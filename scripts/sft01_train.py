#!/usr/bin/env python3
"""SFT01: train the reader on the rows scripts/sft01_data.py left, one arm at a time, and merge it back. Runs on Colab.

Usage (from the generated notebook):
    python scripts/sft01_train.py --out {OUT}
    python scripts/sft01_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_SFT01.md. LoRA sits on every linear layer of the language model and trains in fp16
autocast over fp32 weights, as a T4 has no bf16. The merge adds it into a copy of the original safetensors, because
transformers drops mtp.* on load and the final model must keep every tensor of the base. {OUT} is mirrored to Drive
runs/<run_id>/ and holds only numbers. The rows stay in Drive data/sft01/ and the weights go to Drive weights/sft01/<arm>/.
A run stops before Colab's limit with a checkpoint, and the next run of the same notebook continues the arm from it.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

# Colab has no causal-conv1d, so the reader's linear attention runs its causal conv1d through cuDNN, which keeps an
# execution plan for every input length it meets: up to 10,000 by default. The rows' lengths all differ, which is the
# likeliest reason the training process grew by about 0.07 GB a minute (the card's "学習の途中経過"); the smoke test
# measures it. cuDNN's heuristics pick the same plan for the same shape, so a small cache costs only the rebuilds.
CUDNN_PLAN_CACHE = 64
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", str(CUDNN_PLAN_CACHE))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_common import (ARM_LIMIT_MIN, ARMS, BASE_FILES, BASE_MODEL, BASE_REVISION, END, LORA, MAX_TOKENS, MERGED_DONE,  # noqa: E402
                          RUN_LIMIT_MIN, TRAIN, data_folder, is_lora_layer, merged_folder, read_rows)

BASE_DIR = Path("/content/sft01_base")
MIN_TRANSFORMERS = (5, 5, 3)  # vLLM 0.26.0 asks for it, and Qwen3.5 is in transformers from 5.2.
DEV_CAP = 200
PROBE_STEPS = 3  # The first micro step warms the GPU up and is not timed.
LOG_EVERY = 10
MERGE_MINUTES = 10
FINISH_RESERVE_SEC = 15 * 60  # The dev loss after training, the merge and its check.
# sft_wiki is about 74 optimizer steps, under checkpoint_every: without a clock a lost runtime lost the whole arm.
CHECKPOINT_SEC = 10 * 60
MAX_NAN_STEPS = 10
MERGE_CHECK_ROWS = 2
RECORD_KEYS = ("n_rows", "n_train", "n_dev", "n_dropped_long", "tokens", "dev_loss_before", "dev_loss_after", "optimizer_steps", "micro_steps",
               "seconds", "step_seconds", "estimate_minutes", "lora_b_norm", "nan_steps", "max_memory_gb", "complete", "engineering_failure")


def as_ids(found) -> list:
    """apply_chat_template gives a list, a nested list or a BatchEncoding, depending on the transformers version."""
    if hasattr(found, "keys") and "input_ids" in found.keys():
        found = found["input_ids"]
    if hasattr(found, "tolist"):
        found = found.tolist()
    if found and isinstance(found[0], list):
        if len(found) != 1:
            raise RuntimeError("chat template が 1 つの会話以外を返した")
        found = found[0]
    return [int(token) for token in found]


def prefix_ids(tokenizer, prompt: str) -> list:
    """The official [step7.2] sends the prompt as one user turn, with thinking off."""
    return as_ids(tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=True))


def encode_row(tokenizer, row: dict) -> dict:
    prefix = prefix_ids(tokenizer, row["prompt"])
    target = as_ids(tokenizer(row["target"] + END, add_special_tokens=False)["input_ids"])
    return {"id": row["id"], "split": row["split"], "ids": prefix + target, "n_target": len(target)}


def encode_rows(tokenizer, rows: list, max_tokens: int = MAX_TOKENS) -> tuple:
    """Every row as token ids, and how many were longer than the card allows. Only lengths leave this function."""
    kept, dropped = [], 0
    for row in rows:
        encoded = encode_row(tokenizer, row)
        if len(encoded["ids"]) > max_tokens:
            dropped += 1
        else:
            kept.append(encoded)
    return kept, dropped


def dev_rows(encoded: list, cap: int = DEV_CAP) -> list:
    return sorted((row for row in encoded if row["split"] == "dev"), key=lambda row: row["id"])[:cap]


def train_order(encoded: list, seed: int = TRAIN["seed"]) -> list:
    """The training rows by id, then shuffled once with the card's seed, so a resumed run walks the same order."""
    rows = sorted((row for row in encoded if row["split"] == "train"), key=lambda row: row["id"])
    random.Random(seed).shuffle(rows)
    return rows


def optimizer_steps(n_micro: int, accumulate: int = TRAIN["accumulate"]) -> int:
    return math.ceil(n_micro / accumulate)


def lr_at(step: int, total: int, base_lr: float = TRAIN["lr"], warmup_share: float = TRAIN["warmup_share"]) -> float:
    """Linear warmup over the first share of the optimizer steps, then cosine down to zero."""
    warmup = max(1, math.ceil(warmup_share * total))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def estimate_minutes(step_seconds: float, n_micro: int, n_dev: int) -> float:
    """Training, the dev loss twice (a forward is about a third of a step) and the merge."""
    return round((n_micro + 2 * n_dev / 3) * step_seconds / 60 + MERGE_MINUTES, 1)


def checkpoint_due(step: int, since_sec: float) -> bool:
    """Every checkpoint_every steps, and at least every CHECKPOINT_SEC, so a runtime that dies loses ten minutes."""
    return step % TRAIN["checkpoint_every"] == 0 or since_sec >= CHECKPOINT_SEC


def fits(elapsed_sec: float, more_sec: float, limit_min: float = RUN_LIMIT_MIN, reserve_sec: float = FINISH_RESERVE_SEC) -> bool:
    return elapsed_sec + more_sec + reserve_sec <= limit_min * 60


def lora_names(names) -> list:
    return [name for name in names if is_lora_layer(name)]


def lora_delta(a, b, scaling: float):
    """What LoRA adds to a layer's weight, out x in. Plain matrix products, so numpy arrays work as well as tensors."""
    return (b @ a) * scaling


def checkpoint_paths(weights_root: Path, arm: str) -> dict:
    folder = Path(weights_root) / arm / "checkpoint"
    return {"folder": folder, "file": folder / "state.pt", "temp": folder / "state.pt.tmp"}


def record_of(stats: dict) -> dict:
    """Numbers only: the keys the card reads, nothing that could carry a prompt or a target."""
    return {key: stats[key] for key in RECORD_KEYS if key in stats}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def version_tuple(text: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def lora_type():
    import torch

    class LoRALinear(torch.nn.Module):
        """base(x) + dropout(x) A^T B^T alpha/r. A starts as peft's does, B at zero, so step 0 is the base model."""

        def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float) -> None:
            super().__init__()
            self.base = base
            self.scaling = alpha / r
            self.dropout = torch.nn.Dropout(dropout)
            self.A = torch.nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
            torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (self.dropout(x) @ self.A.t() @ self.B.t()) * self.scaling

    return LoRALinear


def wrap_lora(model, settings: dict = LORA) -> dict:
    """Freeze everything and put LoRA on the card's layers. Returns the LoRA modules by the name of the layer they wrap."""
    import torch
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    names = lora_names(name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear))
    if not names:
        raise RuntimeError("LoRA を付ける層が 1 つもない")
    LoRALinear = lora_type()
    wrapped = {}
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        wrapped[name] = LoRALinear(getattr(parent, child), settings["r"], settings["alpha"], settings["dropout"])
        setattr(parent, child, wrapped[name])
    return wrapped


def lora_parameters(wrapped: dict) -> list:
    return [parameter for name in sorted(wrapped) for parameter in (wrapped[name].A, wrapped[name].B)]


def target_loss(model, ids: list, n_target: int, autocast: bool = True):
    """Cross entropy on the target tokens only. logits_to_keep keeps the 248k-wide logits to the last n_target + 1 places."""
    import torch
    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], device=device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=autocast and device.type == "cuda"):
        output = model(input_ids=input_ids, logits_to_keep=n_target + 1, use_cache=False)
    logits = output.logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, input_ids[0, -n_target:])


def target_logits(model, ids: list, n_target: int):
    import torch
    with torch.no_grad():
        device = next(model.parameters()).device
        output = model(input_ids=torch.tensor([ids], device=device), logits_to_keep=n_target + 1, use_cache=False)
    return output.logits[0, :-1].float()


def mean_loss(model, rows: list) -> float:
    import torch
    model.eval()
    with torch.no_grad():
        losses = [target_loss(model, row["ids"], row["n_target"]).item() for row in rows]
    model.train()
    return round(sum(losses) / len(losses), 5) if losses else None


def load_model(base_dir: Path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForImageTextToText.from_pretrained(base_dir, dtype=torch.float32)
    return tokenizer, model


def prepare_model(base_dir: Path, seed: int = TRAIN["seed"]) -> tuple:
    import torch
    tokenizer, model = load_model(base_dir)
    torch.manual_seed(seed)
    wrapped = wrap_lora(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda")
    model.train()
    return tokenizer, model, wrapped


def merge_into(base_dir: Path, out_dir: Path, deltas: dict) -> dict:
    """Every tensor of the base under its own key and dtype, with LoRA added to the wrapped layers. Returns the files' SHA-256."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    shas, left = {}, set(deltas)
    for name in BASE_FILES:
        source, target = Path(base_dir) / name, out_dir / name
        if name.endswith(".safetensors"):
            with safe_open(str(source), framework="pt") as handle:
                metadata = handle.metadata()
            tensors = load_file(str(source))
            for layer, delta in deltas.items():
                key = layer + ".weight"
                if key in tensors:
                    weight = tensors[key]
                    tensors[key] = (weight.float() + delta.to(torch.float32)).to(weight.dtype).contiguous()
                    left.discard(layer)
            save_file(tensors, str(target), metadata=metadata)
            del tensors
        else:
            shutil.copyfile(source, target)
        shas[name] = sha256_of(target)
    if left:
        raise RuntimeError(f"統合で重みが見つからない層が {len(left)} ある")
    return shas


def deltas_of(wrapped: dict) -> dict:
    return {name: lora_delta(module.A.detach().float().cpu(), module.B.detach().float().cpu(), module.scaling) for name, module in wrapped.items()}


def merge_check(model, merged_dir: Path, rows: list) -> dict:
    """The merged model, loaded fresh, against the LoRA model on a few dev rows: same argmax, and how far the logits move."""
    import torch
    from transformers import AutoModelForImageTextToText
    model.eval()
    merged = AutoModelForImageTextToText.from_pretrained(merged_dir, dtype=torch.float32).to("cuda").eval()
    same, total, largest = 0, 0, 0.0
    for row in rows:
        first, second = target_logits(model, row["ids"], row["n_target"]), target_logits(merged, row["ids"], row["n_target"])
        same += int((first.argmax(-1) == second.argmax(-1)).sum())
        total += first.shape[0]
        largest = max(largest, float((first - second).abs().max()))
    del merged
    torch.cuda.empty_cache()
    model.train()
    return {"n_rows": len(rows), "n_positions": total, "argmax_same": round(same / total, 4) if total else None, "max_abs_diff": round(largest, 4)}


def save_checkpoint(paths: dict, state: dict) -> None:
    import torch
    paths["folder"].mkdir(parents=True, exist_ok=True)
    torch.save(state, paths["temp"])
    os.replace(paths["temp"], paths["file"])


def load_checkpoint(paths: dict):
    import torch
    if not paths["file"].exists():
        return None
    return torch.load(paths["file"], map_location="cpu", weights_only=False)


def probe_seconds(model, rows: list) -> float:
    """Forward and backward on the first rows of the order, then thrown away. Only their time is kept."""
    import torch
    times = []
    for row in rows[:PROBE_STEPS]:
        torch.cuda.synchronize()
        started = time.time()
        target_loss(model, row["ids"], row["n_target"]).backward()
        torch.cuda.synchronize()
        times.append(time.time() - started)
    model.zero_grad(set_to_none=True)
    timed = times[1:] or times
    return round(sum(timed) / len(timed), 3)


def train_arm(arm: str, rows: list, out: Path, weights_root: Path, base_dir: Path, commit: str, started: float, clock, mirror, arm_limit_min: float = ARM_LIMIT_MIN, run_limit_min: float = RUN_LIMIT_MIN) -> str:
    """One arm until it is merged, or until this run's time is up. Returns "done" or "remaining"."""
    import torch
    STAGE["name"] = f"{arm} の準備"
    tokenizer, model, wrapped = prepare_model(base_dir)
    encoded, dropped = encode_rows(tokenizer, rows)
    order, dev = train_order(encoded), dev_rows(encoded)
    if not order or not dev:
        raise RuntimeError(f"{arm}: 学習か検証の行がない")
    lengths = [len(row["ids"]) for row in encoded]
    stats = {"n_rows": len(rows), "n_train": len(order), "n_dev": len(dev), "n_dropped_long": dropped,
             "tokens": {"mean": round(sum(lengths) / len(lengths), 1), "max": max(lengths)}}
    n_micro = len(order) * TRAIN["epochs"]
    total = optimizer_steps(n_micro)
    parameters = lora_parameters(wrapped)
    optimizer = torch.optim.AdamW(parameters, lr=TRAIN["lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    paths = checkpoint_paths(weights_root, arm)
    saved = load_checkpoint(paths)
    fresh = saved is None
    if fresh:
        STAGE["name"] = f"{arm} の時間の見積もり"
        step_seconds = probe_seconds(model, order)
        estimate = estimate_minutes(step_seconds, n_micro, len(dev))
        stats.update(step_seconds=step_seconds, estimate_minutes=estimate)
        log(f"{arm}: 1 micro step {step_seconds} s / 見積もり {estimate} 分 / 学習 {len(order)} 行 / 検証 {len(dev)} 行 / 長すぎて落とした {dropped} 行")
        if estimate > arm_limit_min:
            stats.update(complete=False, engineering_failure=f"学習が {arm_limit_min} 分を超える見込み（{estimate} 分）")
            write_json(out / f"train_{arm}.json", record_of(stats))
            mirror()
            raise RuntimeError(f"{arm}: 学習が {arm_limit_min} 分を超える見込み（{estimate} 分）なので始めない（engineering 失敗）")
        STAGE["name"] = f"{arm} の学習前の検証損失"
        state = {"step": 0, "position": 0, "micro_steps": 0, "seconds": 0.0, "nan_steps": 0, "losses": [], "step_seconds": step_seconds,
                 "estimate_minutes": estimate, "dev_loss_before": mean_loss(model, dev)}
    else:
        for name, module in wrapped.items():
            module.A.data.copy_(saved["lora"][name]["A"])
            module.B.data.copy_(saved["lora"][name]["B"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"]["torch"])
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        state = saved["state"]
        log(f"{arm}: 保存した途中経過から続ける / optimizer step {state['step']} / {total}")
    stats.update(step_seconds=state["step_seconds"], estimate_minutes=state["estimate_minutes"], dev_loss_before=state["dev_loss_before"])

    saved_at = {"clock": clock()}

    def checkpoint() -> None:
        saved_at["clock"] = clock()
        save_checkpoint(paths, {"lora": {name: {"A": module.A.detach().cpu(), "B": module.B.detach().cpu()} for name, module in wrapped.items()},
                                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, "state": state})
        write_json(out / f"train_{arm}.json", record_of({**stats, **progress(), "complete": False}))
        write_json(out / f"loss_{arm}.json", state["losses"])
        mirror()

    def progress() -> dict:
        return {"optimizer_steps": state["step"], "micro_steps": state["micro_steps"], "seconds": round(state["seconds"]), "nan_steps": state["nan_steps"],
                "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}

    if fresh:
        checkpoint()  # The estimate and the dev loss before training reach Drive, and with them the run folder.
    STAGE["name"] = f"{arm} の学習"
    while state["step"] < total:
        if not fits(clock() - started, TRAIN["accumulate"] * state["step_seconds"], limit_min=run_limit_min):
            checkpoint()
            log(f"{arm}: この実行の時間を使い切るので止める。同じ notebook をもう一度実行すると続きから始まる")
            return "remaining"
        step_started = clock()
        batch = order[state["position"]:state["position"] + TRAIN["accumulate"]]
        losses = []
        for row in batch:
            loss = target_loss(model, row["ids"], row["n_target"])
            if not torch.isfinite(loss):
                state["nan_steps"] += 1
                if state["nan_steps"] > MAX_NAN_STEPS:
                    checkpoint()
                    raise RuntimeError(f"{arm}: 損失が NaN になった micro step が {MAX_NAN_STEPS} を超えた（engineering 失敗）")
                continue
            scaler.scale(loss / len(batch)).backward()
            losses.append(loss.item())
        if losses:  # GradScaler cannot step an optimizer that saw no gradient.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, TRAIN["clip"])
            for group in optimizer.param_groups:
                group["lr"] = lr_at(state["step"], total)
            scaler.step(optimizer)
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        state["position"] += len(batch)
        state["micro_steps"] += len(batch)
        state["step"] += 1
        state["seconds"] += clock() - step_started
        if state["step"] % LOG_EVERY == 0 or state["step"] == total:
            entry = {"step": state["step"], "loss": round(sum(losses) / len(losses), 5) if losses else None, "lr": lr_at(state["step"] - 1, total), "scale": scaler.get_scale()}
            state["losses"].append(entry)
            log(f"{arm}: optimizer step {state['step']} / {total}", entry)
        if checkpoint_due(state["step"], clock() - saved_at["clock"]):
            checkpoint()

    STAGE["name"] = f"{arm} の学習後の検証損失"
    checkpoint()
    stats["dev_loss_after"] = mean_loss(model, dev)
    stats["lora_b_norm"] = round(math.sqrt(sum(float(module.B.detach().float().pow(2).sum()) for module in wrapped.values())), 5)
    optimizer.state.clear()  # Its moments are in the checkpoint; the merge check needs the memory.
    torch.cuda.empty_cache()

    STAGE["name"] = f"{arm} の統合"
    folder = merged_folder(weights_root, arm)
    shas = merge_into(base_dir, folder, deltas_of(wrapped))
    STAGE["name"] = f"{arm} の統合の確認"
    write_json(out / f"merge_check_{arm}.json", merge_check(model, folder, dev[:MERGE_CHECK_ROWS]))
    write_json(out / f"train_{arm}.json", record_of({**stats, **progress(), "complete": True}))
    write_json(out / f"loss_{arm}.json", state["losses"])
    # Written last: its presence tells a later run, and the evaluation, that the arm is finished.
    write_json(folder / MERGED_DONE, {"arm": arm, "commit": commit, "steps": state["step"], "lora": LORA, "train": TRAIN, "sha256": shas})
    mirror()
    log(f"{arm}: 統合した / 検証損失 {stats['dev_loss_before']} → {stats['dev_loss_after']}")
    del model
    torch.cuda.empty_cache()
    return "done"


def download_base(base_dir: Path = BASE_DIR) -> Path:
    from huggingface_hub import snapshot_download
    STAGE["name"] = "元のモデルの取得"
    snapshot_download(BASE_MODEL, revision=BASE_REVISION, allow_patterns=list(BASE_FILES), local_dir=str(base_dir))
    missing = [name for name in BASE_FILES if not (base_dir / name).exists()]
    if missing:
        raise RuntimeError(f"元のモデルのファイルが足りない: {missing}")
    return base_dir


def run_stages(out: Path, data_dir, weights_root: Path, commit: str, mirror, base_dir: Path | None = None, train_one=train_arm, download=download_base, clock=time.time, arms=tuple(ARMS), rows_of=read_rows) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    finished_before = [arm for arm in arms if (merged_folder(weights_root, arm) / MERGED_DONE).exists()]
    todo = [arm for arm in arms if arm not in finished_before]
    done, remaining = [], []
    if todo:
        base = base_dir or download()
        for arm in todo:
            if remaining:
                remaining.append(arm)
                continue
            result = train_one(arm, rows_of(data_dir, arm), out, weights_root, base, commit, started, clock, mirror)
            (done if result == "done" else remaining).append(arm)
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


CONV_PROBE_LENGTHS = 120
CONV_PROBE = """
import json, os, sys
import torch
channels, kernel, lengths = (int(value) for value in sys.argv[1:4])
def rss():
    with open("/proc/self/statm") as stream:
        return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
weight = torch.randn(channels, 1, kernel, device="cuda")
def step(length):
    x = torch.randn(1, channels, length, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = torch.nn.functional.conv1d(x, weight, padding=kernel - 1, groups=channels)
    y.float().sum().backward()
step(64)
torch.cuda.synchronize()
before = rss()
for length in range(2001, 2001 + lengths):
    step(length)
torch.cuda.synchronize()
print(json.dumps({"mb": round((rss() - before) / 1e6, 1)}))
"""


def conv_plan_growth(channels: int, kernel: int, limit: int | None, lengths: int = CONV_PROBE_LENGTHS) -> float | None:
    """How much a fresh process grows over `lengths` new input lengths of the model's causal conv1d, forward and
    backward under fp16 autocast as in training. limit None is torch's default cache. None when the probe fails:
    it is a record, not a gate."""
    import subprocess
    env = {key: value for key, value in os.environ.items() if key != "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT"}
    if limit is not None:
        env["TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT"] = str(limit)
    found = subprocess.run([sys.executable, "-c", CONV_PROBE, str(channels), str(kernel), str(lengths)], env=env, capture_output=True, text=True, timeout=600)
    if found.returncode != 0:
        log("畳み込みの確かめが失敗した（記録だけで、止めない）:", found.stderr.strip().splitlines()[-1:] or found.returncode)
        return None
    return json.loads(found.stdout.strip().splitlines()[-1])["mb"]


def smoke(out: Path) -> None:
    """Dependencies, the LoRA and merge arithmetic on a tiny model, and two real steps of the base model on made-up tokens."""
    import tempfile

    import torch
    import transformers
    from safetensors.torch import load_file, save_file
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if version_tuple(transformers.__version__) < MIN_TRANSFORMERS:
        raise RuntimeError(f"transformers が古い: {transformers.__version__}")
    importlib.import_module("safetensors")

    STAGE["name"] = "煙試験: LoRA と統合の計算"
    torch.manual_seed(0)
    layer = torch.nn.Linear(8, 6, bias=False)
    tiny = torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"language_model": torch.nn.ModuleDict({"layers": torch.nn.ModuleList([torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict({"gate_proj": layer})})])})})})
    original = layer.weight.detach().clone()
    wrapped = wrap_lora(tiny)
    if list(wrapped) != ["model.language_model.layers.0.mlp.gate_proj"]:
        raise RuntimeError("LoRA を付けた層が想定と違う")
    module = wrapped["model.language_model.layers.0.mlp.gate_proj"]
    module.B.data.normal_()
    module.eval()
    x = torch.randn(3, 8)
    delta = deltas_of(wrapped)["model.language_model.layers.0.mlp.gate_proj"]
    if not torch.allclose(module(x), x @ (original + delta).t(), atol=1e-5):
        raise RuntimeError("LoRA の出力と統合した重みの出力が違う")
    with tempfile.TemporaryDirectory() as folder:
        base, merged = Path(folder) / "base", Path(folder) / "merged"
        base.mkdir()
        weights = {"model.language_model.layers.0.mlp.gate_proj.weight": original.to(torch.bfloat16), "mtp.fc.weight": torch.ones(2, 2, dtype=torch.bfloat16)}
        for name in BASE_FILES:
            if name.endswith(".safetensors"):
                save_file(weights, str(base / name), metadata={"format": "pt"})
            else:
                (base / name).write_text("{}", encoding="utf-8")
        merge_into(base, merged, {"model.language_model.layers.0.mlp.gate_proj": delta})
        found = load_file(str(merged / next(name for name in BASE_FILES if name.endswith(".safetensors"))))
        if set(found) != set(weights) or found["mtp.fc.weight"].dtype != torch.bfloat16 or not torch.equal(found["mtp.fc.weight"], weights["mtp.fc.weight"]):
            raise RuntimeError("統合で触らない重みが変わった")
        if not torch.allclose(found["model.language_model.layers.0.mlp.gate_proj.weight"].float(), (original + delta), rtol=1e-2, atol=1e-2):
            raise RuntimeError("統合した重みが LoRA の差分と合わない")

    STAGE["name"] = "煙試験: 元のモデルで 2 step"
    base_dir = download_base()
    tokenizer, model, _ = prepare_model(base_dir)
    prompt = "次の資料だけを根拠に質問に答えてください。\n\n資料:\n" + "合成の文です。" * 400 + "\n\n質問: 合成の問い"
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    if prefix_ids(tokenizer, prompt) != as_ids(tokenizer(rendered, add_special_tokens=False)["input_ids"]):
        raise RuntimeError("chat template のトークン列が、描いた文字列のトークン列と違う")
    row = encode_row(tokenizer, {"id": "smoke", "split": "train", "prompt": prompt, "target": '{"answer":"合成","chunk_id":1}'})
    seconds = probe_seconds(model, [row, row])
    STAGE["name"] = "煙試験: 長さごとの cuDNN の計画で増えるメモリ"
    conv = next(module for module in model.modules() if isinstance(module, torch.nn.Conv1d))
    channels, _, kernel = conv.weight.shape
    growth = {name: conv_plan_growth(channels, kernel, limit) for name, limit in (("default", None), ("capped", CUDNN_PLAN_CACHE))}
    log("長さ", CONV_PROBE_LENGTHS, "通りの畳み込みで増えたメモリ（MB）:", growth)
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0), "transformers": transformers.__version__, "tokens": len(row["ids"]), "step_seconds": seconds,
                                       "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                       "conv_plan_mb": {**growth, "lengths": CONV_PROBE_LENGTHS, "channels": channels, "kernel": kernel}})
    log("煙試験に合格 / 1 micro step", seconds, "s /", len(row["ids"]), "トークン")


def run(out: Path, work: Path, data_root: Path, weights_root: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        commit = cv02_job.bundle_commit()
        mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
        return run_stages(out, data_folder(data_root, commit), weights_root, commit, mirror, **kwargs)
    finally:
        stop.set()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft01]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(BASE_DIR), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    root = destination.parents[1]
    (args.out.parent / "work").mkdir(parents=True, exist_ok=True)
    run(args.out, args.out.parent / "work", data_root=root / "data" / "sft01", weights_root=root / "weights" / "sft01", mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
