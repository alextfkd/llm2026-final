#!/usr/bin/env python3
"""SFT06: train the search writer sft_hop on the rows scripts/sft06_data.py left, with SFT01's training over three epochs, and merge it back. Runs on Colab.

Usage (from the generated notebook):
    python scripts/sft06_train.py --out {OUT}
    python scripts/sft06_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-12_SFT06.md (学習). Everything is SFT01's (scripts/sft01_train.py: the base model and its
revision, LoRA on every linear layer of the language model, the rate and its schedule, fp16 autocast with GradScaler,
loss on the assistant's tokens only, the merge into a copy of the base safetensors and its check) but the number of
epochs. sft01_train.train_arm walks its one shuffled order once: with TRAIN["epochs"] = 3 it would run its last two
thirds of optimizer steps on empty batches, as its position is never rewound. So the order here is built whole first:
epoch e is the training rows shuffled with seed + e, the three are joined, every micro step takes the next row of that
list and every optimizer step the next 16 (the last one fewer), so there are 3 x n_train micro steps and no empty batch.
The prompt is one user turn rendered with enable_thinking=False, as the search LLM's worker sends it through vLLM, and
the rows are checked against that rendering before training. The rows are read from Drive data/sft06/<commit>/ of this
bundle's own commit, after their SHA-256 is checked against done.json. {OUT} is mirrored to Drive runs/<run_id>/ and
holds only counts and losses; an exception leaves failure.json with the stage, the type and counts. The checkpoint and
the merged model go to Drive weights/sft06/sft_hop/; running the same notebook again continues from the checkpoint.
Run it on a T4 with high RAM: the merge needs about 10 GB more for a moment.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft01_train  # noqa: E402  First: its import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
import sft06_common as common  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_common import LORA, MAX_TOKENS, MERGED_DONE, merged_folder  # noqa: E402
from sft01_train import (ARM_LIMIT_MIN, BASE_DIR, LOG_EVERY, MAX_NAN_STEPS, MERGE_CHECK_ROWS, RUN_LIMIT_MIN, as_ids, checkpoint_due, checkpoint_paths,  # noqa: E402
                         dev_rows, encode_row, estimate_minutes, fits, lr_at, optimizer_steps, prefix_ids)
from sft06_common import ARM, EPOCHS, MAX_LOSS_RATIO, TRAIN, EngineeringFailure, sha256_text  # noqa: E402

MIN_MERGE_ARGMAX = 0.99  # SFT01's line (scripts/sft01_report.py): the merged model's argmax on the dev rows' targets.
MIN_RAM_GB = 20  # A standard T4 has 12.7 GB, the high-RAM one about 50.
CHAT_CHECK_ROWS = 3  # The card: at least three rows against the worker's rendering.
RECORD_KEYS = ("n_rows", "n_train", "n_dev", "n_dev_compositional", "by_kind_train", "n_dropped_long", "dropped_long_by_kind", "n_compositional_after_length", "tokens", "epochs",
               "micro_steps_expected",
               "chat_check", "dev_loss_before", "dev_loss_after", "dev_loss_compositional_before", "dev_loss_compositional_after", "compositional_loss_ratio",
               "passes_compositional_loss", "optimizer_steps", "micro_steps", "empty_batches", "seconds", "step_seconds", "estimate_minutes", "lora_b_norm", "nan_steps",
               "max_memory_gb", "ram_gb", "merge_argmax_same", "complete", "verdict", "engineering_failure")


def encode_rows(tokenizer, rows: list, max_tokens: int = MAX_TOKENS) -> tuple:
    """SFT01's encoding, each row keeping its kind; the rows longer than the card allows are dropped and counted by kind."""
    kept, dropped = [], Counter()
    for row in rows:
        encoded = {**encode_row(tokenizer, row), "kind": row["kind"]}
        if len(encoded["ids"]) > max_tokens:
            dropped[row["kind"]] += 1
        else:
            kept.append(encoded)
    return kept, dropped


def epoch_order(encoded: list, epochs: int = EPOCHS, seed: int = TRAIN["seed"]) -> list:
    """The card's order: epoch e is the training rows (by id) shuffled with seed + e, and the epochs are joined.

    Epoch 0 is SFT01's train_order, so the first third walks what SFT01 would have walked.
    """
    rows = sorted((row for row in encoded if row["split"] == "train"), key=lambda row: row["id"])
    order = []
    for epoch in range(epochs):
        shuffled = list(rows)
        random.Random(seed + epoch).shuffle(shuffled)
        order += shuffled
    return order


def order_sha(order: list) -> str:
    """The order by row id, so a resumed run can tell it walks the same list."""
    return sha256_text("\n".join(row["id"] for row in order))


def new_state(order: list, commit: str, rows_sha: str | None, step_seconds: float, estimate: float, before: dict) -> dict:
    """A fresh run's state, tied to the bundle commit and the SHA-256 of the rows it trains on, so no later run resumes it on other rows."""
    return {"step": 0, "position": 0, "micro_steps": 0, "empty_batches": 0, "seconds": 0.0, "nan_steps": 0, "losses": [], "step_seconds": step_seconds,
            "estimate_minutes": estimate, "dev_loss_before": before["all"], "dev_loss_compositional_before": before["compositional"], "order_sha": order_sha(order),
            "commit": commit, "rows_sha256": rows_sha}


def resume_mismatch(state: dict, order: list, commit: str, rows_sha: str | None) -> str | None:
    """Why a saved checkpoint must not be continued here (names only), or None. Same ids are not enough: the prompts may have changed with the commit."""
    if state.get("commit") != commit or state.get("rows_sha256") != rows_sha:
        return "保存した途中経過は、別の commit か別の学習の行で学習したもの"
    if state.get("order_sha") != order_sha(order):
        return "保存した途中経過の学習の順番が、今の行の順番と違う"
    return None


def compositional_after_length(encoded: list) -> int:
    """The compositional rows left after the length cap, train and dev: the card's 150-row floor is on the rows actually used."""
    return sum(row["kind"] == "compositional" for row in encoded)


def run_steps(state: dict, order: list, total: int, train_step, clock, room, checkpoint, due, accumulate: int = TRAIN["accumulate"]) -> str:
    """Optimizer steps until total, each on the next rows of the order. Returns "done", or "remaining" when room() says this run's time is up.

    train_step(batch, step) does the forward, the backward and the update, and returns the log entry. An empty batch is
    an engineering failure: it would advance the schedule with nothing learned (sft01_train's loop past one epoch).
    """
    while state["step"] < total:
        if not room():
            checkpoint()
            return "remaining"
        step_started = clock()
        batch = order[state["position"]:state["position"] + accumulate]
        if not batch:
            state["empty_batches"] += 1
            checkpoint()
            raise EngineeringFailure(f"空の batch になった（optimizer step {state['step']} / {total}、micro step {state['micro_steps']} / {len(order)}）")
        entry = train_step(batch, state["step"])
        state["position"] += len(batch)
        state["micro_steps"] += len(batch)
        state["step"] += 1
        state["seconds"] += clock() - step_started
        if state["step"] % LOG_EVERY == 0 or state["step"] == total:
            state["losses"].append({"step": state["step"], **entry})
            log(f"{ARM}: optimizer step {state['step']} / {total}", entry)
        if due(state["step"]):
            checkpoint()
    return "done"


def mean_of(values: list):
    return round(sum(values) / len(values), 5) if values else None


def dev_losses(losses: dict, dev: list) -> dict:
    """The dev loss over all dev rows and over the compositional ones only (the engagement line), from one pass."""
    return {"all": mean_of([losses[row["id"]] for row in dev]), "compositional": mean_of([losses[row["id"]] for row in dev if row["kind"] == "compositional"])}


def loss_ratio(before, after):
    return round(after / before, 4) if before and after is not None else None


def chat_check(tokenizer, prompts: list) -> dict:
    """The training's prompt tokens against the worker's: vLLM's chat renders one user turn with enable_thinking=False to text, then tokenizes it."""
    same = 0
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        mine = prefix_ids(tokenizer, prompt)
        same += mine == as_ids(tokenizer(rendered, add_special_tokens=False)["input_ids"]) == as_ids(tokenizer(rendered, add_special_tokens=True)["input_ids"])
    return {"n": len(prompts), "same": same, "ok": len(prompts) >= CHAT_CHECK_ROWS and same == len(prompts)}


def ram_gb() -> float | None:
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        return None
    return None


def check_ram(found: float | None) -> None:
    if found is not None and found < MIN_RAM_GB:
        raise EngineeringFailure(f"メモリが {found} GB しかない。統合で止まるので、T4 のハイメモリのランタイムで実行する（{MIN_RAM_GB} GB 以上）")


def record_of(stats: dict) -> dict:
    """Numbers only: the keys the card reads, nothing that could carry a prompt or a target."""
    return {key: stats[key] for key in RECORD_KEYS if key in stats}


def row_losses(model, rows: list) -> dict:
    import torch
    model.eval()
    with torch.no_grad():
        found = {row["id"]: sft01_train.target_loss(model, row["ids"], row["n_target"]).item() for row in rows}
    model.train()
    return found


def train_hop(arm: str, rows: list, out: Path, weights_root: Path, base_dir: Path, commit: str, started: float, clock, mirror, arm_limit_min: float = ARM_LIMIT_MIN,
              run_limit_min: float = RUN_LIMIT_MIN, rows_sha: str | None = None) -> str:
    """sft_hop until it is merged, or until this run's time is up. Returns "done" or "remaining". sft01_train.train_arm's steps, on the card's order.

    rows_sha is the SHA-256 of rows.jsonl from done.json: the checkpoint keeps it with the commit, and a resume on anything else stops.
    """
    if arm != ARM:
        raise EngineeringFailure(f"SFT06 の腕は {ARM} だけ")
    import torch
    STAGE["name"] = f"{arm} の準備"
    tokenizer, model, wrapped = sft01_train.prepare_model(base_dir)
    probe_rows = sorted(rows, key=lambda row: row["id"])[:CHAT_CHECK_ROWS]
    checked = chat_check(tokenizer, [row["prompt"] for row in probe_rows])
    log(f"{arm}: 学習のトークン列とワーカーの描き方が同じ行", checked["same"], "/", checked["n"])
    encoded, dropped = encode_rows(tokenizer, rows)
    order, dev = epoch_order(encoded), dev_rows(encoded)
    n_train = len(order) // EPOCHS
    lengths = [len(row["ids"]) for row in encoded]
    stats = {"n_rows": len(rows), "n_train": n_train, "n_dev": len(dev), "n_dev_compositional": sum(row["kind"] == "compositional" for row in dev),
             "by_kind_train": dict(sorted(Counter(row["kind"] for row in encoded if row["split"] == "train").items())), "n_dropped_long": sum(dropped.values()),
             "dropped_long_by_kind": dict(sorted(dropped.items())), "tokens": {"mean": round(sum(lengths) / len(lengths), 1) if lengths else None, "max": max(lengths, default=None)},
             "n_compositional_after_length": compositional_after_length(encoded), "epochs": EPOCHS, "micro_steps_expected": EPOCHS * n_train, "chat_check": checked,
             "ram_gb": ram_gb()}

    def fail(message: str) -> None:
        write_json(out / f"train_{arm}.json", record_of({**stats, "complete": False, "engineering_failure": message}))
        mirror()
        raise EngineeringFailure(f"{arm}: {message}（engineering 失敗）")

    if stats["n_compositional_after_length"] < common.MIN_COMPOSITIONAL:
        # The card's first row of 総合, above every engineering failure: too few rows is 未検証, not a broken run.
        write_json(out / f"train_{arm}.json", record_of({**stats, "complete": False, "verdict": "未検証"}))
        mirror()
        raise EngineeringFailure(f"{arm}: 長さで落としたあとの compositional の行が {stats['n_compositional_after_length']} 行で {common.MIN_COMPOSITIONAL} 行に届かない。"
                                 "学習しない（総合「未検証」）")
    if not checked["ok"]:
        fail(f"学習の入力のトークン列が、ワーカーの chat の描き方と違う（{checked['same']} / {checked['n']} 行が同じ）")
    if not order or not dev or not stats["n_dev_compositional"]:
        fail("学習か検証の行、または検証用の compositional の行がない")
    n_micro = len(order)
    total = optimizer_steps(n_micro)
    parameters = sft01_train.lora_parameters(wrapped)
    optimizer = torch.optim.AdamW(parameters, lr=TRAIN["lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    paths = checkpoint_paths(weights_root, arm)
    saved = sft01_train.load_checkpoint(paths)
    fresh = saved is None
    if fresh:
        STAGE["name"] = f"{arm} の時間の見積もり"
        step_seconds = sft01_train.probe_seconds(model, order)
        estimate = estimate_minutes(step_seconds, n_micro, len(dev))
        stats.update(step_seconds=step_seconds, estimate_minutes=estimate)
        log(f"{arm}: 1 micro step {step_seconds} s / 見積もり {estimate} 分 / 学習 {n_train} 行 × {EPOCHS} エポック / 検証 {len(dev)} 行（compositional {stats['n_dev_compositional']}）"
            f" / 長すぎて落とした {stats['n_dropped_long']} 行")
        if estimate > arm_limit_min:
            fail(f"学習が {arm_limit_min} 分を超える見込み（{estimate} 分）なので始めない")
        STAGE["name"] = f"{arm} の学習前の検証損失"
        before = dev_losses(row_losses(model, dev), dev)
        state = new_state(order, commit, rows_sha, step_seconds, estimate, before)
    else:
        state = saved["state"]
        mismatch = resume_mismatch(state, order, commit, rows_sha)
        if mismatch:
            fail(f"{mismatch}。続けない。Drive weights/sft06/{arm}/ を別の場所に移してから、もう一度実行する")
        for name, module in wrapped.items():
            module.A.data.copy_(saved["lora"][name]["A"])
            module.B.data.copy_(saved["lora"][name]["B"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"]["torch"])
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        log(f"{arm}: 保存した途中経過から続ける / optimizer step {state['step']} / {total}")
    stats.update({key: state[key] for key in ("step_seconds", "estimate_minutes", "dev_loss_before", "dev_loss_compositional_before")})
    saved_at = {"clock": clock()}

    def progress() -> dict:
        return {"optimizer_steps": state["step"], "micro_steps": state["micro_steps"], "empty_batches": state["empty_batches"], "seconds": round(state["seconds"]),
                "nan_steps": state["nan_steps"], "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}

    def checkpoint() -> None:
        saved_at["clock"] = clock()
        sft01_train.save_checkpoint(paths, {"lora": {name: {"A": module.A.detach().cpu(), "B": module.B.detach().cpu()} for name, module in wrapped.items()},
                                            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, "state": state})
        write_json(out / f"train_{arm}.json", record_of({**stats, **progress(), "complete": False}))
        write_json(out / f"loss_{arm}.json", state["losses"])
        mirror()

    def train_step(batch: list, step: int) -> dict:
        losses = []
        for row in batch:
            loss = sft01_train.target_loss(model, row["ids"], row["n_target"])
            if not torch.isfinite(loss):
                state["nan_steps"] += 1
                if state["nan_steps"] > MAX_NAN_STEPS:
                    checkpoint()
                    raise EngineeringFailure(f"{arm}: 損失が NaN になった micro step が {MAX_NAN_STEPS} を超えた（engineering 失敗）")
                continue
            scaler.scale(loss / len(batch)).backward()
            losses.append(loss.item())
        if losses:  # GradScaler cannot step an optimizer that saw no gradient.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, TRAIN["clip"])
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total)
            scaler.step(optimizer)
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return {"loss": mean_of(losses), "lr": lr_at(step, total), "scale": scaler.get_scale()}

    if fresh:
        checkpoint()  # The estimate and the dev losses before training reach Drive, and with them the run folder.
    STAGE["name"] = f"{arm} の学習"
    result = run_steps(state, order, total, train_step, clock, lambda: fits(clock() - started, TRAIN["accumulate"] * state["step_seconds"], limit_min=run_limit_min),
                       checkpoint, lambda step: checkpoint_due(step, clock() - saved_at["clock"]))
    if result == "remaining":
        log(f"{arm}: この実行の時間を使い切るので止める。同じ notebook をもう一度実行すると続きから始まる")
        return "remaining"
    if state["micro_steps"] != EPOCHS * n_train or state["empty_batches"]:
        fail(f"micro step が {state['micro_steps']} で {EPOCHS} × 学習の行 {n_train} と違う、または空の batch が {state['empty_batches']} 回")

    STAGE["name"] = f"{arm} の学習後の検証損失"
    checkpoint()
    after = dev_losses(row_losses(model, dev), dev)
    ratio = loss_ratio(stats["dev_loss_compositional_before"], after["compositional"])
    stats.update(dev_loss_after=after["all"], dev_loss_compositional_after=after["compositional"], compositional_loss_ratio=ratio,
                 passes_compositional_loss=ratio is not None and ratio <= MAX_LOSS_RATIO,
                 lora_b_norm=round(math.sqrt(sum(float(module.B.detach().float().pow(2).sum()) for module in wrapped.values())), 5))
    if any(value is None or not math.isfinite(value) for value in (after["all"], after["compositional"])):
        fail("学習後の検証損失が NaN")
    optimizer.state.clear()  # Its moments are in the checkpoint; the merge check needs the memory.
    torch.cuda.empty_cache()

    STAGE["name"] = f"{arm} の統合"
    folder = merged_folder(weights_root, arm)
    shas = sft01_train.merge_into(base_dir, folder, sft01_train.deltas_of(wrapped))
    STAGE["name"] = f"{arm} の統合の確認"
    merge = sft01_train.merge_check(model, folder, dev[:MERGE_CHECK_ROWS])
    write_json(out / f"merge_check_{arm}.json", merge)
    stats["merge_argmax_same"] = merge["argmax_same"]
    if merge["argmax_same"] is None or merge["argmax_same"] < MIN_MERGE_ARGMAX:
        fail(f"統合の前後で出力が違う（argmax の一致 {merge['argmax_same']}、線 {MIN_MERGE_ARGMAX}）")
    write_json(out / f"train_{arm}.json", record_of({**stats, **progress(), "complete": True}))
    write_json(out / f"loss_{arm}.json", state["losses"])
    # Written last, in sft01_train's form: its presence tells a later run, and CV35, that the arm is finished.
    write_json(folder / MERGED_DONE, {"arm": arm, "commit": commit, "steps": state["step"], "lora": LORA, "train": TRAIN, "sha256": shas})
    mirror()
    log(f"{arm}: 統合した / 検証損失 {stats['dev_loss_before']} → {stats['dev_loss_after']} / compositional {stats['dev_loss_compositional_before']} → "
        f"{stats['dev_loss_compositional_after']}（比 {ratio}、線 {MAX_LOSS_RATIO} 以下）")
    del model
    torch.cuda.empty_cache()
    return "done"


def merged_commit(weights_root: Path) -> str | None:
    """The commit a merged sft_hop was trained at, "" when merged.json does not say, None when there is no merged.json."""
    path = merged_folder(weights_root, ARM) / MERGED_DONE
    if not path.exists():
        return None
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(found.get("commit") or "") if isinstance(found, dict) else ""


def run_stages(out: Path, data_dir: Path, weights_root: Path, commit: str, mirror, **kwargs) -> dict:
    """SFT01's stages (skip a merged arm, download the base, train), for the one arm.

    A merged sft_hop counts as finished only when it was trained at this bundle's commit (so on these rows). One from
    another commit is neither skipped nor trained over: the run stops and says to move it aside.
    """
    marker = common.finished(data_dir)
    if marker is None:
        raise EngineeringFailure("学習データの done.json がない、または行の数か SHA-256 が記録と違う")
    merged = merged_commit(weights_root)
    if merged is not None and merged != commit:
        raise EngineeringFailure(f"Drive weights/sft06/{ARM}/merged/ は別の commit（{merged[:12] or '記録なし'}）の学習で、この bundle は {commit[:12]}。"
                                 f"weights/sft06/{ARM}/ を別の場所に移してから、もう一度実行する")
    train_one = kwargs.pop("train_one", train_hop)

    def train_this(*args) -> str:
        return train_one(*args, rows_sha=marker["sha256"])

    return sft01_train.run_stages(out, data_dir, weights_root, commit, mirror, arms=(ARM,), rows_of=lambda folder, arm: common.read_rows(folder), train_one=train_this, **kwargs)


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        STAGE["name"] = "学習データとメモリを確かめる"
        check_ram(ram_gb())
        commit = cv02_job.bundle_commit()
        folder = common.rows_folder(drive / "data" / "sft06", commit)
        mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
        common.stamp_commit(out, "sft06train", commit)
        mirror()
        return run_stages(out, folder, drive / "weights" / "sft06", commit, mirror, **kwargs)
    finally:
        stop.set()


SMOKE_DOCS = [("架空の本", "架空の本は乙山太郎が書いた。"), ("乙山太郎", "乙山太郎は架空の作家である。"), ("丙", "無関係の本文。" * 50)]
SMOKE_QUESTIONS = ("架空の本の作者の生年は", "架空の町にある塔の高さは", "甲と乙はどちらが先に生まれたか")


def smoke_prompts(template: str) -> list:
    """Three prompts of the training's shape, from the cell's own template and made-up documents."""
    docs = "\n\n".join(f"{title}\n{text}" for title, text in SMOKE_DOCS)
    return [template % (docs, question) for question in SMOKE_QUESTIONS]


def check_plan(n_train: int = 37) -> dict:
    """The card's order on made-up rows: three epochs, each a shuffle, 3 x n_train micro steps and no empty batch."""
    encoded = [{"id": f"r{i:03d}", "split": "train", "kind": "compositional"} for i in range(n_train)] + [{"id": "d", "split": "dev", "kind": "niilc"}]
    order = epoch_order(encoded)
    total = optimizer_steps(len(order))
    state = {"step": 0, "position": 0, "micro_steps": 0, "empty_batches": 0, "seconds": 0.0, "losses": []}
    sizes: list = []
    run_steps(state, order, total, lambda batch, step: sizes.append(len(batch)) or {"loss": 0.0}, lambda: 0.0, lambda: True, lambda: None, lambda step: False)
    found = {"micro_steps": state["micro_steps"], "expected": EPOCHS * n_train, "optimizer_steps": total, "empty_batches": state["empty_batches"], "smallest_batch": min(sizes)}
    epochs = [order[i * n_train:(i + 1) * n_train] for i in range(EPOCHS)]
    if found["micro_steps"] != found["expected"] or found["empty_batches"] or not found["smallest_batch"] \
            or any(sorted(r["id"] for r in epoch) != sorted(r["id"] for r in encoded[:n_train]) for epoch in epochs) or epochs[0] == epochs[1]:
        raise RuntimeError("合成データでの確認に失敗: 学習の順番")
    return found


def smoke(out: Path) -> None:
    """SFT01's smoke test (LoRA and merge arithmetic, two real steps of the base model), then the card's order and the worker's rendering on three rows."""
    from transformers import AutoTokenizer
    found = ram_gb()
    check_ram(found)
    plan = check_plan()
    sft01_train.smoke(out)
    STAGE["name"] = "煙試験: ワーカーの描き方"
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    checked = chat_check(tokenizer, smoke_prompts(common.hop_template(out)))
    if not checked["ok"]:
        raise RuntimeError(f"学習の入力のトークン列が、ワーカーの chat の描き方と違う（{checked['same']} / {checked['n']} 行）")
    write_json(out / "smoke_sft06.json", {"ram_gb": found, "plan": plan, "chat_check": checked})
    log("SFT06 の煙試験に合格 / 描き方", checked["same"], "/", checked["n"], "/ 順番", plan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft06]"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        def smoke_work() -> None:
            stop = cv01_job.start_heartbeat(str(BASE_DIR), busy=cv02_job.gpu_busy)
            try:
                smoke(args.out)
            finally:
                stop.set()

        return common.guarded(args.out, smoke_work)

    def work() -> None:
        destination = Path(os.environ["OPS_MIRROR_DEST"])
        work_dir = args.out.parent / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        run(args.out, work_dir, destination.parents[1], mirror_dest=destination)
        log("完了")

    return common.guarded(args.out, work)


if __name__ == "__main__":
    sys.exit(main())
