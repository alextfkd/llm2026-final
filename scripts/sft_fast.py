"""SFT01's training on flash-linear-attention's kernel, checked against the slow one before it goes on.

Qwen3.5's linear-attention layers run transformers' own gated delta rule (a Python loop over chunks) unless the fla package is installed;
every SFT training so far ran that loop, with the CPU at 100%. RL03 trained on fla's kernel on an A100 and found it fast only once the
inputs' lengths were few (prompts/2026-11-17_RL03.md). This module does the same for SFT01's loop, for a training already running:

  ensure_fla()   installs fla-core in this runtime (before transformers is imported), so the model takes fla's kernel;
  padded()       makes SFT01's loss pad each row on the right to a multiple of 128 tokens (the model is causal: the padding changes
                 nothing before it) and reads the logits at the target's own places;
  train_one()    before SFT01's train_arm goes on, checks on this runtime's model that the fast loss is the slow one's (the dev loss
                 the checkpoint recorded, and loss and LoRA gradients against transformers' own kernel on a few rows) and that it is
                 faster. If a check fails, give_up() takes fla-core out and starts the job again with --slow: the same training as before.

The rows, the order, the settings and the experiment's key do not change: a training goes on from its checkpoint.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import sft01_train
from cv01_job import STAGE, log, write_json

FLA_PIN = "fla-core==0.6.0"  # RL02's and RL03's: the fla package alone (it needs einops only).
BUCKET = 128  # RL03's: the inputs' lengths are multiples of this, so the kernel meets few shapes.
DEV_TOLERANCE = 0.005  # SFT13's: the dev loss before training, fast against the recorded slow one.
LOSS_GAP, GRAD_ERROR = 0.02, 0.05  # A row's loss, and the LoRA gradients' relative L2 error (RL03's line), fast against transformers' kernel.
# The gradients are compared as the training computes them: its backward starts from scaler.scale(loss / 16). GradScaler starts at 2 ** 16
# and halves at every overflow; in every training on record it stood at 256 to 1024 after the first tens of steps (audits/sft01train_*,
# sft02train_*; sft19's full runs: 1024 at step 10). The check takes the checkpoint's scale, and no more than SETTLED_SCALE.
SETTLED_SCALE = 256.0
# The second line, read only when GRAD_ERROR fails. At the training's scale a row with a small loss is rounded coarsely in fp16 on either
# kernel, so fast against slow says little; each is then measured against the same row's gradient in float32 on transformers' kernel. Over
# the checked rows, the fast gradient's mean error may be EXACT_RATIO times the slow one's (the slow one is what every earlier training
# used) or EXACT_FLOOR, whichever is larger, and no row's may pass EXACT_CAP.
EXACT_RATIO, EXACT_FLOOR, EXACT_CAP = 1.5, 0.10, 0.25
CHECK_ROWS = 2
CHECK_POOL = 64  # The gradients are compared on the shortest rows of the order's first ones: that pass runs without gradient checkpointing (eval mode), which a long row cannot afford.
SPEED_ROWS = 6  # Each is run twice; the second pass is timed (the first meets the shapes).
MIN_GAIN = 0.8  # The fast step must take less than this share of the slow one, or the slow path stays.
SLOW_FLAG = "--slow"
SLOW_MARK = Path("/content/sft_slow")  # In the runtime: a failed check leaves it, and later runs of any job stay on the slow path. Its owner may make or remove it.
SLOW_ENV = "SFT_SLOW"


class NotFast(RuntimeError):
    """A check of the fast path did not pass: the training goes back to the slow path."""


def fla_version() -> str | None:
    try:
        return importlib.metadata.version("fla-core")
    except importlib.metadata.PackageNotFoundError:
        return None


def ensure_fla(run=subprocess.run) -> str | None:
    """fla-core in this runtime, installed now if it is not there. None when it cannot be had: the training then runs as before."""
    if importlib.util.find_spec("fla") is None:
        if "transformers" in sys.modules:
            log("速い計算: transformers がもう読み込まれているので、fla を入れても使われない")
            return None
        done = run([sys.executable, "-m", "pip", "install", "-q", FLA_PIN], capture_output=True, text=True)
        importlib.invalidate_caches()
        if done.returncode != 0 or importlib.util.find_spec("fla") is None:
            log("速い計算: fla-core を入れられなかった。これまでの計算で動かす:", (done.stderr or "")[-300:])
            return None
    return fla_version()


def remove_fla(run=subprocess.run) -> bool:
    done = run([sys.executable, "-m", "pip", "uninstall", "-y", "fla-core"], capture_output=True, text=True)
    importlib.invalidate_caches()
    return done.returncode == 0


def give_up(reason: str, execv=os.execv, run=subprocess.run, mark: Path = SLOW_MARK) -> None:
    """Back to the training as it was: fla-core out of the runtime, a mark so that later runs here stay slow, and this job again with
    --slow (a new process, so transformers loads its own kernel). The checkpoint has not been touched."""
    log("速い計算をやめて、これまでの計算に戻す:", reason)
    remove_fla(run)
    with contextlib.suppress(OSError):
        mark.write_text(reason + "\n", encoding="utf-8")
    execv(sys.executable, [sys.executable, *[arg for arg in sys.argv if arg != SLOW_FLAG], SLOW_FLAG])


def wants_slow(flag: bool, mark: Path = SLOW_MARK) -> bool:
    """--slow, the runtime's mark, or SFT_SLOW in the environment."""
    return bool(flag or mark.exists() or os.environ.get(SLOW_ENV))


def prepare(slow: bool, run=subprocess.run) -> str | None:
    """Before anything imports transformers: fla-core in the runtime for the fast path, out of it for the slow one. Returns its version."""
    if slow:
        if importlib.util.find_spec("fla") is not None:
            remove_fla(run)
        return None
    return ensure_fla(run)


def other_trainings(script: str, listing: str | None = None, me: int | None = None) -> list:
    """Process ids of another run of this training script in the runtime (a cell that was interrupted can leave its job running, and two
    jobs would write one checkpoint). This process, its ancestors and its descendants are not counted; a --smoke run is not a training."""
    if listing is None:
        listing = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True).stdout
    rows = [(int(parts[0]), int(parts[1]), parts[2]) for parts in (line.split(None, 2) for line in listing.splitlines()) if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit()]
    parent = {pid: ppid for pid, ppid, _ in rows}
    me = os.getpid() if me is None else me
    family, current = set(), me
    while current is not None and current not in family:  # This process and its ancestors (the notebook's shell holds the same command line).
        family.add(current)
        current = parent.get(current)
    grown = True
    while grown:  # And everything started under this process.
        grown = False
        for pid, ppid, _ in rows:
            if pid not in family and _descends(ppid, me, parent):
                family.add(pid)
                grown = True
    return sorted(pid for pid, _, args in rows if pid not in family and script in args and "--smoke" not in args and "pkill" not in args and "pgrep" not in args)


def _descends(pid: int, ancestor: int, parent: dict) -> bool:
    seen = set()
    while pid is not None and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        pid = parent.get(pid)
    return False


def refuse_twins(script: str) -> None:
    found = other_trainings(script)
    if found:
        pattern = script[:-1] + "[" + script[-1] + "]"  # A pattern that does not match the shell that carries it: "!pkill -f x.py" ends its own cell.
        raise RuntimeError(f"engineering 失敗: 前の学習のプロセスがまだ動いている（{found}）。セルで「!pkill -f '{pattern}'」を実行して、止まってから実行し直す")


REFERENCE_NAME = "torch_chunk_gated_delta_rule"  # transformers' own gated delta rule, in the module that defines the model's layers.


def linear_modules(model) -> list:
    """Older transformers (5.13, RL03's): each linear-attention layer holds the kernel as its own attribute."""
    return [module for module in model.modules() if hasattr(module, "chunk_gated_delta_rule")]


def kernel_home(model):
    """Newer transformers (the latest Colab runtime's): the layers call the module-level torch_chunk_gated_delta_rule, which a decorator
    (integrations.hub_kernels.use_kernel_func_from_hub_with_fallback) has wrapped to send the call to fla's function when fla could be
    imported, and to its own code when not. Returns the module that holds that name, or None."""
    for module in model.modules():
        home = sys.modules.get(type(module).__module__)
        if home is not None and callable(getattr(home, REFERENCE_NAME, None)):
            return home
    return None


def wrapped_chain(function) -> list:
    """The function and what it wraps (functools.wraps keeps the original under __wrapped__), outermost first."""
    found = []
    while function is not None and function not in found:
        found.append(function)
        function = getattr(function, "__wrapped__", None)
    return found


def from_fla(function) -> bool:
    return (getattr(function, "__module__", "") or "").split(".")[0] == "fla"


def kernel_of(model) -> str:
    """The gated delta rule the model's linear attention runs: "fla" (flash-linear-attention's), "torch" (transformers' own loop), or
    "none" for a model this code cannot read. Both ways transformers has wired it are read."""
    found = [module.chunk_gated_delta_rule for module in linear_modules(model)]
    if found:
        return "fla" if all(from_fla(function) for function in found) else "torch"
    home = kernel_home(model)
    if home is None:
        return "none"
    held = [cell.cell_contents for function in wrapped_chain(getattr(home, REFERENCE_NAME)) for cell in (function.__closure__ or ()) if callable(cell.cell_contents)]
    return "fla" if any(from_fla(function) for function in held) else "torch"


def reference_kernel(model):
    """transformers' own gated delta rule (the one every SFT training ran). None if it cannot be found."""
    for module in linear_modules(model):
        home = sys.modules.get(type(module).__module__)
        for name, found in sorted(vars(home).items()) if home else ():
            if name.endswith("chunk_gated_delta_rule") and callable(found) and (getattr(found, "__module__", "") or "").split(".")[0] == "transformers":
                return found
    home = kernel_home(model)
    if home is None:
        return None
    last = wrapped_chain(getattr(home, REFERENCE_NAME))[-1]  # Under every wrapper: the plain function.
    return None if from_fla(last) else last


def why_not_fla() -> str:
    """What stops fla's kernel from being imported here, in a few words (for the log)."""
    try:
        importlib.import_module("fla.ops.gated_delta_rule")
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:200]}"
    return "fla は読み込めるが、transformers が使っていない"


@contextlib.contextmanager
def kernel(model, function):
    """The model's linear attention on the given function, and back (the layers' own attribute, or the module-level name)."""
    modules = linear_modules(model)
    saved = [module.__dict__.get("chunk_gated_delta_rule", None) for module in modules]
    home = None if modules else kernel_home(model)
    kept = getattr(home, REFERENCE_NAME, None) if home is not None else None
    for module in modules:
        module.chunk_gated_delta_rule = function
    if home is not None:
        setattr(home, REFERENCE_NAME, function)
    try:
        yield
    finally:
        for module, old in zip(modules, saved, strict=True):
            if old is None:
                del module.chunk_gated_delta_rule
            else:
                module.chunk_gated_delta_rule = old
        if home is not None:
            setattr(home, REFERENCE_NAME, kept)


def padded_target_loss(model, ids: list, n_target: int, autocast: bool = True, bucket: int = BUCKET):
    """sft01_train.target_loss on the row padded on the right to a multiple of bucket: the same cross entropy on the same target tokens.
    The model is causal, so what follows the row changes nothing at its places; the logits are kept from the target's first place on."""
    import torch
    device = next(model.parameters()).device
    pad = (-len(ids)) % bucket
    input_ids = torch.tensor([list(ids) + [ids[-1]] * pad], device=device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=autocast and device.type == "cuda"):
        output = model(input_ids=input_ids, logits_to_keep=n_target + 1 + pad, use_cache=False)
    logits = output.logits[0, :n_target].float()
    return torch.nn.functional.cross_entropy(logits, input_ids[0, len(ids) - n_target:len(ids)])


@contextlib.contextmanager
def padded():
    """SFT01's training with the padded loss (its dev loss, its probe and its steps all call sft01_train.target_loss), and back."""
    saved = sft01_train.target_loss
    sft01_train.target_loss = padded_target_loss
    try:
        yield
    finally:
        sft01_train.target_loss = saved


def loss_and_gradients(model, wrapped: dict, row: dict, loss_of, scale: float = 1.0) -> tuple:
    """A row's loss and its LoRA gradients as one vector, with the model in eval mode (no dropout, so two passes can be compared). The
    backward starts from loss * scale, as GradScaler's does, and the gradients are divided back."""
    import torch
    model.zero_grad(set_to_none=True)
    loss = loss_of(model, row["ids"], row["n_target"])
    (loss * scale).backward()
    parts = [parameter.grad.detach().float().flatten() / scale if parameter.grad is not None else torch.zeros(parameter.numel(), device=parameter.device) for parameter in sft01_train.lora_parameters(wrapped)]
    model.zero_grad(set_to_none=True)
    return float(loss.item()), torch.cat(parts)


def relative(found, wanted) -> float:
    """The relative L2 error of one gradient vector against another."""
    return float((found - wanted).norm() / wanted.norm().clamp_min(1e-12))


def row_scale(saved: dict | None, settled: float = SETTLED_SCALE) -> float:
    """What a row's loss is multiplied by before the training's backward: the checkpoint's GradScaler scale (no more than the settled one;
    the settled one when there is no checkpoint) over the rows of a batch."""
    held = ((saved or {}).get("scaler") or {}).get("scale")
    return min(float(held), settled) / sft01_train.TRAIN["accumulate"] if held else settled / sft01_train.TRAIN["accumulate"]


def compared(model, wrapped: dict, rows: list, reference, slow_loss=None, fast_loss=None, scale: float = SETTLED_SCALE / sft01_train.TRAIN["accumulate"]) -> tuple:
    """Each row's loss and LoRA gradients on transformers' kernel and on the model's own (fla's, padded), both as the training computes them
    (fp16 autocast, the backward from loss * scale). Returns the numbers of each row and the two gradients of each row. The gradients from
    the bare loss are compared too, for the record only."""
    import torch
    slow_loss, fast_loss = slow_loss or sft01_train.target_loss, fast_loss or padded_target_loss
    numbers, gradients = [], []
    for row in rows:
        with kernel(model, reference):
            slow, slow_grad = loss_and_gradients(model, wrapped, row, slow_loss, scale)
            _, slow_bare = loss_and_gradients(model, wrapped, row, slow_loss)
        fast, fast_grad = loss_and_gradients(model, wrapped, row, fast_loss, scale)
        _, fast_bare = loss_and_gradients(model, wrapped, row, fast_loss)
        numbers.append({"tokens": len(row["ids"]), "finite": bool(torch.isfinite(slow_grad).all() and torch.isfinite(fast_grad).all()),
                        "loss_slow": round(slow, 5), "loss_fast": round(fast, 5), "loss_gap": round(abs(fast - slow), 5), "grad_norm_slow": float(f"{float(slow_grad.norm()):.4g}"),
                        "grad_error": round(relative(fast_grad, slow_grad), 5), "grad_error_bare_loss": round(relative(fast_bare, slow_bare), 5)})
        gradients.append((slow_grad, fast_grad))
        del slow_bare, fast_bare
    return numbers, gradients


def compared_finite(model, wrapped: dict, rows: list, reference, scale: float, compare=None) -> tuple:
    """compared() at the scale, halved while a row's scaled gradients overflow (as GradScaler does when a step's gradients are not finite).
    Returns the scale used, the numbers and the gradients."""
    compare = compare or compared
    while True:
        numbers, gradients = compare(model, wrapped, rows, reference, scale=scale)
        if all(row["finite"] for row in numbers):
            return scale, numbers, gradients
        if scale <= 1.0:
            raise NotFast("損失に倍率を掛けなくても、勾配が有限でない")
        del gradients
        scale = max(scale / 2.0, 1.0)


def exact_errors(model, wrapped: dict, rows: list, reference, gradients: list) -> list | None:
    """Each row's two fp16 gradients against the same row's gradient in float32 on transformers' kernel (no autocast, so no rounding to
    speak of). None when that pass cannot be made here (a float32 backward without gradient checkpointing may not fit the GPU)."""
    import torch
    found = []
    try:
        for row, (slow_grad, fast_grad) in zip(rows, gradients, strict=True):
            with kernel(model, reference):
                _, exact = loss_and_gradients(model, wrapped, row, functools.partial(sft01_train.target_loss, autocast=False))
            found.append({"slow": round(relative(slow_grad, exact), 5), "fast": round(relative(fast_grad, exact), 5)})
            del exact
    except Exception as error:  # Out of memory, or a kernel that does not take float32: the second line is then not read.
        log("float32 の勾配は取れなかった:", type(error).__name__, str(error)[:200])
        return None
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return found


def passes_exact(errors: list | None, ratio: float = EXACT_RATIO, floor: float = EXACT_FLOOR, cap: float = EXACT_CAP) -> bool:
    """The second line: over the rows, the fast gradient's mean distance from the float32 one is no more than ratio times the slow
    gradient's, or no more than floor; and on no row is it more than cap."""
    if not errors or any(row["fast"] != row["fast"] or row["slow"] != row["slow"] for row in errors):
        return False
    fast, slow = [row["fast"] for row in errors], [row["slow"] for row in errors]
    return max(fast) <= cap and sum(fast) / len(fast) <= max(ratio * sum(slow) / len(slow), floor)


def timed_steps(model, rows: list, loss_of) -> float:
    """Seconds of a forward and backward, on rows met once before (the kernel has seen their shapes)."""
    import torch
    times = []
    for timed in (False, True):
        for row in rows:
            torch.cuda.synchronize()
            started = time.time()
            loss_of(model, row["ids"], row["n_target"]).backward()
            torch.cuda.synchronize()
            if timed:
                times.append(time.time() - started)
            model.zero_grad(set_to_none=True)
    return round(sum(times) / len(times), 3)


def self_check(arm: str, rows: list, weights_root, base_dir) -> dict:
    """On this runtime's model, before the training goes on: the kernel is fla's; the dev loss before training, computed the fast way, is the
    one the checkpoint recorded the slow way; a few rows' loss and LoRA gradients are those of transformers' own kernel; and a step is
    faster. Raises NotFast when one does not hold. Only numbers are returned."""
    import torch
    STAGE["name"] = f"{arm} の速い計算の確かめ"
    tokenizer, model, wrapped = sft01_train.prepare_model(base_dir)  # LoRA's B is zero: the weights the training started from.
    record = {"fla_core": fla_version(), "kernel": kernel_of(model), "bucket": BUCKET, "checked": []}
    try:
        if record["kernel"] != "fla":
            raise NotFast(f"線形注意の計算が {record['kernel']} で、fla ではない（{why_not_fla()}）")
        encoded, _ = sft01_train.encode_rows(tokenizer, rows)
        order, dev = sft01_train.train_order(encoded), sft01_train.dev_rows(encoded)
        saved = sft01_train.load_checkpoint(sft01_train.checkpoint_paths(weights_root, arm))
        state = saved["state"] if saved else {}
        if state.get("dev_loss_before") is not None:
            with padded():
                record["dev_loss_fast"] = sft01_train.mean_loss(model, dev)
            record["dev_loss_recorded"] = state["dev_loss_before"]
            if record["dev_loss_fast"] is None or abs(record["dev_loss_fast"] - record["dev_loss_recorded"]) > DEV_TOLERANCE:
                raise NotFast(f"学習前の検証損失が {record['dev_loss_fast']}（記録は {record['dev_loss_recorded']}、幅は {DEV_TOLERANCE}）")
            record["checked"].append("dev_loss")
        reference = reference_kernel(model)
        record["reference_kernel"] = getattr(reference, "__name__", None)
        short = sorted(order[:CHECK_POOL], key=lambda row: len(row["ids"]))[:CHECK_ROWS]
        record["check_tokens"] = [len(row["ids"]) for row in short]
        if reference is not None:
            model.eval()
            try:
                held = ((saved or {}).get("scaler") or {}).get("scale")
                scale, numbers, gradients = compared_finite(model, wrapped, short, reference, row_scale(saved))
                gaps, errors = [row["loss_gap"] for row in numbers], [row["grad_error"] for row in numbers]
                record.update(loss_gap=round(max(gaps), 5), grad_error=round(max(errors), 5), grad_error_bare_loss=round(max(row["grad_error_bare_loss"] for row in numbers), 5),
                              grad_scale={"checkpoint_scaler": held, "per_row": scale}, check_rows=numbers)
                said = f"損失の差 {record['loss_gap']}、勾配の相対誤差 {record['grad_error']}（学習と同じく、損失に {scale:g} を掛けて逆伝播した。checkpoint の倍率は {held}。掛けないと {record['grad_error_bare_loss']}）"
                if not all(gap == gap and gap <= LOSS_GAP for gap in gaps):
                    raise NotFast(f"遅い計算との差が大きい（{said}）")
                if all(error == error and error <= GRAD_ERROR for error in errors):
                    record["checked"].append("gradients")
                else:  # The second line: is the fast gradient farther from the exact one than the slow gradient is?
                    record["grad_error_against_float32"] = exact_errors(model, wrapped, short, reference, gradients)
                    if not passes_exact(record["grad_error_against_float32"]):
                        raise NotFast(f"遅い計算との差が大きい（{said}。float32 の勾配との差は {record['grad_error_against_float32']}）")
                    record["checked"].append("gradients_against_float32")
            finally:
                gradients = None
                model.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()  # What follows is the training's own way (train mode, gradient checkpointing): its memory is the training's.
        speed_rows = order[CHECK_ROWS:CHECK_ROWS + SPEED_ROWS] or order[:SPEED_ROWS]
        record["step_fast"] = timed_steps(model, speed_rows, padded_target_loss)
        longest = max(order, key=lambda row: len(row["ids"]))
        try:  # The longest row of the training, the fast way: if the GPU cannot hold it, the training would stop at that row every time.
            padded_target_loss(model, longest["ids"], longest["n_target"]).backward()
        except torch.cuda.OutOfMemoryError as error:
            raise NotFast(f"いちばん長い行（{len(longest['ids'])} トークン）で GPU のメモリが足りない") from error
        finally:
            model.zero_grad(set_to_none=True)
        record.update(longest_tokens=len(longest["ids"]), memory_fast_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        if state.get("step_seconds"):
            record["step_slow"] = state["step_seconds"]
        elif reference is not None:
            with kernel(model, reference):
                record["step_slow"] = timed_steps(model, speed_rows[:CHECK_ROWS], sft01_train.target_loss)
        if record.get("step_slow") and record["step_fast"] > MIN_GAIN * record["step_slow"]:
            raise NotFast(f"速くならない（1 micro step {record['step_fast']} s、遅い計算は {record['step_slow']} s）")
        if record.get("step_slow"):
            record["checked"].append("speed")
        done = state.get("micro_steps", 0)
        record["minutes_left"] = round((len(order) * sft01_train.TRAIN["epochs"] - done) * record["step_fast"] / 60, 1)
        return record
    except Exception as error:
        with contextlib.suppress(Exception):
            error.record = dict(record)  # The numbers found so far go into the run's record with the reason.
        raise
    finally:
        del model, wrapped
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()  # The training's record of its memory is the training's, not this check's.


def train_one(out_of_arm=None, check=self_check, stop=give_up, **limits):
    """SFT01's train_arm for run_stages: the self-check first, then the training with the padded loss on fla's kernel. A failed check ends in
    stop() (by default: fla-core out, the job again with --slow)."""
    train_arm = functools.partial(sft01_train.train_arm, **limits)

    def train(arm, rows, out, weights_root, base_dir, *rest):
        try:
            record = check(arm, rows, weights_root, base_dir)
        except Exception as error:  # A check that did not hold, or one that could not be made (an error of the kernel itself): the same way back.
            reason = str(error) if isinstance(error, NotFast) else f"確かめの途中のエラー: {type(error).__name__}: {str(error)[:300]}"
            write_json(out / f"fast_{arm}.json", {"fast": False, "reason": reason, "fla_core": fla_version(), **{name: value for name, value in getattr(error, "record", {}).items() if name != "fla_core"}})
            stop(reason)
            raise  # Only when stop() comes back (a test's, or an execv that failed): never the fast path unchecked.
        write_json(out / f"fast_{arm}.json", {"fast": True, **record})
        log(f"{arm}: 速い計算で続ける / fla-core {record['fla_core']} / 確かめ {record['checked']} / 学習前の検証損失 {record.get('dev_loss_fast')}（記録 {record.get('dev_loss_recorded')}）",
            f"/ 損失の差 {record.get('loss_gap')} / 勾配の相対誤差 {record.get('grad_error')}（損失に倍率を掛けないと {record.get('grad_error_bare_loss')}）/ 1 micro step {record['step_fast']} s（遅い計算 {record.get('step_slow')} s）/ 残り約 {record['minutes_left']} 分",
            f"/ いちばん長い行 {record.get('longest_tokens')} トークンまで入れたメモリ {record.get('memory_fast_gb')} GB")
        with padded():
            return train_arm(arm, rows, out, weights_root, base_dir, *rest)

    train.keywords = limits  # As functools.partial's: the limits this run trains under.
    return train


def slow_train_one(**limits):
    """SFT01's train_arm as it was. If fla is still in the runtime (it could not be taken out), the model would take fla's kernel without
    the padding or the checks: the training does not start."""
    train_arm = functools.partial(sft01_train.train_arm, **limits)

    def train(arm, *rest):
        if importlib.util.find_spec("fla") is not None:
            raise RuntimeError("engineering 失敗: --slow なのに fla がランタイムに残っている。pip uninstall -y fla-core をしてから実行し直す")
        return train_arm(arm, *rest)

    train.keywords = limits
    return train


def chosen(slow: bool, **limits):
    """The train_one for this run: the fast one when fla-core is here (installing it if needed), else the training as it was."""
    if wants_slow(slow):
        return slow_train_one(**limits)
    if ensure_fla() is None:
        return functools.partial(sft01_train.train_arm, **limits)
    return train_one(**limits)
