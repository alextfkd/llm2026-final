#!/usr/bin/env python3
"""Train sft13_twice: sft10_pair's merged weights once more on sft10_pair's own rows, at half the learning rate. Runs on Colab (an A100)
from a bundle.

Usage (from the generated notebook):
    python scripts/sft13_train.py --out {OUT}
    python scripts/sft13_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-26_SFT13.md. The rows are SFT10's revision 1 (Drive data/sft10/<commit>/) and must hash to its manifest's
sft10_pair. The weights it starts from are Drive weights/sft01/sft10_pair_r1/merged/, whose folder must hold sft10_pair's experiment; they
are copied to the local disk and every file is checked against the training's record. The training itself is SFT01's
(scripts/sft01_train.py) with two things changed for its duration: the learning rate, and a check that the loss on the dev rows before
training is sft10_pair's loss after its own training, or the run stops before the first step. The arm's folder (Drive
weights/sft01/sft13_twice/) holds sft13_key.json; a later run continues the same experiment from its checkpoint.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft01_train  # noqa: E402  First: its import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
import sft10_common  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft13_common import (ARM, ARM_LIMIT_MIN, BASE_ARM, BASE_DEV_LOSS, BASE_EXPERIMENT, BASE_FOLDER, DEV_LOSS_TOLERANCE, FOLDER, KEY_FILE, LR, ROW_KEYS,  # noqa: E402
                          RUN_LIMIT_MIN, TRAIN, keys_of)

LOCAL_BASE = Path("/content/sft13_base")
BEFORE_STAGE = "の学習前の検証損失"  # sft01_train.train_arm's stage while it measures the dev rows before the first step.


def base_folder(weights_root: Path, folder: str = BASE_FOLDER, key_file: str = sft10_common.KEY_FILE, experiment: str = BASE_EXPERIMENT, name: str = BASE_ARM) -> Path:
    """The base model's merged weights on Drive (sft10_pair's unless told), or nothing: the folder must hold that model's experiment and a
    finished merge."""
    marker = Path(weights_root) / folder / key_file
    found = json.loads(marker.read_text(encoding="utf-8")).get("experiment") if marker.exists() else None
    if found != experiment:
        raise RuntimeError(f"engineering 失敗: {folder} のフォルダの実験が {name} のものでない（{str(found)[:12]}、{experiment[:12]} のはず）")
    merged = merged_folder(weights_root, folder)
    if not (merged / MERGED_DONE).exists():
        raise RuntimeError(f"engineering 失敗: {folder} に統合した重みがない")
    return merged


def copy_base(source: Path, destination: Path = LOCAL_BASE) -> Path:
    """The weights to start from, on the local disk. Every file the training recorded must match."""
    STAGE["name"] = "元の重みを手元に写す"
    done = json.loads((Path(source) / MERGED_DONE).read_text(encoding="utf-8"))
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    for name, digest in done["sha256"].items():
        path = destination / name
        if not path.exists() or sft01_train.sha256_of(path) != digest:
            raise RuntimeError(f"engineering 失敗: 元の重みの {name} が学習の記録と違う")
    return destination


def checked_loss(original, seen: dict, base_loss: float = BASE_DEV_LOSS, name: str = BASE_ARM):
    """SFT01's dev loss, with the one before training held against the base model's loss after its own training (sft10_pair's unless told)."""
    def mean_loss(model, rows):
        value = original(model, rows)
        if STAGE["name"].endswith(BEFORE_STAGE) and "before" not in seen:
            seen["before"] = value
            if value is None or abs(value - base_loss) > DEV_LOSS_TOLERANCE:
                raise RuntimeError(f"engineering 失敗: 学習前の検証損失が {value}（{name} の学習後は {base_loss}、幅は {DEV_LOSS_TOLERANCE}）。元の重みか行が違うので学習を始めない")
        return value
    return mean_loss


@contextlib.contextmanager
def second_pass(seen: dict, base_loss: float = BASE_DEV_LOSS, name: str = BASE_ARM):
    """SFT01's training with this card's learning rate and the check on the dev loss, and back. The rate lives in TRAIN and in lr_at's default."""
    saved = (sft01_train.TRAIN, sft01_train.lr_at, sft01_train.mean_loss)
    sft01_train.TRAIN = TRAIN
    sft01_train.lr_at = functools.partial(saved[1], base_lr=LR)
    sft01_train.mean_loss = checked_loss(saved[2], seen, base_loss, name)
    try:
        yield
    finally:
        sft01_train.TRAIN, sft01_train.lr_at, sft01_train.mean_loss = saved


def run_arm(out: Path, work: Path, folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, copy=copy_base, **kwargs) -> dict:
    """The rows against the manifest, the weights to start from, the folder's experiment, then SFT01's training at this card's rate."""
    out.mkdir(parents=True, exist_ok=True)
    rows = sft10_common.rows_for(folder)
    keys = keys_of(rows)
    wanted = json.loads((Path(folder) / sft10_common.MANIFEST).read_text(encoding="utf-8"))["keys"].get(BASE_ARM) or {}
    manifest = {name: wanted.get(name) for name in ROW_KEYS}
    record = {**keys, "manifest": manifest, "base": BASE_ARM, "base_experiment": BASE_EXPERIMENT, "lr": LR}
    write_json(out / f"keys_{ARM}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if any(keys[name] != manifest[name] for name in ROW_KEYS):
        raise RuntimeError(f"engineering 失敗: 行が manifest の {BASE_ARM} と合わない")
    source = base_folder(weights_root)
    write_json(out / f"keys_{ARM}.json", {**record, "folder": guard(weights_root, keys["experiment"], FOLDER, KEY_FILE)})
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    finished = (merged_folder(weights_root, FOLDER) / MERGED_DONE).exists()
    seen: dict = {}
    with second_pass(seen):
        return sft01_train.run_stages(out, folder, weights_root, commit, mirror, base_dir=None if finished else copy(source), arms=(FOLDER,), rows_of=lambda found, name: rows,
                                      train_one=functools.partial(sft01_train.train_arm, arm_limit_min=ARM_LIMIT_MIN, run_limit_min=RUN_LIMIT_MIN), **kwargs)


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(LOCAL_BASE), busy=cv02_job.gpu_busy)
    try:
        return run_arm(out, work, sft10_common.pinned_rows(drive), drive / "weights" / "sft01", cv02_job.bundle_commit(), mirror_dest, **kwargs)
    finally:
        stop.set()


def check_rules() -> None:
    """The settings, the learning rate inside SFT01's training and the check on the dev loss, without a GPU."""
    plain = sft01_train.TRAIN
    if TRAIN != {**plain, "lr": 5e-5} or LR != 5e-5 or FOLDER != "sft13_twice" or (BASE_ARM, BASE_FOLDER) != ("sft10_pair", "sft10_pair_r1"):
        raise RuntimeError("合成データでの確認に失敗: 設定")
    before, seen = sft01_train.lr_at(0, 100), {}
    with second_pass(seen):
        inside = (sft01_train.TRAIN["lr"], sft01_train.lr_at(0, 100), sft01_train.lr_at(3, 100), sft01_train.lr_at(100, 100))
        STAGE["name"] = "x" + BEFORE_STAGE
        if sft01_train.mean_loss.__name__ != "mean_loss":
            raise RuntimeError("合成データでの確認に失敗: 検証損失の差し替え")
    if inside != (LR, LR / 3, LR, 0.0) or before != plain["lr"] / 3 or sft01_train.lr_at(0, 100) != before or sft01_train.TRAIN is not plain:
        raise RuntimeError(f"合成データでの確認に失敗: 学習率 {inside} {before}")
    for value, stage, stops in ((BASE_DEV_LOSS + 0.004, "a" + BEFORE_STAGE, False), (BASE_DEV_LOSS + 0.006, "a" + BEFORE_STAGE, True), (0.37142, "a" + BEFORE_STAGE, True), (None, "a" + BEFORE_STAGE, True),
                                (0.37142, "a の学習", False)):
        STAGE["name"] = stage
        try:
            checked_loss(lambda model, rows, value=value: value, {})(None, [])
            stopped = False
        except RuntimeError:
            stopped = True
        if stopped != stops:
            raise RuntimeError(f"合成データでの確認に失敗: 学習前の検証損失の確かめ {value} {stage}")
    later = {}
    loss = checked_loss(lambda model, rows: BASE_DEV_LOSS, later)
    STAGE["name"] = "a" + BEFORE_STAGE
    loss(None, [])
    if later != {"before": BASE_DEV_LOSS} or checked_loss(lambda model, rows: 9.9, later)(None, []) != 9.9:  # Checked once: the loss after training is not held to it.
        raise RuntimeError("合成データでの確認に失敗: 確かめは 1 回だけ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = f"[sft13:{ARM}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    run(args.out, work, destination.parents[1], mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
