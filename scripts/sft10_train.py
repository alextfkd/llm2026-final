#!/usr/bin/env python3
"""Train SFT10's arm (sft10_pair) with SFT01's training on SFT10's rows (sft7_hint's rows and the new rows of several questions on one ten).
Runs on Colab (an A100) from a bundle.

Usage (from the generated notebook):
    python scripts/sft10_train.py --out {OUT}
    python scripts/sft10_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-24_SFT10.md. As SFT09's training (scripts/sft09_train.py): the settings are SFT01's (fp16 autocast over fp32
weights, which an A100 runs as a T4 does), the rows come from this bundle's own pack (Drive data/sft10/<commit>/) and must hash to its
manifest, and the arm's folder (Drive weights/sft01/sft10_pair/) holds sft10_key.json, the experiment its checkpoint and merged model belong
to. A later run continues the same experiment from its checkpoint.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft01_train  # noqa: E402  First: its import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft01_common import MERGED  # noqa: E402
from sft10_common import ARM, ARM_LIMIT_MIN, FOLDER, KEY_FILE, MANIFEST, RUN_LIMIT_MIN, keys_of, pinned_rows, rows_for  # noqa: E402


def guard(weights_root: Path, experiment: str, arm: str = FOLDER, key_file: str = KEY_FILE) -> str:
    """The arm's folder belongs to this experiment, or holds nothing yet (then it is claimed). Anything else stops the run."""
    folder = Path(weights_root) / arm
    marker = folder / key_file
    if marker.exists():
        found = json.loads(marker.read_text(encoding="utf-8")).get("experiment")
        if found != experiment:
            raise RuntimeError(f"engineering 失敗: {arm} のフォルダは別の実験のもの（{str(found)[:12]}、今は {experiment[:12]}）。checkpoint も統合モデルも使わない")
        return "same"
    left = [name for name in ("checkpoint", MERGED) if (folder / name).exists()]
    if left:
        raise RuntimeError(f"engineering 失敗: {arm} に実験の記録のない {left} がある。混ぜないので学習を始めない")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(marker, {"arm": arm, "experiment": experiment})
    return "new"


def run_arm(out: Path, work: Path, folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, **kwargs) -> dict:
    """The rows against the manifest, the folder's experiment, then SFT01's training on exactly those rows."""
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_for(folder)
    keys = keys_of(rows)
    wanted = json.loads((Path(folder) / MANIFEST).read_text(encoding="utf-8"))["keys"].get(ARM)
    write_json(out / f"keys_{ARM}.json", {**keys, "manifest": wanted, "folder": None})  # Hashes only; written before anything can stop the run.
    if keys != wanted:
        raise RuntimeError(f"engineering 失敗: {ARM} の行が manifest と合わない")
    write_json(out / f"keys_{ARM}.json", {**keys, "manifest": wanted, "folder": guard(weights_root, keys["experiment"])})
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    return sft01_train.run_stages(out, folder, weights_root, commit, mirror, arms=(FOLDER,), rows_of=lambda found, name: rows,
                                  train_one=functools.partial(sft01_train.train_arm, arm_limit_min=ARM_LIMIT_MIN, run_limit_min=RUN_LIMIT_MIN), **kwargs)


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        commit = cv02_job.bundle_commit()
        # The rows are revision 1's and no others (revision 3): the first run's rows are still on Drive, and a fallback once read them.
        return run_arm(out, work, pinned_rows(drive), drive / "weights" / "sft01", commit, mirror_dest, **kwargs)
    finally:
        stop.set()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = f"[sft10:{ARM}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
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
