#!/usr/bin/env python3
"""Train SFT24's arm (sft_hop8): the query generation model on SFT24's rows, with SFT06's training as it is. Runs on Colab (an A100)
from a bundle, after scripts/sft24_data.py in the same notebook.

Usage (from the generated notebook):
    python scripts/sft24_train.py --out {OUT}
    python scripts/sft24_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-30_SFT24.md. Everything of the training is scripts/sft06_train.py's (the plain base model, LoRA on every
linear layer of the language model, three epochs each its own shuffle, the loss on the target only, the merge and its check): only the
rows (Drive data/sft24/<commit>/, this bundle's own), the arm's name and its folder (Drive weights/sft24/sft_hop8/) differ. This job
writes {OUT}/train/ (numbers only; mirrored to Drive runs/<run_id>/train/).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft06_train as six  # noqa: E402  First: sft01_train's import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
import sft06_common as six_common  # noqa: E402
from cv01_job import STAGE, log  # noqa: E402
from sft06_common import MIN_COMPOSITIONAL, EngineeringFailure  # noqa: E402
from sft24_common import ARM, DATA, WEIGHTS  # noqa: E402

SUB = "train"  # This job's part of {OUT}, beside the data job's.


@contextlib.contextmanager
def as_this_arm():
    """SFT06's job trains the one arm its module names: for this run its steps, its records and its merged folder take SFT24's name."""
    before, six.ARM = six.ARM, ARM
    try:
        yield
    finally:
        six.ARM = before


def rows_folder(data_root: Path, commit: str) -> Path:
    """This bundle's own rows, whole: never another bundle's."""
    folder = Path(data_root) / commit
    marker = six_common.finished(folder)
    if marker is None:
        raise EngineeringFailure(f"SFT24 の学習データが data/{DATA}/{commit}/ にない、または行の数か SHA-256 が記録と違う")
    if not marker["passes_floor"]:
        raise EngineeringFailure(f"compositional の行が {marker['n_compositional']} 行で {MIN_COMPOSITIONAL} 行に届かない。学習しない")
    return folder


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(six.BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        with as_this_arm():
            return run_as_arm(out, work, drive, mirror_dest, **kwargs)
    finally:
        stop.set()


def run_as_arm(out: Path, work: Path, drive: Path, mirror_dest: Path | None, **kwargs) -> dict:
    if six.ARM != ARM:
        raise EngineeringFailure("学習の腕の名前が SFT24 のものでない")
    STAGE["name"] = "学習データとメモリを確かめる"
    six.check_ram(six.ram_gb())
    commit = cv02_job.bundle_commit()
    folder = rows_folder(drive / "data" / DATA, commit)
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    six_common.stamp_commit(out, "sft24train", commit)
    mirror()
    return six.run_stages(out, folder, drive / "weights" / WEIGHTS, commit, mirror, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft24]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)

        def smoke_work() -> None:
            stop = cv01_job.start_heartbeat(str(six.BASE_DIR), busy=cv02_job.gpu_busy)
            try:
                six.smoke(args.out)
            finally:
                stop.set()

        return six_common.guarded(args.out, smoke_work)
    out = args.out / SUB
    out.mkdir(parents=True, exist_ok=True)

    def work() -> None:
        destination = Path(os.environ["OPS_MIRROR_DEST"])
        work_dir = args.out.parent / "work_train"
        work_dir.mkdir(parents=True, exist_ok=True)
        run(out, work_dir, destination.parents[1], mirror_dest=destination / SUB)
        log("完了")

    return six_common.guarded(out, work)


if __name__ == "__main__":
    sys.exit(main())
