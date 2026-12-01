#!/usr/bin/env python3
"""Train SFT18's arm (sft18_jq): sft11_more's merged weights on SFT17's near rows (JaQuAD's made-up tens) and as many of sft11_more's own
rows, at half of SFT01's learning rate. Runs on Colab (an A100) from a bundle.

Usage (from the generated notebook):
    python scripts/sft18_train.py --out {OUT}
    python scripts/sft18_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-27_SFT18.md. Both packs must hash to their manifests (Drive data/sft11/e8fd98db3d52/ under sft11_more, whose
experiment must be RUN048's answer model's; Drive data/sft17near/74f8f61c531d/ under jaquad17_near, as many rows as its manifest says). The weights it starts from are
Drive weights/sft01/sft11_more/merged/, whose folder must hold that experiment, copied to the local disk and checked file by file (SFT13's
copy). The arm's folder (Drive weights/sft01/sft18_jq/) holds sft18_key.json; a later run continues the same experiment from its checkpoint.
Unlike SFT13 and SFT14, the dev loss before training is not held against the base model's: the dev rows are not that training's.
"""
from __future__ import annotations

import argparse
import contextlib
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
import sft11_common  # noqa: E402
import sft12_common  # noqa: E402
import sft13_train  # noqa: E402
import sft_fast  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft01_common import MERGED_DONE, ROWS, merged_folder  # noqa: E402
from sft07_common import keys_of as row_keys_of  # noqa: E402
from sft10_common import MANIFEST  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft18_common import (ARM, ARM_LIMIT_MIN, BASE, BASE_SPEC, KEY_FILE, LR, MAX_NEW_ROWS, MIN_NEW_ROWS, MIX, NEW, NEW_SOURCE, ROW_KEYS, RUN_LIMIT_MIN, TRAIN, keys_of,  # noqa: E402
                          mixed, replay_rows)


@contextlib.contextmanager
def half_rate():
    """SFT01's training at this card's learning rate, and back. The rate lives in TRAIN and in lr_at's default (as SFT13's second pass sets
    it), without SFT13's check on the dev loss."""
    saved = (sft01_train.TRAIN, sft01_train.lr_at)
    sft01_train.TRAIN = TRAIN
    sft01_train.lr_at = functools.partial(saved[1], base_lr=LR)
    try:
        yield
    finally:
        sft01_train.TRAIN, sft01_train.lr_at = saved


def checked_rows(old_folder: Path, new_folder: Path) -> tuple:
    """Both packs' rows, each against its own manifest. Returns (sft11_more's rows, SFT17's rows, what was read and wanted: hashes only)."""
    old = sft11_common.rows_for(old_folder)
    new = [row for row in (json.loads(line) for line in (Path(new_folder) / ROWS).read_text(encoding="utf-8").splitlines() if line) if row["source"] == NEW_SOURCE]
    read = {"old": {name: value for name, value in row_keys_of(old).items() if name in ROW_KEYS}, "new": row_keys_of(new)}
    old_wanted = json.loads((Path(old_folder) / MANIFEST).read_text(encoding="utf-8"))["keys"].get(BASE) or {}
    new_manifest = json.loads((Path(new_folder) / MANIFEST).read_text(encoding="utf-8"))
    manifest = {"old": {name: old_wanted.get(name) for name in (*ROW_KEYS, "experiment")}, "new": new_manifest["keys"].get(NEW_SOURCE) or {}, "n_new": new_manifest.get("n_rows")}
    ok = all(read["old"][name] == manifest["old"][name] for name in ROW_KEYS) and manifest["old"]["experiment"] == BASE_SPEC["experiment"] and read["new"] == manifest["new"]
    return old, new, {"read": read, "manifest": manifest}, ok and isinstance(manifest["n_new"], int)


def run_arm(out: Path, work: Path, old_folder: Path, new_folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, copy=sft13_train.copy_base,
            slow: bool | None = None, **kwargs) -> dict:
    """The two packs against their manifests, the mix and its counts, the weights to start from, the folder's experiment, then the training.
    slow: None is SFT01's training as it is; False lets scripts/sft_fast.py run it on fla's kernel after its checks; True forbids that."""
    out.mkdir(parents=True, exist_ok=True)
    old, new, hashes, ok = checked_rows(old_folder, new_folder)
    record = {**hashes, "base": BASE, "base_experiment": BASE_SPEC["experiment"], "lr": LR, "mix": MIX}
    write_json(out / f"keys_{ARM}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if not ok:
        raise RuntimeError("engineering 失敗: 行が manifest と合わない（sft11_more の行か、SFT17 の行）")
    rows, counts = mixed(old, new, hashes["manifest"]["n_new"])
    write_json(out / f"mix_{ARM}.json", counts)  # Counts only.
    log("行:", counts["n_rows"], "/ JaQuAD", counts["n_new"], "/ 元の行", counts["n_replay"], f"（{counts['n_replay_groups']} 組、手がかりの行つき {counts['replay_with_hint_line']}）", "/ 分け方", counts["by_split"])
    keys = keys_of(rows)
    source = sft13_train.base_folder(weights_root, BASE_SPEC["folder"], BASE_SPEC["key_file"], BASE_SPEC["experiment"], BASE)
    write_json(out / f"keys_{ARM}.json", {**keys, **record, "folder": guard(weights_root, keys["experiment"], ARM, KEY_FILE)})
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    finished = (merged_folder(weights_root, ARM) / MERGED_DONE).exists()
    limits = {"arm_limit_min": ARM_LIMIT_MIN, "run_limit_min": RUN_LIMIT_MIN}
    train_one = functools.partial(sft01_train.train_arm, **limits) if slow is None else sft_fast.chosen(slow, **limits)
    with half_rate():
        return sft01_train.run_stages(out, new_folder, weights_root, commit, mirror, base_dir=None if finished else copy(source), arms=(ARM,), rows_of=lambda found, name: rows,
                                      train_one=train_one, **kwargs)


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft13_train.LOCAL_BASE), busy=cv02_job.gpu_busy)
    try:
        return run_arm(out, work, sft12_common.pinned_pack(drive, *BASE_SPEC["data"]), sft12_common.pinned_pack(drive, *NEW), drive / "weights" / "sft01", cv02_job.bundle_commit(), mirror_dest, **kwargs)
    finally:
        stop.set()


def check_rules() -> None:
    """The settings, the learning rate inside SFT01's training, and the mix on made-up rows, without a GPU."""
    plain = sft01_train.TRAIN
    if TRAIN != {**plain, "lr": 5e-5} or LR != 5e-5 or (ARM, BASE, BASE_SPEC["folder"], NEW, NEW_SOURCE, MIN_NEW_ROWS, MAX_NEW_ROWS) != ("sft18_jq", "sft11_more", "sft11_more", ("sft17near", "74f8f61c531d"),
                                                                                                                         "jaquad17_near", 3_000, 4_003):
        raise RuntimeError("合成データでの確認に失敗: 設定")
    before = sft01_train.lr_at(0, 100)
    with half_rate():
        inside = (sft01_train.TRAIN["lr"], sft01_train.lr_at(0, 100), sft01_train.lr_at(3, 100), sft01_train.lr_at(100, 100), sft01_train.mean_loss.__name__)
    if inside != (LR, LR / 3, LR, 0.0, "mean_loss") or before != plain["lr"] / 3 or sft01_train.lr_at(0, 100) != before or sft01_train.TRAIN is not plain:
        raise RuntimeError(f"合成データでの確認に失敗: 学習率 {inside} {before}")
    head = "指示。\n形式: {}\n\n資料:\n"
    ten = lambda n: "\n\n".join(f"[chunk_id={n * 10 + i}] 題名{n}{i}\n本文{n}{i}。" for i in range(3))  # noqa: E731
    old = [{"id": f"old{n}{q}", "source": "awqa11_hint", "split": "dev" if n == 0 else "train", "prompt": head + ten(n) + ("\n\n手がかり: 次の文。「本文。」" if q else "") + f"\n\n質問: 問い{n}{q}",
            "target": json.dumps({"answer": f"答え{n}{q}", "chunk_id": n * 10})} for n in range(6) for q in range(2)]
    new = [{"id": f"new{i}", "source": NEW_SOURCE, "split": "train", "prompt": head + ten(50 + i) + f"\n\n質問: 新しい問い{i}", "target": json.dumps({"answer": f"新しい答え{i}", "chunk_id": 500 + i * 10})} for i in range(5)]
    replay, counts = replay_rows(old, 5)
    if (counts["n_replay"], counts["n_replay_groups"], counts["n_groups"], counts["replay_with_hint_line"]) != (6, 3, 6, 3) or [row["id"] for row in replay] != [row["id"] for row in old if row in replay]:
        raise RuntimeError(f"合成データでの確認に失敗: 元の行は組ごとに取る {counts}")
    rows, counts = mixed(old, new, 5, (1, 9))
    if (counts["n_rows"], counts["n_new"], counts["n_replay"]) != (11, 5, 6) or rows[-5:] != new or keys_of(rows)["experiment"] in (row_keys_of(rows)["experiment"], BASE_SPEC["experiment"]):
        raise RuntimeError("合成データでの確認に失敗: 混ぜた行")
    for bad_old, bad_new, n, bounds in ((old, new[:4], 5, (1, 9)), (old, [*new[:4], {**new[4], "source": "other"}], 5, (1, 9)), (old[:2], new, 5, (1, 9)),
                                        (old, [*new[:4], {**new[4], "id": replay[0]["id"]}], 5, (1, 9)), (old, new, 5, (6, 9)), (old, new, 5, (1, 4))):
        try:
            mixed(bad_old, bad_new, n, bounds)
        except RuntimeError:
            continue
        raise RuntimeError("合成データでの確認に失敗: 混ぜる前の確かめが止めない")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(sft_fast.SLOW_FLAG, dest="slow", action="store_true", help="SFT01's training as it was, without fla's kernel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = f"[sft18:{ARM}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    sft_fast.refuse_twins("sft18_train.py")  # A cell that was interrupted can leave its job running: two jobs must not write one checkpoint.
    args.slow = sft_fast.wants_slow(args.slow)
    log("速い計算: fla-core", sft_fast.prepare(args.slow), "/ これまでの計算で動かす" if args.slow else "")  # Before anything imports transformers: it takes fla's kernel only if fla is there.
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    run(args.out, work, destination.parents[1], mirror_dest=destination, slow=args.slow)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
