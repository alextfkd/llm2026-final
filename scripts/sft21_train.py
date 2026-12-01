#!/usr/bin/env python3
"""Train SFT21's two stages one after the other: the base model on SFT17's JaQuAD and JSQuAD rows (sft21_squad), then that model's merged
weights on sft11_more's rows (sft21_two). Runs on Colab (an A100) from a bundle.

Usage (from the generated notebook):
    python scripts/sft21_train.py --out {OUT}
    python scripts/sft21_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-27_SFT21.md. Every pack must hash to its manifest (Drive data/sft17near/d8ec8f66792e/ under jaquad17_near,
data/sft17jsquad/16069324e12e/ under jsquad17_near, data/sft11/e8fd98db3d52/ under sft11_more). Both stages are SFT01's training with its own
settings, on fla's kernel after its checks (scripts/sft_fast.py). Stage 2 starts only from stage 1's own merged weights: its folder must
hold stage 1's experiment and a finished merge, and the files are copied to the local disk and checked (SFT13's copy). A later run skips a
finished stage and goes on with the other from its checkpoint.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft01_train  # noqa: E402  First: its import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
import sft12_common  # noqa: E402
import sft13_train  # noqa: E402
import sft18_train  # noqa: E402
import sft19_train  # noqa: E402
import sft_fast  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft21_common import ARM_LIMIT_MIN, FIRST, JAQUAD, JSQUAD, KEY_FILE, OLD, RUN_LIMIT_MIN, SECOND, first_keys, first_rows, second_keys  # noqa: E402


def run_arm(out: Path, work: Path, old_folder: Path, jaquad_folder: Path, jsquad_folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, copy=sft13_train.copy_base,
            slow: bool | None = None, **kwargs) -> dict:
    """The three packs against their manifests, then stage 1 from the base model and, once it is merged, stage 2 from its weights.
    slow: None is SFT01's training as it is; False lets scripts/sft_fast.py run it on fla's kernel after its checks; True forbids that."""
    out.mkdir(parents=True, exist_ok=True)
    old, jaquad, hashes, ok = sft18_train.checked_rows(old_folder, jaquad_folder)
    jsquad, jsquad_hashes, jsquad_ok = sft19_train.jsquad_rows(jsquad_folder)
    record = {**hashes, "jsquad": jsquad_hashes}
    write_json(out / f"keys_{SECOND}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if not ok or not jsquad_ok:
        raise RuntimeError("engineering 失敗: 行が manifest と合わない（sft11_more の行、JaQuAD の行、JSQuAD の行のどれか）")
    rows = first_rows(jaquad, hashes["manifest"]["n_new"], jsquad, jsquad_hashes["n"])
    one = first_keys(rows)
    two = second_keys(old, one["experiment"])
    write_json(out / f"keys_{FIRST}.json", {**one, "n_rows": len(rows), "n_jaquad": len(jaquad), "n_jsquad": len(jsquad), "folder": guard(weights_root, one["experiment"], FIRST, KEY_FILE)})
    log("段 1 の行:", len(rows), "/ JaQuAD", len(jaquad), "/ JSQuAD", len(jsquad), "/ 段 2 の行:", len(old))
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    limits = {"arm_limit_min": ARM_LIMIT_MIN, "run_limit_min": RUN_LIMIT_MIN}
    train_one = functools.partial(sft01_train.train_arm, **limits) if slow is None else sft_fast.chosen(slow, **limits)
    first = sft01_train.run_stages(out, jaquad_folder, weights_root, commit, mirror, arms=(FIRST,), rows_of=lambda found, name: rows, train_one=train_one, **kwargs)
    summary = {"stages": {FIRST: first}, "complete": False}
    if not first.get("complete"):
        write_json(out / "summary.json", summary)
        mirror(final=True)
        return summary
    source = sft13_train.base_folder(weights_root, FIRST, KEY_FILE, one["experiment"], FIRST)
    write_json(out / f"keys_{SECOND}.json", {**two, **record, "base": FIRST, "base_experiment": one["experiment"], "folder": guard(weights_root, two["experiment"], SECOND, KEY_FILE)})
    finished = (merged_folder(weights_root, SECOND) / MERGED_DONE).exists()
    second = sft01_train.run_stages(out, old_folder, weights_root, commit, mirror, base_dir=None if finished else copy(source), arms=(SECOND,), rows_of=lambda found, name: old, train_one=train_one,
                                    **kwargs)
    summary = {"stages": {FIRST: first, SECOND: second}, "complete": bool(second.get("complete"))}
    write_json(out / "summary.json", summary)  # The last word: run_stages wrote each stage's own summary under the same name.
    mirror(final=True)
    return summary


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        return run_arm(out, work, sft12_common.pinned_pack(drive, *OLD), sft12_common.pinned_pack(drive, *JAQUAD), sft12_common.pinned_pack(drive, *JSQUAD), drive / "weights" / "sft01",
                       cv02_job.bundle_commit(), mirror_dest, **kwargs)
    finally:
        stop.set()


def check_rules() -> None:
    """The stages' rows and experiments on made-up rows, without a GPU."""
    import json
    row = lambda row_id, source: {"id": row_id, "source": source, "split": "train", "prompt": f"指示。\n\n資料:\n[chunk_id=1] 題\n本文{row_id}。\n\n質問: 問い{row_id}", "target": json.dumps({"answer": "x", "chunk_id": 1})}  # noqa: E731
    jaquad, jsquad, old = [row(f"ja{i}", "jaquad17_near") for i in range(3)], [row(f"js{i}", "jsquad17_near") for i in range(2)], [row(f"old{i}", "awqa11_hint") for i in range(4)]
    rows = first_rows(jaquad, 3, jsquad, 2, (1, 1))
    one, two = first_keys(rows), second_keys(old, first_keys(rows)["experiment"])
    if rows != [*jaquad, *jsquad] or len({one["experiment"], two["experiment"], second_keys(old, "0" * 64)["experiment"], first_keys(old)["experiment"]}) != 4:
        raise RuntimeError("合成データでの確認に失敗: 段の行か、実験の ID")
    for bad in ((jaquad[:2], 3, jsquad, 2, (1, 1)), (jaquad, 3, jsquad, 2, (4, 1)), (jaquad, 3, [*jsquad[:1], {**jsquad[1], "source": "jaquad17_near"}], 2, (1, 1)), (jaquad, 3, [*jsquad[:1], {**jsquad[1], "id": "ja0"}], 2, (1, 1))):
        try:
            first_rows(*bad)
        except RuntimeError:
            continue
        raise RuntimeError("合成データでの確認に失敗: 段 1 の行の確かめが止めない")
    if (FIRST, SECOND, KEY_FILE) != ("sft21_squad", "sft21_two", "sft21_key.json") or JAQUAD != ("sft17near", "d8ec8f66792e") or JSQUAD != ("sft17jsquad", "16069324e12e") or OLD != ("sft11", "e8fd98db3d52"):
        raise RuntimeError("合成データでの確認に失敗: 設定")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(sft_fast.SLOW_FLAG, dest="slow", action="store_true", help="SFT01's training as it was, without fla's kernel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft21]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    sft_fast.refuse_twins("sft21_train.py")  # A cell that was interrupted can leave its job running: two jobs must not write one checkpoint.
    args.slow = sft_fast.wants_slow(args.slow)
    log("速い計算: fla-core", sft_fast.prepare(args.slow), "/ これまでの計算で動かす" if args.slow else "")
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    summary = run(args.out, work, destination.parents[1], mirror_dest=destination, slow=args.slow)
    log("完了" if summary["complete"] else "途中まで。同じ notebook をもう一度実行すると続きから始まる")
    return 0


if __name__ == "__main__":
    sys.exit(main())
