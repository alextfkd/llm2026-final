#!/usr/bin/env python3
"""Train one of SFT22's arms: a second stage on SFT21's first-stage weights (sft21_squad) over sft11_more's rows. Runs on Colab (an A100)
from a bundle.

Usage (from the generated notebook):
    python scripts/sft22_train.py --arm sft22_cid --out {OUT}
    python scripts/sft22_train.py --arm sft22_cid --smoke --out {OUT}/smoke

The card is prompts/2026-11-28_SFT22.md. The rows must hash to SFT11's manifest (Drive data/sft11/e8fd98db3d52/ under sft11_more). The
weights to start from are stage 1's own merged ones: Drive weights/sft01/sft21_squad/ must hold that experiment and a finished merge, and the
files are copied to the local disk and checked (SFT13's copy). sft22_cid rewrites the evidence lines as SFT20 does; sft22_soft trains the
rows as they are at half of SFT01's learning rate. The training is SFT01's, on fla's kernel after its checks (scripts/sft_fast.py). A later
run of the same notebook goes on from the arm's checkpoint.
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
import sft18_train  # noqa: E402
import sft20_common  # noqa: E402
import sft20_train  # noqa: E402
import sft21_common  # noqa: E402
import sft_fast  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft07_common import keys_of as row_keys_of  # noqa: E402
from sft10_common import MANIFEST  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft22_common import (ARM_LIMIT_MIN, ARMS, DATA, FIRST, FIRST_EXPERIMENT, FIRST_KEY_FILE, HALF, KEY_FILE, PLAIN, ROW_KEYS, ROWS_EXPERIMENT, ROWS_OF, RUN_LIMIT_MIN, keys_of,  # noqa: E402
                          rows_for, spec_of)


def run_arm(arm: str, out: Path, work: Path, folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, copy=sft13_train.copy_base, slow: bool | None = None,
            **kwargs) -> dict:
    """sft11_more's rows against its manifest, the arm's rewriting and its counts, stage 1's folder and the arm's own, then SFT01's training
    on the arm's rows from stage 1's weights. slow: None is SFT01's training as it is; False lets scripts/sft_fast.py run it on fla's kernel
    after its checks; True forbids that."""
    out.mkdir(parents=True, exist_ok=True)
    spec = spec_of(arm)
    rows = sft11_common.rows_for(folder)
    read = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    wanted = json.loads((Path(folder) / MANIFEST).read_text(encoding="utf-8"))["keys"].get(ROWS_OF) or {}
    manifest = {name: wanted.get(name) for name in (*ROW_KEYS, "experiment")}
    record = {"read": read, "manifest": manifest, "rows_of": ROWS_OF, "rows_experiment": ROWS_EXPERIMENT, "base": FIRST, "base_experiment": FIRST_EXPERIMENT, "line": spec["line"],
              "lr": spec["train"]["lr"]}
    write_json(out / f"keys_{arm}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if any(read[name] != manifest[name] for name in ROW_KEYS) or manifest["experiment"] != ROWS_EXPERIMENT:
        raise RuntimeError(f"engineering 失敗: 行が manifest の {ROWS_OF} と合わない")
    rows, counts = rows_for(arm, rows)
    if counts is not None:
        write_json(out / f"line_{arm}.json", counts)  # Counts only; written before the check can stop the run.
        log("書き換え:", counts["n_rows"], "行 / 手がかりの行あり", counts["n_with_line"], "/ chunk_id を書いた", counts["n_named"], "/ そのうち正解の資料", counts["n_chunk_is_target"], "/ 元のまま", counts["kept"])
        sft20_common.check_counts(counts)
    keys = keys_of(rows, arm)
    if keys["rows"] != read["rows"] or keys["order"] != read["order"] or (keys["prompts"] == read["prompts"]) != (spec["line"] is None):
        raise RuntimeError("engineering 失敗: 行か順が変わった、またはプロンプトが腕のとおりでない（書き換える腕で変わっていない、書き換えない腕で変わった）")
    source = sft13_train.base_folder(weights_root, FIRST, FIRST_KEY_FILE, FIRST_EXPERIMENT, FIRST)
    write_json(out / f"keys_{arm}.json", {**keys, **{name: value for name, value in record.items() if name != "read"}, "read": read, "folder": guard(weights_root, keys["experiment"], arm, KEY_FILE)})
    log("腕:", arm, "/ 行:", len(rows), "/ 元の重み:", FIRST, "/ 学習率:", spec["train"]["lr"])
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    finished = (merged_folder(weights_root, arm) / MERGED_DONE).exists()
    limits = {"arm_limit_min": ARM_LIMIT_MIN, "run_limit_min": RUN_LIMIT_MIN}
    train_one = functools.partial(sft01_train.train_arm, **limits) if slow is None else sft_fast.chosen(slow, **limits)  # None: as it is. False: fla's kernel after its checks.
    with sft18_train.half_rate() if spec["train"] == HALF else contextlib.nullcontext():
        return sft01_train.run_stages(out, folder, weights_root, commit, mirror, base_dir=None if finished else copy(source), arms=(arm,), rows_of=lambda found, name: rows, train_one=train_one,
                                      **kwargs)


def run(arm: str, out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft13_train.LOCAL_BASE), busy=cv02_job.gpu_busy)
    try:
        return run_arm(arm, out, work, sft12_common.pinned_pack(drive, *DATA), drive / "weights" / "sft01", cv02_job.bundle_commit(), mirror_dest, **kwargs)
    finally:
        stop.set()


def check_rules() -> None:
    """The arms' settings, rows and experiments on made-up rows, without a GPU."""
    if set(ARMS) != {"sft22_cid", "sft22_soft"} or (FIRST, FIRST_KEY_FILE, KEY_FILE, DATA, ROWS_OF) != ("sft21_squad", "sft21_key.json", "sft22_key.json", ("sft11", "e8fd98db3d52"), "sft11_more"):
        raise RuntimeError("合成データでの確認に失敗: 設定")
    if HALF != {**PLAIN, "lr": 5e-5} or sft18_train.TRAIN != HALF or sft01_train.TRAIN != PLAIN or (ARMS["sft22_cid"], ARMS["sft22_soft"]) != ({"line": sft20_common.LINE, "train": PLAIN}, {"line": None, "train": HALF}):
        raise RuntimeError("合成データでの確認に失敗: 腕の設定")
    with sft18_train.half_rate():
        if (sft01_train.TRAIN["lr"], sft01_train.lr_at(3, 100)) != (5e-5, 5e-5):
            raise RuntimeError("合成データでの確認に失敗: 半分の学習率が学習に届かない")
    if sft01_train.TRAIN["lr"] != 1e-4:
        raise RuntimeError("合成データでの確認に失敗: 学習率が元に戻らない")
    sft20_train.check_rules()  # The rewriting itself, against [step7.1]'s prompt.
    contexts = [{"chunk_id": 10 + i, "title": f"作り物の記事{i}", "text": f"作り物の本文{i}。"} for i in range(3)]
    made = [{"id": f"r{i}", "source": "awqa11_hint", "split": "train", "prompt": sft20_train.cell_prompt(False, f"作り物の問い{i}", contexts, {f"作り物の問い{i}": "作り物の本文1。"} if i else {}),
             "target": json.dumps({"answer": "作り物", "chunk_id": 11})} for i in range(3)]
    named, counts = rows_for("sft22_cid", made)
    same, nothing = rows_for("sft22_soft", made)
    if same != made or nothing is not None or [row["prompt"] != old["prompt"] for row, old in zip(named, made)] != [False, True, True] or (counts["n_with_line"], counts["n_named"]) != (2, 2):
        raise RuntimeError("合成データでの確認に失敗: 腕の行")
    experiments = {keys_of(named, "sft22_cid")["experiment"], keys_of(same, "sft22_soft")["experiment"], keys_of(same, "sft22_cid")["experiment"], sft21_common.second_keys(made, FIRST_EXPERIMENT)["experiment"]}
    if len(experiments) != 4:
        raise RuntimeError("合成データでの確認に失敗: 実験の ID が腕ごとに分かれていない")
    try:
        spec_of("sft21_two")
    except RuntimeError:
        return
    raise RuntimeError("合成データでの確認に失敗: 知らない腕を止めない")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(sft_fast.SLOW_FLAG, dest="slow", action="store_true", help="SFT01's training as it was, without fla's kernel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft22]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    sft_fast.refuse_twins("sft22_train.py")  # A cell that was interrupted can leave its job running: two jobs must not write one checkpoint.
    args.slow = sft_fast.wants_slow(args.slow)
    log("速い計算: fla-core", sft_fast.prepare(args.slow), "/ これまでの計算で動かす" if args.slow else "")
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    summary = run(args.arm, args.out, work, destination.parents[1], mirror_dest=destination, slow=args.slow)
    log("完了" if summary["complete"] else "途中まで。同じ notebook をもう一度実行すると続きから始まる")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
