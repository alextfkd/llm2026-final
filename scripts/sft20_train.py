#!/usr/bin/env python3
"""Train SFT20's arm (sft20_cid): the base model on sft11_more's rows with the chunk id in each evidence line. Runs on Colab (an A100) from
a bundle.

Usage (from the generated notebook):
    python scripts/sft20_train.py --out {OUT}
    python scripts/sft20_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-27_SFT20.md. As SFT16's training (scripts/sft16_train.py): the settings are SFT01's and the rows are SFT11's
pack (Drive data/sft11/e8fd98db3d52/), which must hash to its manifest's sft11_more. Each evidence line is then rewritten in memory to name
the chunk that holds its sentence (scripts/sft20_common.py), the counts are checked and written, and SFT01's training runs on those rows
from the base model, on fla's kernel after its checks (scripts/sft_fast.py). The arm's folder (Drive weights/sft01/sft20_cid/) holds
sft20_key.json.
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
import sft11_common  # noqa: E402
import sft16_common  # noqa: E402
import sft_fast  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft07_common import keys_of as row_keys_of  # noqa: E402
from sft10_common import MANIFEST  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft20_common import ARM, ARM_LIMIT_MIN, KEY_FILE, LINE, ROW_KEYS, ROWS_EXPERIMENT, ROWS_OF, RUN_LIMIT_MIN, check_counts, keys_of, name_rows, named, pack_folder  # noqa: E402


def run_arm(out: Path, work: Path, folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, slow: bool | None = None, **kwargs) -> dict:
    """sft11_more's rows against its manifest, the rewriting and its counts, the folder's experiment, then SFT01's training on those rows.
    slow: None is SFT01's training as it is; False lets scripts/sft_fast.py run it on fla's kernel after its checks; True forbids that."""
    out.mkdir(parents=True, exist_ok=True)
    rows = sft11_common.rows_for(folder)
    read = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    wanted = json.loads((Path(folder) / MANIFEST).read_text(encoding="utf-8"))["keys"].get(ROWS_OF) or {}
    manifest = {name: wanted.get(name) for name in (*ROW_KEYS, "experiment")}
    record = {"read": read, "manifest": manifest, "rows_of": ROWS_OF, "rows_experiment": ROWS_EXPERIMENT, "line": LINE}
    write_json(out / f"keys_{ARM}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if any(read[name] != manifest[name] for name in ROW_KEYS) or manifest["experiment"] != ROWS_EXPERIMENT:
        raise RuntimeError(f"engineering 失敗: 行が manifest の {ROWS_OF} と合わない")
    rows, counts = name_rows(rows)
    write_json(out / f"line_{ARM}.json", counts)  # Counts only; written before the check can stop the run.
    log("書き換え:", counts["n_rows"], "行 / 手がかりの行あり", counts["n_with_line"], "/ chunk_id を書いた", counts["n_named"], "/ そのうち正解の資料", counts["n_chunk_is_target"], "/ 元のまま", counts["kept"])
    check_counts(counts)
    keys = keys_of(rows)
    if keys["rows"] != read["rows"] or keys["order"] != read["order"] or keys["prompts"] == read["prompts"]:
        raise RuntimeError("engineering 失敗: 書き換えのあとで、行か順が変わったか、プロンプトが変わっていない")
    write_json(out / f"keys_{ARM}.json", {**keys, **{name: value for name, value in record.items() if name != "read"}, "read": read, "folder": guard(weights_root, keys["experiment"], ARM, KEY_FILE)})
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    limits = {"arm_limit_min": ARM_LIMIT_MIN, "run_limit_min": RUN_LIMIT_MIN}
    train_one = functools.partial(sft01_train.train_arm, **limits) if slow is None else sft_fast.chosen(slow, **limits)
    return sft01_train.run_stages(out, folder, weights_root, commit, mirror, arms=(ARM,), rows_of=lambda found, name: rows, train_one=train_one, **kwargs)


def run(out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
    try:
        return run_arm(out, work, pack_folder(drive), drive / "weights" / "sft01", cv02_job.bundle_commit(), mirror_dest, **kwargs)
    finally:
        stop.set()


def cell_prompt(chunk: bool, question: str, contexts: list, evidence: dict) -> str:
    """[step7.1]'s answer_prompt as the submission notebook runs it, with RUN048's settings and the chunk id's flag (RUN053's)."""
    scope = sft16_common.cell_scope()
    scope.update(HOP_HINT="none", READ_EVIDENCE=True, READ_EVIDENCE_CHUNK=chunk, EVIDENCE=evidence)
    return scope["answer_prompt"](question, contexts)


def check_rules() -> None:
    """Made-up rows: a rewritten row is the prompt [step7.1] writes with READ_EVIDENCE_CHUNK, and rows the job cannot rewrite are kept and counted."""
    contexts = [{"chunk_id": 10 + i, "title": f"作り物の記事{i}", "text": f"作り物の本文{i}。\n\n「引用」のある二つ目の段落{i}。"} for i in range(4)]
    row = lambda row_id, question, evidence, target: {"id": row_id, "source": "awqa11_hint", "split": "train", "prompt": cell_prompt(False, question, contexts, evidence),  # noqa: E731
                                                      "target": json.dumps({"answer": "作り物", "chunk_id": target})}
    for sentence, chunk in (("作り物の本文2。", 12), ("「引用」のある二つ目の段落1。", 11)):
        old = row("a", "作り物の問い", {"作り物の問い": sentence}, 12)
        new, note = named(old)
        if new["prompt"] != cell_prompt(True, "作り物の問い", contexts, {"作り物の問い": sentence}) or note != {"reason": None, "chunk_is_target": chunk == 12} or f"[chunk_id={chunk}] の次の文" not in new["prompt"]:
            raise RuntimeError("合成データでの確認に失敗: 書き換えた行が [step7.1] の READ_EVIDENCE_CHUNK のプロンプトと違う")
    plain = row("b", "別の問い", {}, 10)
    lost = row("c", "三つ目の問い", {"三つ目の問い": "どの資料にもない文。"}, 10)
    broken = {**plain, "id": "d", "prompt": "資料のないプロンプト"}
    hinted = row("a", "作り物の問い", {"作り物の問い": "作り物の本文2。"}, 12)
    found, counts = name_rows([hinted, plain, lost, broken])
    if [r["prompt"] for r in found[1:]] != [plain["prompt"], lost["prompt"], broken["prompt"]] or counts["kept"] != {"no_line": 1, "no_materials": 1, "sentence_not_in_materials": 1}:
        raise RuntimeError(f"合成データでの確認に失敗: 書き換えない行 {counts}")
    if (counts["n_with_line"], counts["n_named"], counts["n_chunk_is_target"], counts["share_named"]) != (2, 1, 1, 0.5):
        raise RuntimeError(f"合成データでの確認に失敗: 数 {counts}")
    for bad, stops in (({**counts, "n_with_line": 6000, "share_named": 0.89}, True), ({**counts, "n_with_line": 4999, "share_named": 0.99}, True), ({**counts, "n_with_line": 6000, "share_named": 0.95}, False)):
        try:
            check_counts(bad)
            stopped = False
        except RuntimeError:
            stopped = True
        if stopped != stops:
            raise RuntimeError("合成データでの確認に失敗: 数の確かめ")
    rows = [hinted, {**plain, "split": "dev"}]
    if keys_of(name_rows(rows)[0])["experiment"] == keys_of(rows)["experiment"] or {n: keys_of(rows)[n] for n in ("rows", "order")} != {n: row_keys_of(rows)[n] for n in ("rows", "order")}:
        raise RuntimeError("合成データでの確認に失敗: 実験の ID")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(sft_fast.SLOW_FLAG, dest="slow", action="store_true", help="SFT01's training as it was, without fla's kernel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = f"[sft20:{ARM}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    sft_fast.refuse_twins("sft20_train.py")  # A cell that was interrupted can leave its job running: two jobs must not write one checkpoint.
    args.slow = sft_fast.wants_slow(args.slow)
    log("速い計算: fla-core", sft_fast.prepare(args.slow), "/ これまでの計算で動かす" if args.slow else "")
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    run(args.out, work, destination.parents[1], mirror_dest=destination, slow=args.slow)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
