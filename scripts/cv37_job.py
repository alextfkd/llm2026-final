#!/usr/bin/env python3
"""CV37: the writer's hop-1 name and query handed to the reader's prompt, on RUN028's contexts. No search, no training. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv37_job.py --out {OUT}
    python scripts/cv37_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-13_CV37.md. Every arm reads, with sft_jem, the ten contexts CV35 saved for RUN028's search (hop_sft_r2), in the
saved order, each in a process of its own as in scripts/cv36_job.py. plain keeps the official [step7.1]; the hint arms use
src/cells/step7_1_prompt_hop_hint.py, whose answer_prompt reads SECOND_HOP (question -> the writer's name, query and check), built here from
CV35's saved hop/hop_sft_r2.json. {OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id; names, queries and answers stay in
Drive data/cv37/<commit>/ and data/cv35/. A later run of the same bundle continues from the arms that folder holds.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv12_job  # noqa: E402
import cv21_gen  # noqa: E402
import cv36_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import RUN, copy_merged, generate, load_facts, model_cell, scored  # noqa: E402

READER = "sft_jem"
SOURCE = "hop_sft_r2"
CV35_COMMIT = cv36_job.CV35_COMMIT
HINT_CELL = "src/cells/step7_1_prompt_hop_hint.py"
ARMS = {"plain": {"hint": None},  # Runs first: the hint arms check their unhinted answers against it.
        "hint_full": {"hint": "full"},
        "hint_bridge": {"hint": "bridge"}}
PLAIN = "plain"
HINTS, MIN_HINTED = "hints.json", {"compositional": 60, CV24_GROUP: 120}
MIN_SAME_UNHINTED = 0.99
RUNNING = {"child": False}


def passes(record: dict | None) -> bool:
    """The writer's output passed CV34's mechanical check: the same questions RUN028 filled its slots for."""
    return bool(record) and record.get("reason") is None and bool(record.get("bridge"))


def load_saved(cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, **expected) -> tuple:
    """CV36's questions and contexts, and CV35's writer records by question text, for the cell's SECOND_HOP."""
    generation, composed, items, contexts = cv36_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    path = Path(cv35_pack) / "hop" / f"{SOURCE}.json"
    if not path.exists():
        raise RuntimeError(f"engineering 失敗: CV35 の書き手の出力がない: {SOURCE}")
    by_id = json.loads(path.read_text(encoding="utf-8"))
    missing = [item["q_id"] for item in items if item["q_id"] not in by_id]
    if missing:
        raise RuntimeError(f"engineering 失敗: CV35 の書き手の出力に {len(missing)} 問ない")
    second_hop = {item["question"]: by_id[item["q_id"]] for item in items}
    hinted = [item["q_id"] for item in items if passes(by_id[item["q_id"]])]
    return generation, composed, items, contexts[SOURCE], second_hop, hinted


def arm_cell(arm: str, model: str) -> str:
    """plain: the evaluations' own [step7.1] (RUN002's sampling) with the reader; the hint arms: the same values in the hint cell."""
    hint = ARMS[arm]["hint"]
    if hint is None:
        return model_cell(model)
    values = dict(json.loads((ROOT / RUN["config"]).read_text(encoding="utf-8"))["set"][cv02_job.GENERATION_CELL])
    values.update({"GENERATOR.model": model, "GENERATOR.revision": None, "HOP_HINT": hint})
    notebook = build({"run_id": f"cv37_{arm}", "set": {cv02_job.GENERATION_CELL: values}, "replace_cells": {cv02_job.GENERATION_CELL: HINT_CELL}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv37_job"}, root=ROOT)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def hint_counts(items: list, hinted: list, groups: dict) -> dict:
    hinted_set = set(hinted)
    return {"q_ids": hinted, "by_group": {group: sum(q in hinted_set for q in ids) for group, ids in groups.items()}, "n": len(hinted)}


def same_where_unhinted(rows: list, plain_rows: list, hinted: list) -> dict:
    """On the questions whose prompt is plain's, this arm's answers against plain's. Counts only."""
    skip, plain = set(hinted), {row["q_id"]: row for row in plain_rows}
    pairs = [(row, plain[row["q_id"]]) for row in rows if row["q_id"] not in skip and row["q_id"] in plain]
    same = sum(row.get("answer") == other.get("answer") and row.get("chunk_id") == other.get("chunk_id") for row, other in pairs)
    return {"n": len(pairs), "same": same, "share": round(same / len(pairs), 4) if pairs else None}


def answer_is_bridge(rows: list, second_hop: dict, items: list, hinted: list) -> dict:
    """How often the answer is the writer's name itself, on the hinted questions. Counts only."""
    question_of, skip = {item["q_id"]: item["question"] for item in items}, set(hinted)
    found = [row for row in rows if row["q_id"] in skip]
    same = sum(isinstance(row.get("answer"), str) and cvset.normalize(row["answer"]) == cvset.normalize(second_hop[question_of[row["q_id"]]]["bridge"]) for row in found)
    return {"n": len(found), "answer_is_bridge": same}


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, weights_root: Path, retriever: str = "ruri",
          copy_root: Path = Path("/content"), fetch_bytes=cv01_job.fetch, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time, **expected) -> None:
    """One arm in one process: sft_jem on RUN028's saved contexts, with the arm's [step7.1]."""
    STAGE["name"] = f"腕 {arm} の準備"
    generation, composed, items, ids_of, second_hop, hinted = load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    model = str(copy_merged(merged_folder(weights_root, READER), Path(copy_root) / f"cv37_{READER}"))
    cells, namespace = start_namespace(f"cv37_{arm}", work / arm, local_data, retriever, items)
    cell = arm_cell(arm, model)
    arm_cells = {"base": cell, arm: cell}

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**cv12_job.RUN, "contexts": SOURCE, "model": READER, "rank_order": False, "prompt": HINT_CELL if ARMS[arm]["hint"] else None, "hint": ARMS[arm]["hint"]}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    namespace["SECOND_HOP"] = second_hop  # What [step5.1] leaves in a submission; the plain cell never reads it.
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, seconds = generate(namespace, cells, items, ids_of, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
    n_generation = len(generation)
    per_question = scored(generation, rows[:n_generation], ids_of, chunks, facts)
    for item, row in zip(composed, rows[n_generation:]):
        found = cv21_gen.scored(item, row, ids_of[item["q_id"]], chunks)
        per_question[item["q_id"]] = {**found, "chunk_ok": found["chunk_gold_answer"]}
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "reader": READER, "generation": config, "seconds": seconds,
                                             "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question})
    write_json(out / HINTS, hint_counts(items, hinted, groups))
    if ARMS[arm]["hint"]:
        plain_rows = json.loads((pack / "answers" / f"{PLAIN}.json").read_text(encoding="utf-8"))["answers"]
        write_json(out / f"same_unhinted_{arm}.json", same_where_unhinted(rows, plain_rows, hinted))
        write_json(out / f"answer_is_bridge_{arm}.json", answer_is_bridge(rows, second_hop, items, hinted))
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / 手がかりを渡した問題", len(hinted) if ARMS[arm]["hint"] else 0, "/ %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=lambda: RUNNING["child"] or cv02_job.gpu_busy())
    try:
        return run_stages(out, work, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, weights_root: Path, mirror_dest: Path | None = None, pack_dest: Path | None = None,
               runner=None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, clock=time.time, **expected) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    runner = runner or cv36_job.subprocess_runner(out, Path(__file__))

    STAGE["name"] = "保存物を読む"
    _, _, items, _, _, hinted = load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    if not (merged_folder(weights_root, READER) / MERGED_DONE).exists():
        raise RuntimeError(f"engineering 失敗: 統合したモデルがない: {READER}")
    log("保存物を読んだ:", len(items), "問 / 手がかりを渡す問題:", len(hinted))

    for arm in ARMS:  # What an earlier run of this bundle left: a finished arm is not run again.
        source = Path(pack_dest) / "answers" / f"{arm}.json" if pack_dest else None
        if source and source.exists() and not (pack / "answers" / f"{arm}.json").exists():
            shutil.copyfile(source, pack / "answers" / f"{arm}.json")

    finished_before = [arm for arm in ARMS if (pack / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        RUNNING["child"] = True
        try:
            runner(arm)
        finally:
            RUNNING["child"] = False
        mirror()
        done.append(arm)
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items), "n_hinted": len(hinted),
               "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    """The cell and the counts on made-up rows."""
    namespace: dict = {}
    exec(arm_cell("hint_full", "/nonexistent/model").split("\nprint(")[0], namespace)
    contexts = [{"chunk_id": 3, "title": "甲", "text": "本文"}]
    plain = namespace["answer_prompt"]("問い", contexts)
    namespace["SECOND_HOP"] = {"問い": {"bridge": "乙", "query": "乙の生年", "reason": None}, "別": {"bridge": "乙", "query": "乙の生年", "reason": "no_bridge"}}
    hinted = namespace["answer_prompt"]("問い", contexts)
    if "手がかり" in plain or "「乙」を突き止め、「乙の生年」" not in hinted or "手がかり" in namespace["answer_prompt"]("別", contexts) or not hinted.endswith("質問: 問い"):
        raise RuntimeError("合成データでの確認に失敗: 手がかりの行")
    rows = [{"q_id": "a", "answer": "乙", "chunk_id": 1}, {"q_id": "b", "answer": "丙", "chunk_id": 2}]
    if same_where_unhinted(rows, [{"q_id": "a", "answer": "x", "chunk_id": 1}, {"q_id": "b", "answer": "丙", "chunk_id": 2}], ["a"]) != {"n": 1, "same": 1, "share": 1.0}:
        raise RuntimeError("合成データでの確認に失敗: 手がかりのない問題の一致")
    if answer_is_bridge(rows, {"問": {"bridge": "乙"}}, [{"q_id": "a", "question": "問"}, {"q_id": "b", "question": "問"}], ["a"]) != {"n": 1, "answer_is_bridge": 1}:
        raise RuntimeError("合成データでの確認に失敗: 答えが名前そのもの")


def smoke(out: Path) -> None:
    check_rules()
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", help="one child process; the parent starts these")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv37]" if args.arm is None else f"[cv37:{args.arm}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    paths = {"cv02_pack": drive / "data" / "cv02" / eda01_job.CV02_COMMIT, "cv24_pack": drive / "data" / "cv24" / CV24_COMMIT, "cv35_pack": drive / "data" / "cv35" / CV35_COMMIT}
    weights_root = drive / "weights" / "sft01"
    if args.arm is not None:
        local_data = "/content/rag_data"
        work = args.out.parent / "work"
        stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
        try:
            child(args.arm, args.out, work, local_data, weights_root=weights_root, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "cv37" / cv02_job.bundle_commit(), weights_root=weights_root, **paths)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
