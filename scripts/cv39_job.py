#!/usr/bin/env python3
"""CV39: the upper bound of reordering RUN028's ten, cutting them to eight or six, and reordering them with the reranker. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv39_job.py --out {OUT}
    python scripts/cv39_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-13_CV39.md. A first child process finds, in each question's ten saved by CV35 for RUN028's search, the first chunk
holding the answer (the scoring's own rule), and has the distributed reranker reorder the ten by the original question and by the query
generation model's query; the orders stay in Drive data/cv39/<commit>/. Then each arm reads its ten with sft_jem and the official prompt, in a
process of its own as in scripts/cv37_job.py. {OUT} is mirrored to Drive runs/<run_id>/ with counts and numbers keyed by q_id only. A later
run of the same bundle continues from what that folder holds.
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
import cv37_job  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import rank_order, start_namespace  # noqa: E402
from cv37_job import arm_cell, passes  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import copy_merged, generate, load_facts, scored  # noqa: E402

READER = "sft_jem"
CV35_COMMIT = cv36_job.CV35_COMMIT
ARMS = {"plain": {"cut": None, "order": None},  # Runs first: the reordered arms check their unchanged questions against it.
        "top8": {"cut": 8, "order": None},
        "top6": {"cut": 6, "order": None},
        "oracle_first": {"cut": None, "order": "oracle_first"},
        "rerank_q": {"cut": None, "order": "rerank_q"},
        "rerank_hop": {"cut": None, "order": "rerank_hop"}}
PLAIN, PREPARE = "plain", "prepare"
ORDERS, ORDERS_CHECK = "orders.json", "orders_check.json"
EXPECTED_IN_TEN = {"niilc": 141, "compositional": 64, "comparison": 111}  # CV36's hop_jem: questions whose answer chunk is in the ten.
MAX_IN_TEN_GAP = 2
MIN_SAME_UNCHANGED = 0.99
RUNNING = {"child": False}


def answer_position(item: dict, ids: list, chunks) -> int | None:
    """1-based: the first of the ten holding the answer. The scoring's rule for the current CV; a gold chunk for CV24's composed questions."""
    if "gold_norm" in item and item.get("group") != "composed":
        return eda01_job.position_of(ids, chunks, item["gold_norm"])
    gold = set(item.get("gold_answer") or [])
    return next((index + 1 for index, chunk_id in enumerate(ids) if chunk_id in gold), None)


def oracle_first(ids: list, position: int | None) -> list:
    if position is None or position == 1:
        return list(ids)
    chosen = ids[position - 1]
    return [chosen, *(chunk_id for chunk_id in ids if chunk_id != chosen)]


def orders_check(items: list, ids_of: dict, orders: dict, positions: dict, groups: dict) -> dict:
    """Counts only: how many answers are in the ten, how many the oracle moved, how many orders the reranker changed, all by group."""
    def by_group(test) -> dict:
        return {group: sum(bool(test(q)) for q in ids) for group, ids in groups.items()}
    return {"n": len(items), "in_ten": by_group(lambda q: positions[q] is not None), "moved_by_oracle": by_group(lambda q: positions[q] not in (None, 1)),
            "order_differs": {name: by_group(lambda q, name=name: orders[name][q] != ids_of[q]) for name in ("rerank_q", "rerank_hop")},
            "same_set": {name: sum(set(orders[name][q]) == set(ids_of[q]) for q in ids_of) for name in orders}}


def prepare(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, retriever: str = "ruri", reranker_factory=None, **expected) -> None:
    """The orders, in a process of their own: the reranker is gone before any answer generation model starts."""
    STAGE["name"] = "並べ直しの準備"
    generation, composed, items, ids_of, first_by_question, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    _, namespace = start_namespace("cv39_prepare", work / PREPARE, local_data, retriever, items)
    reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    positions = {item["q_id"]: answer_position(item, ids_of[item["q_id"]], chunks) for item in items}

    def hop_query(item: dict) -> str:
        record = first_by_question.get(item["question"])
        return record["query"] if passes(record) else item["question"]

    orders = {"oracle_first": {item["q_id"]: oracle_first(ids_of[item["q_id"]], positions[item["q_id"]]) for item in items},
              "rerank_q": {item["q_id"]: rank_order(item["question"], ids_of[item["q_id"]], chunks, reranker) for item in items},
              "rerank_hop": {item["q_id"]: rank_order(hop_query(item), ids_of[item["q_id"]], chunks, reranker) for item in items}}
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    check = orders_check(items, ids_of, orders, positions, groups)
    write_json(out / ORDERS_CHECK, check)
    write_json(pack / ORDERS, orders)  # Written last: its presence tells a later run that this step is done.
    log("並べ直し:", {"in_ten": check["in_ten"], "moved_by_oracle": check["moved_by_oracle"]})


def arm_ids(arm: str, ids_of: dict, orders: dict | None) -> dict:
    spec = ARMS[arm]
    if spec["order"]:
        return orders[spec["order"]]
    if spec["cut"]:
        return {q: ids[:spec["cut"]] for q, ids in ids_of.items()}
    return ids_of


def same_where_unchanged(rows: list, plain_rows: list, ids: dict, plain_ids: dict) -> dict:
    """On the questions whose ten keep plain's order, this arm's answers against plain's. Counts only."""
    plain = {row["q_id"]: row for row in plain_rows}
    pairs = [(row, plain[row["q_id"]]) for row in rows if row["q_id"] in plain and ids[row["q_id"]] == plain_ids[row["q_id"]]]
    same = sum(row.get("answer") == other.get("answer") and row.get("chunk_id") == other.get("chunk_id") for row, other in pairs)
    return {"n": len(pairs), "same": same, "share": round(same / len(pairs), 4) if pairs else None}


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, weights_root: Path, retriever: str = "ruri",
          copy_root: Path = Path("/content"), fetch_bytes=cv01_job.fetch, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time, **expected) -> None:
    """One arm in one process: sft_jem with the official prompt on the arm's ten."""
    STAGE["name"] = f"腕 {arm} の準備"
    generation, composed, items, saved, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    orders = json.loads((pack / ORDERS).read_text(encoding="utf-8")) if ARMS[arm]["order"] else None
    ids_of = arm_ids(arm, saved, orders)
    model = str(copy_merged(merged_folder(weights_root, READER), Path(copy_root) / f"cv39_{READER}"))
    cells, namespace = start_namespace(f"cv39_{arm}", work / arm, local_data, retriever, items)
    cell = arm_cell(PLAIN, model)
    arm_cells = {"base": cell, arm: cell}

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**cv12_job.RUN, "contexts": cv37_job.SOURCE, "model": READER, "rank_order": False, "cut": ARMS[arm]["cut"], "order": ARMS[arm]["order"]}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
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
    if ARMS[arm]["order"]:
        plain_rows = json.loads((pack / "answers" / f"{PLAIN}.json").read_text(encoding="utf-8"))["answers"]
        write_json(out / f"same_unchanged_{arm}.json", same_where_unchanged(rows, plain_rows, ids_of, saved))
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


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
    _, _, items, _, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    if not (merged_folder(weights_root, READER) / MERGED_DONE).exists():
        raise RuntimeError(f"engineering 失敗: 統合したモデルがない: {READER}")
    log("保存物を読んだ:", len(items), "問")

    for name in (ORDERS, *(f"answers/{arm}.json" for arm in ARMS)):  # What an earlier run of this bundle left.
        source = Path(pack_dest) / name if pack_dest else None
        if source and source.exists() and not (pack / name).exists():
            shutil.copyfile(source, pack / name)

    def in_child(name: str) -> None:
        RUNNING["child"] = True
        try:
            runner(name)
        finally:
            RUNNING["child"] = False
        mirror()

    orders_before = (pack / ORDERS).exists()
    if not orders_before:
        in_child(PREPARE)
    finished_before = [arm for arm in ARMS if (pack / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        in_child(arm)
        done.append(arm)
    summary = {"orders_before": orders_before, "done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining,
               "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    """The orders and the counts on made-up rows."""
    if oracle_first([5, 6, 7], 3) != [7, 5, 6] or oracle_first([5, 6, 7], 1) != [5, 6, 7] or oracle_first([5, 6, 7], None) != [5, 6, 7]:
        raise RuntimeError("合成データでの確認に失敗: 1 位に動かす")
    if answer_position({"group": "composed", "gold_answer": [6]}, [5, 6, 7], None) != 2 or answer_position({"group": "composed", "gold_answer": [9]}, [5, 6], None) is not None:
        raise RuntimeError("合成データでの確認に失敗: CV24 の正解の位置")
    cut = arm_ids("top6", {"a": list(range(10))}, None)
    if cut["a"] != [0, 1, 2, 3, 4, 5] or arm_ids("plain", {"a": [1]}, None) != {"a": [1]}:
        raise RuntimeError("合成データでの確認に失敗: 件数を切る")
    rows = [{"q_id": "a", "answer": "甲", "chunk_id": 1}, {"q_id": "b", "answer": "乙", "chunk_id": 2}]
    found = same_where_unchanged(rows, [{"q_id": "a", "answer": "甲", "chunk_id": 1}, {"q_id": "b", "answer": "丙", "chunk_id": 2}], {"a": [1, 2], "b": [2, 1]}, {"a": [1, 2], "b": [1, 2]})
    if found != {"n": 1, "same": 1, "share": 1.0}:
        raise RuntimeError("合成データでの確認に失敗: 並びが同じ問題の一致")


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
    cv01_job.LOG_PREFIX["text"] = "[cv39]" if args.arm is None else f"[cv39:{args.arm}]"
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
            if args.arm == PREPARE:
                prepare(args.out, work, local_data, **paths)
            else:
                child(args.arm, args.out, work, local_data, weights_root=weights_root, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "cv39" / cv02_job.bundle_commit(), weights_root=weights_root, **paths)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
