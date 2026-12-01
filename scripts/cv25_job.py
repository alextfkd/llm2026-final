#!/usr/bin/env python3
"""CV25: CV18's five searches on CV24's questions, with no generation. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv25_job.py --out {OUT}
    python scripts/cv25_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-08_CV25.md. Each arm is judged by whether the chunk with the answer and the bridge chunk are
among the ten. {OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id; the rankings and the LLM's queries
stay in the pack, Drive data/cv25/<commit>/. A later run of the same bundle continues from the arms that folder holds.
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
import cv18_job  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv18_job import ARMS, LLM_CACHE, arm_cell, saved_contexts  # noqa: E402
from cv24_job import COMPARE, COMPOSED, PACK_ITEMS, SAME  # noqa: E402

CV24_COMMIT = "3822ba4d0fb7"  # The pack the owner read: 28 of 30.
N_ITEMS = 368
GROUPS = (COMPOSED, COMPARE, SAME)
AGAINST = {"hop5": "base", "hop5_bridge": "hop5", "expand10": "hop5", "expand10_bridge": "expand10"}  # Each runs after its reference.


def scored(item: dict, ids: list, against: list | None) -> dict:
    shown = set(ids)
    gold, bridge = bool(set(item["gold_answer"]) & shown), bool(set(item["gold_bridge"]) & shown)
    row = {"gold@10": int(gold), "bridge@10": int(bridge), "both@10": int(gold and bridge)}
    if against is not None:
        row["changed@10"] = len(shown - set(against))
    return row


def groups_of(items: list) -> dict:
    return {group: [item["q_id"] for item in items if item["group"] == group] for group in GROUPS}


def load_items(cv24_pack: Path, expected: int = N_ITEMS) -> list:
    items = json.loads((Path(cv24_pack) / PACK_ITEMS).read_text(encoding="utf-8"))["items"]
    if len(items) != expected or any(not item["q_id"].startswith("cv_24c_") for item in items):
        raise RuntimeError(f"engineering 失敗: CV24 の問題が {expected} 問でない（{len(items)} 問）")
    return items


def run_arm(namespace: dict, arm: str, items: list, reranker: PairCachedReranker, out: Path, pack: Path, pack_dest: Path | None, clock, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    against = saved_contexts(AGAINST[arm], pack, pack_dest) if arm in AGAINST else None
    namespace["reranker"] = reranker
    started = clock()
    deadline = started + limit_sec
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question, ids_of = {}, {}
    for item in items:
        if clock() > deadline:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = scored(item, ids, against[item["q_id"]] if against else None)
    namespace["free_gpu"]()
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": ARMS[arm], "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in items], "groups": groups_of(items), "per_question": per_question,
                                              "cost": dict(namespace["SECOND_STATS"])})
    write_json(pack / "contexts" / f"{arm}.json", ids_of)
    log(f"腕 {arm}:", len(items), "問 / %d s" % (clock() - started))


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv24_pack: Path, retriever: str = "ruri", reranker_factory=None, search_stub=None, llm_worker_command: list | None = None, expected: int = N_ITEMS,
               mirror_dest: Path | None = None, pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "contexts").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    items = load_items(cv24_pack, expected)
    log("保存物を読んだ:", len(items), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv25", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
    if llm_worker_command:
        namespace["LLM_WORKER_COMMAND"] = llm_worker_command
    # The LLM's queries are written once: both bridge arms read the same provisional top five, and a later run reuses them.
    if pack_dest and (Path(pack_dest) / LLM_CACHE).exists() and not (pack / LLM_CACHE).exists():
        shutil.copyfile(Path(pack_dest) / LLM_CACHE, pack / LLM_CACHE)
    namespace["LLM_CACHE_PATH"] = str(pack / LLM_CACHE)
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))

    finished_before = [arm for arm in ARMS if pack_dest and (Path(pack_dest) / "contexts" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        run_arm(namespace, arm, items, reranker, out, pack, pack_dest, clock, arm_limit_sec)
        done.append(arm)
        mirror()
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_scoring() -> None:
    row = scored({"gold_answer": [1], "gold_bridge": [2]}, [1, 3], [3, 4])
    if row != {"gold@10": 1, "bridge@10": 0, "both@10": 0, "changed@10": 1}:
        raise RuntimeError(f"合成データでの確認に失敗: {row}")


def smoke(out: Path) -> None:
    """The scoring, then CV18's check of the cells with the LLM started for real."""
    check_scoring()
    cv18_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv25]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv24_pack=data / "cv24" / CV24_COMMIT, mirror_dest=destination, pack_dest=data / "cv25" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search LLM's process must not hold the exit or the log pipe.
