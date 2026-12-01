#!/usr/bin/env python3
"""CV26: where the answer chunk of CV24's composed questions is lost, on RUN010's and RUN015's searches. A diagnosis. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv26_job.py --out {OUT}
    python scripts/cv26_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-08_CV26.md. {OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id only: no
question, title or chunk text.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv18_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import CAP, PIPELINE_CELL  # noqa: E402
from cv18_job import arm_cell  # noqa: E402
from cv24_job import COMPOSED  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402

ARMS = ("hop5", "expand10")
N_COMPOSED = 168
CATEGORIES = ("in_ten", "capped", "ranked_out", "title_followed_not_found", "title_not_followed")


def diagnose(question: str, gold: set, plan: dict, ranked: list, ten: list, title_b: str, cap: int = CAP) -> dict:
    """Which of the card's categories one answer chunk falls in, with its place among the candidates."""
    ids = [c["chunk_id"] for c in ranked]
    places = [ids.index(chunk_id) for chunk_id in gold if chunk_id in ids]
    place = min(places) if places else None
    followed = title_b in [sub[:-(len(question) + 1)] for sub in plan]
    if gold & {c["chunk_id"] for c in ten}:
        category = "in_ten"
    elif place is not None:
        category = "capped" if sum(c["title"] == title_b for c in ranked[:place]) >= cap else "ranked_out"
    else:
        category = "title_followed_not_found" if followed else "title_not_followed"
    return {"category": category, "place": None if place is None else place + 1, "pool": len(ids), "followed": int(followed), "n_queries": len(plan)}


def composed_items(items: list, expected: int = N_COMPOSED) -> list:
    found = [item for item in items if item["group"] == COMPOSED]
    if len(found) != expected:
        raise RuntimeError(f"engineering 失敗: たどる問題が {expected} 問でない（{len(found)} 問）")
    return found


def run_arm(namespace: dict, arm: str, items: list, reranker: PairCachedReranker, out: Path, clock) -> None:
    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = reranker
    started = clock()
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question = {}
    for item in items:
        question, gold = item["question"], set(item["gold_answer"])
        title_b = namespace["get_chunks"](item["gold_answer"][:1])[0]["title"]
        ranked, _ = namespace["final_ranking"](question)
        per_question[item["q_id"]] = diagnose(question, gold, namespace["SECOND_PLANS"].get(question, {}), ranked, namespace["limit_per_article"](ranked), title_b)
    namespace["free_gpu"]()
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in items], "per_question": per_question})
    log(f"腕 {arm}:", len(items), "問 / %d s" % (clock() - started))


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv24_pack: Path, retriever: str = "ruri", reranker_factory=None, search_stub=None, expected_items: int | None = None, expected_composed: int = N_COMPOSED,
               mirror_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, None)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    items = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv26", [retriever], work, local_data)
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
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
    for arm in ARMS:
        run_arm(namespace, arm, items, reranker, out, clock)
        mirror()
    summary = {"complete": True, "done": list(ARMS), "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    return summary


def check_rules() -> None:
    one = {"chunk_id": 1, "title": "乙"}
    found = diagnose("問", {1}, {"乙 問": [1]}, [{"chunk_id": 2, "title": "甲"}, one], [{"chunk_id": 2, "title": "甲"}], "乙")
    if (found["category"], found["place"], found["followed"]) != ("ranked_out", 2, 1):
        raise RuntimeError(f"合成データでの確認に失敗: {found}")


def smoke(out: Path) -> None:
    check_rules()
    cv18_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv26]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    run(args.out, args.out.parent / "work", cv24_pack=destination.parents[1] / "data" / "cv24" / CV24_COMMIT, mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
