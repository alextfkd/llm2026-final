#!/usr/bin/env python3
"""CV27: the per-article cap on RUN015's search, measured with no generation. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv27_job.py --out {OUT}
    python scripts/cv27_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-08_CV27.md. Every arm answers the current CV's 500 questions and CV24's composed questions.
{OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id only; the rankings stay in Drive data/cv27/<commit>/.
A later run of the same bundle continues from the arms that folder holds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv03_job  # noqa: E402
import cv18_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search, scores_of  # noqa: E402
from cv06_job import PIPELINE_CELL, check_against_cv05  # noqa: E402
from cv12_job import CV09_COMMIT  # noqa: E402
from cv25_job import CV24_COMMIT, load_items, scored  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402

EXPAND = 10
REFERENCE = "expand10"
ARMS = {REFERENCE: {"stage": "titles", "expand": EXPAND},  # Runs first: the others compare with it.
        "expand10_cap1": {"stage": "titles", "expand": EXPAND, "cap": 1},
        "expand10_cap3": {"stage": "titles", "expand": EXPAND, "cap": 3},
        "expand10_cap4": {"stage": "titles", "expand": EXPAND, "cap": 4}}
ARM_LIMIT_SEC = 150 * 60  # The card's engineering failure.
CV24_GROUP = "cv24_composed"


def arm_cell(arm: str) -> str:
    return cv18_job.arm_cell(arm, spec=ARMS[arm])


def score_item(item: dict, ids: list, pool: list, sets_of: dict, scan: dict, against: list | None) -> dict:
    """A CV24 question by its chunk ids, a current CV question by its facts and answers."""
    row = scored(item, ids, None) if item["q_id"].startswith("cv_24c_") else scores_of(item, ids, pool, sets_of.get(item["q_id"]), scan)
    if against is not None:
        row["changed@10"] = len(set(ids) - set(against))
    return row


def run_arm(namespace: dict, arm: str, items: list, generation: list, sets_of: dict, scan: dict, pool: dict, reranker: PairCachedReranker, out: Path, pack: Path, pack_dest: Path | None, clock, limit_sec: float) -> dict:
    STAGE["name"] = f"腕 {arm}"
    against = cv18_job.saved_contexts(REFERENCE, pack, pack_dest) if arm != REFERENCE else None
    namespace["reranker"] = reranker
    started = clock()
    deadline = started + limit_sec
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question, ids_of = {}, {}
    for item in items:
        if clock() > deadline:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        pool["ids"] = {}
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = score_item(item, ids, list(pool["ids"]), sets_of, scan, against[item["q_id"]] if against else None)
    namespace["free_gpu"]()
    groups = {**cv03_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in items if item["q_id"].startswith("cv_24c_")]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": ARMS[arm], "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question, "cost": dict(namespace["SECOND_STATS"])})
    write_json(pack / "contexts" / f"{arm}.json", ids_of)
    log(f"腕 {arm}:", len(items), "問 / %d s" % (clock() - started))
    return ids_of


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv09_pack: Path, cv24_pack: Path, fetch_bytes=cv01_job.fetch, retriever: str = "ruri", reranker_factory=None, search_stub=None, expected_items: int | None = None,
               expected_composed: int = N_COMPOSED, mirror_dest: Path | None = None, pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "contexts").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    if not (cv09_pack / "contexts" / f"{REFERENCE}.json").exists():
        raise RuntimeError("CV09 の保存物がない")
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    multi = [item for item in generation if item["tier"] == "multi"]
    missing = [item["q_id"] for item in multi if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    items = [*generation, *composed]
    log("保存物を読んだ:", len(generation), "問 ＋", len(composed), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv27", [retriever], work, local_data)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()

    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), generation)
    needed = {step["title"] for item in multi for step in facts[item["q_id"]]}
    _, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed)
    sets_of = {item["q_id"]: eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in multi}
    write_json(out / "stage0_counts.json", {"n_generation": len(generation), "n_multi": len(multi), "n_measurable_multi": sum(eda02_job.is_measurable(sets_of[i["q_id"]]) for i in multi), "n_composed": len(composed)})

    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
    pool = {"ids": {}}
    get_chunks = namespace["get_chunks"]

    def watching(chunk_ids):
        pool["ids"].update(dict.fromkeys(chunk_ids))
        return get_chunks(chunk_ids)

    namespace["get_chunks"] = watching
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))

    finished_before = [arm for arm in ARMS if pack_dest and (Path(pack_dest) / "contexts" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        ids_of = run_arm(namespace, arm, items, generation, sets_of, scan, pool, reranker, out, pack, pack_dest, clock, arm_limit_sec)
        if arm == REFERENCE:
            check = check_against_cv05(REFERENCE, {item["q_id"]: ids_of[item["q_id"]] for item in generation}, cv09_pack)
            write_json(out / "cv09_check_expand10.json", check)
            log("CV09 との照合:", check)
        done.append(arm)
        mirror()
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    for arm, spec in ARMS.items():
        if f"MAX_CHUNKS_PER_ARTICLE = {spec.get('cap', 2)}" not in arm_cell(arm):
            raise RuntimeError(f"合成データでの確認に失敗: {arm} の上限がセルに入っていない")


def smoke(out: Path) -> None:
    check_rules()
    cv18_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv27]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv09_pack=data / "cv09" / CV09_COMMIT, cv24_pack=data / "cv24" / CV24_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv27" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
