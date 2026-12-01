#!/usr/bin/env python3
"""CV09: BM25 union and searching inside the top articles, without new vectors or an LLM. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv09_job.py --out {OUT}
    python scripts/cv09_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-05_CV09.md. It uses CV03's questions and judges each arm by the chunks that hold the evidence
facts. The answers are not generated. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and
q_id-keyed numbers. The chunk ids stay in the pack, Drive data/cv09/<commit>/. A later run of the same bundle continues
from that folder, so scripts/cv09_report.py takes every run folder.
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
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search, scores_of  # noqa: E402
from cv06_job import CAP, CELL_PATH, HOP_TITLES, PIPELINE_CELL, check_against_cv05  # noqa: E402
from eda05_job import CV06_COMMIT  # noqa: E402
from make_run_notebook import build  # noqa: E402

# expand5's pairs are a part of expand10's, so the smaller goes first.
ARMS = {
    "base": {"stage": "none"},
    "hop5": {"stage": "titles"},
    "union50": {"stage": "titles", "union": 50},
    "union100": {"stage": "titles", "union": 100},
    "expand5": {"stage": "titles", "expand": 5},
    "expand10": {"stage": "titles", "expand": 10},
}
CV06_ARMS = ("base", "hop5")
RETRIEVERS = {"single": ["ruri"], "union": ["bm25", "ruri"]}


def arm_cell(arm: str, root: Path = ROOT) -> str:
    spec = ARMS[arm]
    values = {"MAX_CHUNKS_PER_ARTICLE": CAP, "SECOND_STAGE": spec["stage"], "HOP_TITLES": HOP_TITLES, "UNION_BM25_TOP_K": spec.get("union", 0), "ARTICLE_EXPAND_TOP": spec.get("expand", 0)}
    notebook = build({"run_id": f"cv09_{arm}", "set": {PIPELINE_CELL: values}, "replace_cells": {PIPELINE_CELL: CELL_PATH}}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv09_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def question_flags(generation: list) -> dict:
    """Two numbers per question for the card's cuts: the mechanical kind of the answer, and whether the question holds an Arabic digit."""
    return {item["q_id"]: {"gold_kind": cvset.gold_kind(item), "digit_in_question": int(any(character.isdigit() for character in item["question"]))} for item in generation}


def run_arm(namespace: dict, arm: str, generation: list, sets_of: dict, scan: dict, pool: dict, reranker: PairCachedReranker, retrievers: dict, timing: dict, out: Path, pack: Path, clock, limit_sec: float) -> dict:
    STAGE["name"] = f"腕 {arm}"
    spec = ARMS[arm]
    before = (reranker.requested, reranker.scored, reranker.seconds, timing["seconds"], timing["queries"])
    namespace["reranker"] = reranker
    namespace["RETRIEVERS"] = list(retrievers["union"] if spec.get("union") else retrievers["single"])
    started = clock()
    deadline = started + limit_sec
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question, ids_of = {}, {}
    for item in generation:
        if clock() > deadline:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        pool["ids"] = {}
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = scores_of(item, ids, list(pool["ids"]), sets_of.get(item["q_id"]), scan)
    namespace["free_gpu"]()
    record = {"arm": arm, "spec": spec, "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in generation],
              "groups": cv03_job.groups_of(generation), "per_question": per_question,
              "cost": {"requested_pairs": reranker.requested - before[0], "scored_pairs": reranker.scored - before[1], "score_seconds": round(reranker.seconds - before[2], 1),
                       "search_seconds": round(timing["seconds"] - before[3], 1), "searched_queries": timing["queries"] - before[4], **namespace["SECOND_STATS"]}}
    write_json(out / "arms" / f"{arm}.json", record)
    write_json(pack / "contexts" / f"{arm}.json", ids_of)
    log(f"腕 {arm}:", len(generation), "問 / %d s" % record["seconds"], record["cost"])
    return ids_of


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv06_pack: Path, fetch_bytes=cv01_job.fetch, retrievers: dict | None = None, reranker_factory=None, search_stub=None,
               mirror_dest: Path | None = None, pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    retrievers = retrievers or RETRIEVERS
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    if not all((cv06_pack / "contexts" / f"{arm}.json").exists() for arm in CV06_ARMS):
        raise RuntimeError("CV06 の保存物がない")
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    multi = [item for item in generation if item["tier"] == "multi"]
    missing = [item["q_id"] for item in multi if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    write_json(out / "question_flags.json", question_flags(generation))
    log("保存物を読んだ: 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv09", list(retrievers["union"]), work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "gb": round(cv01_job.folder_gb(local_data), 1)})
    mirror()

    STAGE["name"] = "全チャンクの走査"
    scan_started = time.time()
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), generation,
                             progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - scan_started)))
    needed = {step["title"] for item in multi for step in facts[item["q_id"]]}
    _, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed)
    sets_of = {item["q_id"]: eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in multi}
    write_json(out / "stage0_counts.json", {
        "n_generation": len(generation), "n_multi": len(multi),
        "n_measurable": {"multi": sum(eda02_job.is_measurable(sets_of[i["q_id"]]) for i in multi),
                         **{kind: sum(eda02_job.is_measurable(sets_of[i["q_id"]]) for i in multi if i["type"] == kind) for kind in ("comparison", "compositional")}}})

    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    timing = {"seconds": 0.0, "queries": 0}
    if search_stub is not None:
        namespace["search_dense_index"] = search_stub
    else:
        namespace["search_dense_index"], timing = cached_search(namespace["search_dense_index"])
    # To see the candidates each arm hands the reranker: every chunk read for a question, whichever ranking asked for it.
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
        ids_of = run_arm(namespace, arm, generation, sets_of, scan, pool, reranker, retrievers, timing, out, pack, clock, arm_limit_sec)
        if arm in CV06_ARMS:
            check = check_against_cv05(arm, ids_of, cv06_pack)
            write_json(out / f"cv06_check_{arm}.json", check)
            log("CV06 との照合:", arm, check)
        done.append(arm)
        mirror()

    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_generation": len(generation), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def smoke(out: Path) -> None:
    """Dependencies and the cells on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    from huggingface_hub import constants
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    if cv02_job.gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が処理を止めてしまう")
    for arm in ARMS:
        arm_cell(arm)
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv09]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv06_pack=data / "cv06" / CV06_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv09" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
