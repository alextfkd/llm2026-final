#!/usr/bin/env python3
"""CV05: retrieval architectures compared without generation, with the official cells. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv05_job.py --out {OUT}
    python scripts/cv05_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-05_CV05.md. It uses CV03's questions and judges each arm by the chunks that hold the
evidence facts. No LLM runs. Like CV02 it refuses every path to the real questions, and nothing here goes to Omnicampus.

{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers. The chunk ids of each
arm stay in the pack, Drive data/cv05/<commit>/. A later run of the same bundle continues from that folder, so
scripts/cv05_report.py takes every run folder.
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
from make_run_notebook import build  # noqa: E402

PIPELINE_CELL = cv03_job.PIPELINE_CELL
HOP_CELL_PATH = "src/cells/step5_1_pipeline_hop.py"
KS = (5, 10)
# In the order they run. Each changes one thing from base, RUN006's search. hop10 goes before hop5, whose queries it holds.
ARMS = {
    "base": {"cap": 2},
    "cap1": {"cap": 1},
    "cap3": {"cap": 3},
    "cap4": {"cap": 4},
    "cap5": {"cap": 5},
    "nocap": {"cap": 10},  # A cap as large as the contexts is no cap: RUN007's search.
    "cand100": {"cap": 2, "candidates": 100},
    "bge": {"cap": 2, "reranker": "bge"},
    "qwen": {"cap": 2, "reranker": "qwen"},
    "bm25": {"cap": 2, "fusion": True},
    "hop10": {"cap": 2, "hop": 10},
    "hop5": {"cap": 2, "hop": 5},
}
CV03_ARMS = {"base": "rerank_cap2", "cap3": "rerank_cap3"}


class PairCachedReranker:
    """Score each (question, passage) once. The arms share most candidates, and only the first to see a pair pays for it."""

    def __init__(self, model) -> None:
        self.model = model
        self.scores: dict = {}
        self.requested = 0
        self.scored = 0
        self.seconds = 0.0

    def score(self, query: str, passages: list) -> list:
        self.requested += len(passages)
        missing = [passage for passage in dict.fromkeys(passages) if (query, passage) not in self.scores]
        if missing:
            started = time.time()
            for passage, value in zip(missing, self.model.score(query, missing)):
                self.scores[(query, passage)] = value
            self.seconds += time.time() - started
            self.scored += len(missing)
        return [self.scores[(query, passage)] for passage in passages]


def hop_cell(cap: int, titles: int, root: Path = ROOT) -> str:
    notebook = build({"run_id": f"cv05_hop{titles}", "set": {PIPELINE_CELL: {"MAX_CHUNKS_PER_ARTICLE": cap, "HOP_TITLES": titles}},
                      "replace_cells": {PIPELINE_CELL: HOP_CELL_PATH}}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv05_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def arm_cell(arm: str) -> str:
    spec = ARMS[arm]
    return hop_cell(spec["cap"], spec["hop"]) if "hop" in spec else cv03_job.pipeline_cell(spec["cap"])


def scores_of(item: dict, ids: list, pool: list, sets: list | None, scan: dict) -> dict:
    row = {**cvset.score_ranking(ids, item, scan, ks=KS), "n_pool": len(pool), "n_chunks": len(ids),
           "n_articles": len({scan["title_of"].get(chunk_id) for chunk_id in ids})}
    if sets is not None:
        row["measurable"] = int(eda02_job.is_measurable(sets))
        if row["measurable"]:
            row.update(eda02_job.fact_scores(ids, sets, KS))
            pool_set = set(pool)
            row["all_facts@pool"] = int(all(pool_set & chunk_set for chunk_set in sets))
            row["fact_best_rank"] = eda02_job.best_ranks(ids, sets)
    return row


def cached_search(search):
    """hop5's queries are among hop10's, and the document vectors are slow to walk."""
    cache: dict = {}
    timing = {"seconds": 0.0, "queries": 0}

    def wrapped(name: str, queries: list) -> dict:
        missing = [query for query in queries if query not in cache]
        if missing:
            started = time.time()
            cache.update(search(name, missing))
            timing["seconds"] += time.time() - started
            timing["queries"] += len(missing)
        return {query: cache[query] for query in queries}

    return wrapped, timing


def run_arm(namespace: dict, arm: str, generation: list, sets_of: dict, scan: dict, last_pool: dict, rerankers: dict, reranker_factory,
            retrievers: dict, timing: dict, out: Path, pack: Path, clock, limit_sec: float) -> dict:
    STAGE["name"] = f"腕 {arm}"
    spec = ARMS[arm]
    name = spec.get("reranker", "ruri")
    if name not in rerankers:
        rerankers[name] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"][name]))
    reranker = rerankers[name]
    before = (reranker.requested, reranker.scored, reranker.seconds, timing["seconds"], timing["queries"])
    namespace["RETRIEVERS"] = list(retrievers["fusion"] if spec.get("fusion") else retrievers["single"])
    namespace["RERANK_CANDIDATES"] = spec.get("candidates", 50)
    namespace["reranker"] = reranker
    started = clock()
    deadline = started + limit_sec
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question, ids_of = {}, {}
    for item in generation:
        if clock() > deadline:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = scores_of(item, ids, last_pool["ids"], sets_of.get(item["q_id"]), scan)
    namespace["reranker"] = None
    namespace["RERANK_CANDIDATES"] = 50
    if name != "ruri":
        reranker.model = None
        del rerankers[name]
    namespace["free_gpu"]()
    record = {"arm": arm, "spec": spec, "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in generation],
              "groups": cv03_job.groups_of(generation), "per_question": per_question,
              "cost": {"requested_pairs": reranker.requested - before[0], "scored_pairs": reranker.scored - before[1],
                       "score_seconds": round(reranker.seconds - before[2], 1), "hop_search_seconds": round(timing["seconds"] - before[3], 1),
                       "hop_queries": timing["queries"] - before[4], "reranker": name}}
    write_json(out / "arms" / f"{arm}.json", record)
    write_json(pack / "contexts" / f"{arm}.json", ids_of)
    log(f"腕 {arm}:", len(generation), "問 / %d s" % record["seconds"], record["cost"])
    return ids_of


def check_against_cv03(arm: str, ids_of: dict, cv03_contexts: dict) -> dict:
    """base and cap3 are RUN006's search and CV03's rerank_cap3, so they must give the contexts CV03 saved."""
    other = cv03_contexts[CV03_ARMS[arm]]
    common = [q for q in ids_of if q in other]
    differing = sum(ids_of[q] != other[q] for q in common)
    return {"cv03_arm": CV03_ARMS[arm], "n": len(common), "n_differ": differing, "share": round(differing / len(common), 4) if common else None}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv03_pack: Path, fetch_bytes=cv01_job.fetch, retrievers: dict | None = None,
               reranker_factory=None, search_stub=None, mirror_dest: Path | None = None, pack_dest: Path | None = None,
               budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    retrievers = retrievers or {"single": ["ruri"], "fusion": ["bm25", "ruri"]}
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
    cv03_contexts = cv03_job.load_contexts(cv03_pack, generation)
    if cv03_contexts is None:
        raise RuntimeError("CV03 の保存物がない")
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    multi = [item for item in generation if item["tier"] == "multi"]
    missing = [item["q_id"] for item in multi if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    log("保存物を読んだ: 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    fresh_runtime = not os.path.isdir(os.path.join(local_data, "data"))
    union = list(dict.fromkeys([*retrievers["single"], *retrievers["fusion"]]))
    cells, namespace = cv01_job.official_namespace("cv05", union, work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "fresh_runtime": fresh_runtime,
                                             "gb": round(cv01_job.folder_gb(local_data), 1)})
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
    # To see the candidates each arm hands the reranker. The last call for a question is the pool the official code ranks.
    last_pool = {"ids": []}
    get_chunks = namespace["get_chunks"]

    def watching(chunk_ids):
        last_pool["ids"] = list(chunk_ids)
        return get_chunks(chunk_ids)

    namespace["get_chunks"] = watching

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "contexts" / f"{arm}.json").exists()]
    done, remaining = [], []
    rerankers: dict = {}
    checks = {}
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        ids_of = run_arm(namespace, arm, generation, sets_of, scan, last_pool, rerankers, reranker_factory, retrievers, timing, out, pack, clock, arm_limit_sec)
        if arm in CV03_ARMS:
            checks[arm] = check_against_cv03(arm, ids_of, cv03_contexts)
            write_json(out / f"cv03_check_{arm}.json", checks[arm])
            log("CV03 との照合:", arm, checks[arm])
        done.append(arm)
        mirror()

    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining,
               "n_generation": len(generation), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def smoke(out: Path) -> None:
    """Dependencies and the mechanical steps on made-up rows. No network, no real data, and no LLM to start."""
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
    model = PairCachedReranker(type("Stub", (), {"score": lambda self, query, passages: [0.0] * len(passages)})())
    if model.score("問", ["a", "a", "b"]) != [0.0, 0.0, 0.0] or model.scored != 2:
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv05]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv03_pack=data / "cv03" / eda02_job.CV03_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv05" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
