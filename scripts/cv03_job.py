#!/usr/bin/env python3
"""CV03: the article cap measured through generation, with the official cells. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv03_job.py --out {OUT}
    python scripts/cv03_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-04_CV03.md. It builds on what CV02 saved: the question set, and the base answers it
must reproduce. Like CV02 it refuses every path to the real questions, and nothing here goes to Omnicampus.

{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers, so later analysis
needs no Colab run. Files with question or answer text stay in the pack, which goes to Drive data/cv03/<commit>/.
A later run of the same bundle continues from that folder, so scripts/cv03_report.py takes every run folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from make_run_notebook import build  # noqa: E402

PIPELINE_CELL = "step5.1 pipeline"
CAP_CELL_PATH = "src/cells/step5_1_pipeline_cap.py"
CV02_ARM_NAMES = tuple(cv02_job.ARMS)
# In the order they run. Only the contexts differ: the generator and the prompt stay RUN002's.
ARMS = {
    "base": {"cap": None, "rerank": False},
    "cap2": {"cap": 2, "rerank": False},
    "cap3": {"cap": 3, "rerank": False},
    "rerank_cap2": {"cap": 2, "rerank": True},
    "rerank_cap3": {"cap": 3, "rerank": True},
}
PROGRESS_EVERY = 100
ARM_KS = (5, 10)


class CachedReranker:
    """Score each question once. The arms see the same candidates and differ only in which of them they keep."""

    def __init__(self, model) -> None:
        self.model = model
        self.scores: dict = {}

    def score(self, query: str, passages: list) -> list:
        if query not in self.scores:
            self.scores[query] = self.model.score(query, passages)
            if len(self.scores) % PROGRESS_EVERY == 0:
                log("リランカー:", len(self.scores), "問")
        return self.scores[query]


def pipeline_cell(cap: int, root: Path = ROOT) -> str:
    """The cell a submission would run with this cap, through the same build as the submission notebooks."""
    notebook = build({"run_id": f"cv03_cap{cap}", "set": {PIPELINE_CELL: {"MAX_CHUNKS_PER_ARTICLE": cap}},
                      "replace_cells": {PIPELINE_CELL: CAP_CELL_PATH}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv03_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def rank_arm(namespace: dict, cell: str, items: list, reranker) -> dict:
    run_cell(namespace, {PIPELINE_CELL: cell}, PIPELINE_CELL)
    namespace["reranker"] = reranker
    ranked = {item["q_id"]: cv02_job.ranked_ids(namespace, item["question"]) for item in items}
    namespace["reranker"] = None
    return ranked


def question_features(item: dict, ranking: list, chunks: eda01_job.Chunks, scan: dict, article_sizes: Counter) -> dict:
    """Numbers and labels about one question and its ranking. No text."""
    best_rank: dict = {}
    for rank, chunk_id in enumerate(ranking, 1):
        best_rank.setdefault(chunks.title(chunk_id), rank)
    return {"type": item["type"], "tier": item["tier"], "split": item["split"], "strict": item["strict"],
            "question_len": len(item["question"]), "gold_len": len(item["gold_norm"][0]),
            "gold_df": max(scan["df"].get(gold, 0) for gold in item["gold_norm"]), "gold_kind": cvset.gold_kind(item),
            "n_support": len(item["support_norm"]), "support_chunks": [article_sizes[title] for title in item["support_norm"]],
            "support_best_rank": [best_rank.get(title) for title in item["support_norm"]],
            "gold_first_rank": eda01_job.position_of(ranking, chunks, item["gold_norm"])}


def answer_features(item: dict, row: dict, ids: list, chunks: eda01_job.Chunks) -> dict:
    record = eda01_job.question_record(item, row, ids, chunks)
    return {**record["scores"], **eda01_job.occupancy_row(item, ids, chunks), "answer_type": record["kind"], "loss": record["loss"],
            "gold_position": record["gold_position"], "chosen_position": record["chosen_position"],
            "source_position": record["source_position"]}


def groups_of(generation: list) -> dict:
    return {group: [item["q_id"] for item in generation if item["type"] == group] for group in cvset.GEN_GROUPS}


def export_cv02_arms(items: list, cv02_pack: Path, out: Path, chunks: eda01_job.Chunks) -> None:
    """The numbers for CV02's saved arms, on its own questions, so its cuts need no Colab run either."""
    cv02_items = cvset.select_generation_items(items)
    contexts = json.loads((cv02_pack / "contexts.json").read_text(encoding="utf-8"))
    by_id = {item["q_id"]: item for item in cv02_items}
    for arm in CV02_ARM_NAMES:
        saved = json.loads((cv02_pack / "answers" / f"{arm}.json").read_text(encoding="utf-8"))["answers"]
        ids_of = contexts[cv02_job.ARMS[arm]["contexts"]]
        rows = {row["q_id"]: answer_features(by_id[row["q_id"]], row, ids_of[row["q_id"]], chunks) for row in saved}
        write_json(out / "features" / f"cv02_{arm}.json", rows)


def prepare(namespace: dict, cells: dict, items: list, generation: list, retriever: str, reranker_name: str, reranker_factory,
            cv02_pack: Path, out: Path, pack: Path, mirror) -> dict:
    """Everything before the generator: rankings, each arm's contexts, the retrieval metrics and the question numbers."""
    started = time.time()
    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), items,
                             progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - started)))
    article_sizes = Counter(scan["title_of"].values())
    write_json(out / "stage0_counts.json", {
        "n_items": len(items), "n_generation": len(generation), "generation": {k: len(v) for k, v in groups_of(generation).items()},
        "generation_by_split": dict(Counter(f"{item['type']}/{item['split']}" for item in generation)),
        "n_chunks": len(scan["title_of"]), "n_titles": len(scan["titles"])})
    mirror()

    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)

    STAGE["name"] = "順位の取得"
    ranks = cv01_job.rank_all(namespace, [retriever], items)
    write_json(pack / "ranks.json", ranks)
    rank_check = cv02_job.check_ranks(ranks[retriever], cv02_pack / "ranks.json", retriever)
    write_json(out / "rank_check.json", rank_check)
    log("CV02 との順位の照合:", rank_check)
    ranking = {item["q_id"]: namespace["fuse"]({retriever: ranks[retriever][item["q_id"]]}) for item in items}

    chunks = eda01_job.Chunks(namespace["get_chunks"])
    STAGE["name"] = "各腕の資料"
    official = cells[PIPELINE_CELL]
    plain = rank_arm(namespace, official, items, None)
    cached = CachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"][reranker_name]))
    reranked = rank_arm(namespace, official, items, cached)
    ranked_of = {"base": plain, f"{retriever}__{reranker_name}": reranked}
    for arm, spec in ARMS.items():
        if spec["cap"]:
            ranked_of[arm] = rank_arm(namespace, pipeline_cell(spec["cap"]), items, cached if spec["rerank"] else None)
            log("腕", arm, "の資料を作った")
    cached.model = None
    namespace["free_gpu"]()

    STAGE["name"] = "検索の指標と問題ごとの数値"
    per_question = {retriever: {item["q_id"]: cvset.score_ranking(ranking[item["q_id"]], item, scan) for item in items}}
    for name, ranked in ranked_of.items():
        if name != "base":
            per_question[name] = {item["q_id"]: cvset.score_ranking(ranked[item["q_id"]], item, scan, ks=ARM_KS) for item in items}
    strict = [{**item, "tier": "strict"} for item in items if item["strict"]]
    write_json(out / "stage1_retrieval.json", {
        "retriever": retriever, "reranker": f"{retriever}__{reranker_name}",
        "configs": {name: cvset.summarize(items, scores) for name, scores in per_question.items()},
        "strict": {name: cvset.summarize(strict, scores) for name, scores in per_question.items()},
        "seconds": round(time.time() - started)})
    write_json(out / "stage1_per_question.json", per_question)
    write_json(out / "features" / "question_features.json", {
        item["q_id"]: question_features(item, ranking[item["q_id"]], chunks, scan, article_sizes) for item in items})
    export_cv02_arms(items, cv02_pack, out, chunks)

    q_ids = [item["q_id"] for item in generation]
    contexts = {arm: {q: ranked_of[arm][q] for q in q_ids} for arm in ARMS}
    # Written last: its presence tells a later run that everything before the generator is done.
    write_json(pack / "contexts.json", {"questions_sha": cv02_job.questions_sha(generation), **contexts})
    mirror()
    log("生成の前の準備が終わった / %.0f s" % (time.time() - started))
    return contexts


def load_contexts(pack_dest: Path | None, generation: list) -> dict | None:
    if pack_dest is None or not (pack_dest / "contexts.json").exists():
        return None
    contexts = json.loads((pack_dest / "contexts.json").read_text(encoding="utf-8"))
    if contexts.pop("questions_sha") != cv02_job.questions_sha(generation):
        raise RuntimeError("保存した問題の集合が今回の選び方と合わない")
    return contexts


def run_arm(namespace: dict, cells: dict, arm: str, config: dict, generation: list, contexts: dict, cv02_answers: list,
            work: Path, out: Path, pack: Path, clock, limit: dict, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    ids_of = contexts[arm]
    namespace["generation_inputs"] = [
        {"q_id": item["q_id"], "question": item["question"],
         "contexts": [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids_of[item["q_id"]]]}
        for item in generation]
    run_cell(namespace, cells, "step6.2 validate")
    namespace["RUN_DIR"] = str(work / "arms" / arm)
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    started = clock()
    limit["deadline"] = started + limit_sec
    run_cell(namespace, cells, "step8.1 generation")
    STAGE["name"] = f"腕 {arm}"
    rows = namespace["submission"]
    q_ids = [item["q_id"] for item in generation]
    if [row["q_id"] for row in rows] != q_ids:
        raise RuntimeError(f"腕 {arm}: 回答の並びが問題と違う")
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(generation), "answers": rows})
    per_question = {item["q_id"]: answer_features(item, row, ids_of[item["q_id"]], chunks) for item, row in zip(generation, rows)}
    seconds = round(clock() - started)
    write_json(out / "arms" / f"{arm}.json", {
        "arm": arm, "retrieval": ARMS[arm], "generation": config, "seconds": seconds, "q_ids": q_ids,
        "cv02_q_ids": [row["q_id"] for row in cv02_answers], "groups": groups_of(generation), "per_question": per_question})
    if arm == "base":
        write_json(out / "reproduction.json", reproduction(rows, cv02_answers))
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def reproduction(rows: list, cv02_answers: list) -> dict:
    """The same questions in the same order as CV02, at temperature 0. What differs is the generator's own noise."""
    if [row["q_id"] for row in rows[:len(cv02_answers)]] != [row["q_id"] for row in cv02_answers]:
        raise RuntimeError("CV02 の問題が同じ順で先頭に並んでいない")
    pairs = list(zip(rows, cv02_answers))
    same_answer = sum(a["answer"] == b["answer"] for a, b in pairs)
    return {"n": len(pairs), "same_answer": same_answer, "same_chunk": sum(a["chunk"] == b["chunk"] for a, b in pairs),
            "share_same_answer": round(same_answer / len(pairs), 4) if pairs else None}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, retriever: str = "ruri", reranker_name: str = "ruri",
               reranker_factory=None, mirror_dest: Path | None = None, pack_dest: Path | None = None,
               budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Read what CV02 left before downloading anything, so a wrong path fails in seconds.
    STAGE["name"] = "CV02 の保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    items, _ = prepared
    cv02_answers = json.loads((cv02_pack / "answers" / "base.json").read_text(encoding="utf-8"))["answers"]
    generation = cvset.select_cv03_items(items)
    log("CV02 の保存物を読んだ:", len(items), "問 / 生成", len(generation), "問")

    fresh_runtime = not os.path.isdir(os.path.join(local_data, "data"))
    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv03", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    base_cell = cv02_job.arm_cell("base")
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    contexts = load_contexts(pack_dest, generation)
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "fresh_runtime": fresh_runtime,
                                             "gb": round(cv01_job.folder_gb(local_data), 1), "resumed": contexts is not None})
    mirror()

    if contexts is None:
        contexts = prepare(namespace, cells, items, generation, retriever, reranker_name, reranker_factory, cv02_pack, out, pack, mirror)
    else:
        log("保存した資料を使う:", len(generation), "問")
        cv02_job.resume_cells(namespace, cells, items)

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "answers" / f"{arm}.json").exists()]
    todo = [arm for arm in ARMS if arm not in finished_before]
    done, remaining = [], []
    if todo:
        namespace["reranker"] = None
        limit = {"deadline": float("inf")}
        arm_cells = {"base": base_cell}
        fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
        config = cv02_job.use_arm(namespace, "base", arm_cells, fixed)
        for arm in todo:
            if clock() - started > budget_sec:
                remaining.append(arm)
                continue
            run_arm(namespace, cells, arm, config, generation, contexts, cv02_answers, work, out, pack, clock, limit, arm_limit_sec)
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
    """CV02's checks with a real vLLM start, plus the cells only this job uses. On made-up rows."""
    for spec in ARMS.values():
        if spec["cap"]:
            pipeline_cell(spec["cap"])
    item = {"gold_norm": ["はい"], "support_norm": []}
    if cvset.gold_kind(item) != "yes_no":
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv03]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, mirror_dest=destination,
        pack_dest=data / "cv03" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
