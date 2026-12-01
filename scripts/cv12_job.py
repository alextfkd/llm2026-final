#!/usr/bin/env python3
"""CV12: the article search and fifteen contexts measured through generation. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv12_job.py --out {OUT}
    python scripts/cv12_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-05_CV12.md. It reuses CV03's answers for base and CV09's contexts, and searches again only
for the arm with fifteen contexts. Like CV02 it refuses every path to the real questions, and nothing here goes to
Omnicampus. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers. Files with
answer text stay in the pack, which goes to Drive data/cv12/<commit>/. A later run of the same bundle continues from that
folder, so scripts/cv12_report.py takes every run folder.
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
import cv04_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker  # noqa: E402
from cv06_job import CAP, CELL_PATH, HOP_TITLES, PIPELINE_CELL  # noqa: E402
from eda02_job import CV03_COMMIT  # noqa: E402
from make_run_notebook import build  # noqa: E402

CV09_COMMIT = "c8cc6ddb583d"
BASE_ANSWERS = "rerank_cap2"
RUN = {"temperature": 0.0, "presence_penalty": 0.0, "config": "configs/runs/run002.json", "prompt": None}
ARMS = {
    "hop5": {**RUN, "contexts": "hop5"},
    "expand10": {**RUN, "contexts": "expand10"},
    "expand10_top15": {**RUN, "contexts": "expand10_top15", "top_k": 15},
}
TOP15 = 15
EXPAND_TOP = 10
TEMPLATE_MARGIN = 64


def top15_cell(root: Path = ROOT) -> str:
    values = {"MAX_CHUNKS_PER_ARTICLE": CAP, "SECOND_STAGE": "titles", "HOP_TITLES": HOP_TITLES, "ARTICLE_EXPAND_TOP": EXPAND_TOP}
    notebook = build({"run_id": "cv12_top15", "set": {PIPELINE_CELL: values}, "replace_cells": {PIPELINE_CELL: CELL_PATH}}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv12_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def groups_of(generation: list) -> dict:
    groups = cv04_job.groups_of(generation)
    groups["digit"] = [item["q_id"] for item in generation if cvset.gold_kind(item) == "digit"]
    return groups


def write_arm(out: Path, arm: str, spec: dict, config: dict, seconds: int, generation: list, per_question: dict) -> None:
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "generation": config, "seconds": seconds, "q_ids": [item["q_id"] for item in generation], "groups": groups_of(generation), "per_question": per_question})


def differing_share(first: dict, second: dict, q_ids: list) -> float:
    return round(sum(first[q] != second[q] for q in q_ids) / len(q_ids), 4)


def fit_contexts(ids_of: dict, generation: list, render, count_tokens, limit: int) -> tuple:
    """Drop the lowest ranked contexts of a prompt that would not fit. Returns the contexts and only numbers about them."""
    fitted, longest, trimmed = {}, 0, 0
    for item in generation:
        ids = list(ids_of[item["q_id"]])
        tokens = count_tokens(render(item["question"], ids))
        longest = max(longest, tokens)
        cut = False
        while tokens > limit and ids:
            ids.pop()
            tokens = count_tokens(render(item["question"], ids))
            cut = True
        trimmed += cut
        fitted[item["q_id"]] = ids
    return fitted, {"longest_prompt_tokens": longest, "n_trimmed": trimmed, "share_trimmed": round(trimmed / len(generation), 4)}


def official_token_counter(namespace: dict):
    from transformers import AutoTokenizer
    spec = namespace["GENERATOR"]
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def search_top15(namespace: dict, cells: dict, generation: list, reranker_factory, search_stub) -> dict:
    """The one arm with no saved contexts. CONTEXT_TOP_K also sets how many contexts the second stage reads titles from."""
    STAGE["name"] = "15 件の資料の検索"
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    if search_stub is not None:
        namespace["search_dense_index"] = search_stub
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
    namespace["reranker"] = reranker
    namespace["CONTEXT_TOP_K"] = TOP15
    started = time.time()
    run_cell(namespace, {PIPELINE_CELL: top15_cell()}, PIPELINE_CELL)
    STAGE["name"] = "15 件の資料の検索"
    ids_of = {item["q_id"]: cv02_job.ranked_ids(namespace, item["question"]) for item in generation}
    log("15 件の資料を作った / %.0f s" % (time.time() - started), {"requested_pairs": reranker.requested, "scored_pairs": reranker.scored})
    # The generator needs the GPU. Nothing below searches.
    namespace["reranker"] = None
    reranker.model = None
    namespace["free_gpu"]()
    return ids_of


def prepare(namespace: dict, cells: dict, generation: list, base_rows: list, cv03_contexts: dict, cv09_pack: Path, arm_cells: dict, reranker_factory, search_stub, count_tokens, out: Path, pack: Path, mirror) -> dict:
    """The contexts of every arm, and base from CV03's saved answers."""
    q_ids = [item["q_id"] for item in generation]
    saved = {arm: json.loads((cv09_pack / "contexts" / f"{arm}.json").read_text(encoding="utf-8")) for arm in ("base", "hop5", "expand10")}
    write_json(out / "contexts_check.json", {"base_differs_from_cv09": differing_share(cv03_contexts[BASE_ANSWERS], saved["base"], q_ids)})
    contexts = {"base": {q: cv03_contexts[BASE_ANSWERS][q] for q in q_ids}, "hop5": {q: saved["hop5"][q] for q in q_ids}, "expand10": {q: saved["expand10"][q] for q in q_ids}}
    contexts["expand10_top15"] = search_top15(namespace, cells, generation, reranker_factory, search_stub)

    STAGE["name"] = "入力の長さの確認"
    run_cell(namespace, {cv02_job.GENERATION_CELL: arm_cells["base"]}, cv02_job.GENERATION_CELL)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    spec = namespace["GENERATOR"]
    limit = spec["max_model_len"] - spec["max_new_tokens"] - TEMPLATE_MARGIN

    def render(question: str, ids: list) -> str:
        return namespace["answer_prompt"](question, [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids])

    counter = count_tokens or official_token_counter(namespace)
    lengths = {}
    for arm in ARMS:
        contexts[arm], lengths[arm] = fit_contexts(contexts[arm], generation, render, counter, limit)
    write_json(out / "prompt_lengths.json", {"limit": limit, **lengths})
    log("入力の長さ:", lengths)
    write_arm(out, "base", {**RUN, "contexts": "base", "source": "cv03"}, {"source": "cv03"}, 0, generation, cv04_job.scored_rows(generation, base_rows, contexts["base"], chunks))
    # Written last: its presence tells a later run that everything before the generator is done.
    write_json(pack / "contexts.json", {"questions_sha": cv02_job.questions_sha(generation), **contexts})
    mirror()
    return contexts


def run_arm(namespace: dict, cells: dict, arm: str, arm_cells: dict, fixed: dict, generation: list, contexts: dict, work: Path, out: Path, pack: Path, clock, limit: dict, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    spec = ARMS[arm]
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    ids_of = contexts[spec["contexts"]]
    namespace["generation_inputs"] = cv04_job.generation_inputs(generation, ids_of, chunks)
    run_cell(namespace, cells, "step6.2 validate")
    namespace["RUN_DIR"] = str(work / "arms" / arm)
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    started = clock()
    limit["deadline"] = started + limit_sec
    run_cell(namespace, cells, "step8.1 generation")
    STAGE["name"] = f"腕 {arm}"
    rows = namespace["submission"]
    if [row["q_id"] for row in rows] != [item["q_id"] for item in generation]:
        raise RuntimeError(f"腕 {arm}: 回答の並びが問題と違う")
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(generation), "answers": rows})
    seconds = round(clock() - started)
    write_arm(out, arm, spec, config, seconds, generation, cv04_job.scored_rows(generation, rows, ids_of, chunks))
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv03_pack: Path, cv09_pack: Path, retriever: str = "ruri", reranker_factory=None, search_stub=None, count_tokens=None, mirror_dest: Path | None = None,
               pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Read what the earlier runs left before downloading anything, so a wrong path fails in seconds.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    items, _ = prepared
    generation = cvset.select_cv03_items(items)
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    cv03_contexts = cv03_job.load_contexts(cv03_pack, generation)
    if cv03_contexts is None:
        raise RuntimeError("CV03 の保存物がない")
    saved = json.loads((cv03_pack / "answers" / f"{BASE_ANSWERS}.json").read_text(encoding="utf-8"))
    if saved["questions_sha"] != cv02_job.questions_sha(generation):
        raise RuntimeError("CV03 の問題の集合と違う")
    base_rows = saved["answers"]
    if not all((cv09_pack / "contexts" / f"{arm}.json").exists() for arm in ("base", "hop5", "expand10")):
        raise RuntimeError("CV09 の保存物がない")
    log("保存物を読んだ:", len(items), "問 / 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv12", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    base_cell = cv02_job.arm_cell("base")
    arm_cells = {"base": base_cell, **{arm: base_cell for arm in ARMS}}
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    contexts = cv03_job.load_contexts(pack_dest, generation)
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "gb": round(cv01_job.folder_gb(local_data), 1), "resumed": contexts is not None})
    mirror()

    if contexts is None:
        cv02_job.write_cv_questions(namespace, generation)
        run_cell(namespace, cells, "step2.1 data")
        cv02_job.check_only_cv_questions(namespace, generation)
        contexts = prepare(namespace, cells, generation, base_rows, cv03_contexts, cv09_pack, arm_cells, reranker_factory, search_stub, count_tokens, out, pack, mirror)
    else:
        log("保存した資料を使う:", len(generation), "問")
        cv02_job.resume_cells(namespace, cells, generation)

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "answers" / f"{arm}.json").exists()]
    todo = [arm for arm in ARMS if arm not in finished_before]
    done, remaining = [], []
    if todo:
        namespace["reranker"] = None
        limit = {"deadline": float("inf")}
        fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
        cv02_job.use_arm(namespace, "base", arm_cells, fixed, {**RUN, "contexts": "base"})
        cv04_job.check_reproduction(namespace, cells, generation, base_rows, contexts, work, out)
        mirror()
        for arm in todo:
            if clock() - started > budget_sec:
                remaining.append(arm)
                continue
            run_arm(namespace, cells, arm, arm_cells, fixed, generation, contexts, work, out, pack, clock, limit, arm_limit_sec)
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
    """CV02's checks with a real vLLM start, plus the cell only this job uses. On made-up rows."""
    top15_cell()
    fitted, numbers = fit_contexts({"cv_a": [1, 2, 3]}, [{"q_id": "cv_a", "question": "問"}], lambda question, ids: "語" * (len(ids) * 10), len, 25)
    if fitted != {"cv_a": [1, 2]} or numbers["n_trimmed"] != 1:
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv12]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv03_pack=data / "cv03" / CV03_COMMIT, cv09_pack=data / "cv09" / CV09_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv12" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
