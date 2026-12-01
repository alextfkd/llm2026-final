#!/usr/bin/env python3
"""CV04: prompts and context counts measured through generation, with the official cells. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv04_job.py --out {OUT}
    python scripts/cv04_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-04_CV04.md. It reuses CV03's questions, contexts and base answers, so it searches nothing.
It first regenerates the start of base, to show the answers it compares with still come from the same setup. Like
CV02 it refuses every path to the real questions, and nothing here goes to Omnicampus.

{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers. Files with answer
text stay in the pack, which goes to Drive data/cv04/<commit>/. A later run of the same bundle continues from that
folder, so scripts/cv04_report.py takes every run folder.
"""
from __future__ import annotations

import argparse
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
import cv03_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from eda02_job import CV03_COMMIT  # noqa: E402
from make_run_notebook import build  # noqa: E402

RUN002 = {"temperature": 0.0, "presence_penalty": 0.0, "config": "configs/runs/run002.json"}
# In the order they run. Each changes one thing from RUN002: the prompt or the number of contexts.
ARMS = {
    "yes_no": {**RUN002, "prompt": "src/cells/step7_1_prompt_yes_no.py", "contexts": "base"},
    "short_only": {**RUN002, "prompt": "src/cells/step7_1_prompt_short_only.py", "contexts": "base"},
    "no_abstain": {**RUN002, "prompt": "src/cells/step7_1_prompt_no_abstain.py", "contexts": "base"},
    "top5": {**RUN002, "prompt": None, "contexts": "top5", "top_k": 5},
    "top3": {**RUN002, "prompt": None, "contexts": "top3", "top_k": 3},
}
REPRODUCE = 50


def prompt_cell(arm: str, root: Path = ROOT) -> str:
    """RUN002's generation cell, with the arm's prompt if it has one, through the same build as the submission notebooks."""
    prompt = ARMS[arm]["prompt"]
    if prompt is None:
        return cv02_job.arm_cell("base")
    config = json.loads((root / RUN002["config"]).read_text(encoding="utf-8"))
    notebook = build({"run_id": f"cv04_{arm}", "set": config["set"], "replace_cells": {cv02_job.GENERATION_CELL: prompt}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv04_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def contexts_of_arms(base_ids: dict) -> dict:
    """top5 and top3 are the start of base: with no reranker, the official retrieve keeps fused[:CONTEXT_TOP_K]."""
    contexts = {"base": base_ids}
    for spec in ARMS.values():
        if "top_k" in spec:
            contexts[spec["contexts"]] = {q: ids[:spec["top_k"]] for q, ids in base_ids.items()}
    return contexts


def groups_of(generation: list) -> dict:
    groups = cv03_job.groups_of(generation)
    multi = [item for item in generation if item["tier"] == "multi"]
    groups["yes_no"] = [item["q_id"] for item in multi if cvset.gold_kind(item) == "yes_no"]
    groups["comparison_title"] = [item["q_id"] for item in multi if item["type"] == "comparison" and cvset.gold_kind(item) == "title"]
    return groups


def gold_words(items: list) -> dict:
    """How the yes/no answers are written. Only these four fixed words can appear here."""
    return dict(Counter(gold for item in items for gold in item["gold_norm"] if cvset.gold_kind(item) == "yes_no" and gold in cvset.YES_NO))


def scored_rows(generation: list, rows: list, ids_of: dict, chunks: eda01_job.Chunks) -> dict:
    return {item["q_id"]: {**cv03_job.answer_features(item, row, ids_of[item["q_id"]], chunks), **cvset.alias_scores(row["answer"], item)}
            for item, row in zip(generation, rows)}


def write_arm(out: Path, arm: str, spec: dict, config: dict, seconds: int, generation: list, per_question: dict) -> None:
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "generation": config, "seconds": seconds,
                                              "q_ids": [item["q_id"] for item in generation], "groups": groups_of(generation),
                                              "per_question": per_question})


def prepare(namespace: dict, items: list, generation: list, base_rows: list, retriever: str, cv03_contexts: dict, cv03_pack: Path,
            out: Path, pack: Path, mirror) -> dict:
    """The numbers per question, and base from CV03's saved answers. No search: the contexts are CV03's."""
    started = time.time()
    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), items,
                             progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - started)))
    article_sizes = Counter(scan["title_of"].values())
    write_json(out / "stage0_counts.json", {
        "n_items": len(items), "n_generation": len(generation), "generation": {k: len(v) for k, v in groups_of(generation).items()},
        "generation_by_split": dict(Counter(f"{item['type']}/{item['split']}" for item in generation)),
        "yes_no_gold_words": gold_words(generation), "n_chunks": len(scan["title_of"]), "n_titles": len(scan["titles"])})

    STAGE["name"] = "問題ごとの数値"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    ranks = json.loads((cv03_pack / "ranks.json").read_text(encoding="utf-8"))[retriever]
    write_json(out / "features" / "question_features.json", {
        item["q_id"]: {**cv03_job.question_features(item, [chunk_id for chunk_id, _ in ranks[item["q_id"]]], chunks, scan, article_sizes),
                       "gold_word": next((gold for gold in item["gold_norm"] if gold in cvset.YES_NO), None)} for item in items})
    write_arm(out, "base", {**RUN002, "prompt": None, "contexts": "base", "source": "cv03"}, {"source": "cv03"}, 0, generation,
              scored_rows(generation, base_rows, cv03_contexts["base"], chunks))
    contexts = contexts_of_arms(cv03_contexts["base"])
    # Written last: its presence tells a later run that everything before the generator is done.
    write_json(pack / "contexts.json", {"questions_sha": cv02_job.questions_sha(generation), **contexts})
    mirror()
    log("生成の前の準備が終わった / %.0f s" % (time.time() - started))
    return contexts


def generation_inputs(generation: list, ids_of: dict, chunks: eda01_job.Chunks) -> list:
    return [{"q_id": item["q_id"], "question": item["question"],
             "contexts": [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids_of[item["q_id"]]]}
            for item in generation]


def check_reproduction(namespace: dict, cells: dict, generation: list, base_rows: list, contexts: dict, work: Path, out: Path) -> None:
    """Regenerate the start of base, since every arm is compared with answers CV03 saved."""
    STAGE["name"] = "再現の確認"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    namespace["generation_inputs"] = generation_inputs(generation[:REPRODUCE], contexts["base"], chunks)
    run_cell(namespace, cells, "step6.2 validate")
    namespace["RUN_DIR"] = str(work / "reproduction")
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    run_cell(namespace, cells, "step8.1 generation")
    result = cv03_job.reproduction(namespace["submission"], base_rows[:REPRODUCE])
    write_json(out / "reproduction.json", result)
    log("CV03 の base との照合:", result)


def run_arm(namespace: dict, cells: dict, arm: str, arm_cells: dict, fixed: dict, generation: list, contexts: dict,
            work: Path, out: Path, pack: Path, clock, limit: dict, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    spec = ARMS[arm]
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    ids_of = contexts[spec["contexts"]]
    namespace["generation_inputs"] = generation_inputs(generation, ids_of, chunks)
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
    write_arm(out, arm, spec, config, seconds, generation, scored_rows(generation, rows, ids_of, chunks))
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv03_pack: Path, retriever: str = "ruri", mirror_dest: Path | None = None,
               pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC,
               clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Read what CV02 and CV03 left before downloading anything, so a wrong path fails in seconds.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    items, _ = prepared
    generation = cvset.select_cv03_items(items)
    cv03_contexts = cv03_job.load_contexts(cv03_pack, generation)
    if cv03_contexts is None:
        raise RuntimeError("CV03 の保存物がない")
    saved = json.loads((cv03_pack / "answers" / "base.json").read_text(encoding="utf-8"))
    if saved["questions_sha"] != cv02_job.questions_sha(generation):
        raise RuntimeError("CV03 の問題の集合と違う")
    base_rows = saved["answers"]
    log("保存物を読んだ:", len(items), "問 / 生成", len(generation), "問")

    fresh_runtime = not os.path.isdir(os.path.join(local_data, "data"))
    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv04", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    arm_cells = {"base": cv02_job.arm_cell("base"), **{arm: prompt_cell(arm) for arm in ARMS}}
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    contexts = cv03_job.load_contexts(pack_dest, generation)
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "fresh_runtime": fresh_runtime,
                                             "gb": round(cv01_job.folder_gb(local_data), 1), "resumed": contexts is not None})
    mirror()
    cv02_job.resume_cells(namespace, cells, items)

    if contexts is None:
        contexts = prepare(namespace, items, generation, base_rows, retriever, cv03_contexts, cv03_pack, out, pack, mirror)

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "answers" / f"{arm}.json").exists()]
    todo = [arm for arm in ARMS if arm not in finished_before]
    done, remaining = [], []
    if todo:
        namespace["reranker"] = None
        limit = {"deadline": float("inf")}
        fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
        cv02_job.use_arm(namespace, "base", arm_cells, fixed, {**RUN002, "contexts": "base"})
        check_reproduction(namespace, cells, generation, base_rows, contexts, work, out)
        mirror()
        for arm in todo:
            if clock() - started > budget_sec:
                remaining.append(arm)
                continue
            run_arm(namespace, cells, arm, arm_cells, fixed, generation, contexts, work, out, pack, clock, limit, arm_limit_sec)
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
    for arm in ARMS:
        prompt_cell(arm)
    scores = cvset.alias_scores("はい", {"gold_norm": ["yes"]})
    if not (scores["answer_exact_alias"] and scores["yes_no_form"] and scores["yes_no_right"]):
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv04]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv03_pack=data / "cv03" / CV03_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv04" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
