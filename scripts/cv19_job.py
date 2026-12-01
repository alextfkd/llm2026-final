#!/usr/bin/env python3
"""CV19: how the reader picks its chunk_id, under four prompts on RUN015's contexts. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv19_job.py --out {OUT}
    python scripts/cv19_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_CV19.md. It generates CV's 500 questions on CV12's expand10 contexts, in CV12's order,
once per arm in this one run, base first. Each arm changes only the [step7.1] prompt; temperature and presence
penalty stay at RUN015's 0.0. Besides CV12's numbers it scores the chosen chunk: for the multi questions, whether it
holds one of the derivation's facts (all_facts@10's matching); for NIILC, whether it holds the answer. {OUT} is
mirrored to Drive runs/<run_id>/ with numbers only; the answers and chunk ids stay in the pack, Drive data/cv19/<commit>/.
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
import cv04_job  # noqa: E402
import cv12_job  # noqa: E402
import cvset  # noqa: E402
from cvset import chunk_features, fact_chunks_in  # noqa: E402,F401  Shared with sft01_eval.
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from cv17_job import CONTEXTS, load_saved  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_eval import generate  # noqa: E402

# In the order they run. base is the official cell with RUN002's settings, which RUN015 used.
ARMS = {
    "base": {"config": "configs/runs/run002.json", "prompt": None},
    "no_abstain": {"config": "configs/runs/run005.json", "prompt": "src/cells/step7_1_prompt_no_abstain.py"},
    "cite_answer": {"config": None, "prompt": "src/cells/step7_1_prompt_cite_answer.py"},
    "no_abstain_cite": {"config": None, "prompt": "src/cells/step7_1_prompt_no_abstain_cite.py"},
}
SETTINGS = {"GENERATOR.temperature": 0.0, "GENERATOR.presence_penalty": 0.0}
ARM_LIMIT_SEC = 30 * 60
REPRODUCE_LINE = 0.90


def prompt_cell(arm: str, root: Path = ROOT) -> str:
    """The arm's generation cell, through the same build as a submission notebook."""
    if ARMS[arm]["prompt"] is None:
        return cv02_job.arm_cell("base")
    notebook = build({"run_id": f"cv19_{arm}", "set": {cv02_job.GENERATION_CELL: SETTINGS}, "replace_cells": {cv02_job.GENERATION_CELL: ARMS[arm]["prompt"]}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv19_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def fact_chunks_of(generation: list, facts: dict, article_chunks: dict, bodies: dict) -> dict:
    """For each multi question, the chunks that hold one of its derivation's facts."""
    return {item["q_id"]: set().union(*eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies))
            for item in generation if item["tier"] == "multi"}


def scored(generation: list, rows: list, contexts: dict, chunks, fact_chunks: dict, base_rows: dict | None) -> dict:
    per_question = cv04_job.scored_rows(generation, rows, contexts, chunks)
    for item, row in zip(generation, rows):
        q = item["q_id"]
        per_question[q].update(chunk_features(row, contexts[q], fact_chunks.get(q), per_question[q], base_rows[q] if base_rows else None))
    return per_question


def reproduction(rows: list, reference: dict) -> dict:
    """base against CV12's expand10 answers: same contexts, same order, same batches."""
    n = len(rows)
    same = sum(row["answer"] == reference[row["q_id"]]["answer"] for row in rows)
    same_chunk = sum(row["chunk"] == reference[row["q_id"]]["chunk"] for row in rows)
    share = round(same / n, 4) if n else None
    return {"n": n, "n_same_answer": same, "n_same_chunk": same_chunk, "share": share, "line": REPRODUCE_LINE, "passes": bool(n and share >= REPRODUCE_LINE)}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, fetch_bytes=cv01_job.fetch, retriever: str = "ruri", mirror_dest: Path | None = None,
               pack_dest: Path | None = None, arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time, arms: dict | None = None, cell_of=None, run_name: str = "cv19",
               finish=None) -> dict:
    """CV19's run. A later card passes its own arms (base first), their cells, and finish(out, rows, per_question) for its own counts."""
    arms = arms or ARMS
    cell_of = cell_of or prompt_cell
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    generation, contexts, reference = load_saved(cv02_pack, cv12_pack)
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    multi = [item for item in generation if item["tier"] == "multi"]
    missing = [item["q_id"] for item in multi if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    arm_cells = {arm: cell_of(arm) for arm in arms}
    log("保存物を読んだ: 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace(run_name, [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download

    STAGE["name"] = "事実のチャンク"
    needed = {step["title"] for item in multi for step in facts[item["q_id"]]}
    _, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed)
    fact_chunks = fact_chunks_of(generation, facts, article_chunks, bodies)
    write_json(out / "stage0_counts.json", {
        "n_generation": len(generation), "n_multi": len(multi), "n_multi_with_fact_chunks": sum(bool(found) for found in fact_chunks.values()),
        "n_multi_fact_in_ten": sum(bool(fact_chunks[item["q_id"]] & set(contexts[item["q_id"]])) for item in multi)})
    mirror()
    cv02_job.resume_cells(namespace, cells, generation)

    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    base_rows = None
    rows_of, per_question_of = {}, {}
    for arm, spec in arms.items():
        STAGE["name"] = f"腕 {arm}"
        arm_spec = {**cv12_job.RUN, **spec, "contexts": CONTEXTS}
        config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, arm_spec)
        rows, seconds = generate(namespace, cells, generation, contexts, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
        write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(generation), "answers": rows})
        per_question = scored(generation, rows, contexts, chunks, fact_chunks, base_rows)
        cv12_job.write_arm(out, arm, arm_spec, config, seconds, generation, per_question)
        rows_of[arm], per_question_of[arm] = rows, per_question
        if base_rows is None:
            base_rows = {row["q_id"]: row for row in rows}
            write_json(out / "reproduction.json", reproduction(rows, reference))
        log(f"腕 {arm}: {seconds} s, chunk_ok", round(sum(r["chunk_ok"] for r in per_question.values()) / len(per_question), 4))
        mirror()
    summary = {"complete": True, "arms": list(arms), "n_generation": len(generation)}
    if finish is not None:
        summary.update(finish(out, rows_of, per_question_of))
    summary["seconds"] = round(clock() - started)
    write_json(out / "summary.json", summary)
    mirror(final=True)
    return summary


def smoke(out: Path) -> None:
    """CV02's checks with a real vLLM start, plus the cells and the chunk scores on made-up rows."""
    cite = "chunk_id は answer に書いた語が書かれている資料の chunk_id"
    if cite not in prompt_cell("cite_answer") or cite not in prompt_cell("no_abstain_cite") or "必ず1つ選んで" not in prompt_cell("no_abstain_cite"):
        raise RuntimeError("プロンプトが想定と違う")
    base = {"answer": "東京", "chunk": 3}
    found = chunk_features({"answer": "東京", "chunk": 2}, [1, 2, 3], {2}, {"chunk_has_answer": 0, "gold_position": None}, base)
    if (found["chunk_ok"], found["right_in_ten"], found["same_chunk_as_base"], found["chunk_outside"]) != (1, 1, 0, 0):
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv19]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, mirror_dest=destination, pack_dest=data / "cv19" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
