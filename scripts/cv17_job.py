#!/usr/bin/env python3
"""CV17: does the reader follow RUN017's and RUN018's prompts without changing its answers? Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv17_job.py --out {OUT}
    python scripts/cv17_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_RUN017.md. It generates CV's 500 questions on CV12's expand10 contexts, in CV12's order,
once with each prompt, built from configs/runs/run017.json and run018.json exactly as their submission notebooks will
be. It compares the answers with CV12's expand10 answers (RUN002's settings, the official prompt) and writes only
counts. {OUT} is mirrored to Drive runs/<run_id>/; the answers stay in the pack, Drive data/cv17/<commit>/.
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
import cv12_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_eval import generate  # noqa: E402

CONTEXTS = "expand10"
SUFFIX = "です"
ARMS = {
    "chunk_null": {"config": "configs/runs/run017.json", "prompt": "src/cells/step7_1_prompt_chunk_null.py"},
    "suffix_desu": {"config": "configs/runs/run018.json", "prompt": "src/cells/step7_1_prompt_suffix_desu.py"},
}
LINES = {"chunk_null": {"null_share": 0.99, "same_share": 0.90}, "suffix_desu": {"suffix_share": 0.95, "same_share": 0.85, "abstain_gap": 0.05}}


def prompt_cell(arm: str, root: Path = ROOT) -> str:
    """The arm's generation cell, through the same build as its submission notebook."""
    config = json.loads((root / ARMS[arm]["config"]).read_text(encoding="utf-8"))
    notebook = build({"run_id": f"cv17_{arm}", "set": config["set"], "replace_cells": config["replace_cells"]}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv17_job"}, root=root)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def is_abstain(row: dict) -> bool:
    return row["answer"] == cvset.ABSTAIN_ANSWER


def chunk_null_numbers(rows: list, reference: dict) -> dict:
    """RUN017's prompt: every chunk null, and the answers CV12 wrote."""
    n = len(rows)
    nulls = sum(row["chunk"] is None for row in rows)
    same = sum(row["answer"] == reference[row["q_id"]]["answer"] for row in rows)
    found = {"n": n, "n_null": nulls, "null_share": round(nulls / n, 4) if n else None, "n_same": same, "same_share": round(same / n, 4) if n else None}
    line = LINES["chunk_null"]
    found["passes"] = bool(n and found["null_share"] >= line["null_share"] and found["same_share"] >= line["same_share"])
    return found


def suffix_numbers(rows: list, reference: dict) -> dict:
    """RUN018's prompt: the suffix on every answer that is not the abstain words, and CV12's answers under it."""
    n = len(rows)
    answered = [row for row in rows if not is_abstain(row)]
    suffixed = sum(isinstance(row["answer"], str) and row["answer"].endswith(SUFFIX) for row in answered)

    def same(row: dict) -> bool:
        before = reference[row["q_id"]]["answer"]
        if is_abstain(row) or before == cvset.ABSTAIN_ANSWER:
            return is_abstain(row) and before == cvset.ABSTAIN_ANSWER
        return isinstance(row["answer"], str) and row["answer"].endswith(SUFFIX) and row["answer"][:-len(SUFFIX)] == before

    n_same = sum(same(row) for row in rows)
    abstain_now = sum(is_abstain(row) for row in rows) / n if n else None
    abstain_before = sum(reference[row["q_id"]]["answer"] == cvset.ABSTAIN_ANSWER for row in rows) / n if n else None
    found = {"n": n, "n_answered": len(answered), "n_suffixed": suffixed, "suffix_share": round(suffixed / len(answered), 4) if answered else None,
             "n_same": n_same, "same_share": round(n_same / n, 4) if n else None,
             "abstain_share": round(abstain_now, 4) if n else None, "abstain_share_cv12": round(abstain_before, 4) if n else None}
    line = LINES["suffix_desu"]
    found["passes"] = bool(n and answered and found["suffix_share"] >= line["suffix_share"] and found["same_share"] >= line["same_share"]
                           and abs(abstain_now - abstain_before) <= line["abstain_gap"])
    return found


def load_saved(cv02_pack: Path, cv12_pack: Path) -> tuple:
    """CV's questions, CV12's expand10 contexts and answers. Everything that can fail in seconds."""
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    saved = cv03_job.load_contexts(cv12_pack, generation)
    if saved is None or CONTEXTS not in saved:
        raise RuntimeError("CV12 の資料がない")
    path = cv12_pack / "answers" / f"{CONTEXTS}.json"
    if not path.exists():
        raise RuntimeError("CV12 の回答がない")
    found = json.loads(path.read_text(encoding="utf-8"))
    if found["questions_sha"] != cv02_job.questions_sha(generation):
        raise RuntimeError("CV12 の問題の集合と違う")
    return generation, saved[CONTEXTS], {row["q_id"]: row for row in found["answers"]}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, retriever: str = "ruri", mirror_dest: Path | None = None, pack_dest: Path | None = None,
               arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    STAGE["name"] = "保存物を読む"
    generation, contexts, reference = load_saved(cv02_pack, cv12_pack)
    log("保存物を読んだ: 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv17", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    arm_cells = {"base": cv02_job.arm_cell("base"), **{arm: prompt_cell(arm) for arm in ARMS}}
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    cv02_job.resume_cells(namespace, cells, generation)

    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    numbers = {}
    for arm, spec in ARMS.items():
        STAGE["name"] = f"腕 {arm}"
        arm_spec = {**cv12_job.RUN, **spec, "contexts": CONTEXTS}
        config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, arm_spec)
        rows, seconds = generate(namespace, cells, generation, contexts, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
        write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(generation), "answers": rows})
        numbers[arm] = (chunk_null_numbers if arm == "chunk_null" else suffix_numbers)(rows, reference)
        cv12_job.write_arm(out, arm, arm_spec, config, seconds, generation, cv04_job.scored_rows(generation, rows, contexts, chunks))
        log(f"腕 {arm}:", numbers[arm])
        mirror()
    write_json(out / "compliance.json", {"lines": LINES, **numbers})
    summary = {"complete": True, "passes": {arm: found["passes"] for arm, found in numbers.items()}, "n_generation": len(generation), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    return summary


def smoke(out: Path) -> None:
    """CV02's checks with a real vLLM start, plus both cells and the counts on made-up rows."""
    if '"chunk_id":null' not in prompt_cell("chunk_null") or f"「{SUFFIX}」" not in prompt_cell("suffix_desu"):
        raise RuntimeError("プロンプトが想定と違う")
    reference = {"a": {"answer": "東京"}, "b": {"answer": cvset.ABSTAIN_ANSWER}}
    rows = [{"q_id": "a", "answer": "東京です", "chunk": 1}, {"q_id": "b", "answer": cvset.ABSTAIN_ANSWER, "chunk": None}]
    found = suffix_numbers(rows, reference)
    if (found["n_same"], found["suffix_share"]) != (2, 1.0):
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv17]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, mirror_dest=destination, pack_dest=data / "cv17" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
