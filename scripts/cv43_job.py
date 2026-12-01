#!/usr/bin/env python3
"""CV43: sft_jem reads RUN028's saved ten with a short-answer line, an evidence sentence the reranker picks, or both. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv43_job.py --out {OUT}
    python scripts/cv43_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-13_CV43.md. A first child process has the distributed reranker score the sentences of the top three of each
question's ten CV35 saved for RUN028's search, with the submission's [step5.1] functions; the evidence stays in Drive data/cv43/<commit>/.
Then each arm reads the same ten with sft_jem, in a process of its own as in scripts/cv37_job.py: plain (the official prompt), short, evidence
and both (the hint cell's READ_ settings). {OUT} is mirrored to Drive runs/<run_id>/ with counts and numbers keyed by q_id only.
A later run of the same bundle continues from what that folder holds.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv12_job  # noqa: E402
import cv21_gen  # noqa: E402
import cv36_job  # noqa: E402
import cv37_job  # noqa: E402
import cv41_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv06_job import CELL_PATH  # noqa: E402
from cv25_job import CV24_COMMIT  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from cv37_job import HINT_CELL, passes, same_where_unhinted  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import RUN, copy_merged, generate, load_facts, scored  # noqa: E402

READER = "sft_jem"
CV35_COMMIT = cv36_job.CV35_COMMIT
CV39_COMMIT = cv41_job.CV39_COMMIT  # CV39's saved answers: plain here must reproduce them.
ARMS = {"plain": {"short": False, "evidence": False},  # Runs first: evidence checks its questions without a sentence against it.
        "short": {"short": True, "evidence": False},
        "evidence": {"short": False, "evidence": True},
        "both": {"short": True, "evidence": True}}
PLAIN, PREPARE = "plain", "prepare"
EVIDENCE, EVIDENCE_COUNTS, REPRODUCTION = "evidence.json", "evidence_counts.json", "reproduction.json"
EVIDENCE_NAMES = {"EVIDENCE_CHUNKS", "EVIDENCE_MIN_CHARS", "EVIDENCE_MAX_CHARS", "split_sentences", "evidence_sentence"}
MIN_REPRODUCED, MIN_EVIDENCE, MIN_SAME_WITHOUT = 0.95, 0.90, 0.99
RUNNING = {"child": False}


def evidence_namespace(reranker) -> dict:
    """The submission's [step5.1] evidence pieces, unchanged, with the given reranker."""
    tree = ast.parse((ROOT / CELL_PATH).read_text(encoding="utf-8"))
    keep = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
            or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in EVIDENCE_NAMES for target in node.targets))
            or (isinstance(node, ast.FunctionDef) and node.name in EVIDENCE_NAMES)]
    namespace: dict = {"reranker": reranker}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "step5.1 pipeline", "exec"), namespace)
    missing = sorted(EVIDENCE_NAMES - set(namespace))
    if missing:
        raise RuntimeError(f"engineering 失敗: [step5.1] のセルに {missing} がない")
    return namespace


def reading_cell(arm: str, model: str) -> str:
    """plain: the evaluations' own [step7.1] with the reader; the others: the same values in the hint cell, its name hint off."""
    spec = ARMS[arm]
    if not spec["short"] and not spec["evidence"]:
        return cv37_job.arm_cell(PLAIN, model)
    values = dict(json.loads((ROOT / RUN["config"]).read_text(encoding="utf-8"))["set"][cv02_job.GENERATION_CELL])
    values.update({"GENERATOR.model": model, "GENERATOR.revision": None, "HOP_HINT": "none", "READ_SHORT": spec["short"], "READ_EVIDENCE": spec["evidence"]})
    notebook = build({"run_id": f"cv43_{arm}", "set": {cv02_job.GENERATION_CELL: values}, "replace_cells": {cv02_job.GENERATION_CELL: HINT_CELL}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv43_job"}, root=ROOT)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def evidence_of(items: list, ids_of: dict, first_by_question: dict, chunks, pieces: dict) -> tuple:
    """Each question's sentence, and the rank of the chunk it came from. The query is the writer's where it passed (the cell's evidence_query)."""
    sentences, ranks = {}, {}
    for item in items:
        record = first_by_question.get(item["question"])
        query = record["query"] if passes(record) and record.get("query") else item["question"]
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids_of[item["q_id"]]]
        sentence = pieces["evidence_sentence"](query, contexts)
        sentences[item["q_id"]] = sentence
        ranks[item["q_id"]] = next((rank for rank, c in enumerate(contexts[:pieces["EVIDENCE_CHUNKS"]], 1) if sentence and sentence in c["text"]), None)
    return sentences, ranks


def evidence_counts(items: list, sentences: dict, ranks: dict, groups: dict) -> dict:
    """Counts only: how many questions got a sentence, how many of those hold the answer, and where they came from."""
    golds = {item["q_id"]: item["gold_norm"] for item in items}
    holds = {q: bool(sentence) and any(gold in cvset.normalize(sentence) for gold in golds[q]) for q, sentence in sentences.items()}
    return {"n": len(items), "with_sentence": sum(bool(s) for s in sentences.values()), "share_with_sentence": round(sum(bool(s) for s in sentences.values()) / len(items), 4) if items else None,
            "by_group": {group: {"n": len(ids), "with_sentence": sum(bool(sentences[q]) for q in ids), "holds_answer": sum(holds[q] for q in ids),
                                 "from_rank": dict(sorted(Counter(str(ranks[q]) for q in ids if sentences[q]).items()))} for group, ids in groups.items()},
            "line": MIN_EVIDENCE}


def prepare(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, retriever: str = "ruri", reranker_factory=None, **expected) -> None:
    """The sentences, in a process of their own: the reranker is gone before any answer generation model starts."""
    STAGE["name"] = "根拠の文の準備"
    generation, composed, items, ids_of, first_by_question, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    _, namespace = start_namespace("cv43_prepare", work / PREPARE, local_data, retriever, items)
    reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    sentences, ranks = evidence_of(items, ids_of, first_by_question, chunks, evidence_namespace(reranker))
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    counts = evidence_counts(items, sentences, ranks, groups)
    write_json(out / EVIDENCE_COUNTS, counts)
    write_json(pack / EVIDENCE, sentences)  # Written last: its presence tells a later run that this step is done.
    log("根拠の文:", counts["with_sentence"], "/", counts["n"], "問")


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, cv39_pack: Path, weights_root: Path, retriever: str = "ruri",
          copy_root: Path = Path("/content"), fetch_bytes=cv01_job.fetch, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time, **expected) -> None:
    """One arm in one process: sft_jem on RUN028's saved ten, with the arm's prompt."""
    STAGE["name"] = f"腕 {arm} の準備"
    generation, composed, items, ids_of, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    sentences = json.loads((pack / EVIDENCE).read_text(encoding="utf-8"))
    model = str(copy_merged(merged_folder(weights_root, READER), Path(copy_root) / f"cv43_{READER}"))
    cells, namespace = start_namespace(f"cv43_{arm}", work / arm, local_data, retriever, items)
    cell = reading_cell(arm, model)
    arm_cells = {"base": cell, arm: cell}

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**cv12_job.RUN, "contexts": cv37_job.SOURCE, "model": READER, "rank_order": False, "prompt": None if arm == PLAIN else HINT_CELL, **ARMS[arm]}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    namespace["EVIDENCE"] = {item["question"]: sentences.get(item["q_id"]) for item in items}  # What [step5.1] leaves in a submission; only READ_EVIDENCE reads it.
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, seconds = generate(namespace, cells, items, ids_of, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
    n_generation = len(generation)
    per_question = scored(generation, rows[:n_generation], ids_of, chunks, facts)
    for item, row in zip(composed, rows[n_generation:]):
        found = cv21_gen.scored(item, row, ids_of[item["q_id"]], chunks)
        per_question[item["q_id"]] = {**found, "chunk_ok": found["chunk_gold_answer"]}
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "reader": READER, "generation": config, "seconds": seconds,
                                             "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question})
    records = {item["q_id"]: cv41_job.classify(item, row, ids_of[item["q_id"]], chunks) for item, row in zip(items, rows)}
    write_json(out / f"classes_{arm}.json", {group: cv41_job.kind_counts(records, ids) for group, ids in {**groups, "reading": [q for g in cv41_job.READING_GROUPS for q in groups[g]]}.items()})
    if arm == PLAIN:
        path = Path(cv39_pack) / "answers" / f"{PLAIN}.json"
        found = cv36_job.reproduction(rows, json.loads(path.read_text(encoding="utf-8"))["answers"]) if path.exists() else {"n": len(rows), "share": None, "why": "CV39 の回答がない"}
        write_json(out / REPRODUCTION, found)
        log("CV39 の plain と同じ回答:", found.get("same_answer"), "/", found["n"])
    elif arm == "evidence":
        plain_rows = json.loads((pack / "answers" / f"{PLAIN}.json").read_text(encoding="utf-8"))["answers"]
        write_json(out / "same_without_evidence.json", same_where_unhinted(rows, plain_rows, [q for q, sentence in sentences.items() if sentence]))
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=lambda: RUNNING["child"] or cv02_job.gpu_busy())
    try:
        return run_stages(out, work, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, weights_root: Path, mirror_dest: Path | None = None, pack_dest: Path | None = None,
               runner=None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, clock=time.time, **expected) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    runner = runner or cv36_job.subprocess_runner(out, Path(__file__))

    STAGE["name"] = "保存物を読む"
    _, _, items, _, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    if not (merged_folder(weights_root, READER) / MERGED_DONE).exists():
        raise RuntimeError(f"engineering 失敗: 統合したモデルがない: {READER}")
    log("保存物を読んだ:", len(items), "問")
    for name in (EVIDENCE, *(f"answers/{arm}.json" for arm in ARMS)):  # What an earlier run of this bundle left.
        source = Path(pack_dest) / name if pack_dest else None
        if source and source.exists() and not (pack / name).exists():
            shutil.copyfile(source, pack / name)

    def in_child(name: str) -> None:
        RUNNING["child"] = True
        try:
            runner(name)
        finally:
            RUNNING["child"] = False
        mirror()

    evidence_before = (pack / EVIDENCE).exists()
    if not evidence_before:
        in_child(PREPARE)
    finished_before = [arm for arm in ARMS if (pack / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        in_child(arm)
        done.append(arm)
    summary = {"evidence_before": evidence_before, "done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining,
               "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    """The evidence pieces and the cells on made-up rows."""
    class Likes:
        def score(self, query, passages):
            return [10.0 if "1900" in passage else 1.0 for passage in passages]

    pieces = evidence_namespace(Likes())
    contexts = [{"chunk_id": 1, "title": "甲", "text": "甲は作家である。甲は1900年に乙で生まれた。\n短い。"}, {"chunk_id": 2, "title": "丙", "text": "丙は1900年に建った塔である。"}]
    if pieces["split_sentences"](contexts[0]["text"]) != ["甲は作家である。", "甲は1900年に乙で生まれた。", "短い。"]:
        raise RuntimeError("合成データでの確認に失敗: 文の区切り")
    if pieces["evidence_sentence"]("問", contexts) != "甲は1900年に乙で生まれた。" or evidence_namespace(None)["evidence_sentence"]("問", contexts) is not None:
        raise RuntimeError("合成データでの確認に失敗: 根拠の文")
    text = reading_cell("both", "/nonexistent/model")
    if "READ_SHORT = True" not in text or "READ_EVIDENCE = True" not in text or "HOP_HINT = 'none'" not in text and 'HOP_HINT = "none"' not in text:
        raise RuntimeError("合成データでの確認に失敗: 読みのセル")


def smoke(out: Path) -> None:
    cv37_job.check_rules()
    check_rules()
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", help="one child process; the parent starts these")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv43]" if args.arm is None else f"[cv43:{args.arm}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    paths = {"cv02_pack": drive / "data" / "cv02" / eda01_job.CV02_COMMIT, "cv24_pack": drive / "data" / "cv24" / CV24_COMMIT, "cv35_pack": drive / "data" / "cv35" / CV35_COMMIT}
    weights_root = drive / "weights" / "sft01"
    if args.arm is not None:
        local_data = "/content/rag_data"
        work = args.out.parent / "work"
        stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
        try:
            if args.arm == PREPARE:
                prepare(args.out, work, local_data, **paths)
            else:
                child(args.arm, args.out, work, local_data, weights_root=weights_root, cv39_pack=drive / "data" / "cv39" / CV39_COMMIT, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "cv43" / cv02_job.bundle_commit(), weights_root=weights_root, **paths)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
