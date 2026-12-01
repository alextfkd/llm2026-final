#!/usr/bin/env python3
"""CV36: the readers on RUN028's contexts. CV35's saved contexts, no search, one reader per arm. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv36_job.py --out {OUT}
    python scripts/cv36_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-13_CV36.md. Each arm reads, in a process of its own as in scripts/cv31_job.py, the ten contexts CV35 saved for
RUN023's search (base) or RUN028's (hop_sft_r2), in the saved order, with one merged reader from Drive weights/sft01/<reader>/merged/.
The arms whose reader is optional run only when its merged model is there. base_jem's answers are checked against CV31's base (the same
reader on RUN023's contexts) on Colab. {OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id; the answers stay in Drive
data/cv36/<commit>/. A later run of the same bundle continues from the arms that folder holds.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv12_job  # noqa: E402
import cv21_gen  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import copy_merged, generate, load_facts, model_cell, scored  # noqa: E402

CV35_COMMIT = "a5b9eecb6c9c"  # The bundle whose run saved base's and hop_sft_r2's contexts in Drive data/cv35/<commit>/contexts/.
CV31_COMMIT = "41fa173d33fd"  # The bundle whose run saved sft_jem's answers on base's contexts in Drive data/cv31/<commit>/answers/base.json.
SOURCES = ("base", "hop_sft_r2")
ARMS = {"base_jem": {"source": "base", "reader": "sft_jem", "required": True},  # Runs first: the reproduction against CV31.
        "hop_jem": {"source": "hop_sft_r2", "reader": "sft_jem", "required": True},
        "hop_sft4_1k5": {"source": "hop_sft_r2", "reader": "sft4_1k5", "required": True},
        "hop_sft4_3k": {"source": "hop_sft_r2", "reader": "sft4_3k", "required": False},
        "hop_sft5_nemo": {"source": "hop_sft_r2", "reader": "sft5_nemo", "required": False}}
REFERENCE, CONTROL = "hop_jem", "base_jem"
REPRODUCTION = "reproduction.json"
RUNNING = {"child": False}


def load_saved(cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, expected_items: int | None = None, expected_composed: int = N_COMPOSED) -> tuple:
    """Everything that can fail in seconds: the questions and CV35's contexts for each of them."""
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    items = [*generation, *composed]
    contexts = {}
    for source in SOURCES:
        path = Path(cv35_pack) / "contexts" / f"{source}.json"
        if not path.exists():
            raise RuntimeError(f"engineering 失敗: CV35 の資料がない: {source}")
        contexts[source] = json.loads(path.read_text(encoding="utf-8"))
        missing = [item["q_id"] for item in items if item["q_id"] not in contexts[source]]
        if missing:
            raise RuntimeError(f"engineering 失敗: CV35 の資料に {source} の問題が {len(missing)} 問ない")
    return generation, composed, items, contexts


def arms_to_run(weights_root: Path) -> tuple:
    """The card: every required arm, and the optional ones whose reader has a merged model. A required reader without one stops the job."""
    present = {arm: (merged_folder(weights_root, spec["reader"]) / MERGED_DONE).exists() for arm, spec in ARMS.items()}
    missing = [ARMS[arm]["reader"] for arm, found in present.items() if ARMS[arm]["required"] and not found]
    if missing:
        raise RuntimeError(f"engineering 失敗: 統合したモデルがない: {sorted(set(missing))}")
    return [arm for arm, found in present.items() if found], [arm for arm, found in present.items() if not found]


def reproduction(rows: list, reference_rows: list) -> dict:
    """base_jem's answers against CV31's base, question by question. Counts only."""
    reference = {row["q_id"]: row for row in reference_rows}
    shared = [row for row in rows if row["q_id"] in reference]
    same = sum(row.get("answer") == reference[row["q_id"]].get("answer") for row in shared)
    same_chunk = sum(row.get("chunk_id") == reference[row["q_id"]].get("chunk_id") for row in shared)
    return {"n": len(rows), "compared": len(shared), "same_answer": same, "same_chunk_id": same_chunk, "share": round(same / len(rows), 4) if rows else None}


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, cv31_pack: Path, weights_root: Path, retriever: str = "ruri",
          copy_root: Path = Path("/content"), fetch_bytes=cv01_job.fetch, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time, **expected) -> None:
    """One arm in one process: one reader on one search's saved contexts, in the saved order."""
    STAGE["name"] = f"腕 {arm} の準備"
    spec_of = ARMS[arm]
    generation, composed, items, contexts = load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    ids_of = contexts[spec_of["source"]]
    model = str(copy_merged(merged_folder(weights_root, spec_of["reader"]), Path(copy_root) / f"cv36_{spec_of['reader']}"))
    cells, namespace = start_namespace(f"cv36_{arm}", work / arm, local_data, retriever, items)
    cell = model_cell(model)
    arm_cells = {"base": cell, arm: cell}

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**cv12_job.RUN, "contexts": spec_of["source"], "model": spec_of["reader"], "rank_order": False}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, seconds = generate(namespace, cells, items, ids_of, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
    n_generation = len(generation)
    per_question = scored(generation, rows[:n_generation], ids_of, chunks, facts)
    for item, row in zip(composed, rows[n_generation:]):
        found = cv21_gen.scored(item, row, ids_of[item["q_id"]], chunks)
        per_question[item["q_id"]] = {**found, "chunk_ok": found["chunk_gold_answer"]}
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "reader": spec_of["reader"], "generation": config, "seconds": seconds,
                                             "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question})
    if arm == CONTROL:
        path = Path(cv31_pack) / "answers" / "base.json"
        found = reproduction(rows, json.loads(path.read_text(encoding="utf-8"))["answers"]) if path.exists() else {"n": len(rows), "share": None, "why": "CV31 の回答がない"}
        write_json(out / REPRODUCTION, found)
        log("CV31 の base と同じ回答:", found.get("same_answer"), "/", found["n"])
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def subprocess_runner(out: Path, script: Path | None = None):
    """Each arm in a child process of the given job script (this one unless another job reuses the runner)."""
    def run_child(arm: str) -> None:
        done = subprocess.run([sys.executable, str(Path(script or __file__).resolve()), "--arm", arm, "--out", str(out)], check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{arm} の子プロセスが終了コード {done.returncode} で止まった")

    return run_child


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
    runner = runner or subprocess_runner(out)

    STAGE["name"] = "保存物を読む"
    _, _, items, _ = load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    arms, not_trained = arms_to_run(weights_root)
    log("保存物を読んだ:", len(items), "問 / 回す腕:", arms, "/ 学習していない腕:", not_trained)

    # What an earlier run of this bundle left: a finished arm is not run again.
    for arm in arms:
        source = Path(pack_dest) / "answers" / f"{arm}.json" if pack_dest else None
        if source and source.exists() and not (pack / "answers" / f"{arm}.json").exists():
            shutil.copyfile(source, pack / "answers" / f"{arm}.json")

    finished_before = [arm for arm in arms if (pack / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in arms if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        RUNNING["child"] = True
        try:
            runner(arm)
        finally:
            RUNNING["child"] = False
        mirror()
        done.append(arm)
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "not_trained": not_trained, "complete": not remaining,
               "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    """The parts of this job on made-up rows."""
    found = reproduction([{"q_id": "a", "answer": "甲", "chunk_id": 1}, {"q_id": "b", "answer": "乙", "chunk_id": 2}], [{"q_id": "a", "answer": "甲", "chunk_id": 3}, {"q_id": "b", "answer": "丙", "chunk_id": 2}])
    if (found["same_answer"], found["same_chunk_id"], found["share"]) != (1, 1, 0.5):
        raise RuntimeError("合成データでの確認に失敗: 再現の数え方")
    if ARMS[CONTROL]["source"] != "base" or {spec["source"] for arm, spec in ARMS.items() if arm != CONTROL} != {"hop_sft_r2"} or ARMS[REFERENCE]["reader"] != ARMS[CONTROL]["reader"]:
        raise RuntimeError("合成データでの確認に失敗: 腕の表")


def smoke(out: Path) -> None:
    """The parts above and CV02's checks with a real vLLM start."""
    check_rules()
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", help="one child process; the parent starts these")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv36]" if args.arm is None else f"[cv36:{args.arm}]"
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
            child(args.arm, args.out, work, local_data, weights_root=weights_root, cv31_pack=drive / "data" / "cv31" / CV31_COMMIT, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "cv36" / cv02_job.bundle_commit(), weights_root=weights_root, **paths)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
