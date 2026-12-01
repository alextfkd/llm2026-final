#!/usr/bin/env python3
"""CV31: which part of RUN024 the reader feels. CV28's saved contexts, sft_jem as the reader, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv31_job.py --out {OUT}
    python scripts/cv31_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-09_CV31.md. One child process puts the saved contexts in the order the original question ranks them and
reads, from what Qwen read and wrote in CV28, whether the right bridge was in sight; each arm then runs in a process of its own, as in
scripts/sft01_eval.py. {OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id; the answers stay in Drive data/cv31/<commit>/.
A later run of the same bundle continues from the arms that folder holds.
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
import cv18_job  # noqa: E402
import cv21_gen  # noqa: E402
import cv28_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv18_job import LLM_CACHE  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv28_worker import QUESTION_MARK  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import copy_merged, generate, load_facts, model_cell, scored  # noqa: E402

READER = "sft_jem"
CV28_COMMIT = "6ea0eaf4b8de"  # The run that saved the contexts and Qwen's queries.
BASE = "base"
SOURCES = ("written_r2", "given_r2")
PREPARE = "prepare"
ARMS = {BASE: {"source": BASE, "rank_order": False},  # Runs first: the given arms check their NIILC answers against it.
        "written_sel": {"source": "written_r2", "rank_order": True},
        "written_first": {"source": "written_r2", "rank_order": False},
        "given_sel": {"source": "given_r2", "rank_order": True},
        "given_first": {"source": "given_r2", "rank_order": False}}
GIVEN_ARMS = ("given_sel", "given_first")
ORDERS, FLAGS, CHECK = "orders.json", "bridge_flags.json", "contexts_check.json"
RUNNING = {"child": False}


def rank_order(question: str, ids: list, chunks, reranker) -> list:
    """The contexts in the order the original question ranks them: the reranker's reading and its tie break, as [step5.1] has them."""
    rows = [chunks(chunk_id) for chunk_id in ids]
    scores = reranker.score(question, [f"{row['title']}\n{row['text']}" for row in rows])
    return [ids[index] for index in sorted(range(len(ids)), key=lambda index: (-scores[index], ids[index]))]


def arm_contexts(arm: str, contexts: dict, orders: dict) -> dict:
    spec = ARMS[arm]
    return orders[spec["source"]] if spec["rank_order"] else contexts[spec["source"]]


def order_numbers(saved: dict, ordered: dict, q_ids: list) -> dict:
    return {"n": len(q_ids), "same_set": sum(set(saved[q]) == set(ordered[q]) for q in q_ids), "order_differs": sum(saved[q] != ordered[q] for q in q_ids)}


def niilc_numbers(given: dict, ordered: dict, base: dict, q_ids: list) -> dict:
    """A one-step question gets no sub-question in CV28, so the given arms must show it what base shows it."""
    return {"n": len(q_ids), "saved_same_as_base": sum(given[q] == base[q] for q in q_ids), "ordered_same_as_base": sum(ordered[q] == base[q] for q in q_ids)}


def prompts_by_question(cache: dict) -> dict:
    """question -> (what Qwen read, what it wrote), from CV28's saved calls."""
    found = {}
    for prompt, raw in cache.items():
        head, question = prompt.rsplit(QUESTION_MARK, 1)
        found[question] = (head.split("資料:\n", 1)[-1], raw)
    return found


def targets_of(item: dict, facts: dict) -> list:
    """The article a question has to reach: the bridge for a composed question, both articles for a comparison."""
    steps = facts[item["q_id"]]
    return [steps[-1]["title"]] if item["type"] == "compositional" else list(dict.fromkeys(step["title"] for step in steps))


def flag_of(targets: list, read: str, queries: list) -> dict:
    shown, written = cvset.normalize(read), cvset.normalize(" ".join(queries))
    return {"visible": int(all(target in shown for target in targets)), "written": int(all(target in written for target in targets)), "n_queries": len(queries)}


def bridge_flags(generation: list, composed: list, cache: dict, facts: dict, title_of, clean) -> dict:
    by_question = prompts_by_question(cache)
    flags = {}
    for item in [item for item in generation if item["tier"] == "multi"]:
        read, raw = by_question[item["question"]]
        flags[item["q_id"]] = flag_of(targets_of(item, facts), read, clean(raw, item["question"]))
    for item in composed:
        read, raw = by_question[item["question"]]
        flags[item["q_id"]] = flag_of([cvset.normalize(title_of(item["gold_answer"][0]))], read, clean(raw, item["question"]))
    return flags


def query_cleaner(folder: Path):
    """The cell's own reading of what Qwen wrote."""
    namespace = cv18_job.smoke_namespace(folder)
    exec(compile(cv28_job.arm_cell("written_r2"), "<cell>", "exec"), namespace)
    return namespace["clean_queries"]


def load_saved(cv02_pack: Path, cv24_pack: Path, cv28_pack: Path, expected_items: int | None = None, expected_composed: int = N_COMPOSED) -> tuple:
    """Everything that can fail in seconds: the questions and CV28's contexts for each of them."""
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    items = [*generation, *composed]
    contexts = {}
    for source in (BASE, *SOURCES):
        path = Path(cv28_pack) / "contexts" / f"{source}.json"
        if not path.exists():
            raise RuntimeError(f"CV28 の資料がない: {source}")
        contexts[source] = json.loads(path.read_text(encoding="utf-8"))
        missing = [item["q_id"] for item in items if item["q_id"] not in contexts[source]]
        if missing:
            raise RuntimeError(f"CV28 の資料に {source} の問題が {len(missing)} 問ない")
    return generation, composed, items, contexts


def start_namespace(name: str, work: Path, local_data: str, retriever: str, items: list) -> tuple:
    sys.modules["google.colab"] = None  # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    cells, namespace = cv01_job.official_namespace(name, [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for cell in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, cell)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    cv02_job.resume_cells(namespace, cells, items)
    return cells, namespace


def prepare(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv28_pack: Path, retriever: str = "ruri", reranker_factory=None, fetch_bytes=cv01_job.fetch, **expected) -> None:
    """The saved contexts in the original question's order, and what Qwen had in sight. The reranker's process ends before the reader's starts."""
    STAGE["name"] = "表示順と橋の確認"
    generation, composed, items, contexts = load_saved(cv02_pack, cv24_pack, cv28_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    cache = json.loads((Path(cv28_pack) / LLM_CACHE).read_text(encoding="utf-8"))
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    _, namespace = start_namespace("cv31_prepare", work / PREPARE, local_data, retriever, items)
    reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    q_ids = [item["q_id"] for item in items]
    niilc = [item["q_id"] for item in generation if item["tier"] == "niilc"]
    orders = {source: {item["q_id"]: rank_order(item["question"], contexts[source][item["q_id"]], chunks, reranker) for item in items} for source in SOURCES}
    check = {source: order_numbers(contexts[source], orders[source], q_ids) for source in SOURCES}
    check["given_niilc"] = niilc_numbers(contexts["given_r2"], orders["given_r2"], contexts[BASE], niilc)
    flags = bridge_flags(generation, composed, cache, facts, lambda chunk_id: chunks(chunk_id)["title"], query_cleaner(work))
    write_json(out / CHECK, check)
    write_json(out / FLAGS, flags)
    write_json(pack / ORDERS, orders)  # Written last: its presence tells a later run that this step is done.
    log("表示順の確認:", check)


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv28_pack: Path, weights_root: Path, retriever: str = "ruri", copy_root: Path = Path("/content"), fetch_bytes=cv01_job.fetch,
          arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time, **expected) -> None:
    """One arm in one process: the same reader on the arm's contexts."""
    STAGE["name"] = f"腕 {arm} の準備"
    generation, composed, items, contexts = load_saved(cv02_pack, cv24_pack, cv28_pack, **expected)
    facts = load_facts(generation, fetch_bytes)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    orders = json.loads((pack / ORDERS).read_text(encoding="utf-8"))
    ids_of = arm_contexts(arm, contexts, orders)
    model = str(copy_merged(merged_folder(weights_root, READER), Path(copy_root) / f"cv31_{READER}"))
    cells, namespace = start_namespace(f"cv31_{arm}", work / arm, local_data, retriever, items)
    cell = model_cell(model)
    arm_cells = {"base": cell, arm: cell}

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**cv12_job.RUN, "contexts": ARMS[arm]["source"], "model": READER, "rank_order": ARMS[arm]["rank_order"]}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, seconds = generate(namespace, cells, items, ids_of, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
    n_generation = len(generation)
    per_question = scored(generation, rows[:n_generation], ids_of, chunks, facts)
    for item, row in zip(composed, rows[n_generation:]):
        found = cv21_gen.scored(item, row, ids_of[item["q_id"]], chunks)
        per_question[item["q_id"]] = {**found, "chunk_ok": found["chunk_gold_answer"]}
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": spec, "generation": config, "seconds": seconds, "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question})
    if arm in GIVEN_ARMS:
        reference = {row["q_id"]: row for row in json.loads((pack / "answers" / f"{BASE}.json").read_text(encoding="utf-8"))["answers"]}
        niilc = {item["q_id"] for item in generation if item["tier"] == "niilc"}
        same = [row["answer"] == reference[row["q_id"]]["answer"] for row in rows if row["q_id"] in niilc]
        write_json(out / f"same_as_base_{arm}.json", {"n": len(same), "same_answer": sum(same), "share": round(sum(same) / len(same), 4) if same else None})
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def subprocess_runner(out: Path):
    def run_child(arm: str) -> None:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", arm, "--out", str(out)], check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{arm} の子プロセスが終了コード {done.returncode} で止まった")

    return run_child


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=lambda: RUNNING["child"] or cv02_job.gpu_busy())
    try:
        return run_stages(out, work, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, cv02_pack: Path, cv24_pack: Path, cv28_pack: Path, weights_root: Path, mirror_dest: Path | None = None, pack_dest: Path | None = None, runner=None,
               budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, clock=time.time, **expected) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "answers").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    runner = runner or subprocess_runner(out)

    STAGE["name"] = "保存物を読む"
    _, _, items, _ = load_saved(cv02_pack, cv24_pack, cv28_pack, **expected)
    if not (merged_folder(weights_root, READER) / MERGED_DONE).exists():
        raise RuntimeError(f"統合したモデルがない: {READER}")
    log("保存物を読んだ:", len(items), "問")

    # What an earlier run of this bundle left: the children read these from the local pack.
    for name in (ORDERS, *(f"answers/{arm}.json" for arm in ARMS)):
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

    if not (pack / ORDERS).exists():
        in_child(PREPARE)
    finished_before = [arm for arm in ARMS if (pack / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        in_child(arm)
        done.append(arm)
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules(folder: Path) -> None:
    """The parts of this job on made-up rows."""
    class Scores:
        def score(self, query, passages):
            return [0.1, 0.9, 0.5][:len(passages)]

    text = {i: {"title": "甲", "text": "本文"} for i in (1, 2, 3)}
    if rank_order("問い", [1, 2, 3], text.__getitem__, Scores()) != [2, 3, 1]:
        raise RuntimeError("合成データでの確認に失敗: 表示順")
    read, raw = prompts_by_question({"指示\n\n資料:\n乙\n本文\n\n質問: 問い": '{"queries":["乙の出身"]}'})["問い"]
    if flag_of(["乙"], read, query_cleaner(folder)(raw, "問い")) != {"visible": 1, "written": 1, "n_queries": 1}:
        raise RuntimeError("合成データでの確認に失敗: 橋の確認")


def smoke(out: Path) -> None:
    """The parts above and CV02's checks with a real vLLM start."""
    check_rules(out)
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", help="one child process; the parent starts these")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv31]" if args.arm is None else f"[cv31:{args.arm}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    paths = {"cv02_pack": drive / "data" / "cv02" / eda01_job.CV02_COMMIT, "cv24_pack": drive / "data" / "cv24" / CV24_COMMIT, "cv28_pack": drive / "data" / "cv28" / CV28_COMMIT}
    weights_root = drive / "weights" / "sft01"
    if args.arm is not None:
        local_data = "/content/rag_data"
        work = args.out.parent / "work"
        stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
        try:
            if args.arm == PREPARE:
                prepare(args.out, work, local_data, **paths)
            else:
                child(args.arm, args.out, work, local_data, weights_root=weights_root, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "cv31" / cv02_job.bundle_commit(), weights_root=weights_root, **paths)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
