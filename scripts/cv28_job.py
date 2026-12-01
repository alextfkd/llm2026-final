#!/usr/bin/env python3
"""CV28: how far RUN023's search rises if the second stage is given the right sub-questions, and how much of that plain Qwen's own queries reach. No generation. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv28_job.py --out {OUT}
    python scripts/cv28_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-09_CV28.md. Every arm answers the current CV's 500 questions and CV24's composed questions.
The right sub-questions are made by rule from JEMHopQA's derivations and CV24's construction, and stay on the Colab VM.
Qwen3.5-0.8B writes its queries once, in a process of its own that ends before the next search.
{OUT} is mirrored to Drive runs/<run_id>/ with numbers keyed by q_id only; the rankings and Qwen's queries stay in Drive data/cv28/<commit>/.
A later run of the same bundle continues from the arms that folder holds.
"""
from __future__ import annotations

import argparse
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
import cv03_job  # noqa: E402
import cv18_job  # noqa: E402
import cv28_worker  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import CELL_PATH, PIPELINE_CELL  # noqa: E402
from cv18_job import LLM_CACHE  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from cv27_job import CV24_GROUP, score_item  # noqa: E402
from make_run_notebook import build  # noqa: E402

RUN023 = json.loads((ROOT / "configs" / "runs" / "run023.json").read_text(encoding="utf-8"))["set"]
RUN023_RETRIEVERS = RUN023["step1.1 config"]["RETRIEVERS"]
REFERENCE = "base"
GIVEN, WRITTEN = "given", "written"
ARMS = {REFERENCE: {"stage": RUN023[PIPELINE_CELL]["SECOND_STAGE"], "slots": 0, "source": None},  # Runs first: the others compare with it.
        "given_add": {"stage": "titles_bridge", "slots": 0, "source": GIVEN},
        "given_r2": {"stage": "titles_bridge", "slots": 2, "source": GIVEN},
        "given_r4": {"stage": "titles_bridge", "slots": 4, "source": GIVEN},
        "written_r2": {"stage": "titles_bridge", "slots": 2, "source": WRITTEN},
        "written_r4": {"stage": "titles_bridge", "slots": 4, "source": WRITTEN}}
RESERVED_ARMS = ("given_r2", "given_r4")
GIVEN_ARMS = ("given_add", *RESERVED_ARMS)
WRITTEN_ARMS = ("written_r2", "written_r4")
ARM_LIMIT_SEC = 150 * 60  # The card's engineering failure.
GIVEN_FILE = "given_queries.json"  # In the work folder, which is not mirrored.
WORKER = ROOT / "scripts" / "cv28_worker.py"
ATTRIBUTE = {"birth_date": "生年月日", "birthplace": "出身地"}


class CachedBm25:
    """Each arm asks BM25 the same questions several times, and it is a walk over a million chunks."""

    def __init__(self, inner) -> None:
        self.inner, self.cache = inner, {}

    def search(self, query: str):
        if query not in self.cache:
            self.cache[query] = self.inner.search(query)
        return self.cache[query]


def arm_cell(arm: str) -> str:
    spec = ARMS[arm]
    reserved = bool(spec["slots"])
    values = {**RUN023[PIPELINE_CELL], "SECOND_STAGE": spec["stage"], "RESERVED_SLOTS": spec["slots"], "RESERVED_FIRST": reserved, "RESERVED_WRITTEN_ONLY": reserved}
    notebook = build({"run_id": f"cv28_{arm}", "set": {PIPELINE_CELL: values}, "replace_cells": {PIPELINE_CELL: CELL_PATH}}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv28_job"}, root=ROOT)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def jem_subs(row: dict) -> list:
    """One sub-question per derivation step: the article and the relation, never the value."""
    subs = []
    for step in row["derivations"]:
        if not (isinstance(step, list) and len(step) >= 3 and isinstance(step[0], str) and isinstance(step[1], str)):
            raise RuntimeError("JEMHopQA の derivations の形が想定と違う")
        subs.append(f"{step[0]}の{step[1]}")
    return list(dict.fromkeys(subs))


def cv24_subs(item: dict, title_of: dict) -> list:
    kind, name = item["kind"].split("×")
    return [f"{title_of[item['gold_bridge'][0]]}の{kind}", f"{title_of[item['gold_answer'][0]]}の{ATTRIBUTE[name]}"]


def given_queries(generation: list, composed: list, rows: list, title_of: dict) -> dict:
    """A one-step question gets no sub-question, so a given arm leaves it as the base arm has it."""
    by_id = {f"cv_jem_{row['qid']}": row for row in rows}
    return {**{item["question"]: jem_subs(by_id[item["q_id"]]) if item["tier"] == "multi" else [] for item in generation}, **{item["question"]: cv24_subs(item, title_of) for item in composed}}


def set_source(namespace: dict, source: str | None, given_command: list, written_command: list | None, cache_path: str) -> None:
    """The prompts are the same for both sources, so only Qwen's own answers may go through the cache."""
    if source == GIVEN:
        namespace["LLM_WORKER_COMMAND"] = given_command
        namespace.pop("LLM_CACHE_PATH", None)
    else:
        namespace["LLM_WORKER_COMMAND"] = written_command
        namespace["LLM_CACHE_PATH"] = cache_path


def run_arm(namespace: dict, arm: str, items: list, generation: list, sets_of: dict, scan: dict, pool: dict, reranker: PairCachedReranker, out: Path, pack: Path, pack_dest: Path | None, clock, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    against = cv18_job.saved_contexts(REFERENCE, pack, pack_dest) if arm != REFERENCE else None
    namespace["reranker"] = reranker
    started = clock()
    deadline = started + limit_sec
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    per_question, ids_of = {}, {}
    for item in items:
        if clock() > deadline:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        pool["ids"] = {}
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = score_item(item, ids, list(pool["ids"]), sets_of, scan, against[item["q_id"]] if against else None)
    namespace["free_gpu"]()
    groups = {**cv03_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in items if item["q_id"].startswith("cv_24c_")]}
    write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": ARMS[arm], "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in items], "groups": groups, "per_question": per_question, "cost": dict(namespace["SECOND_STATS"])})
    write_json(pack / "contexts" / f"{arm}.json", ids_of)
    log(f"腕 {arm}:", len(items), "問 / %d s" % (clock() - started))


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, fetch_bytes=cv01_job.fetch, retrievers: list | None = None, reranker_factory=None, search_stub=None, llm_worker_command: list | None = None, expected_items: int | None = None,
               expected_composed: int = N_COMPOSED, mirror_dest: Path | None = None, pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "contexts").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    check_rules()
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    multi = [item for item in generation if item["tier"] == "multi"]
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    rows: list = []
    for split in ("train", "dev"):
        rows += json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))
    facts = eda02_job.parse_facts(rows)
    missing = [item["q_id"] for item in multi if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    items = [*generation, *composed]
    log("保存物を読んだ:", len(generation), "問 ＋", len(composed), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv28", retrievers or RUN023_RETRIEVERS, work, local_data)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()

    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), generation)
    needed = {step["title"] for item in multi for step in facts[item["q_id"]]}
    _, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed)
    sets_of = {item["q_id"]: eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in multi}
    given = given_queries(generation, composed, rows, scan["title_of"])
    (work / GIVEN_FILE).write_text(json.dumps(given, ensure_ascii=False), encoding="utf-8")
    given_command = [sys.executable, str(WORKER), str(work / GIVEN_FILE)]
    write_json(out / "stage0_counts.json", {"n_generation": len(generation), "n_multi": len(multi), "n_measurable_multi": sum(eda02_job.is_measurable(sets_of[i["q_id"]]) for i in multi), "n_composed": len(composed), "n_given": len(given), "subs_per_question": dict(Counter(str(len(subs)) for subs in given.values()))})

    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
    # Qwen's queries are written once: both written arms read the same provisional top five, and a later run reuses them.
    if pack_dest and (Path(pack_dest) / LLM_CACHE).exists() and not (pack / LLM_CACHE).exists():
        shutil.copyfile(Path(pack_dest) / LLM_CACHE, pack / LLM_CACHE)
    if namespace.get("bm25") is not None:
        namespace["bm25"] = CachedBm25(namespace["bm25"])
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
        set_source(namespace, ARMS[arm]["source"], given_command, llm_worker_command, str(pack / LLM_CACHE))
        run_arm(namespace, arm, items, generation, sets_of, scan, pool, reranker, out, pack, pack_dest, clock, arm_limit_sec)
        done.append(arm)
        mirror()
    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules() -> None:
    """The base arm is RUN023's search by construction; the arms differ from it only as the card says."""
    for arm, spec in ARMS.items():
        cell = arm_cell(arm)
        reserved = bool(spec["slots"])
        wanted = [f"{name} = {value!r}" for name, value in {**RUN023[PIPELINE_CELL], "SECOND_STAGE": spec["stage"], "RESERVED_SLOTS": spec["slots"], "RESERVED_FIRST": reserved, "RESERVED_WRITTEN_ONLY": reserved}.items()]
        for needed in wanted:
            if needed not in cell:
                raise RuntimeError(f"合成データでの確認に失敗: {arm} のセルに {needed} がない")
    if cv28_worker.answers(["資料\n\n質問: 問い"], {"問い": ["甲の乙"]}) != ['{"queries": ["甲の乙"]}']:
        raise RuntimeError("合成データでの確認に失敗: 部分質問の受け渡し")
    if jem_subs({"derivations": [["甲", "関係", ["値"]], ["甲", "関係", ["値"]], ["乙", "別", ["値"]]]}) != ["甲の関係", "乙の別"]:
        raise RuntimeError("合成データでの確認に失敗: 導出からの部分質問")
    if cv24_subs({"kind": "作者×birthplace", "gold_bridge": [1], "gold_answer": [2]}, {1: "甲", 2: "乙"}) != ["甲の作者", "乙の出身地"]:
        raise RuntimeError("合成データでの確認に失敗: CV24 の部分質問")


def smoke(out: Path) -> None:
    """Dependencies, the GPU and the cells, with the LLM started for real: it is the part that can fail after two hours."""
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
    check_rules()
    for arm in ARMS:
        exec(compile(arm_cell(arm), "<cell>", "exec"), cv18_job.smoke_namespace(out))
    namespace = cv18_job.smoke_namespace(out)
    exec(compile(arm_cell(WRITTEN_ARMS[0]), "<cell>", "exec"), namespace)
    outputs = namespace["run_llm_worker"](["架空の質問です。JSON を返してください。"])
    if len(outputs) != 1 or not isinstance(json.loads(outputs[0]).get("queries"), list):
        raise RuntimeError("検索用の LLM の出力が想定と違う")
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv28]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv24_pack=data / "cv24" / CV24_COMMIT, mirror_dest=destination, pack_dest=data / "cv28" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
