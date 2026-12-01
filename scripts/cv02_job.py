#!/usr/bin/env python3
"""CV02: generate answers on the CV set with the official cells, to split the lost points. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv02_job.py --out {OUT}
    python scripts/cv02_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-03_CV02.md. Like CV01 this executes the official cells unchanged and refuses
every path that could reach the real questions. It is not a submission: nothing here goes to Omnicampus.

{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers. Files with
question or answer text stay in the pack, which goes to Drive data/cv02/<commit>/. A later run of the same
bundle continues from that folder, skipping the arms it already finished. Their numbers stay in the earlier
run folder, so scripts/cv02_report.py takes every run folder of the campaign.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cvset  # noqa: E402
from check_run_notebook import BASELINE_META_PATH, BASELINE_PATH, FROZEN_CELLS, cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from make_run_notebook import build  # noqa: E402
from ops_mirror import mirror_tree  # noqa: E402

GENERATION_CELL = "step7.1 generation-config"
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
# In the order they run: the arms the card's decisions need come first. Each reuses a submission's own config.
ARMS = {
    "base": {"config": "configs/runs/run002.json", "contexts": "plain", "temperature": 0.0, "presence_penalty": 0.0},
    "old_sampling": {"config": "configs/runs/run001.json", "contexts": "plain", "temperature": 1.0, "presence_penalty": 2.0},
    "oracle": {"config": "configs/runs/run002.json", "contexts": "oracle", "temperature": 0.0, "presence_penalty": 0.0},
    "prompt_v2": {"config": "configs/runs/run003.json", "contexts": "plain", "temperature": 0.0, "presence_penalty": 0.0},
    "rerank": {"config": "configs/runs/run002.json", "contexts": "rerank", "temperature": 0.0, "presence_penalty": 0.0},
}
ARM_START_BUDGET_SEC = 180 * 60
ARM_LIMIT_SEC = 90 * 60
GPU_BUSY_PERCENT = 5
TESTED_VERSIONS = {"vllm": "0.26.0", "torch": "2.11.0"}  # The official [step1.2] expects these.
PROGRESS_EVERY = 100


def gpu_utilization() -> int | None:
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10)
        return int(done.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def gpu_busy() -> bool:
    """vLLM generates in a process of its own, so this process looks idle while the GPU works."""
    utilization = gpu_utilization()
    return utilization is not None and utilization >= GPU_BUSY_PERCENT


def arm_cell(arm: str) -> str:
    config = json.loads((ROOT / ARMS[arm]["config"]).read_text(encoding="utf-8"))
    notebook = build({"run_id": f"cv02_{arm}", "set": config.get("set", {}), "replace_cells": config.get("replace_cells", {})},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv02_job"})
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == GENERATION_CELL)


def check_frozen(cells: dict) -> None:
    if hashlib.sha256(BASELINE_PATH.read_bytes()).hexdigest() != json.loads(BASELINE_META_PATH.read_text())["clean_sha256"]:
        raise RuntimeError("配布 notebook の写しが記録と違う")
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    official = {cell_name(c): cell_text(c) for c in baseline["cells"] if cell_name(c)}
    for name in FROZEN_CELLS:
        if cells[name] != official[name]:
            raise RuntimeError(f"[{name}] が配布版と違う")


def questions_sha(items: list) -> str:
    return hashlib.sha256("\n".join(item["q_id"] for item in items).encode("utf-8")).hexdigest()


def check_ranks(current: dict, previous_path: Path | None, retriever: str, top: int = 10) -> dict:
    """Compare with CV01's ranking, on the questions both runs have. A difference means the data or code moved."""
    if previous_path is None or not previous_path.exists():
        return {"status": "missing"}
    previous = json.loads(previous_path.read_text(encoding="utf-8")).get(retriever, {})
    common = sorted(set(current) & set(previous))

    def differing(k: int) -> int:
        return sum([c for c, _ in current[q][:k]] != [c for c, _ in previous[q][:k]] for q in common)

    n_diff = differing(top)
    return {"status": "ok", "n_common": len(common), "n_diff_top10": n_diff, "n_diff_top100": differing(100),
            "share_diff_top10": round(n_diff / len(common), 4) if common else None}


def ranked_ids(namespace: dict, question: str) -> list:
    return [context["chunk_id"] for context in namespace["retrieve"](question)]


def prepare(namespace: dict, cells: dict, raw_items: list, sources: dict, retriever: str, reranker_name: str,
            reranker_factory, out: Path, pack: Path, mirror, cv01_ranks: Path | None) -> tuple[list, dict]:
    """Everything before the generator: the question set, the rankings and the contexts of each arm."""
    started = time.time()
    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), raw_items,
                             progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - started)))
    items, counts = cvset.annotate_multi(raw_items, scan)
    generation = cvset.select_generation_items(items)
    n_multi = counts.get("tier:multi", 0)
    n_generation = sum(item["tier"] == "multi" for item in generation)
    log("全チャンクを走査 / %.0f s" % (time.time() - started), "/ multi", n_multi, "/ 生成", len(generation))
    write_json(out / "stage0_counts.json", {
        "sources": sources, "counts": counts, "n_chunks": len(scan["title_of"]), "n_titles": len(scan["titles"]),
        "n_generation": {"all": len(generation), "multi": n_generation},
        "gate": {"retrieval": cvset.gate_for_count(n_multi), "generation": cvset.gate_for_count(n_generation)}})
    write_json(pack / "cv_items.json", items)
    mirror()
    if not generation:
        raise RuntimeError("生成にかける問題が 0 件")

    write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)

    STAGE["name"] = "順位の取得"
    ranks = cv01_job.rank_all(namespace, [retriever], items)
    write_json(pack / "ranks.json", ranks)
    rank_check = check_ranks(ranks[retriever], cv01_ranks, retriever)
    write_json(out / "rank_check.json", rank_check)
    log("CV01 との順位の照合:", rank_check)
    ranking = {item["q_id"]: namespace["fuse"]({retriever: ranks[retriever][item["q_id"]]}) for item in items}
    per_question = {retriever: {item["q_id"]: cvset.score_ranking(ranking[item["q_id"]], item, scan) for item in items}}
    contexts = {"plain": {item["q_id"]: ranked_ids(namespace, item["question"]) for item in generation}}

    STAGE["name"] = "リランカー"
    label = f"{retriever}__{reranker_name}"
    namespace["reranker"] = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"][reranker_name])
    reranked = {}
    for count, item in enumerate(items, 1):
        reranked[item["q_id"]] = ranked_ids(namespace, item["question"])
        if count % PROGRESS_EVERY == 0:
            log("リランカー:", count, "/", len(items), "問")
    namespace["reranker"] = None
    namespace["free_gpu"]()
    per_question[label] = {item["q_id"]: cvset.score_ranking(reranked[item["q_id"]], item, scan, ks=(5, 10)) for item in items}
    contexts["rerank"] = {item["q_id"]: reranked[item["q_id"]] for item in generation}

    STAGE["name"] = "oracle の資料"
    needed = {title for item in generation for title in item["support_norm"]}
    article_chunks: dict = {title: [] for title in needed}
    for chunk_id, title in scan["title_of"].items():
        if title in needed:
            article_chunks[title].append(chunk_id)
    texts: dict = {}

    def text_of(chunk_id: int) -> str:
        if chunk_id not in texts:
            texts[chunk_id] = cvset.normalized_chunk(namespace["get_chunks"]([chunk_id])[0])
        return texts[chunk_id]

    contexts["oracle"] = {}
    for item in generation:
        contexts["oracle"][item["q_id"]] = cvset.oracle_chunk_ids(
            item, ranking[item["q_id"]], article_chunks, scan["postings"],
            lambda chunk_id: any(gold in text_of(chunk_id) for gold in item["gold_norm"]))
    per_question["oracle"] = {item["q_id"]: cvset.score_ranking(contexts["oracle"][item["q_id"]], item, scan, ks=(5, 10))
                              for item in generation}

    strict = [{**item, "tier": "strict"} for item in items if item["strict"]]
    write_json(out / "stage1_retrieval.json", {
        "retriever": retriever, "reranker": label,
        "configs": {config: cvset.summarize(items, scores) for config, scores in per_question.items()},
        "strict": {config: cvset.summarize(strict, scores) for config, scores in per_question.items() if config != "oracle"},
        "seconds": round(time.time() - started)})
    write_json(out / "stage1_per_question.json", per_question)
    # Written last: its presence tells a later run that everything before the generator is done.
    write_json(pack / "contexts.json", {"questions_sha": questions_sha(generation), **contexts})
    mirror()
    return items, contexts


def write_cv_questions(namespace: dict, items: list) -> None:
    # The official [step2.1] reads this file when it exists, so it never asks Hugging Face for the real ones.
    namespace["write_json"](namespace["QUESTIONS_PATH"], [{"q_id": i["q_id"], "question": i["question"]} for i in items])


def check_only_cv_questions(namespace: dict, items: list) -> None:
    outsiders = [q for q in namespace["questions"] if not q["q_id"].startswith("cv_")]
    if outsiders or len(namespace["questions"]) != len(items):
        raise RuntimeError("実行対象が CV の問題だけになっていない")


def load_prepared(pack_dest: Path | None) -> tuple[list, dict] | None:
    if pack_dest is None or not (pack_dest / "contexts.json").exists():
        return None
    items = json.loads((pack_dest / "cv_items.json").read_text(encoding="utf-8"))
    contexts = json.loads((pack_dest / "contexts.json").read_text(encoding="utf-8"))
    if contexts.pop("questions_sha") != questions_sha(cvset.select_generation_items(items)):
        raise RuntimeError("保存した問題の集合が今回の選び方と合わない")
    return items, contexts


def resume_cells(namespace: dict, cells: dict, items: list) -> None:
    """The cells a later run needs when the rankings are already saved: the chunks and free_gpu, no search."""
    write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.2 reranker"):
        run_cell(namespace, cells, name)
    namespace["re"] = re  # [step7.2] uses the import that [step4.1] made.


def start_generator(namespace: dict, cells: dict, arm_cells: dict, clock, limit: dict) -> dict:
    """Start vLLM once. Its sampling settings are per request, so each arm only changes those and the prompt."""
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    run_cell(namespace, {GENERATION_CELL: arm_cells["base"]}, GENERATION_CELL)
    fixed = {key: value for key, value in namespace["GENERATOR"].items() if key not in SAMPLING_KEYS}
    run_cell(namespace, cells, "step7.2 generator")
    generator = namespace["generator"]
    generate = generator.generate

    def bounded(prompts: list, schemas: list) -> list:
        if clock() > limit["deadline"]:
            raise RuntimeError(f"{STAGE['name']}: 1 つの腕の上限を超えた（engineering 失敗）")
        return generate(prompts, schemas)

    generator.generate = bounded  # The official [step8.1] calls it unchanged.
    return fixed


def use_arm(namespace: dict, arm: str, arm_cells: dict, fixed: dict, spec: dict | None = None) -> dict:
    spec_of_arm = spec or ARMS[arm]
    run_cell(namespace, {GENERATION_CELL: arm_cells[arm]}, GENERATION_CELL)
    spec = namespace["GENERATOR"]
    if {key: value for key, value in spec.items() if key not in SAMPLING_KEYS} != fixed:
        raise RuntimeError(f"腕 {arm}: 起動した vLLM と設定が違う")
    for key in ("temperature", "presence_penalty"):
        if spec[key] != spec_of_arm[key]:
            raise RuntimeError(f"腕 {arm}: {key} がカードと違う")
    namespace["generator"].spec = spec
    namespace["generator"].sampling.update({key: spec[key] for key in SAMPLING_KEYS})
    return {"temperature": spec["temperature"], "presence_penalty": spec["presence_penalty"],
            "contexts": spec_of_arm["contexts"], "run_config": spec_of_arm["config"],
            "cell_sha256": hashlib.sha256(arm_cells[arm].encode("utf-8")).hexdigest()}


def run_arm(namespace: dict, cells: dict, arm: str, arm_cells: dict, fixed: dict, generation: list, contexts: dict,
            work: Path, out: Path, pack: Path, clock, limit: dict, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    config = use_arm(namespace, arm, arm_cells, fixed)
    chosen = contexts[ARMS[arm]["contexts"]]
    namespace["generation_inputs"] = [
        {"q_id": item["q_id"], "question": item["question"],
         "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
                      for c in namespace["get_chunks"](chosen[item["q_id"]])]}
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
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": questions_sha(generation), "answers": rows})
    per_question = {}
    for item, row, inputs in zip(generation, rows, namespace["generation_inputs"]):
        by_id = {context["chunk_id"]: context for context in inputs["contexts"]}
        per_question[item["q_id"]] = cvset.score_answer(row["answer"], by_id.get(row["chunk"]), item)
    seconds = round(clock() - started)
    write_json(out / "arms" / f"{arm}.json", {
        "arm": arm, "config": config, "seconds": seconds, "q_ids": q_ids, "per_question": per_question,
        "groups": {group: [i["q_id"] for i in generation if i["type"] == group] for group in cvset.GEN_GROUPS},
        "summary": cvset.summarize(generation, per_question)})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def make_mirror(out: Path, pack: Path, mirror_dest: Path | None, pack_dest: Path | None):
    snapshots = iter(range(10 ** 6))

    def mirror(final: bool = False) -> None:
        """A Drive hiccup must not end hours of work: what failed goes out with the next copy, the last one excepted."""
        try:
            # The notebook is still appending to run.log and copies it at the end. Keep a still copy in case the VM dies first.
            log_path = out / "run.log"
            if log_path.exists():
                (out / "logs").mkdir(exist_ok=True)
                shutil.copyfile(log_path, out / "logs" / f"run_{next(snapshots):03d}.log")
            if mirror_dest:
                mirror_tree(out, mirror_dest, skip=("run.log",))
            if pack_dest:
                mirror_tree(pack, pack_dest)
        except (OSError, RuntimeError) as error:
            if final:
                raise
            log("Drive への複製に失敗。次の複製でやり直す:", type(error).__name__)

    return mirror


def run_stages(out: Path, work: Path, local_data: str, fetch_bytes=cv01_job.fetch, retriever: str = "ruri",
               reranker_name: str = "ruri", reranker_factory=None, mirror_dest: Path | None = None,
               pack_dest: Path | None = None, cv01_ranks: Path | None = None,
               budget_sec: float = ARM_START_BUDGET_SEC, arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = make_mirror(out, pack, mirror_dest, pack_dest)

    fresh_runtime = not os.path.isdir(os.path.join(local_data, "data"))
    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv02", [retriever], work, local_data)
    check_frozen(cells)
    arm_cells = {arm: arm_cell(arm) for arm in ARMS}
    run_cell(namespace, cells, "step1.1 config")

    prepared = load_prepared(pack_dest)
    raw_items, sources = (None, None)
    if prepared is None:
        STAGE["name"] = "CV データの取得"
        raw_items, sources = cv01_job.load_datasets(fetch_bytes)
        log("データを読んだ:", sources)
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "fresh_runtime": fresh_runtime,
                                             "gb": round(cv01_job.folder_gb(local_data), 1), "resumed": prepared is not None})
    mirror()

    if prepared is None:
        items, contexts = prepare(namespace, cells, raw_items, sources, retriever, reranker_name, reranker_factory,
                                  out, pack, mirror, cv01_ranks)
    else:
        items, contexts = prepared
        log("保存した順位と資料を使う:", len(items), "問")
        resume_cells(namespace, cells, items)
    generation = cvset.select_generation_items(items)

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "answers" / f"{arm}.json").exists()]
    todo = [arm for arm in ARMS if arm not in finished_before]
    done, remaining = [], []
    if todo:
        namespace["reranker"] = None
        limit = {"deadline": float("inf")}
        fixed = start_generator(namespace, cells, arm_cells, clock, limit)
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
    """Dependencies, the mechanical steps and a real vLLM start, on made-up rows. Only the model comes from the network."""
    import ahocorasick  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    from huggingface_hub import constants
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    # As [step1.2] does in the real run. is_available() alone touches CUDA without counting as initialized, so vLLM
    # would fork its engine, and a forked process cannot start CUDA again. Initialized, it spawns, as the real run will.
    device = torch.cuda.get_device_name(0)
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    for package, version in TESTED_VERSIONS.items():
        if not importlib.metadata.version(package).startswith(version):
            raise RuntimeError(f"{package} の版が配布版の想定と違う: {importlib.metadata.version(package)}")
    if gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が生成を止めてしまう")
    if os.environ.get("HF_READ_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HF_READ_TOKEN"]

    rows = [{"qid": "a", "type": "compositional", "question": "問", "answer": "答えA",
             "derivations": [["記事1", "r", ["x"]], ["記事2", "r", ["答えA"]]], "page_ids": ["1", "2"],
             "time_dependent": False}]
    items = cvset.parse_jemhopqa(rows, "train")
    chunks = [{"chunk_id": 0, "title": "記事1", "text": "x"}, {"chunk_id": 1, "title": "記事2", "text": "答えA"}]
    scan = cvset.scan_chunks(chunks, items)
    kept, _ = cvset.annotate_multi(items, scan)
    if kept[0]["tier"] != "multi" or not cvset.score_answer("答えA", chunks[1], kept[0])["answer_exact"]:
        raise RuntimeError("合成データでの確認に失敗")

    arm_cells = {arm: arm_cell(arm) for arm in ARMS}
    notebook = build({"run_id": "cv02_smoke"}, {"drive_project_colab": "/nonexistent"}, {"generator": "cv02_job"})
    cells = {cell_name(c): cell_text(c) for c in notebook["cells"] if cell_name(c)}
    check_frozen(cells)

    def write(path: str, value: object) -> None:
        write_json(Path(path), value)

    namespace = {"__name__": "__cv02__", "json": json, "os": os, "re": re, "time": time, "write_json": write,
                 "RUN_DIR": tempfile.mkdtemp(prefix="cv02_smoke_"), "free_gpu": lambda: None, "reranker": None, "bm25": None,
                 "generation_inputs": [{"q_id": f"cv_smoke_{i}", "question": "記事2 に書かれている語は何ですか。",
                                        "contexts": [dict(chunk) for chunk in chunks]} for i in range(2)]}
    limit = {"deadline": float("inf")}
    fixed = start_generator(namespace, cells, arm_cells, time.time, limit)
    for arm in ARMS:
        use_arm(namespace, arm, arm_cells, fixed)
        run_cell(namespace, cells, "step8.1 generation")
        if len(namespace["submission"]) != 2 or not any(isinstance(r["answer"], str) for r in namespace["submission"]):
            raise RuntimeError(f"腕 {arm}: 合成の問題に回答できなかった")
    write_json(out / "smoke_ok.json", {"gpu": device, "gpu_utilization": gpu_utilization()})
    log("煙試験に合格")


PACK_COMMIT_ENV = "LLM2FINAL_PACK_COMMIT"  # For running a job again from another bundle: the folder name its pack is written under and read back from.
PACK_COMMIT_SAID = set()


def bundle_commit() -> str:
    """The folder for a later run of the same bundle to continue from. Another bundle starts clean.

    The jobs after this one read its pack under the name of the bundle that first made it, a name the code holds fixed. A bundle built from
    another commit (the public copy of the repository, say) writes under its own name and the next job does not find the pack. Setting
    LLM2FINAL_PACK_COMMIT to that fixed name makes this job write, and read its own pack, under it. Off unless set: in the experiments a
    job never takes another bundle's pack for its own. The bundle's real commit stays in ops_run.json."""
    named = os.environ.get(PACK_COMMIT_ENV)
    if named:
        if not re.fullmatch(r"[0-9a-f]{12}", named):
            raise RuntimeError(f"engineering 失敗: {PACK_COMMIT_ENV} は 12 桁の 16 進の名前にする（{named!r}）")
        if named not in PACK_COMMIT_SAID:
            PACK_COMMIT_SAID.add(named)
            log(f"{PACK_COMMIT_ENV} = {named}: この job の pack のフォルダ名を、bundle の commit ではなくこの名前にする（やり直し用）")
        return named
    return json.loads((ROOT.parent / "MANIFEST.json").read_text())["commit"][:12]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv02]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = os.environ.get("OPS_MIRROR_DEST")
    mirror_dest = pack_dest = cv01_ranks = None
    if destination:
        mirror_dest = Path(destination)
        data = mirror_dest.parents[1] / "data"
        pack_dest = data / "cv02" / bundle_commit()
        cv01_ranks = data / "cv01" / "ranks.json"
    run(args.out, args.out.parent / "work", mirror_dest=mirror_dest, pack_dest=pack_dest, cv01_ranks=cv01_ranks)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
