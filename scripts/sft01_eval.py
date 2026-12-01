#!/usr/bin/env python3
"""SFT01's evaluation: CV's 500 questions on CV12's hop5 contexts, with each merged model. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft01_eval.py --out {OUT}
    python scripts/sft01_eval.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_SFT01.md. vLLM starts once per process, so every model runs in a fresh child process
(`--arm NAME`, started by this script): first the official model on the first 50 questions against CV12's answers, then
each arm whose merged model scripts/sft01_train.py left in Drive weights/sft01/<arm>/merged/. The prompt, the contexts,
the sampling and [step7.2] and [step8.1] are RUN010's; only GENERATOR's model changes. {OUT} is mirrored to Drive
runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers. The answers stay in the pack, Drive
data/sft01eval/<commit>/. A later run of the same bundle continues from that folder, so scripts/sft01_report.py takes every
run folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
import eda02_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv12_job import RUN  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_common import ARMS, MERGED_DONE, merged_folder  # noqa: E402

# Revision 5: the official model answers all the questions in this run, and the arms are compared with that, not with
# CV12's answers from another run. CV12 is only a check that the pipeline is the same.
BASE = "base"
CONTEXTS = "hop5"
TEMPLATE_PROMPTS = ("合成の問いその一", "合成の問いその二", "合成の問いその三")
RUNNING = {"child": False}  # The parent's heartbeat leaves a running child to the child's own heartbeat.


def model_cell(model: str | None = None) -> str:
    """RUN010's generation-config cell (RUN002's sampling), reading the generator from model when one is given."""
    values = dict(json.loads((ROOT / RUN["config"]).read_text(encoding="utf-8"))["set"][cv02_job.GENERATION_CELL])
    if model is not None:
        values.update({"GENERATOR.model": model, "GENERATOR.revision": None})
    notebook = build({"run_id": "sft01_eval", "set": {cv02_job.GENERATION_CELL: values}}, {"drive_project_colab": "/nonexistent"}, {"generator": "sft01_eval"})
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == cv02_job.GENERATION_CELL)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_merged(source: Path, destination: Path) -> Path:
    """The merged model, read from the local disk rather than Drive. Every file the training recorded must match."""
    done = json.loads((source / MERGED_DONE).read_text(encoding="utf-8"))
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    for name, digest in done["sha256"].items():
        path = destination / name
        if not path.exists() or sha256_of(path) != digest:
            raise RuntimeError(f"統合した重みの {name} が記録と違う")
    return destination


def token_ids(rendered) -> list:
    """apply_chat_template gives a list, a batch of one, or a mapping with input_ids, depending on the version."""
    if hasattr(rendered, "keys") and "input_ids" in rendered:
        rendered = rendered["input_ids"]
    rendered = list(rendered)
    if rendered and isinstance(rendered[0], (list, tuple)):
        rendered = list(rendered[0])
    return [int(token) for token in rendered]


def load_tokenizer(model: str, revision: str | None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, revision=revision)


def template_check(namespace: dict, tokenizer) -> dict:
    """vLLM's own tokens for made-up prompts against the tokenizer the training rendered with. No question goes in."""
    generator = namespace["generator"]
    prompts = [namespace["answer_prompt"](text, [{"chunk_id": 1, "title": "合成の題", "text": "合成の本文"}]) for text in TEMPLATE_PROMPTS]
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    params = [generator.SamplingParams(max_tokens=1, temperature=0.0, presence_penalty=0.0) for _ in prompts]
    thinking = {"enable_thinking": generator.spec["enable_thinking"]}
    outputs = generator.llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs=thinking)
    same = sum(list(output.prompt_token_ids) == token_ids(tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, **thinking))
               for conversation, output in zip(conversations, outputs))
    return {"n": len(prompts), "same": same}


def changed(rows: list, reference: dict) -> dict:
    """How many answers the trained model wrote differently from CV12's base. Counts only."""
    n_changed = sum(row["answer"] != reference[row["q_id"]]["answer"] for row in rows)
    return {"n": len(rows), "n_changed": n_changed, "n_changed_chunk": sum(row["chunk"] != reference[row["q_id"]]["chunk"] for row in rows),
            "share": round(n_changed / len(rows), 4) if rows else None}


def load_facts(generation: list, fetch_bytes) -> dict:
    """JEMHopQA's derivations for the multi questions, for chunk_ok. An error names counts only."""
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    missing = [item["q_id"] for item in generation if item["tier"] == "multi" and item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    return facts


def scored(generation: list, rows: list, contexts: dict, chunks, facts: dict) -> dict:
    """CV04's numbers plus CV19's chunk_ok (revision 4): the card's half_ok reads both."""
    per_question = cv04_job.scored_rows(generation, rows, contexts, chunks)
    for item, row in zip(generation, rows):
        q = item["q_id"]
        fact_chunks = cvset.fact_chunks_in(contexts[q], facts[q], chunks) if item["tier"] == "multi" else None
        per_question[q].update(cvset.chunk_features(row, contexts[q], fact_chunks, per_question[q], None))
    return per_question


def load_saved(cv02_pack: Path, cv12_pack: Path) -> tuple:
    """CV's questions, CV12's hop5 contexts and CV12's hop5 answers. Everything that can fail in seconds."""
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
    return generation, saved[CONTEXTS], found["answers"]


def generate(namespace: dict, cells: dict, items: list, contexts: dict, chunks, run_dir: Path, clock, limit: dict, limit_sec: float) -> tuple:
    namespace["generation_inputs"] = cv04_job.generation_inputs(items, contexts, chunks)
    run_cell(namespace, cells, "step6.2 validate")
    namespace["RUN_DIR"] = str(run_dir)
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    started = clock()
    limit["deadline"] = started + limit_sec
    run_cell(namespace, cells, "step8.1 generation")
    rows = namespace["submission"]
    if [row["q_id"] for row in rows] != [item["q_id"] for item in items]:
        raise RuntimeError(f"{STAGE['name']}: 回答の並びが問題と違う")
    return rows, round(clock() - started)


def child(arm: str, out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, weights_root: Path, retriever: str = "ruri", copy_root: Path = Path("/content"),
          tokenizer_loader=load_tokenizer, fetch_bytes=cv01_job.fetch, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC, clock=time.time) -> None:
    """One model in one process: base on the official model, or an arm on its merged model."""
    STAGE["name"] = f"腕 {arm} の準備"
    generation, contexts, cv12_rows = load_saved(cv02_pack, cv12_pack)
    facts = load_facts(generation, fetch_bytes)
    reference = {row["q_id"]: row for row in cv12_rows}
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    model = None if arm == BASE else str(copy_merged(merged_folder(weights_root, arm), Path(copy_root) / f"sft01_{arm}"))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace(f"sft01eval_{arm}", [retriever], work / arm, local_data)
    cv02_job.check_frozen(cells)
    cell = model_cell(model)
    arm_cells = {"base": cell, arm: cell}
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    cv02_job.resume_cells(namespace, cells, generation)

    STAGE["name"] = f"腕 {arm}"
    namespace["reranker"] = None
    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    spec = {**RUN, "contexts": CONTEXTS, "model": "official" if model is None else arm}
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    generator = namespace["GENERATOR"]
    check = template_check(namespace, tokenizer_loader(generator["model"], generator["revision"]))
    write_json(out / f"template_check_{arm}.json", check)
    log(f"腕 {arm} の chat template の照合:", check)

    chunks = eda01_job.Chunks(namespace["get_chunks"])
    if arm == BASE:
        rows, seconds = generate(namespace, cells, generation, contexts, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
        result = cv03_job.reproduction(rows, cv12_rows)
        write_json(out / "reproduction.json", result)
        log("CV12 の hop5 との照合:", result)
        cv12_job.write_arm(out, "base", {**spec, "source": "this_run"}, config, seconds, generation, scored(generation, rows, contexts, chunks, facts))
    else:
        rows, seconds = generate(namespace, cells, generation, contexts, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
        result = changed(rows, reference)
        write_json(out / f"changed_{arm}.json", result)
        log(f"腕 {arm} で CV12 の base と違う回答:", result)
        cv12_job.write_arm(out, arm, spec, config, seconds, generation, scored(generation, rows, contexts, chunks, facts))
    # Written last: its presence tells a later run that this arm is done.
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(generation), "answers": rows})
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def subprocess_runner(out: Path):
    def run_child(arm: str) -> None:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", arm, "--out", str(out)], check=False)
        if done.returncode != 0:
            raise RuntimeError(f"腕 {arm} の子プロセスが終了コード {done.returncode} で止まった")

    return run_child


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=lambda: RUNNING["child"] or cv02_job.gpu_busy())
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, weights_root: Path, mirror_dest: Path | None = None, pack_dest: Path | None = None, runner=None,
               budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, clock=time.time, trained: tuple = tuple(ARMS)) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    runner = runner or subprocess_runner(out)

    STAGE["name"] = "保存物を読む"
    generation, _, _ = load_saved(cv02_pack, cv12_pack)
    models = [arm for arm in trained if (merged_folder(weights_root, arm) / MERGED_DONE).exists()]
    missing = [arm for arm in trained if arm not in models]
    log("保存物を読んだ: 生成", len(generation), "問 / 統合済みのモデル", models, "/ まだない", missing)

    finished_before = [arm for arm in (BASE, *models) if pack_dest and (Path(pack_dest) / "answers" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in (BASE, *models) if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        RUNNING["child"] = True
        try:
            runner(arm)
        finally:
            RUNNING["child"] = False
        done.append(arm)
        mirror()

    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "missing_models": missing, "complete": not remaining and not missing,
               "n_generation": len(generation), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining, "/ モデルがまだない:", missing)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    if missing:
        log("学習の notebook が統合したモデルを置いたあとで、同じ notebook をもう一度実行すると評価する")
    return summary


def smoke(out: Path) -> None:
    """CV02's checks with a real vLLM start, plus what only this job does. On made-up files."""
    cell = model_cell("/content/sft01_smoke")
    if "'/content/sft01_smoke'" not in cell or "None" not in cell:
        raise RuntimeError("生成の設定に統合したモデルを入れられない")
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "merged"
        source.mkdir()
        (source / "weights.bin").write_bytes(b"made-up")
        (source / MERGED_DONE).write_text(json.dumps({"sha256": {"weights.bin": sha256_of(source / "weights.bin")}}), encoding="utf-8")
        copy_merged(source, Path(folder) / "copy")
        (source / "weights.bin").write_bytes(b"changed")
        try:
            copy_merged(source, Path(folder) / "copy")
        except RuntimeError:
            pass
        else:
            raise RuntimeError("壊れた重みを見逃した")
    if token_ids({"input_ids": [[1, 2]]}) != [1, 2] or token_ids([3]) != [3]:
        raise RuntimeError("chat template のトークンを読めない")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", help="one model in this process; the parent starts these")
    parser.add_argument("--trained", help="the trained arms, comma separated, instead of SFT01's two")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft01eval]" if args.arm is None else f"[sft01eval:{args.arm}]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    paths = {"cv02_pack": drive / "data" / "cv02" / eda01_job.CV02_COMMIT, "cv12_pack": drive / "data" / "cv12" / CV12_COMMIT, "weights_root": drive / "weights" / "sft01"}
    if args.arm is not None:
        local_data = "/content/rag_data"
        stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
        try:
            child(args.arm, args.out, args.out.parent / "work", local_data, **paths)
        finally:
            stop.set()
        return 0
    run(args.out, args.out.parent / "work", mirror_dest=destination, pack_dest=drive / "data" / "sft01eval" / cv02_job.bundle_commit(), **paths,
        **({"trained": tuple(args.trained.split(","))} if args.trained else {}))
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
