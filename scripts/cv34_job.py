#!/usr/bin/env python3
"""CV34: the second stage's phrase as "the question with the first hop's answer put in", against RUN024's phrases and CV28's ceiling. Search only, no generation. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv34_job.py --out {OUT}
    python scripts/cv34_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-12_CV34.md. Six arms answer the current CV's 500 questions and CV24's composed questions, in
this order, on the same search caches: base (RUN023's search), written_r2 (RUN024's form, written again), hop_r2 (the new
second stage titles_hop of src/cells/step5_1_pipeline_second.py, Qwen as distributed), written_gate_r2 (written_r2's
saved phrases, only where hop_r2's mechanical check passed; no LLM), given_r2 (CV28's ceiling) and hop_jem_r2 (the new
form written by sft_jem, copied from Drive weights/sft01/sft_jem/merged/ with its SHA-256 checked, and compared with the
Hugging Face revision configs/derived_models.json names). The search LLM runs in a process of its own that ends before
the next search; each arm has its own LLM cache. {OUT} is mirrored to Drive runs/<run_id>/ with numbers, names and q_ids
only; the rankings, the LLM's outputs, the bridge names and queries stay in Drive data/cv34/<commit>/, which the agent
never reads. A later run of the same bundle continues from the arms that folder holds. An engineering failure stops the
job with its names and counts in failure.json; one confined to hop_jem_r2 leaves the other arms' readings standing.
The lines are in scripts/cv34_report.py.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv03_job  # noqa: E402
import cv18_job  # noqa: E402
import cv28_job  # noqa: E402
import cv28_worker  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import CELL_PATH, PIPELINE_CELL  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from cv27_job import CV24_GROUP, score_item  # noqa: E402
from cv28_worker import QUESTION_MARK  # noqa: E402
from cv31_job import CV28_COMMIT, prompts_by_question, targets_of  # noqa: E402
from cv34_report import (ARM_LIMIT_SEC, ARMS as ARM_NAMES, GATE, GIVEN, HOP, HOP_ARMS, JEM, LOSE, REFERENCE, WIN, WRITTEN, hop_failures, model_failures,  # noqa: E402
                         overall_of, readings, render, side)
from hfupload_job import WEIGHTS, git_blob_sha1, lfs_sha256  # noqa: E402
from make_run_notebook import build  # noqa: E402
from sft01_common import MERGED_DONE, merged_folder  # noqa: E402
from sft01_eval import copy_merged  # noqa: E402

RUN023 = cv28_job.RUN023
RUN024 = json.loads((ROOT / "configs" / "runs" / "run024.json").read_text(encoding="utf-8"))["set"]  # Every arm but base: RUN024's step5.1 but for SECOND_STAGE.
JEM_MODEL = "sft_jem"
JEM_REPO = "tkatsuma/llm2026-final-sft-jem"  # The weights the submissions use.
DERIVED = json.loads((ROOT / "configs" / "derived_models.json").read_text(encoding="utf-8"))
JEM_COPY = "/content/cv34_sft_jem"  # Where the merged copy goes on the VM.
SOURCE_WRITTEN, SOURCE_HOP, SOURCE_GATED, SOURCE_GIVEN = "written", "hop", "gated", "given"
ARMS = {REFERENCE: {"stage": RUN023[PIPELINE_CELL]["SECOND_STAGE"], "slots": 0, "source": None, "writer": None},  # Runs first: the others compare with it.
        WRITTEN: {"stage": "titles_bridge", "slots": 2, "source": SOURCE_WRITTEN, "writer": "qwen"},
        HOP: {"stage": "titles_hop", "slots": 2, "source": SOURCE_HOP, "writer": "qwen"},
        GATE: {"stage": "titles_bridge", "slots": 2, "source": SOURCE_GATED, "writer": None},  # written_r2's saved phrases where hop_r2's check passed.
        GIVEN: {"stage": "titles_bridge", "slots": 2, "source": SOURCE_GIVEN, "writer": None},
        JEM: {"stage": "titles_hop", "slots": 2, "source": SOURCE_HOP, "writer": JEM_MODEL}}
if tuple(ARMS) != ARM_NAMES:
    raise RuntimeError("腕の並びが cv34_report と違う")
EMPTY = '{"queries": []}'  # What written_gate_r2 is given where hop_r2's check failed: no LLM phrase.
GATE_FILE = "written_gate_by_question.json"  # In the pack: question -> written_r2's own output, or EMPTY.
# written_gate_r2 never runs an LLM. Its stand-in answers each prompt by the question after the last QUESTION_MARK, as
# cv28_worker does, so a provisional top 5 that differs from written_r2's (a later run on another VM) cannot stop the arm.
# A question that written_r2 never wrote for stops it, with the kind of error only.
GATE_WORKER = """
import json, sys
by_question_path, spec_path, input_path, output_path = sys.argv[1:5]
by_question = json.load(open(by_question_path, encoding="utf-8"))
prompts = json.load(open(input_path, encoding="utf-8"))
questions = [prompt.rsplit(MARK, 1)[-1] for prompt in prompts]
if any(question not in by_question for question in questions):
    sys.stderr.write("LookupError: written_r2 の出力がない問題\\n")
    sys.exit(3)
json.dump([by_question[question] for question in questions], open(output_path, "w", encoding="utf-8"), ensure_ascii=False)
""".replace("MARK", repr(QUESTION_MARK))
CONTROL3, JEM_RECORD, FAILURE = "control3.json", "jem_model.json", "failure.json"


class ArmFailure(RuntimeError):
    """One of the card's engineering failures, in names and counts."""

    def __init__(self, reasons: list) -> None:
        self.reasons = list(reasons)
        super().__init__(" / ".join(self.reasons))


def cell_values(arm: str, model: str = JEM_COPY) -> dict:
    spec = ARMS[arm]
    reserved = bool(spec["slots"])
    values = {**RUN023[PIPELINE_CELL], "SECOND_STAGE": spec["stage"], "RESERVED_SLOTS": spec["slots"], "RESERVED_FIRST": reserved, "RESERVED_WRITTEN_ONLY": reserved}
    if spec["writer"] == JEM_MODEL:
        values.update({"LLM_SPEC.model": model, "LLM_SPEC.revision": None})  # The rest of LLM_SPEC stays Qwen's.
    return values


def arm_cell(arm: str, model: str = JEM_COPY) -> str:
    notebook = build({"run_id": f"cv34_{arm}", "set": {PIPELINE_CELL: cell_values(arm, model)}, "replace_cells": {PIPELINE_CELL: CELL_PATH}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "cv34_job"}, root=ROOT)
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def cache_name(arm: str) -> str:
    return f"llm_{arm}.json"


def gate_answers(written: dict, passed: set) -> dict:
    """written_gate_r2's outputs by question: written_r2's own where hop_r2's check passed on the question, no phrase elsewhere."""
    return {question: raw if question in passed else EMPTY for question, (_, raw) in prompts_by_question(written).items()}


def gate_command(pack: Path) -> list:
    return [sys.executable, "-c", GATE_WORKER, str(pack / GATE_FILE)]


def set_source(namespace: dict, arm: str, given_command: list, llm_command: list | None, pack: Path) -> None:
    """Each arm's own cache, so no arm reads another's outputs through the cell; the given answers never reach a cache."""
    source = ARMS[arm]["source"]
    namespace.pop("LLM_CACHE_PATH", None)
    namespace["LLM_WORKER_COMMAND"] = None
    if source == SOURCE_GIVEN:
        namespace["LLM_WORKER_COMMAND"] = given_command
    elif source == SOURCE_GATED:
        namespace["LLM_WORKER_COMMAND"] = gate_command(pack)
        namespace["LLM_CACHE_PATH"] = str(pack / cache_name(arm))
    elif source in (SOURCE_WRITTEN, SOURCE_HOP):
        namespace["LLM_WORKER_COMMAND"] = llm_command
        namespace["LLM_CACHE_PATH"] = str(pack / cache_name(arm))


def write_gate_cache(pack: Path, items: list) -> None:
    for name in (cache_name(WRITTEN), f"hop/{HOP}.json"):
        if not (pack / name).exists():
            raise ArmFailure([f"{GATE} に要るものがない: {name}"])
    written = json.loads((pack / cache_name(WRITTEN)).read_text(encoding="utf-8"))
    hop = json.loads((pack / "hop" / f"{HOP}.json").read_text(encoding="utf-8"))
    passed = {item["question"] for item in items if hop[item["q_id"]]["reason"] is None}
    answers = gate_answers(written, passed)
    missing = len({item["question"] for item in items} - set(answers))
    if missing:
        raise ArmFailure([f"{GATE}: {WRITTEN} の出力がない問題が {missing} 問"])
    (pack / GATE_FILE).write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
    (pack / cache_name(GATE)).unlink(missing_ok=True)  # Its prompts are this run's: a cache from an earlier try would add stale ones.


def gate_reads(gated: dict, written: dict) -> dict:
    """How many questions written_gate_r2 read the same five documents for as written_r2 did: counts only."""
    mine, theirs = prompts_by_question(gated), prompts_by_question(written)
    same = sum(mine[question][0] == theirs[question][0] for question in mine if question in theirs)
    return {"n": len(mine), "same_read": same, "differ": len(mine) - same}


def stage_counts(arm: str, items: list, groups: dict, targets: dict, per_question: dict, cache: dict, hop: dict | None, clean, raw_targets: dict | None = None) -> dict:
    """The card's stage counts, as CV31 matched them (the normalized target contained in the normalized text): counts only.

    targets are normalized titles. A hop arm has a bridge name B: said is B containing the title, as CV31's flag_of matches,
    and said_exact B equal to it. A written arm has only its phrases. raw_targets (the compositional titles as JEMHopQA writes
    them, not normalized) give in_query_cv31, CV31's own count, to set beside its 42 of 88.
    """
    by_question = prompts_by_question(cache)
    group_of = {q_id: name for name, members in groups.items() for q_id in members}
    phrases = {name: Counter() for name in groups}
    target_counts = {name: Counter() for name in ("compositional", CV24_GROUP)}
    c1 = Counter()
    for item in items:
        q_id = item["q_id"]
        read_text, raw = by_question.get(item["question"], ("", None))
        record = hop[q_id] if hop is not None else None
        used = ([record["query"]] if record["reason"] is None else []) if record else (clean(raw, item["question"]) if raw is not None else [])
        counts = phrases.setdefault(group_of.get(q_id, "other"), Counter())
        counts["n"] += 1
        counts["with_phrase"] += bool(used)
        if record:
            counts["unreadable"] += record["reason"] == "unreadable"
            counts["truncated"] += record["finish"] == "length"
        if q_id not in targets:
            continue
        target = targets[q_id]
        flag = {"visible": target in cvset.normalize(read_text)}
        written = record["query"] if record else " ".join(used)
        if record:
            bridge = cvset.normalize(record["bridge"])
            flag.update(said=target in bridge, said_exact=bridge == target, gate=record["reason"] is None, in_query=target in cvset.normalize(written))
            flag["used_with_target"] = flag["gate"] and flag["in_query"]
        else:
            flag.update(in_query=target in cvset.normalize(written))
        if raw_targets and q_id in raw_targets:
            flag["in_query_cv31"] = raw_targets[q_id] in cvset.normalize(written)
        found = target_counts["compositional" if q_id in groups["compositional"] else CV24_GROUP]
        found["n"] += 1
        for name, value in flag.items():
            found[name] += int(value)
        if record:
            found["reason:" + str(record["reason"])] += 1
        row = per_question[q_id]
        if q_id in groups["compositional"] and row.get("measurable"):
            hit = int(row["all_facts@10"])
            c1["n"] += 1
            c1["all_facts@10"] += hit
            for name, value in flag.items():
                c1[name] += int(value)
            if record:
                c1["not_said"] += int(not flag["said"])
                c1["said_but_gated_out"] += int(flag["said"] and not flag["gate"])
                c1["gate_not_top10"] += int(flag["gate"] and not hit)
                c1["gate_top10"] += int(flag["gate"] and hit)
            else:
                c1["in_query_top10"] += int(flag["in_query"] and hit)
    return {"targets": {name: dict(counts) for name, counts in target_counts.items()}, "c1_measurable": dict(c1), "phrases": {name: dict(counts) for name, counts in phrases.items()}}


def stage_targets(multi: list, composed: list, facts: dict, title_of) -> tuple:
    """The bridge article each counted question has to reach, normalized like the text it is matched in; and the
    compositional titles as JEMHopQA writes them, which CV31 matched unnormalized (for its 42 of 88)."""
    cv31_targets = {item["q_id"]: targets_of(item, facts)[0] for item in multi if item["type"] == "compositional"}
    targets = {**{q_id: cvset.normalize(title) for q_id, title in cv31_targets.items()},
               **{item["q_id"]: cvset.normalize(title_of[item["gold_answer"][0]]) for item in composed}}
    return targets, cv31_targets


def phrase_match(cache: dict, saved: dict, clean, questions: list) -> dict:
    """Control 3: written_r2's phrases against CV28's saved ones, question by question, as the cell reads them."""
    mine, theirs = prompts_by_question(cache), prompts_by_question(saved)
    same = same_read = missing = 0
    for question in questions:
        if question not in mine or question not in theirs:
            missing += 1
            continue
        same += clean(mine[question][1], question) == clean(theirs[question][1], question)
        same_read += mine[question][0] == theirs[question][0]
    return {"n": len(questions), "same": same, "same_read": same_read, "missing": missing, "share": round(same / len(questions), 4) if questions else None}


def hf_check(api, folder: Path, done: dict, repo: str = JEM_REPO) -> dict:
    """The copy against the files of the Hugging Face revision configs/derived_models.json names: metadata only, nothing downloaded."""
    found = {"repo": repo, "revision": DERIVED[repo]["revision"], "checked": False}
    if api is None:
        found["why"] = "HF_READ_TOKEN がない"
        return found
    try:
        siblings = {sibling.rfilename: sibling for sibling in api.model_info(repo, revision=found["revision"], files_metadata=True).siblings}
    except Exception as error:  # noqa: BLE001  Unreadable is recorded, not fatal: the SHA check against the training's record still holds.
        found["why"] = type(error).__name__
        return found
    same, differ, absent = [], [], []
    for name, digest in sorted(done.get("sha256", {}).items()):
        sibling = siblings.get(name)
        if sibling is None:
            absent.append(name)
            continue
        remote = lfs_sha256(sibling)
        ok = remote == digest if remote else getattr(sibling, "blob_id", None) == git_blob_sha1(folder / name)
        (same if ok else differ).append(name)
    found.update(checked=True, same=same, differ=differ, absent=absent, same_weights=WEIGHTS in same and not differ)
    return found


def prepare_jem(weights_root: Path, copy_root: Path, hf_api, out: Path, pack: Path) -> str:
    """sft_jem's merged copy on the VM's disk, every file against the training's record, as CV31 copies it."""
    STAGE["name"] = "sft_jem を写す"
    source = merged_folder(weights_root, JEM_MODEL)
    if not (source / MERGED_DONE).exists():
        raise ArmFailure([f"統合したモデルがない: {JEM_MODEL}"])
    try:
        local = copy_merged(source, Path(copy_root) / "cv34_sft_jem")
    except RuntimeError:
        raise ArmFailure(["統合したモデルの SHA が記録と違う"]) from None
    done = json.loads((local / MERGED_DONE).read_text(encoding="utf-8"))
    record = {"model": JEM_MODEL, "files_checked": len(done.get("sha256", {})), "hf": hf_check(hf_api, local, done)}
    write_json(out / JEM_RECORD, record)
    write_json(pack / JEM_RECORD, record)
    failures = model_failures(record)
    if failures:
        raise ArmFailure(failures)
    log("sft_jem を写した:", record["files_checked"], "ファイル / Hugging Face と", "同じ" if record["hf"]["checked"] else f"照合できない（{record['hf']['why']}）")
    return str(local)


def run_arm(namespace: dict, arm: str, ctx: dict, out: Path, pack: Path, clock, limit_sec: float) -> None:
    spec = ARMS[arm]
    items = ctx["items"]
    STAGE["name"] = f"腕 {arm}"
    against = cv18_job.saved_contexts(REFERENCE, pack, None) if arm != REFERENCE else None
    namespace["reranker"] = ctx["reranker"]
    started = clock()
    deadline = started + limit_sec
    model = prepare_jem(ctx["weights_root"], ctx["copy_root"], ctx["hf_api"], out, pack) if spec["writer"] == JEM_MODEL else JEM_COPY
    if spec["source"] == SOURCE_GATED:
        write_gate_cache(pack, items)
    set_source(namespace, arm, ctx["given_command"], ctx["llm_command"], pack)
    run_cell(namespace, {PIPELINE_CELL: arm_cell(arm, model)}, PIPELINE_CELL)
    STAGE["name"] = f"腕 {arm}"
    stats = dict(namespace["SECOND_STATS"])
    hop = None
    if arm in HOP_ARMS:
        hop = {item["q_id"]: namespace["SECOND_HOP"][item["question"]] for item in items}
        failures = hop_failures(stats)
        if failures:
            raise ArmFailure(failures)
    per_question, ids_of = {}, {}
    for item in items:
        if clock() > deadline:
            raise ArmFailure(["150 分を超えた"])
        ctx["pool"]["ids"] = {}
        ids = cv02_job.ranked_ids(namespace, item["question"])
        ids_of[item["q_id"]] = ids
        per_question[item["q_id"]] = score_item(item, ids, list(ctx["pool"]["ids"]), ctx["sets_of"], ctx["scan"], against[item["q_id"]] if against else None)
    namespace["free_gpu"]()
    stages = None
    if spec["source"] in (SOURCE_WRITTEN, SOURCE_HOP, SOURCE_GATED):
        cache = json.loads((pack / cache_name(arm)).read_text(encoding="utf-8")) if (pack / cache_name(arm)).exists() else {}
        stages = stage_counts(arm, items, ctx["groups"], ctx["targets"], per_question, cache, hop, namespace["clean_queries"], ctx.get("cv31_targets"))
        if arm == WRITTEN:
            write_control3(cache, namespace["clean_queries"], ctx, out, pack)
    record = {"arm": arm, "spec": dict(spec), "seconds": round(clock() - started), "q_ids": [item["q_id"] for item in items], "groups": ctx["groups"],
              "per_question": per_question, "cost": stats, "stages": stages}
    if spec["source"] == SOURCE_GATED:
        record["gate_read"] = gate_reads(cache, json.loads((pack / cache_name(WRITTEN)).read_text(encoding="utf-8")))
        log(f"腕 {arm}: {WRITTEN} と同じ 5 件を読んだ問題", record["gate_read"]["same_read"], "/", record["gate_read"]["n"])
    write_json(out / "arms" / f"{arm}.json", record)
    write_json(pack / "arms" / f"{arm}.json", record)
    if hop is not None:
        write_json(pack / "hop" / f"{arm}.json", hop)
    write_json(pack / "contexts" / f"{arm}.json", ids_of)  # Written last: its presence tells a later run that this arm is done.
    log(f"腕 {arm}:", len(items), "問 / %d s" % (clock() - started), "/ 語句のある問題", stats.get("n_with_llm_queries"))


def write_control3(cache: dict, clean, ctx: dict, out: Path, pack: Path) -> None:
    saved_path = Path(ctx["cv28_pack"]) / cv18_job.LLM_CACHE if ctx["cv28_pack"] else None
    questions = list(dict.fromkeys(item["question"] for item in ctx["items"]))
    if saved_path is None or not saved_path.exists():
        found = {"n": len(questions), "same": None, "share": None, "why": "CV28 の語句がない"}
    else:
        found = phrase_match(cache, json.loads(saved_path.read_text(encoding="utf-8")), clean, questions)
    write_json(out / CONTROL3, found)
    write_json(pack / CONTROL3, found)
    log("対照 3 の語句:", found.get("same"), "/", found["n"], "問が CV28 と同じ")


def restore(pack: Path, pack_dest: Path | None) -> None:
    """What an earlier run of this bundle left on Drive, so a later run continues from it."""
    if not pack_dest or not Path(pack_dest).exists():
        return
    for source in sorted(Path(pack_dest).rglob("*")):
        target = pack / source.relative_to(pack_dest)
        if source.is_file() and ".conflict-" not in source.name and not source.name.endswith(".partial") and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def finish(out: Path, pack: Path, summary: dict, failure: dict | None) -> dict:
    """Every finished arm's numbers in this run folder, then the readings on all of them."""
    for name in [f"arms/{arm}.json" for arm in ARMS] + [CONTROL3, JEM_RECORD]:
        if (pack / name).exists() and not (out / name).exists():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pack / name, out / name)
    arms = {arm: json.loads((out / "arms" / f"{arm}.json").read_text(encoding="utf-8")) for arm in ARMS if (out / "arms" / f"{arm}.json").exists()}
    failures: dict = {"global": [], "hop_jem": []}
    if failure:
        failures["hop_jem" if failure["arm"] == JEM else "global"] += [f"腕 {failure['arm']}: {why}" for why in failure["reasons"]]
    extras = [json.loads((out / name).read_text(encoding="utf-8")) if (out / name).exists() else None for name in (CONTROL3, JEM_RECORD)]
    read = readings(arms, failures, *extras)
    summary = {**summary, "failure": failure, "overall": {name: found["label"] for name, found in read["overall"].items()}, "writer": read["writer"]["value"]}
    write_json(out / "readings.json", read)
    write_json(out / "summary.json", summary)
    (out / "summary.md").write_text(render(read, summary) + "\n", encoding="utf-8")
    return summary


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, weights_root: Path, cv28_pack: Path | None = None, fetch_bytes=cv01_job.fetch,
               retrievers: list | None = None, reranker_factory=None, search_stub=None, llm_worker_command: list | None = None, expected_items: int | None = None,
               expected_composed: int = N_COMPOSED, mirror_dest: Path | None = None, pack_dest: Path | None = None, copy_root: Path = Path("/content"), hf_api=None,
               budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    (pack / "contexts").mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    check_rules(work)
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
    if not (merged_folder(weights_root, JEM_MODEL) / MERGED_DONE).exists():
        log(f"注意: {JEM_MODEL} の統合したモデルがない。{JEM} だけが engineering 失敗になる")
    log("保存物を読んだ:", len(generation), "問 ＋", len(composed), "問")
    restore(pack, pack_dest)

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv34", retrievers or cv28_job.RUN023_RETRIEVERS, work, local_data)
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
    given = cv28_job.given_queries(generation, composed, rows, scan["title_of"])
    (work / cv28_job.GIVEN_FILE).write_text(json.dumps(given, ensure_ascii=False), encoding="utf-8")
    groups = {**cv03_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}
    targets, cv31_targets = stage_targets(multi, composed, facts, scan["title_of"])
    write_json(out / "stage0_counts.json", {"n_generation": len(generation), "n_multi": len(multi), "n_measurable_multi": sum(eda02_job.is_measurable(sets_of[i["q_id"]]) for i in multi),
                                            "n_composed": len(composed), "n_given": len(given), "n_targets": dict(Counter("compositional" if q.startswith("cv_jem_") else CV24_GROUP for q in targets)),
                                            "groups": {name: len(members) for name, members in groups.items()}})

    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
    if namespace.get("bm25") is not None:
        namespace["bm25"] = cv28_job.CachedBm25(namespace["bm25"])
    pool = {"ids": {}}
    get_chunks = namespace["get_chunks"]

    def watching(chunk_ids):
        pool["ids"].update(dict.fromkeys(chunk_ids))
        return get_chunks(chunk_ids)

    namespace["get_chunks"] = watching
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
    ctx = {"items": items, "groups": groups, "targets": targets, "cv31_targets": cv31_targets, "sets_of": sets_of, "scan": scan, "pool": pool, "reranker": reranker, "weights_root": weights_root,
           "copy_root": copy_root, "hf_api": hf_api, "cv28_pack": cv28_pack, "llm_command": llm_worker_command,
           "given_command": [sys.executable, str(cv28_job.WORKER), str(work / cv28_job.GIVEN_FILE)]}

    finished_before = [arm for arm in ARMS if (pack / "contexts" / f"{arm}.json").exists()]
    done, remaining = [], []
    for arm in (arm for arm in ARMS if arm not in finished_before):
        if clock() - started > budget_sec:
            remaining.append(arm)
            continue
        try:
            run_arm(namespace, arm, ctx, out, pack, clock, arm_limit_sec)
        except Exception as error:
            reasons = error.reasons if isinstance(error, ArmFailure) else [f"例外 {type(error).__name__}（{STAGE['name']}）"]
            failure = {"arm": arm, "reasons": reasons}
            write_json(out / FAILURE, failure)
            log(f"engineering 失敗で止まる: 腕 {arm}:", reasons)
            finish(out, pack, {"done": done, "finished_before": finished_before, "remaining": [a for a in ARMS if a not in finished_before and a not in done],
                               "complete": False, "n_items": len(items), "seconds": round(clock() - started)}, failure)
            mirror()
            raise
        done.append(arm)
        mirror()
    summary = finish(out, pack, {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_items": len(items),
                                 "seconds": round(clock() - started)}, None)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining, "/ 総合:", summary["overall"])
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def check_rules(folder: Path) -> None:
    """The arms differ from RUN023's search only as the card says, and the mechanical parts work on made-up rows."""
    with tempfile.TemporaryDirectory(dir=folder if Path(folder).exists() else None) as tmp:
        cells = {}
        for arm in ARMS:
            namespace = cv18_job.smoke_namespace(Path(tmp))
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(arm_cell(arm), "<cell>", "exec"), namespace)
            cells[arm] = namespace
            spec = ARMS[arm]
            # The card's values, not ARMS's own: base is RUN023, every other arm RUN024 (RESERVED_SLOTS = 2, RESERVED_FIRST, RESERVED_WRITTEN_ONLY) with its stage.
            wanted_values = {**RUN023[PIPELINE_CELL], "RESERVED_FIRST": False, "RESERVED_WRITTEN_ONLY": False} if arm == REFERENCE else {**RUN024[PIPELINE_CELL], "SECOND_STAGE": spec["stage"]}
            for name, value in wanted_values.items():
                if namespace[name] != value:
                    raise RuntimeError(f"合成データでの確認に失敗: {arm} の {name}")
            wanted = dict(cells[REFERENCE]["LLM_SPEC"], model=JEM_COPY, revision=None) if spec["writer"] == JEM_MODEL else cells[REFERENCE]["LLM_SPEC"]
            if namespace["LLM_SPEC"] != wanted or namespace["LLM_MAX_NEW_TOKENS"] != 128:
                raise RuntimeError(f"合成データでの確認に失敗: {arm} の LLM_SPEC")
        hop = cells[HOP]
    if not hop["LLM_PROMPTS"]["hop"].endswith("\n\n資料:\n%s" + QUESTION_MARK + "%s") or "例:" in hop["LLM_PROMPTS"]["hop"]:
        raise RuntimeError("合成データでの確認に失敗: hop のプロンプトの形")
    shown = [{"title": "架空の本", "text": "作者は乙山太郎である。"}]
    cases = {'{"bridge":"乙山太郎","query":"乙山太郎の生年"}': None, '{"bridge":"","query":""}': "no_bridge", '{"bridge":"丙川","query":"丙川の生年"}': "bridge_not_in_contexts",
             '{"bridge":"乙山太郎","query":"作者の生年"}': "query_lacks_bridge", '{"bridge":"乙山 太郎","query":"架空の本の乙山太郎の生年は"}': "query_is_question"}
    for raw, reason in cases.items():
        bridge, query = hop["read_hop"](raw)
        if hop["hop_gate"](bridge, query, "架空の本の乙山太郎の生年は", shown) != reason:
            raise RuntimeError("合成データでの確認に失敗: 機械の確かめ")
    if hop["read_hop"]('{"bridge":"乙山') is not None or hop["read_hop"]('["乙山"]') is not None:
        raise RuntimeError("合成データでの確認に失敗: 読めない JSON")
    if gate_answers({"資料:\n甲" + QUESTION_MARK + "問一": "甲", "資料:\n乙" + QUESTION_MARK + "問二": "乙"}, {"問一"}) != {"問一": "甲", "問二": EMPTY}:
        raise RuntimeError("合成データでの確認に失敗: written_gate_r2 の語句")
    if cv28_worker.answers(["資料\n\n質問: 問い"], {"問い": ["甲の乙"]}) != ['{"queries": ["甲の乙"]}']:
        raise RuntimeError("合成データでの確認に失敗: 部分質問の受け渡し")
    ci = {"n": 58, "diff": 0.05}
    if [side({**ci, "low": 0.0, "high": 0.1}), side({**ci, "low": 0.01, "high": 0.1}), side({**ci, "low": -0.1, "high": -0.01})] != ["flat", WIN, LOSE]:
        raise RuntimeError("合成データでの確認に失敗: 差の表")
    if overall_of(True, True, WIN, "candidate")["label"] != "置き換えは候補" or overall_of(True, False, WIN, "candidate")["label"] != "保留" or overall_of(False, True, WIN, "candidate")["label"] != "判定なし":
        raise RuntimeError("合成データでの確認に失敗: 総合の表")


DRY_CHUNKS = [("架空の本", "架空の本は乙山太郎が書いた。"), ("乙山太郎", "乙山太郎は 1900 年に生まれた架空の作家である。"), ("丙", "無関係の本文。")]
DRY_QUESTION = "架空の本の作者の生年は"
DRY_WORKER = """
import json, sys
spec_path, input_path, output_path = sys.argv[1:4]
spec = json.load(open(spec_path, encoding="utf-8"))
prompts = json.load(open(input_path, encoding="utf-8"))
hop = '"bridge"' in json.dumps(spec["schema"])
if spec.get("record_finish"):
    json.dump(["stop" for _ in prompts], open(output_path + ".finish", "w", encoding="utf-8"))
answer = '{"bridge":"乙山太郎","query":"乙山太郎の生年"}' if hop else '{"queries":["乙山太郎"]}'
json.dump([answer for _ in prompts], open(output_path, "w", encoding="utf-8"), ensure_ascii=False)
"""


def dry_namespace(folder: Path, arm: str, command: list) -> dict:
    """The arm's cell on a made-up corpus of three chunks and one made-up question, with a stand-in LLM."""
    chunks = {i: {"chunk_id": i, "title": title, "text": text} for i, (title, text) in enumerate(DRY_CHUNKS)}
    (folder / "chunks-000.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in chunks.values()) + "\n", encoding="utf-8")
    namespace = {**cv18_job.smoke_namespace(folder), "RETRIEVERS": ["ruri"], "DENSE_NAMES": ["ruri"], "DENSE_RESULTS": {"ruri": {DRY_QUESTION: [(0, 1.0), (2, 0.5)]}},
                 "CHUNK_FILES": ["chunks-000.jsonl"], "N_CHUNKS": len(chunks), "get_chunks": lambda ids: [chunks[i] for i in ids], "TARGET_QUESTIONS": [{"q_id": "cv_dry", "question": DRY_QUESTION}],
                 "search_dense_index": lambda name, queries: {query: [(1, 1.0)] for query in queries}, "LLM_WORKER_COMMAND": command}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(arm_cell(arm), "<cell>", "exec"), namespace)
    return namespace


def dry_run(folder: Path) -> dict:
    """hop_r2's cell end to end on made-up rows: the reading, the check, the one phrase, the reserved slot. Returns counts only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dry_worker.py").write_text(DRY_WORKER, encoding="utf-8")
    command = [sys.executable, str(folder / "dry_worker.py")]
    namespace = dry_namespace(folder, HOP, command)
    record = namespace["SECOND_HOP"][DRY_QUESTION]
    plan = namespace["SECOND_PLANS"][DRY_QUESTION]
    contexts = namespace["retrieve"](DRY_QUESTION)
    stats = namespace["SECOND_STATS"]
    if record["reason"] is not None or "乙山太郎の生年" not in plan or record["shown"][:1] != [0] or stats["n_with_llm_queries"] != 1 or stats["n_hop_truncated"] != 0:
        raise RuntimeError("合成データでの確認に失敗: hop_r2 のセル")
    if contexts[0]["chunk_id"] != 1:
        raise RuntimeError("合成データでの確認に失敗: 問いの予約枠")
    base = dry_namespace(folder, REFERENCE, command)
    if [c["chunk_id"] for c in base["retrieve"](DRY_QUESTION)] == [c["chunk_id"] for c in contexts]:
        raise RuntimeError("合成データでの確認に失敗: hop_r2 と base が同じ")
    return {"n_with_llm_queries": stats["n_with_llm_queries"], "n_contexts": len(contexts)}


def smoke(out: Path) -> None:
    """Dependencies, the rules, the cells, a dry run with a stand-in LLM, the new schema with the LLM started for real, then CV02's checks with a real vLLM start."""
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
    check_rules(out)
    log("合成データでの試走:", dry_run(out / "dry"))
    namespace = cv18_job.smoke_namespace(out)
    exec(compile(arm_cell(HOP), "<cell>", "exec"), namespace)
    finish_of: dict = {}
    prompt = namespace["LLM_PROMPTS"]["hop"] % ("架空の本\n架空の本は乙山太郎が書いた。", "架空の本の作者の生年は")
    outputs = namespace["run_llm_worker"]([prompt], namespace["HOP_SCHEMA"], finish_of)
    if len(outputs) != 1 or namespace["read_hop"](outputs[0]) is None or finish_of.get(prompt) not in ("stop", "length"):
        raise RuntimeError("検索用の LLM の出力が新しい形と違う")
    log("新しい形の出力を読めた / 終わり方:", finish_of.get(prompt))
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv34]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        try:
            smoke(args.out)
        finally:
            stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    data = drive / "data"
    hf_api = None
    if os.environ.get("HF_READ_TOKEN"):
        from huggingface_hub import HfApi
        hf_api = HfApi(token=os.environ["HF_READ_TOKEN"])
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv24_pack=data / "cv24" / CV24_COMMIT, cv28_pack=data / "cv28" / CV28_COMMIT,
        weights_root=drive / "weights" / "sft01", mirror_dest=destination, pack_dest=data / "cv34" / cv02_job.bundle_commit(), hf_api=hf_api)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
