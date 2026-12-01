#!/usr/bin/env python3
"""CV15: hand the reader contexts that hold every fact, from the same candidates. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv15_job.py --out {OUT}
    python scripts/cv15_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_CV15.md. It searches hop5 and expand10 again as CV14 does, on the measurable multi
questions only, puts the facts their top ten miss into CV12's contexts, and generates with RUN010's settings. hop5 and
expand10 themselves are CV12's saved answers. The facts choose these contexts, so nothing here belongs in a submission
notebook. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics, labels and q_id-keyed numbers. The
chunk ids and the answers stay in the pack, Drive data/cv15/<commit>/. A later run of the same bundle continues from that
folder, so scripts/cv15_report.py takes every run folder.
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
import cv04_job  # noqa: E402
import cv12_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import CAP, PIPELINE_CELL, check_against_cv05  # noqa: E402
from cv12_job import CV09_COMMIT, RUN, TEMPLATE_MARGIN, fit_contexts, official_token_counter  # noqa: E402
from cv14_job import arm_cell  # noqa: E402

CV12_COMMIT = "865354e98078"
TOP_K = 10
POOLS = ("hop5", "expand10")
KINDS = ("complete", "missed", "not_coverable")
# A reference runs before the arms that compare with it: the pools are CV12's saved answers.
ARMS = {
    "oracle_hop5": {**RUN, "contexts": "oracle_hop5", "pool": "hop5", "against": "hop5"},
    "facts_hop5": {**RUN, "contexts": "facts_hop5", "pool": "hop5", "against": "oracle_hop5"},
    "oracle_expand10": {**RUN, "contexts": "oracle_expand10", "pool": "expand10", "against": "expand10"},
}


def covering_set(base: list, order: list, sets: list, title_of: dict, score_of: dict, cap: int = CAP, top_k: int = TOP_K) -> list | None:
    """Chunks that hold every fact, at most cap from an article and top_k in all. None when there are none.

    CV14's oracle@10 search, made to name what it found. It tries the chunks of base first, then the higher scores.
    """
    in_base = {chunk_id: rank for rank, chunk_id in enumerate(base)}
    pool = set(order) | set(base)

    def preference(chunk_id) -> tuple:
        return (chunk_id not in in_base, in_base.get(chunk_id, 0), -score_of.get(chunk_id, float("-inf")), chunk_id)

    choices = [sorted(pool & chunk_set, key=preference) for chunk_set in sets]
    if not all(choices):
        return None

    def place(index: int, chosen: list, counts: dict) -> list | None:
        if index == len(choices):
            return chosen
        if set(chosen).intersection(choices[index]):
            return place(index + 1, chosen, counts)
        if len(chosen) == top_k:
            return None
        for chunk_id in choices[index]:
            title = title_of[chunk_id]
            if counts.get(title, 0) < cap:
                found = place(index + 1, [*chosen, chunk_id], {**counts, title: counts.get(title, 0) + 1})
                if found is not None:
                    return found
        return None

    return place(0, [], {})


def contexts_of(base: list, order: list, sets: list, title_of: dict, score_of: dict) -> tuple:
    """The card's kind of one question, its oracle contexts and its facts-only contexts.

    Only a missed question that can be covered changes its ten: the facts go in, the lowest of the rest go out. The order
    is the reranker's score.
    """
    chosen = covering_set(base, order, sets, title_of, score_of)
    if chosen is None:
        return "not_coverable", list(base), list(base)

    def by_score(ids: list) -> list:
        position = {chunk_id: rank for rank, chunk_id in enumerate(dict.fromkeys([*base, *order]))}
        return sorted(ids, key=lambda chunk_id: (-score_of.get(chunk_id, float("-inf")), position.get(chunk_id, len(position))))

    facts = by_score(chosen)
    if all(set(base) & chunk_set for chunk_set in sets):
        return "complete", list(base), facts
    kept, counts = list(chosen), Counter(title_of[chunk_id] for chunk_id in chosen)
    target = min(TOP_K, max(len(base), len(chosen)))
    for chunk_id in [*base, *order]:
        if len(kept) >= target:
            break
        title = title_of[chunk_id]
        if chunk_id not in kept and counts[title] < CAP:
            kept.append(chunk_id)
            counts[title] += 1
    return "missed", by_score(kept), facts


def covered(ids: list, sets: list) -> int:
    return int(all(set(ids) & chunk_set for chunk_set in sets))


def reproduction(rows: list, reference: dict, ids_of: dict, base_of: dict) -> dict:
    """The questions whose contexts did not change must get CV12's answers again, at temperature 0."""
    same = [row for row in rows if ids_of[row["q_id"]] == base_of[row["q_id"]]]
    same_answer = sum(row["answer"] == reference[row["q_id"]]["answer"] for row in same)
    return {"n": len(same), "same_answer": same_answer, "same_chunk": sum(row["chunk"] == reference[row["q_id"]]["chunk"] for row in same),
            "share_same_answer": round(same_answer / len(same), 4) if same else None}


def search_contexts(namespace: dict, cells: dict, multi: list, sets_of: dict, title_of: dict, base_of: dict, cv09_pack: Path, reranker_factory, search_stub, out: Path) -> dict:
    """hop5 and expand10 searched again for their candidates and scores. Their top ten must be CV09's."""
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    if search_stub is not None:
        namespace["search_dense_index"] = search_stub
    else:
        namespace["search_dense_index"], _ = cached_search(namespace["search_dense_index"])
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
    namespace["reranker"] = reranker
    contexts = {}
    for pool in POOLS:
        STAGE["name"] = f"{pool} の候補"
        started = time.time()
        run_cell(namespace, {PIPELINE_CELL: arm_cell(pool)}, PIPELINE_CELL)
        STAGE["name"] = f"{pool} の候補"
        tops = {}
        for item in multi:
            q, question = item["q_id"], item["question"]
            tops[q] = cv02_job.ranked_ids(namespace, question)
            order = [c["chunk_id"] for c in namespace["final_ranking"](question)[0]]
            score_of = {c["chunk_id"]: score for c, score in namespace["scored_contexts"](question, order)}
            kind, oracle, facts = contexts_of(base_of[pool][q], order, sets_of[q], title_of, score_of)
            contexts.setdefault(f"kind_{pool}", {})[q] = kind
            contexts.setdefault(f"oracle_{pool}", {})[q] = oracle
            if pool == "hop5":
                contexts.setdefault("facts_hop5", {})[q] = facts
        check = check_against_cv05(pool, tops, cv09_pack)
        write_json(out / f"cv09_check_{pool}.json", check)
        log(f"{pool} の候補 / %.0f s" % (time.time() - started), "CV09 との照合:", check, {"requested_pairs": reranker.requested, "scored_pairs": reranker.scored})
    # The generator needs the GPU. Nothing below searches.
    namespace["reranker"] = None
    reranker.model = None
    namespace["free_gpu"]()
    return contexts


def labels_of(multi: list, contexts: dict, base_of: dict, sets_of: dict) -> dict:
    """Numbers and labels only: what each question's contexts became, and whether they hold every fact."""
    found = {}
    for pool in POOLS:
        rows = {}
        for item in multi:
            q = item["q_id"]
            oracle = contexts[f"oracle_{pool}"][q]
            row = {"kind": contexts[f"kind_{pool}"][q], "changed": int(oracle != base_of[pool][q]), "n_contexts": len(oracle), "all_facts": covered(oracle, sets_of[q])}
            if pool == "hop5":
                row.update(n_facts=len(contexts["facts_hop5"][q]), facts_all_facts=covered(contexts["facts_hop5"][q], sets_of[q]))
            rows[q] = row
        found[pool] = rows
    return found


def prepare(namespace: dict, cells: dict, generation: list, multi: list, sets_of: dict, scan: dict, saved: dict, saved_answers: dict, cv09_pack: Path, arm_cells: dict,
            reranker_factory, search_stub, count_tokens, out: Path, pack: Path, mirror) -> dict:
    """The contexts of every arm, and hop5 and expand10 from CV12's saved answers."""
    base_of = {pool: {item["q_id"]: saved[pool][item["q_id"]] for item in multi} for pool in POOLS}
    write_json(out / "contexts_check.json", {pool: check_against_cv05(pool, base_of[pool], cv09_pack) for pool in POOLS})
    contexts = search_contexts(namespace, cells, multi, sets_of, scan["title_of"], base_of, cv09_pack, reranker_factory, search_stub, out)

    STAGE["name"] = "入力の長さの確認"
    run_cell(namespace, {cv02_job.GENERATION_CELL: arm_cells["base"]}, cv02_job.GENERATION_CELL)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    spec = namespace["GENERATOR"]
    limit = spec["max_model_len"] - spec["max_new_tokens"] - TEMPLATE_MARGIN

    def render(question: str, ids: list) -> str:
        return namespace["answer_prompt"](question, [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids])

    counter = count_tokens or official_token_counter(namespace)
    lengths = {}
    for arm in ARMS:
        contexts[arm], lengths[arm] = fit_contexts(contexts[arm], multi, render, counter, limit)
    write_json(out / "prompt_lengths.json", {"limit": limit, **lengths})
    log("入力の長さ:", lengths)
    for pool, rows in labels_of(multi, contexts, base_of, sets_of).items():
        write_json(out / "oracle" / f"{pool}.json", rows)
        log(f"{pool} の問題の種類:", dict(Counter(row["kind"] for row in rows.values())))
    for pool in POOLS:
        rows = [saved_answers[pool][item["q_id"]] for item in multi]
        cv12_job.write_arm(out, pool, {**RUN, "contexts": pool, "source": "cv12"}, {"source": "cv12"}, 0, multi, cv04_job.scored_rows(multi, rows, base_of[pool], chunks))
    # Written last: its presence tells a later run that everything before the generator is done.
    write_json(pack / "contexts.json", {"questions_sha": cv02_job.questions_sha(multi), "q_ids": [item["q_id"] for item in multi], **base_of,
                                        **{arm: contexts[arm] for arm in ARMS}})
    mirror()
    return {**base_of, **{arm: contexts[arm] for arm in ARMS}}


def load_saved(pack_dest: Path | None, generation: list) -> tuple | None:
    """What an earlier run of the same bundle left before the generator: the questions it measured and their contexts."""
    if pack_dest is None or not (pack_dest / "contexts.json").exists():
        return None
    contexts = json.loads((pack_dest / "contexts.json").read_text(encoding="utf-8"))
    wanted = set(contexts.pop("q_ids"))
    multi = [item for item in generation if item["q_id"] in wanted]
    if contexts.pop("questions_sha") != cv02_job.questions_sha(multi):
        raise RuntimeError("保存した問題の集合が今回の選び方と合わない")
    return multi, contexts


def run_arm(namespace: dict, cells: dict, arm: str, arm_cells: dict, fixed: dict, multi: list, contexts: dict, saved_answers: dict, work: Path, out: Path, pack: Path, clock, limit: dict, limit_sec: float) -> None:
    STAGE["name"] = f"腕 {arm}"
    spec = ARMS[arm]
    config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, spec)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    ids_of = contexts[spec["contexts"]]
    namespace["generation_inputs"] = cv04_job.generation_inputs(multi, ids_of, chunks)
    run_cell(namespace, cells, "step6.2 validate")
    namespace["RUN_DIR"] = str(work / "arms" / arm)
    os.makedirs(namespace["RUN_DIR"], exist_ok=True)
    started = clock()
    limit["deadline"] = started + limit_sec
    run_cell(namespace, cells, "step8.1 generation")
    STAGE["name"] = f"腕 {arm}"
    rows = namespace["submission"]
    if [row["q_id"] for row in rows] != [item["q_id"] for item in multi]:
        raise RuntimeError(f"腕 {arm}: 回答の並びが問題と違う")
    write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(multi), "answers": rows})
    if spec["against"] in POOLS:
        write_json(out / f"reproduction_{arm}.json", reproduction(rows, saved_answers[spec["against"]], ids_of, contexts[spec["against"]]))
    seconds = round(clock() - started)
    cv12_job.write_arm(out, arm, spec, config, seconds, multi, cv04_job.scored_rows(multi, rows, ids_of, chunks))
    log(f"腕 {arm}:", len(rows), "問 / %d s" % seconds)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv09_pack: Path, cv12_pack: Path, fetch_bytes=cv01_job.fetch, retriever: str = "ruri", reranker_factory=None, search_stub=None,
               count_tokens=None, mirror_dest: Path | None = None, pack_dest: Path | None = None, budget_sec: float = cv02_job.ARM_START_BUDGET_SEC, arm_limit_sec: float = cv02_job.ARM_LIMIT_SEC,
               clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    if not all((cv09_pack / "contexts" / f"{pool}.json").exists() for pool in POOLS):
        raise RuntimeError("CV09 の保存物がない")
    saved_answers = {}
    for pool in POOLS:
        path = cv12_pack / "answers" / f"{pool}.json"
        if not path.exists():
            raise RuntimeError("CV12 の回答がない")
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["questions_sha"] != cv02_job.questions_sha(generation):
            raise RuntimeError("CV12 の問題の集合と違う")
        saved_answers[pool] = {row["q_id"]: row for row in found["answers"]}
    saved = cv03_job.load_contexts(cv12_pack, generation)
    if saved is None:
        raise RuntimeError("CV12 の資料がない")
    resumed = load_saved(pack_dest, generation)
    facts: dict = {}
    if resumed is None:
        for split in ("train", "dev"):
            facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
        missing = [item["q_id"] for item in generation if item["tier"] == "multi" and item["q_id"] not in facts]
        if missing:
            raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    log("保存物を読んだ: 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv15", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    base_cell = cv02_job.arm_cell("base")
    arm_cells = {"base": base_cell, **{arm: base_cell for arm in ARMS}}
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "gb": round(cv01_job.folder_gb(local_data), 1), "resumed": resumed is not None})
    mirror()

    if resumed is None:
        STAGE["name"] = "全チャンクの走査"
        scan_started = time.time()
        multi_all = [item for item in generation if item["tier"] == "multi"]
        scan = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), generation,
                                 progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - scan_started)))
        needed = {step["title"] for item in multi_all for step in facts[item["q_id"]]}
        _, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed)
        sets_of = {item["q_id"]: eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in multi_all}
        multi = [item for item in multi_all if eda02_job.is_measurable(sets_of[item["q_id"]])]
        write_json(out / "stage0_counts.json", {"n_generation": len(generation), "n_multi": len(multi_all),
                                                "n_measurable": {"multi": len(multi), **{kind: sum(item["type"] == kind for item in multi) for kind in ("comparison", "compositional")}}})
        cv02_job.write_cv_questions(namespace, generation)
        run_cell(namespace, cells, "step2.1 data")
        cv02_job.check_only_cv_questions(namespace, generation)
        contexts = prepare(namespace, cells, generation, multi, sets_of, scan, saved, saved_answers, cv09_pack, arm_cells, reranker_factory, search_stub, count_tokens, out, pack, mirror)
    else:
        multi, contexts = resumed
        log("保存した資料を使う:", len(multi), "問")
        cv02_job.resume_cells(namespace, cells, generation)

    finished_before = [arm for arm in ARMS if pack_dest and (pack_dest / "answers" / f"{arm}.json").exists()]
    todo = [arm for arm in ARMS if arm not in finished_before]
    done, remaining = [], []
    if todo:
        namespace["reranker"] = None
        limit = {"deadline": float("inf")}
        fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
        for arm in todo:
            if clock() - started > budget_sec:
                remaining.append(arm)
                continue
            run_arm(namespace, cells, arm, arm_cells, fixed, multi, contexts, saved_answers, work, out, pack, clock, limit, arm_limit_sec)
            done.append(arm)
            mirror()

    summary = {"done": done, "finished_before": finished_before, "remaining": remaining, "complete": not remaining, "n_generation": len(multi), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("完了した腕:", done, "/ 残り:", remaining)
    if remaining:
        log("残りの腕がある。同じ notebook をもう一度実行すると続きから始まる")
    return summary


def smoke(out: Path) -> None:
    """CV02's checks with a real vLLM start, plus what only this job does. On made-up rows."""
    for pool in POOLS:
        arm_cell(pool)
    titles = {1: "甲", 2: "甲", 3: "乙", 4: "丙"}
    kind, oracle, facts = contexts_of([1, 2, 3], [1, 2, 3, 4], [{1}, {4}], titles, {1: 3.0, 2: 2.0, 3: 1.0, 4: 0.5})
    if (kind, oracle, facts) != ("missed", [1, 2, 4], [1, 4]):
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv15]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv09_pack=data / "cv09" / CV09_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT,
        mirror_dest=destination, pack_dest=data / "cv15" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
