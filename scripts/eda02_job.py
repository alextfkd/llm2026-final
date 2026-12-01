#!/usr/bin/env python3
"""EDA02: judge retrieval by the chunks that hold the evidence facts. No GPU, no new generation, no LLM judge.

Usage (from the generated notebook):
    python scripts/eda02_job.py --out {OUT}
    python scripts/eda02_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-04_EDA02.md. JEMHopQA's derivations name the facts each question rests on, and a chunk
counts when it belongs to the fact's article and its body holds one of the fact's values: plain string matching on
Colab. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, means and q_id-keyed numbers. The generated
answers are not read at all: their scores come from the numbers CV02 and CV03 already wrote.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cvset  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from eda01_job import ARTICLE_CAPS, CV02_COMMIT, CV02_RUN, read_json  # noqa: E402
from ops_mirror import mirror_tree  # noqa: E402

CV03_COMMIT = "43d0b5cc6ed7"
RANKING_KS = (5, 10, 20, 50, 100)
CONTEXT_KS = (5, 10)
VALUE_LEN_BUCKETS = ((1, 2), (3, 4), (5, 10 ** 6))
CV03_ARMS = ("base", "cap2", "cap3", "rerank_cap2", "rerank_cap3")
# CV02's arms in the card, each with the contexts it was given.
CV02_ARMS = {"base": "plain", "oracle": "oracle", "prompt_v2": "plain", "rerank": "rerank"}
MIN_MEASURABLE_SHARE = 0.5
MIN_MEASURABLE_QUESTIONS = 100
ARTICLE_GAP = 0.10
MIN_EXACT_RETRIEVAL_FIRST = 0.50
MIN_EXACT_BOTH = 0.30
MIN_QUESTIONS_FOR_EXACT = 30
MAX_CAP_DIFF_SHARE = 0.01


def parse_facts(rows: list) -> dict:
    """q_id -> the facts of its derivations, normalized. An error names types only, never the text."""
    facts = {}
    for index, row in enumerate(rows):
        steps = []
        for step in row["derivations"]:
            valid = (isinstance(step, list) and len(step) >= 3 and isinstance(step[0], str) and isinstance(step[2], list)
                     and all(isinstance(value, str) for value in step[2]))
            if not valid:
                shape = [type(part).__name__ for part in step] if isinstance(step, list) else type(step).__name__
                raise ValueError(f"JEMHopQA row {index}: derivations の形が想定と違う: {shape}")
            steps.append({"title": cvset.normalize(step[0]),
                          "values": [value for value in (cvset.normalize(raw) for raw in step[2]) if value]})
        facts[f"cv_jem_{row['qid']}"] = steps
    return facts


def read_corpus(chunks, needed: set, progress=None, progress_every: int = 100_000) -> tuple[dict, dict, dict]:
    """One pass over the chunks: every chunk's article, and the bodies of the articles the facts name."""
    title_of: dict = {}
    interned: dict = {}
    article_chunks: dict = {title: [] for title in needed}
    bodies: dict = {}
    for count, chunk in enumerate(chunks, 1):
        if progress and count % progress_every == 0:
            progress(count)
        title = cvset.normalize(chunk["title"])
        title = interned.setdefault(title, title)
        title_of[chunk["chunk_id"]] = title
        if title in article_chunks:
            article_chunks[title].append(chunk["chunk_id"])
            bodies[chunk["chunk_id"]] = cvset.normalize(chunk["text"])
    return title_of, article_chunks, bodies


def fact_chunk_sets(steps: list, article_chunks: dict, bodies: dict) -> list:
    """For each fact, the chunks of its article whose body holds one of its values. Titles are not looked at."""
    return [{chunk_id for chunk_id in article_chunks.get(step["title"], [])
             if any(value in bodies[chunk_id] for value in step["values"])} for step in steps]


def is_measurable(sets: list) -> bool:
    return bool(sets) and all(sets)


def fact_scores(ids: list, sets: list, ks: tuple) -> dict:
    scores = {}
    for k in ks:
        top = set(ids[:k])
        hits = [bool(top & chunk_set) for chunk_set in sets]
        scores[f"all_facts@{k}"] = int(all(hits))
        scores[f"any_fact@{k}"] = int(any(hits))
    union = set().union(*sets) if sets else set()
    scores["fact_chunks@10"] = len(set(ids[:10]) & union)
    return scores


def both_articles(ids: list, item: dict, title_of: dict, k: int) -> int:
    found = {title_of.get(chunk_id) for chunk_id in ids[:k]}
    return int(all(title in found for title in item["support_norm"]))


def best_ranks(ids: list, sets: list) -> list:
    return [next((rank for rank, chunk_id in enumerate(ids, 1) if chunk_id in chunk_set), None) for chunk_set in sets]


def capped_ids(ids: list, title_of: dict, cap: int, top_k: int = 10) -> list:
    counts: dict = {}
    kept = []
    for chunk_id in ids:
        title = title_of[chunk_id]
        if counts.get(title, 0) < cap:
            counts[title] = counts.get(title, 0) + 1
            kept.append(chunk_id)
        if len(kept) == top_k:
            break
    return kept


def mean(values: list) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def groups_of(items: list) -> dict:
    return {"multi": items, "comparison": [i for i in items if i["type"] == "comparison"],
            "compositional": [i for i in items if i["type"] == "compositional"]}


def score_contexts(items: list, ids_of: dict, sets_of: dict, title_of: dict, ks: tuple) -> dict:
    """q_id -> the metrics for one set of contexts, on the measurable questions it covers."""
    scores = {}
    for item in items:
        q_id = item["q_id"]
        if q_id in ids_of and is_measurable(sets_of[q_id]):
            scores[q_id] = {**fact_scores(ids_of[q_id], sets_of[q_id], ks),
                            **{f"both_articles@{k}": both_articles(ids_of[q_id], item, title_of, k) for k in ks}}
    return scores


def table_of(items: list, scores: dict, plain: dict | None) -> dict:
    """Means per group, with the paired difference from plain retrieval when there is one to compare with."""
    table = {}
    for name, members in groups_of(items).items():
        ids = [item["q_id"] for item in members if item["q_id"] in scores]
        if not ids:
            continue
        table[name] = {"n": len(ids), **{metric: mean([scores[q][metric] for q in ids]) for metric in sorted(scores[ids[0]])}}
        if plain is not None:
            table[name]["all_facts@10_vs_ruri"] = cvset.paired_ci([scores[q]["all_facts@10"] for q in ids], [plain[q]["all_facts@10"] for q in ids])
            table[name]["both_articles@10_vs_ruri"] = cvset.paired_ci([scores[q]["both_articles@10"] for q in ids], [plain[q]["both_articles@10"] for q in ids])
    return table


def rank_summary(items: list, sets_of: dict, ranked_of: dict) -> dict:
    summary = {}
    for name, members in groups_of(items).items():
        ranks = [best_ranks(ranked_of[i["q_id"]], sets_of[i["q_id"]]) for i in members if is_measurable(sets_of[i["q_id"]])]
        if ranks:
            found = [[rank for rank in row if rank is not None] for row in ranks]
            first = [min(row) for row in found if row]
            last = [max(row) for row, whole in zip(found, ranks) if len(row) == len(whole)]
            summary[name] = {"n": len(ranks), "median_first_fact_rank": statistics.median(first) if first else None,
                             "median_last_fact_rank": statistics.median(last) if last else None,
                             "share_all_facts_in_top100": mean([int(None not in row) for row in ranks])}
    return summary


def value_len_table(items: list, facts: dict, sets_of: dict, plain: dict) -> dict:
    """How short the values are: a short value can match a chunk by chance."""
    table = {}
    for low, high in VALUE_LEN_BUCKETS:
        rows = [item["q_id"] for item in items if facts[item["q_id"]] and any(step["values"] for step in facts[item["q_id"]])
                and low <= min(len(value) for step in facts[item["q_id"]] for value in step["values"]) <= high]
        measured = [q for q in rows if q in plain]
        table[f"{low}-{high}" if high < 10 ** 6 else f"{low}+"] = {
            "n": len(rows), "n_measurable": len(measured),
            "all_facts@10": mean([plain[q]["all_facts@10"] for q in measured]),
            "both_articles@10": mean([plain[q]["both_articles@10"] for q in measured])}
    return table


def split_by_facts(items: list, ids_of: dict, sets_of: dict, per_question: dict) -> dict:
    """The answers on questions whose contexts hold all the facts, against those that do not."""
    result = {}
    for name, members in groups_of(items).items():
        rows = {"with_all_facts": [], "without_all_facts": []}
        for item in members:
            q_id = item["q_id"]
            if q_id in ids_of and q_id in per_question and is_measurable(sets_of[q_id]):
                holds = fact_scores(ids_of[q_id], sets_of[q_id], (10,))["all_facts@10"]
                rows["with_all_facts" if holds else "without_all_facts"].append(per_question[q_id])
        result[name] = {side: {"n": len(found), **{metric: mean([row[metric] for row in found])
                                                   for metric in ("answer_exact", "answer_contains", "abstain")}}
                        for side, found in rows.items()}
    return result


def read_results(result: dict, ok: bool) -> dict:
    """The card's reading rules, applied as written. Void when a check failed: the values stay for looking into it."""
    n = result["n"]
    share = n["measurable"] / n["multi"] if n["multi"] else 0
    plain = result["retrieval"]["ruri"].get("multi", {})
    gap = None
    if plain:
        gap = round(plain["both_articles@10"] - plain["all_facts@10"], 4)
    arms = [name for name, table in result["retrieval"].items()
            if name != "ruri" and table.get("multi", {}).get("all_facts@10_vs_ruri", {}).get("low") is not None
            and table["multi"]["all_facts@10_vs_ruri"]["low"] > 0]
    base = result["facts_and_answers"].get("cv03_base") or result["facts_and_answers"].get("cv02_base") or {}
    source = "cv03_base" if "cv03_base" in result["facts_and_answers"] else "cv02_base"
    holding = base.get("multi", {}).get("with_all_facts", {"n": 0, "answer_exact": None})
    exact = holding["answer_exact"]
    if holding["n"] < MIN_QUESTIONS_FOR_EXACT or exact is None:
        next_step = "not_enough_questions"
    elif exact >= MIN_EXACT_RETRIEVAL_FIRST:
        next_step = "retrieval_first"
    else:
        next_step = "both" if exact >= MIN_EXACT_BOTH else "generation_first"
    return {"void": not ok, "measurable_share": round(share, 4), "n_measurable": n["measurable"],
            "ruler": "candidate_primary" if share >= MIN_MEASURABLE_SHARE else "reference_only",
            "large_differences_only": n["measurable"] < MIN_MEASURABLE_QUESTIONS,
            "article_minus_fact": gap, "article_metric_flatters": gap is not None and gap >= ARTICLE_GAP,
            "arms_raising_facts": arms, "exact_with_all_facts": exact, "exact_source": source, "n_with_all_facts": holding["n"],
            "next_step": next_step}


def analyse(items: list, facts: dict, ranked_of: dict, cv02_contexts: dict, cv03_contexts: dict | None, cv02_arms: dict, cv03_arms: dict,
            title_of: dict, article_chunks: dict, bodies: dict) -> tuple[dict, dict, dict]:
    sets_of = {item["q_id"]: fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in items}
    plain = score_contexts(items, ranked_of, sets_of, title_of, RANKING_KS)
    retrieval = {"ruri": table_of(items, plain, None)}
    ids_by_name: dict = {"ruri": ranked_of}
    for cap in ARTICLE_CAPS:
        ids_by_name[f"estimate_cap{cap}"] = {q: capped_ids(ids, title_of, cap) for q, ids in ranked_of.items()}
    ids_by_name["cv02_rerank"] = cv02_contexts["rerank"]
    ids_by_name["cv02_oracle"] = cv02_contexts["oracle"]
    for arm in CV03_ARMS[1:]:
        if cv03_contexts and arm in cv03_contexts:
            ids_by_name[arm] = cv03_contexts[arm]
    for name, ids_of in ids_by_name.items():
        if name != "ruri":
            retrieval[name] = table_of(items, score_contexts(items, ids_of, sets_of, title_of, CONTEXT_KS), plain)

    answers = {}
    for arm, contexts_name in CV02_ARMS.items():
        if arm in cv02_arms:
            answers[f"cv02_{arm}"] = split_by_facts(items, cv02_contexts[contexts_name], sets_of, cv02_arms[arm])
    for arm in CV03_ARMS:
        if cv03_contexts and arm in cv03_contexts and arm in cv03_arms:
            answers[f"cv03_{arm}"] = split_by_facts(items, cv03_contexts[arm], sets_of, cv03_arms[arm])

    result = {
        "n": {"multi": len(items), "measurable": sum(is_measurable(sets_of[item["q_id"]]) for item in items),
              **{f"measurable/{name}": sum(is_measurable(sets_of[item["q_id"]]) for item in members)
                 for name, members in groups_of(items).items() if name != "multi"},
              **{f"all/{name}": len(members) for name, members in groups_of(items).items() if name != "multi"}},
        "retrieval": retrieval, "fact_ranks": rank_summary(items, sets_of, ranked_of),
        "by_value_length": value_len_table(items, facts, sets_of, plain), "facts_and_answers": answers,
        "cv03": {"contexts": sorted(cv03_contexts) if cv03_contexts else [], "arms": sorted(cv03_arms)}}

    features = {}
    for item in items:
        q_id = item["q_id"]
        values = [len(value) for step in facts[q_id] for value in step["values"]]
        features[q_id] = {"measurable": is_measurable(sets_of[q_id]), "n_facts": len(facts[q_id]), "min_value_len": min(values) if values else None,
                          "fact_best_rank": best_ranks(ranked_of[q_id], sets_of[q_id]),
                          "fact_chunks_in_corpus": [len(chunk_set) for chunk_set in sets_of[q_id]],
                          "contexts": {name: fact_scores(ids_of[q_id], sets_of[q_id], CONTEXT_KS)
                                       for name, ids_of in ids_by_name.items() if q_id in ids_of}}
    return result, features, ids_by_name


def check_against_records(items: list, ranked_of: dict, title_of: dict, recorded: dict, ids_by_name: dict) -> dict:
    """Zero differences say this job reads CV02's rankings and CV03's cap the way those jobs did."""
    ranking = sum(both_articles(ranked_of[item["q_id"]], item, title_of, 10) != recorded[item["q_id"]]["both_articles@10"] for item in items)
    caps = {}
    for arm, cap in (("cap2", 2), ("cap3", 3)):
        if arm in ids_by_name:
            common = [q for q in ids_by_name[arm] if q in ranked_of]
            differing = sum(ids_by_name[arm][q] != ids_by_name[f"estimate_cap{cap}"][q] for q in common)
            caps[arm] = {"n": len(common), "n_differ": differing, "share": round(differing / len(common), 4) if common else None}
    ok = ranking == 0 and all(row["share"] is None or row["share"] <= MAX_CAP_DIFF_SHARE for row in caps.values())
    return {"both_articles_mismatches": ranking, "caps_against_estimate": caps, "ok": ok}


def load_cv03(cv03_pack: Path | None, runs_root: Path) -> tuple[dict | None, dict]:
    """CV03's contexts and numbers if it got that far. A later run folder replaces an arm an earlier one also has."""
    contexts = None
    if cv03_pack is not None and (cv03_pack / "contexts.json").exists():
        contexts = read_json(cv03_pack / "contexts.json")
        contexts.pop("questions_sha")
    arms = {}
    for run in sorted(runs_root.glob("cv03_*")):
        for arm in CV03_ARMS:
            path = run / "arms" / f"{arm}.json"
            if path.exists():
                arms[arm] = read_json(path)["per_question"]
    return contexts, arms


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv02_run: Path, cv03_pack: Path | None = None,
               fetch_bytes=cv01_job.fetch, mirror_dest: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    all_items, cv02_contexts = prepared
    if any(not item["q_id"].startswith("cv_") for item in all_items):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    items = [item for item in all_items if item["tier"] == "multi"]
    stage1 = read_json(cv02_run / "stage1_retrieval.json")
    retriever = stage1["retriever"]
    recorded = read_json(cv02_run / "stage1_per_question.json")[retriever]
    ranked_of = {q: [chunk_id for chunk_id, _ in rows] for q, rows in read_json(cv02_pack / "ranks.json")[retriever].items()}
    cv02_arms = {arm: read_json(cv02_run / "arms" / f"{arm}.json")["per_question"] for arm in CV02_ARMS}
    cv03_contexts, cv03_arms = load_cv03(cv03_pack, cv02_run.parent)
    log("CV03 の資料:", sorted(cv03_contexts) if cv03_contexts else "なし", "/ CV03 の腕:", sorted(cv03_arms))
    facts = {}
    for split in ("train", "dev"):
        facts.update(parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    missing = [item["q_id"] for item in items if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    log("derivations を読んだ:", len(items), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("eda02", [retriever], work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download

    STAGE["name"] = "全チャンクの走査"
    needed = {step["title"] for item in items for step in facts[item["q_id"]]}
    title_of, article_chunks, bodies = read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed,
                                                   progress=lambda count: log("走査中:", count, "チャンク"))
    STAGE["name"] = "事実の集計"
    result, features, ids_by_name = analyse(items, facts, ranked_of, cv02_contexts, cv03_contexts, cv02_arms, cv03_arms,
                                            title_of, article_chunks, bodies)
    result["checks"] = check_against_records(items, ranked_of, title_of, recorded, ids_by_name)
    result["readings"] = read_results(result, result["checks"]["ok"])
    write_json(out / "eda02.json", result)
    write_json(out / "features" / "facts.json", features)
    if mirror_dest:
        mirror_tree(out, mirror_dest, skip=("run.log",))
    log("照合:", result["checks"])
    log("読み方:", result["readings"])
    return result


def smoke(out: Path) -> None:
    """Dependencies and the mechanical steps on made-up rows. No network, no real data."""
    from huggingface_hub import constants
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    rows = [{"qid": "a", "derivations": [["記事1", "r", ["値1"]], ["記事2", "r", ["値2"]]]}]
    facts = parse_facts(rows)["cv_jem_a"]
    corpus = [{"chunk_id": 0, "title": "記事1", "text": "値1"}, {"chunk_id": 1, "title": "記事2", "text": "別"}]
    title_of, article_chunks, bodies = read_corpus(corpus, {"記事1", "記事2"})
    sets = fact_chunk_sets(facts, article_chunks, bodies)
    if [len(chunk_set) for chunk_set in sets] != [1, 0] or is_measurable(sets) or title_of[1] != "記事2":
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"ok": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[eda02]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / CV02_COMMIT, cv02_run=destination.parent / CV02_RUN,
        cv03_pack=data / "cv03" / CV03_COMMIT, mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
