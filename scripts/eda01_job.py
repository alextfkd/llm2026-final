#!/usr/bin/env python3
"""EDA01: where the generator's answers go wrong, from what CV02 saved. No GPU and no new generation.

Usage (from the generated notebook):
    python scripts/eda01_job.py --out {OUT}
    python scripts/eda01_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-04_EDA01.md. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts and
means. The rows stay in Drive data/cv02/<commit>/, read here on Colab, and nothing here copies them out.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cvset  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from ops_mirror import mirror_tree  # noqa: E402

CV02_COMMIT = "262a61b10eef"
CV02_RUN = "cv02_20261104T000410Z"
TOP_K = 10
ARTICLE_CAPS = (1, 2, 3, 5)
GOLD_BUCKETS = ("1", "2", "3", "4-5", "6-10", "none")
LOSS_CATEGORIES = ("retrieval_short", "abstain", "wording", "wrong_pick", "outside_contexts")
BIAS_SHARE = 0.6
BIAS_MARGIN = 0.1
CLOSE_LOSSES = 0.05


class Chunks:
    """The official get_chunks with its results kept, since the same chunks come up for every arm."""

    def __init__(self, get_chunks) -> None:
        self.get_chunks = get_chunks
        self.raw: dict = {}
        self.normalized_text: dict = {}
        self.titles: dict = {}

    def __call__(self, chunk_id: int) -> dict:
        if chunk_id not in self.raw:
            self.raw[chunk_id] = self.get_chunks([chunk_id])[0]
        return self.raw[chunk_id]

    def title(self, chunk_id: int) -> str:
        if chunk_id not in self.titles:
            self.titles[chunk_id] = cvset.normalize(self(chunk_id)["title"])
        return self.titles[chunk_id]

    def text(self, chunk_id: int) -> str:
        if chunk_id not in self.normalized_text:
            self.normalized_text[chunk_id] = cvset.normalized_chunk(self(chunk_id))
        return self.normalized_text[chunk_id]


def groups_of(items: list) -> dict:
    multi = [item for item in items if item["tier"] == "multi"]
    found = {"multi": multi, **{group: [item for item in items if item["type"] == group] for group in cvset.GEN_GROUPS}}
    return {name: rows for name, rows in found.items() if rows}


def mean(values: list) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def occupancy_row(item: dict, ids: list, chunks: Chunks) -> dict:
    counts = Counter(chunks.title(chunk_id) for chunk_id in ids)
    row = {"n_chunks": len(ids), "n_articles": len(counts), "top_article_chunks": max(counts.values(), default=0)}
    if item["support_norm"]:
        found = [title for title in item["support_norm"] if title in counts]
        row["n_support_found"] = len(found)
        row["support_chunks"] = sum(counts[title] for title in found)
        row["other_chunks"] = len(ids) - row["support_chunks"]
    return row


def averaged(rows: list) -> dict:
    keys = sorted({key for row in rows for key in row})
    return {"n": len(rows), **{key: mean([row[key] for row in rows if key in row]) for key in keys}}


def occupancy_table(items: list, ids_of: dict, chunks: Chunks) -> dict:
    table = {}
    for name, members in groups_of(items).items():
        rows = [occupancy_row(item, ids_of[item["q_id"]], chunks) for item in members]
        table[name] = averaged(rows)
        if any("n_support_found" in row for row in rows):
            table[name]["by_support_found"] = {
                str(n): averaged([row for row in rows if row.get("n_support_found") == n]) for n in (0, 1, 2)
                if any(row.get("n_support_found") == n for row in rows)}
    return table


def capped_ids(ids: list, chunks: Chunks, cap: int | None, top_k: int = TOP_K) -> list:
    """The ranking with at most `cap` chunks per article, until top_k are kept. None is the plain ranking."""
    counts: Counter = Counter()
    kept = []
    for chunk_id in ids:
        title = chunks.title(chunk_id)
        if cap is None or counts[title] < cap:
            kept.append(chunk_id)
            counts[title] += 1
        if len(kept) == top_k:
            break
    return kept


def retrieval_hits(item: dict, ids: list, chunks: Chunks) -> dict:
    """Same definitions as cvset.score_ranking, computed from the text so a cap needs no postings."""
    hits = {}
    if item["answers_norm"]:
        hits["answer_hit@10"] = int(any(answer in chunks.text(c) for c in ids for answer in item["answers_norm"]))
    if item["support_norm"]:
        titles = {chunks.title(c) for c in ids}
        hits["both_articles@10"] = int(all(title in titles for title in item["support_norm"]))
    return hits


def article_cap_table(items: list, ranked_of: dict, chunks: Chunks) -> tuple[dict, dict]:
    plain = {item["q_id"]: retrieval_hits(item, capped_ids(ranked_of[item["q_id"]], chunks, None), chunks) for item in items}
    table: dict = {}
    for cap in ARTICLE_CAPS:
        capped = {item["q_id"]: retrieval_hits(item, capped_ids(ranked_of[item["q_id"]], chunks, cap), chunks) for item in items}
        table[str(cap)] = {}
        for name, members in groups_of(items).items():
            table[str(cap)][name] = {}
            for metric in ("both_articles@10", "answer_hit@10"):
                ids = [item["q_id"] for item in members if metric in plain[item["q_id"]]]
                if ids:
                    table[str(cap)][name][metric] = {
                        "mean": mean([capped[q][metric] for q in ids]), "plain_mean": mean([plain[q][metric] for q in ids]),
                        **cvset.paired_ci([capped[q][metric] for q in ids], [plain[q][metric] for q in ids])}
    return table, plain


def position_of(ids: list, chunks: Chunks, needles: list) -> int | None:
    for position, chunk_id in enumerate(ids, 1):
        if any(needle in chunks.text(chunk_id) for needle in needles):
            return position
    return None


def gold_bucket(position: int | None) -> str:
    if position is None:
        return "none"
    if position <= 3:
        return str(position)
    return "4-5" if position <= 5 else "6-10"


def answer_type(answer, item: dict, ids: list, chunks: Chunks) -> str:
    predicted = cvset.normalize(answer) if isinstance(answer, str) else ""
    golds = item["gold_norm"]
    if not predicted:
        return "empty"
    if predicted in golds:
        return "exact"
    if predicted == cvset.normalize(cvset.ABSTAIN_ANSWER):
        return "abstain"
    if any(gold in predicted for gold in golds):
        return "longer_than_gold"
    if any(predicted in gold for gold in golds):
        return "part_of_gold"
    if predicted in cvset.normalize(item["question"]):
        return "from_question"
    return "other_in_contexts" if position_of(ids, chunks, [predicted]) else "not_in_contexts"


def loss_category(kind: str, gold_in_contexts: bool) -> str | None:
    if kind == "exact":
        return None
    if not gold_in_contexts:
        return "retrieval_short"
    return {"abstain": "abstain", "longer_than_gold": "wording", "part_of_gold": "wording", "from_question": "wrong_pick",
            "other_in_contexts": "wrong_pick"}.get(kind, "outside_contexts")


def question_record(item: dict, row: dict, ids: list, chunks: Chunks) -> dict:
    chosen = row["chunk"] if row["chunk"] in ids else None
    scores = cvset.score_answer(row["answer"], chunks(chosen) if chosen is not None else None, item)
    kind = answer_type(row["answer"], item, ids, chunks)
    gold = position_of(ids, chunks, item["gold_norm"])
    source = None
    if kind not in ("empty", "abstain"):
        source = position_of(ids, chunks, [cvset.normalize(row["answer"])])
    return {"scores": scores, "kind": kind, "gold_position": gold, "chosen_position": ids.index(chosen) + 1 if chosen is not None else None,
            "source_position": source, "loss": loss_category(kind, gold is not None)}


def histogram(values: list) -> dict:
    return {("none" if key is None else str(key)): count for key, count in sorted(Counter(values).items(), key=lambda kv: (kv[0] is None, kv[0]))}


def group_summary(records: list) -> dict:
    with_gold = [r for r in records if r["gold_position"] is not None]
    chosen_with_gold = [r for r in with_gold if r["chosen_position"] is not None]
    lost = [r for r in records if r["loss"]]
    by_gold = {}
    for bucket in GOLD_BUCKETS:
        rows = [r for r in records if gold_bucket(r["gold_position"]) == bucket]
        if rows:
            by_gold[bucket] = {"n": len(rows), **{m: mean([r["scores"][m] for r in rows])
                                                  for m in ("answer_exact", "answer_contains", "chunk_has_answer", "abstain")}}

    def share(rows: list, key: str, low: int, high: int) -> float | None:
        return mean([int(low <= r[key] <= high) for r in rows])

    return {
        "n": len(records), "n_gold_in_contexts": len(with_gold),
        "chosen_position": histogram([r["chosen_position"] for r in records]),
        "source_position": histogram([r["source_position"] for r in records]),
        "gold_position": histogram([r["gold_position"] for r in records]),
        "by_gold_position": by_gold,
        "given_gold_in_contexts": {
            "n": len(chosen_with_gold),
            "chosen_top3": share(chosen_with_gold, "chosen_position", 1, 3), "gold_top3": share(chosen_with_gold, "gold_position", 1, 3),
            "chosen_last3": share(chosen_with_gold, "chosen_position", 8, 10), "gold_last3": share(chosen_with_gold, "gold_position", 8, 10)},
        "answer_types": {"gold_in_contexts": dict(Counter(r["kind"] for r in with_gold)),
                         "gold_not_in_contexts": dict(Counter(r["kind"] for r in records if r["gold_position"] is None))},
        "median_answer_len_by_type": {kind: statistics.median(r["scores"]["answer_len"] for r in records if r["kind"] == kind)
                                      for kind in sorted({r["kind"] for r in records})},
        "n_lost": len(lost),
        "loss_shares": {category: mean([int(r["loss"] == category) for r in lost]) for category in LOSS_CATEGORIES},
    }


def read_results(result: dict) -> dict:
    """The card's reading rules, applied as written."""
    candidates = []
    for cap, table in result["article_cap"].items():
        both = table.get("multi", {}).get("both_articles@10")
        guard = table.get("niilc", {}).get("answer_hit@10")
        if both and both["low"] > 0 and (not guard or guard["high"] >= 0):
            candidates.append((both["diff"], int(cap)))
    base = result["arms"]["base"].get("multi")
    if not base:
        return {"article_cap": max(candidates)[1] if candidates else None}
    shares = base["given_gold_in_contexts"]
    order = "no_bias"
    if shares["n"]:
        if shares["chosen_top3"] >= BIAS_SHARE and shares["chosen_top3"] >= shares["gold_top3"] + BIAS_MARGIN:
            order = "front_heavy"
        elif shares["chosen_last3"] >= BIAS_SHARE and shares["chosen_last3"] >= shares["gold_last3"] + BIAS_MARGIN:
            order = "back_heavy"
    ranked = sorted((share, category) for category, share in base["loss_shares"].items() if share is not None)
    largest = [category for share, category in ranked if ranked and share > ranked[-1][0] - CLOSE_LOSSES]
    return {"article_cap": max(candidates)[1] if candidates else None, "order": order, "largest_losses": largest[::-1]}


def analyse(items: list, generation: list, contexts: dict, ranked_of: dict, answers: dict, chunks: Chunks) -> dict:
    STAGE["name"] = "占有"
    generation_ids = [item["q_id"] for item in generation]
    occupancy = {"all_plain": occupancy_table(items, {q: capped_ids(ids, chunks, None) for q, ids in ranked_of.items()}, chunks)}
    for name in ("plain", "rerank", "oracle"):
        occupancy[f"generation_{name}"] = occupancy_table(generation, contexts[name], chunks)
    cap_table, plain_hits = article_cap_table(items, ranked_of, chunks)
    log("占有と記事の上限を計算した")

    STAGE["name"] = "位置と誤答の型"
    arms: dict = {}
    records_of: dict = {}
    for arm, spec in cv02_job.ARMS.items():
        rows = answers[arm]
        if [row["q_id"] for row in rows] != generation_ids:
            raise RuntimeError(f"腕 {arm}: 回答の並びが問題と違う")
        records = {item["q_id"]: question_record(item, row, contexts[spec["contexts"]][item["q_id"]], chunks)
                   for item, row in zip(generation, rows)}
        records_of[arm] = records
        arms[arm] = {name: group_summary([records[item["q_id"]] for item in members]) for name, members in groups_of(generation).items()}
        log("腕", arm, "を計算した")
    gold_is_title = {name: mean([int(any(gold in item["support_norm"] for gold in item["gold_norm"])) for item in members])
                     for name, members in groups_of(items).items()}
    result = {"n": {name: len(members) for name, members in groups_of(items).items()},
              "n_generation": {name: len(members) for name, members in groups_of(generation).items()},
              "occupancy": occupancy, "article_cap": cap_table, "gold_is_support_title": gold_is_title, "arms": arms}
    result["readings"] = read_results(result)
    return {"result": result, "plain_hits": plain_hits, "records": records_of}


def mismatches(found: dict, recorded: dict, metrics: tuple | None = None) -> int:
    """How many questions differ from CV02's own numbers. Zero says this job reads the same data the same way."""
    count = 0
    for q_id, row in found.items():
        keys = metrics or tuple(row)
        count += any(row.get(key) != recorded[q_id].get(key) for key in keys if key in row)
    return count


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, pack: Path, cv02_run: Path, mirror_dest: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    # Read what CV02 left before downloading anything, so a wrong path fails in seconds.
    STAGE["name"] = "CV02 の保存物を読む"
    prepared = cv02_job.load_prepared(pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    items, contexts = prepared
    generation = cvset.select_generation_items(items)
    expected_sha = cv02_job.questions_sha(generation)
    answers = {}
    recorded_arms = {}
    for arm in cv02_job.ARMS:
        saved = read_json(pack / "answers" / f"{arm}.json")
        if saved["questions_sha"] != expected_sha:
            raise RuntimeError(f"腕 {arm}: 問題の集合が CV02 と違う")
        answers[arm] = saved["answers"]
        recorded_arms[arm] = read_json(cv02_run / "arms" / f"{arm}.json")["per_question"]
    stage1 = read_json(cv02_run / "stage1_retrieval.json")
    recorded_ranking = read_json(cv02_run / "stage1_per_question.json")[stage1["retriever"]]
    retriever = stage1["retriever"]
    ranks = read_json(pack / "ranks.json")[retriever]
    ranked_of = {q_id: [chunk_id for chunk_id, _ in rows] for q_id, rows in ranks.items()}
    log("CV02 の保存物を読んだ:", len(items), "問 / 生成", len(generation), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("eda01", [retriever], work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)

    analysed = analyse(items, generation, contexts, ranked_of, answers, Chunks(namespace["get_chunks"]))
    result = analysed["result"]
    result["checks"] = {
        "ranking_mismatches": mismatches(analysed["plain_hits"], recorded_ranking),
        "arm_mismatches": {arm: mismatches({q: r["scores"] for q, r in analysed["records"][arm].items()}, recorded_arms[arm])
                           for arm in cv02_job.ARMS}}
    result["checks"]["ok"] = result["checks"]["ranking_mismatches"] == 0 and not any(result["checks"]["arm_mismatches"].values())
    write_json(out / "eda01.json", result)
    if mirror_dest:
        mirror_tree(out, mirror_dest, skip=("run.log",))
    log("照合:", result["checks"])
    log("読み方:", result["readings"])
    return result


def smoke(out: Path) -> None:
    """Dependencies and the mechanical steps on made-up rows. No network, no real data."""
    import numpy  # noqa: F401
    from huggingface_hub import constants
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    corpus = {0: {"chunk_id": 0, "title": "記事1", "text": "x"}, 1: {"chunk_id": 1, "title": "記事2", "text": "答えA"}}
    chunks = Chunks(lambda ids: [corpus[i] for i in ids])
    item = {"q_id": "cv_a", "tier": "multi", "type": "compositional", "question": "問", "gold_norm": ["答えa"],
            "answers_norm": ["答えa"], "support_norm": ["記事1", "記事2"]}
    record = question_record(item, {"answer": "答えA", "chunk": 1}, [0, 1], chunks)
    if record["kind"] != "exact" or record["gold_position"] != 2 or record["chosen_position"] != 2:
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"ok": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[eda01]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", pack=data / "cv02" / CV02_COMMIT, cv02_run=destination.parent / CV02_RUN,
        mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
