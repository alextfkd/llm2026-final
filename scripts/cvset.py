#!/usr/bin/env python3
"""Build and score the cross-validation set from allowed datasets. Mechanical steps only (rule 6.2).

Nothing here chooses a row by reading it: rows are kept or dropped by exact string conditions, and
errors and summaries name keys and counts, never question or answer text. Run on Colab only; the
tests feed it made-up rows.
"""
from __future__ import annotations

import hashlib
import random
import unicodedata
import xml.etree.ElementTree as ET

MAX_ANSWER_DF = 1000  # An answer found in more chunks than this matches by chance too often.
KS = (5, 10, 20, 50, 100)
ABSTAIN_ANSWER = "資料からは特定できません"  # The official prompt's words for declining to answer.
GEN_GROUPS = ("comparison", "compositional", "niilc")
YES_WORDS = {"yes", "はい"}
NO_WORDS = {"no", "いいえ"}
YES_NO = YES_WORDS | NO_WORDS
JEMHOPQA_KEYS = {"qid", "type", "question", "answer", "derivations", "page_ids", "time_dependent"}


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def parse_jemhopqa(rows: list, source_split: str) -> list[dict]:
    items = []
    for index, row in enumerate(rows):
        missing = JEMHOPQA_KEYS - set(row)
        if missing:
            raise ValueError(f"JEMHopQA row {index} lacks {sorted(missing)}")
        if not isinstance(row["answer"], str) or not isinstance(row["question"], str):
            raise ValueError(f"JEMHopQA row {index}: question and answer must be strings")
        titles = list(dict.fromkeys(step[0] for step in row["derivations"]))
        items.append({"q_id": f"cv_jem_{row['qid']}", "dataset": "jemhopqa", "question": row["question"],
                      "answers": [row["answer"]], "support_titles": titles, "type": row["type"],
                      "time_dependent": bool(row["time_dependent"]), "source_split": source_split})
    return items


def parse_niilc(xml_bytes: bytes, source_split: str) -> list[dict]:
    items = []
    for index, question in enumerate(ET.fromstring(xml_bytes).findall("question")):
        q_id, text = question.get("id"), (question.findtext("text") or "").strip()
        if not q_id or not text:
            raise ValueError(f"NIILC question {index} lacks an id or text")
        answers = [a.text.strip() for a in question.findall("answers/answer") if a.text and a.text.strip()]
        items.append({"q_id": f"cv_nii_{q_id}", "dataset": "niilc", "question": text, "answers": answers,
                      "support_titles": [], "type": "niilc", "time_dependent": False,
                      "source_split": source_split})
    return items


def pattern_finder(patterns: set):
    """Return text -> the patterns it contains. Colab has pyahocorasick; the plain loop is for tests."""
    if not patterns:
        return lambda text: set()  # pyahocorasick refuses to search with an automaton that holds no word.
    try:
        import ahocorasick
    except ImportError:
        return lambda text: {pattern for pattern in patterns if pattern in text}
    automaton = ahocorasick.Automaton()
    for pattern in patterns:
        automaton.add_word(pattern, pattern)
    automaton.make_automaton()
    return lambda text: {found for _, found in automaton.iter(text)}


def scan_chunks(chunks, items: list, progress=None, progress_every: int = 100_000) -> dict:
    """One pass over the chunks: where each answer occurs, and which article each chunk belongs to."""
    patterns = {normalize(answer) for item in items for answer in item["answers"]} - {""}
    find = pattern_finder(patterns) if patterns else (lambda text: set())
    df = dict.fromkeys(patterns, 0)
    postings: dict = {pattern: [] for pattern in patterns}
    title_of: dict = {}
    interned: dict = {}
    for count, chunk in enumerate(chunks, 1):
        if progress and count % progress_every == 0:
            progress(count)
        title = normalize(chunk["title"])
        title = interned.setdefault(title, title)
        title_of[chunk["chunk_id"]] = title
        for pattern in find(title + "\n" + normalize(chunk["text"])):
            df[pattern] += 1
            if len(postings[pattern]) <= MAX_ANSWER_DF:
                postings[pattern].append(chunk["chunk_id"])
    return {"df": df, "postings": postings, "title_of": title_of, "titles": set(interned)}


def holdout_bit(q_id: str) -> bool:
    return bool(hashlib.sha256(q_id.encode("utf-8")).digest()[0] & 0x80)


def annotate(items: list, scan: dict) -> tuple[list, dict]:
    """Assign each row a tier by the card's conditions. Returns the kept rows and the drop counts."""
    kept, counts = [], {}

    def count(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    for item in items:
        count(f"{item['dataset']}:all")
        answers = [normalize(answer) for answer in item["answers"]]
        usable = [a for a in answers if a and 1 <= scan["df"].get(a, 0) <= MAX_ANSWER_DF]
        if not usable:
            common = any(scan["df"].get(a, 0) > MAX_ANSWER_DF for a in answers)
            count(f"{item['dataset']}:dropped_answer_too_common" if common
                  else f"{item['dataset']}:dropped_answer_absent")
            continue
        if item["time_dependent"]:
            count(f"{item['dataset']}:dropped_time_dependent")
            continue
        support = [normalize(title) for title in item["support_titles"]]
        found = [title for title in support if title in scan["titles"]]
        if item["dataset"] == "niilc":
            tier = "niilc"
        elif len(support) >= 2 and len(found) == len(support):
            tier = "strict"
        else:
            tier = "loose"
            count("jemhopqa:loose_missing_article")
        count(f"tier:{tier}")
        count(f"tier:{tier}:{item['type']}")
        split = "holdout" if holdout_bit(item["q_id"]) else "tune"
        count(f"tier:{tier}:{split}")
        kept.append({**item, "answers_norm": usable, "support_norm": support, "tier": tier, "split": split})
    return kept, counts


def annotate_multi(items: list, scan: dict) -> tuple[list, dict]:
    """CV02's tiers. `multi` drops the upper limit on how often the answer occurs, which only answer_hit needs."""
    kept, counts = [], {}

    def count(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    for item in items:
        count(f"{item['dataset']}:all")
        golds = [a for a in (normalize(answer) for answer in item["answers"]) if a]
        if not any(scan["df"].get(a, 0) >= 1 for a in golds):
            count(f"{item['dataset']}:dropped_answer_absent")
            continue
        if item["time_dependent"]:
            count(f"{item['dataset']}:dropped_time_dependent")
            continue
        usable = [a for a in golds if 1 <= scan["df"].get(a, 0) <= MAX_ANSWER_DF]
        support = [normalize(title) for title in item["support_titles"]]
        if item["dataset"] == "niilc":
            if not usable:
                count("niilc:dropped_answer_too_common")
                continue
            tier = "niilc"
        else:
            if len(support) < 2 or any(title not in scan["titles"] for title in support):
                count("jemhopqa:dropped_missing_article")
                continue
            tier = "multi"
        strict = tier == "multi" and bool(usable)
        count(f"tier:{tier}")
        count(f"tier:{tier}:{item['type']}")
        if strict:
            count("tier:multi:strict")
        split = "holdout" if holdout_bit(item["q_id"]) else "tune"
        kept.append({**item, "answers_norm": usable, "gold_norm": golds, "support_norm": support, "tier": tier,
                     "strict": strict, "split": split})
    return kept, counts


def select_generation_items(items: list, per_group: int = 100) -> list:
    """The questions the generator runs on: the first of each group in SHA-256 order of the q_id."""
    chosen = []
    for group in GEN_GROUPS:
        rows = [item for item in items if item["type"] == group]
        chosen += sorted(rows, key=lambda item: hashlib.sha256(item["q_id"].encode("utf-8")).hexdigest())[:per_group]
    return chosen


def select_cv03_items(items: list, niilc_holdout: int = 100) -> list:
    """CV02's questions in CV02's order, so its answers can be reproduced, then enough to fill the holdout side.

    CV02 took the start of the SHA-256 order, and the split reads the first bit of the same hash, so nearly all of
    its questions sit on the tune side.
    """
    first = select_generation_items(items)
    chosen = {item["q_id"] for item in first}

    def sha(item: dict) -> str:
        return hashlib.sha256(item["q_id"].encode("utf-8")).hexdigest()

    rest = sorted((item for item in items if item["tier"] == "multi" and item["q_id"] not in chosen), key=sha)
    holdout = sorted((item for item in items if item["tier"] == "niilc" and item["q_id"] not in chosen and holdout_bit(item["q_id"])), key=sha)
    return [*first, *rest, *holdout[:niilc_holdout]]


def gold_kind(item: dict) -> str:
    """A mechanical label for the answer, first match wins. Says nothing about what it means."""
    golds = item["gold_norm"]
    if any(gold in YES_NO for gold in golds):
        return "yes_no"
    if any(gold in item["support_norm"] for gold in golds):
        return "title"
    return "digit" if any(character.isdigit() for gold in golds for character in gold) else "other"


def alias_scores(answer, item: dict) -> dict:
    """Exact match that treats yes and はい as one answer, and no and いいえ. The official scoring of wording is unpublished."""
    predicted = normalize(answer) if isinstance(answer, str) else ""
    golds = item["gold_norm"]
    right = (any(gold in YES_WORDS for gold in golds) and predicted in YES_WORDS) or (any(gold in NO_WORDS for gold in golds) and predicted in NO_WORDS)
    return {"answer_exact_alias": int(predicted in golds or right), "yes_no_form": int(predicted in YES_NO), "yes_no_right": int(right)}


def normalized_chunk(chunk: dict) -> str:
    return normalize(chunk["title"]) + "\n" + normalize(chunk["text"])


def oracle_chunk_ids(item: dict, ranked: list, article_chunks: dict, postings: dict, contains, top_k: int = 10) -> list:
    """The card's `oracle` contexts: a chunk per supporting article up front, then the ranking.

    Near the ideal, not a ceiling: nothing makes sure the chosen chunk holds the fact the question needs.
    """
    rank_of = {chunk_id: rank for rank, chunk_id in enumerate(ranked)}

    def best(candidates: list) -> int:
        return min(candidates, key=lambda chunk_id: (rank_of.get(chunk_id, len(ranked)), chunk_id))

    if item["support_norm"]:
        picked = []
        for title in item["support_norm"]:
            chunks = article_chunks[title]
            picked.append(best([chunk_id for chunk_id in chunks if contains(chunk_id)] or chunks))
    else:
        picked = [best([chunk_id for answer in item["answers_norm"] for chunk_id in postings[answer]])]
    return list(dict.fromkeys([*picked, *ranked]))[:top_k]


def score_answer(answer, chunk, item: dict) -> dict:
    """One generated row against the gold answers. Exact match is the strict reading: the official formula is unpublished."""
    golds = item["gold_norm"]
    predicted = normalize(answer) if isinstance(answer, str) else ""
    text = normalized_chunk(chunk) if chunk else ""
    exact = int(predicted in golds)
    has_answer = int(any(gold in text for gold in golds))
    scores = {"answer_exact": exact, "answer_contains": int(any(gold in predicted for gold in golds)),
              "chunk_has_answer": has_answer, "half": 0.5 * exact + 0.5 * has_answer,
              "abstain": int(chunk is None or predicted == normalize(ABSTAIN_ANSWER)),
              "answer_none": int(answer is None), "answer_len": len(answer) if isinstance(answer, str) else 0}
    if item["support_norm"]:
        scores["chunk_in_support"] = int(chunk is not None and normalize(chunk["title"]) in item["support_norm"])
    return scores


def holds_fact(chunk_id: int, steps: list, chunks) -> bool:
    """fact_chunk_sets' matching for one chunk: its article is a fact's, and its body holds one of that fact's values."""
    return any(chunks.title(chunk_id) == step["title"] and any(value in chunks.text(chunk_id) for value in step["values"]) for step in steps)


def fact_chunks_in(ids: list, steps: list, chunks) -> set:
    """The fact chunks among the contexts, without a pass over the corpus. chunk_features needs no others."""
    return {chunk_id for chunk_id in ids if holds_fact(chunk_id, steps, chunks)}


def chunk_features(row: dict, ids: list, fact_chunks: set | None, record: dict, base_row: dict | None) -> dict:
    """The chosen chunk against the card's chunk_ok, plus what the card's readings and failures need."""
    chunk = row["chunk"]
    inside = chunk in ids
    found = {"chunk_null": int(chunk is None), "chunk_outside": int(chunk is not None and not inside)}
    if fact_chunks is None:
        found["chunk_ok"] = record["chunk_has_answer"]
        found["right_in_ten"] = int(record["gold_position"] is not None)
    else:
        found["chunk_has_fact"] = int(inside and chunk in fact_chunks)
        found["chunk_ok"] = found["chunk_has_fact"]
        found["right_in_ten"] = int(bool(fact_chunks & set(ids)))
    if base_row is not None:
        found["same_chunk_as_base"] = int(chunk == base_row["chunk"])
        found["same_answer_as_base"] = int(row["answer"] == base_row["answer"])
    return found


def score_ranking(ranked: list, item: dict, scan: dict, ks=KS) -> dict:
    positives = {c for answer in item["answers_norm"] for c in scan["postings"].get(answer, [])}
    scores = {}
    for k in ks:
        top = ranked[:k]
        if item["answers_norm"]:
            scores[f"answer_hit@{k}"] = int(any(c in positives for c in top))
        if item["support_norm"]:
            found = {scan["title_of"].get(c) for c in top}
            hits = [title in found for title in item["support_norm"]]
            scores[f"both_articles@{k}"] = int(all(hits))
            scores[f"any_article@{k}"] = int(any(hits))
    return scores


def summarize(items: list, per_question: dict) -> dict:
    """Mean of each metric per tier, per tier and split, and per tier and question type."""
    groups: dict = {}
    for item in items:
        if item["q_id"] not in per_question:
            continue
        for key in (item["tier"], f"{item['tier']}/{item['split']}", f"{item['tier']}/{item['type']}"):
            groups.setdefault(key, []).append(per_question[item["q_id"]])
    summary = {}
    for key, rows in sorted(groups.items()):
        summary[key] = {"n": len(rows)}
        for metric in sorted({m for row in rows for m in row}):
            values = [row[metric] for row in rows if metric in row]
            summary[key][metric] = round(sum(values) / len(values), 4)
            if len(values) != len(rows):  # answer_hit skips answers that occur too often.
                summary[key][f"n:{metric}"] = len(values)
    return summary


def paired_ci(a: list, b: list, boots: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the mean of a - b over the same questions."""
    if len(a) != len(b) or not a:
        return {"n": len(a), "diff": None, "low": None, "high": None}
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(boots))
    return {"n": n, "diff": round(sum(diffs) / n, 4),
            "low": round(means[int(0.025 * boots)], 4), "high": round(means[int(0.975 * boots) - 1], 4)}


def select_config(items: list, results: dict, tier="strict", metric="both_articles@10", baseline="ruri") -> dict:
    """The card's rule: pick on the tune split, then measure against the baseline on the holdout split."""
    ids = {split: [i["q_id"] for i in items if i["tier"] == tier and i["split"] == split]
           for split in ("tune", "holdout")}

    def values(config: str, split: str) -> list:
        return [results[config][q][metric] for q in ids[split]]

    if not ids["tune"] or not ids["holdout"] or baseline not in results:
        return {"tier": tier, "metric": metric, "best": None, "n_tune": len(ids["tune"]),
                "n_holdout": len(ids["holdout"])}
    tune_means = {config: sum(values(config, "tune")) / len(ids["tune"]) for config in results}
    best = sorted(results, key=lambda c: (-tune_means[c], c.count("+"), c))[0]
    return {"tier": tier, "metric": metric, "best": best, "baseline": baseline, "n_tune": len(ids["tune"]),
            "n_holdout": len(ids["holdout"]), "tune_best": round(tune_means[best], 4),
            "tune_baseline": round(tune_means[baseline], 4),
            "holdout_vs_baseline": paired_ci(values(best, "holdout"), values(baseline, "holdout"))}


def compare_on_tier(items: list, results: dict, tier: str, metric: str, config: str, baseline: str) -> dict:
    """The card's guard: the chosen config against the baseline on a whole tier."""
    ids = [item["q_id"] for item in items if item["tier"] == tier]
    return {"tier": tier, "metric": metric, "config": config, "baseline": baseline,
            **paired_ci([results[config][q][metric] for q in ids], [results[baseline][q][metric] for q in ids])}


def gate_for_count(n: int) -> str:
    if n >= 200:
        return "primary"
    return "large_differences_only" if n >= 100 else "not_primary"


def gate(counts: dict) -> str:
    return gate_for_count(counts.get("tier:strict", 0))


def split_losses(base: list, oracle: list) -> dict:
    """The card's split of the lost points, over the same questions in the same order.

    R: wrong with the real retrieval, right with the near-ideal contexts. G: wrong with both.
    """
    n = len(base)
    recoverable = [int(not b and o) for b, o in zip(base, oracle)]
    both_wrong = [int(not b and not o) for b, o in zip(base, oracle)]
    r, g = sum(recoverable) / n, sum(both_wrong) / n
    verdict = "retrieval_first" if r >= g else "generation_first" if g >= 2 * r else "both"
    return {"n": n, "R": paired_ci(recoverable, [0] * n), "G": paired_ci(both_wrong, [0] * n), "verdict": verdict,
            "oracle_only_lost": round(sum(int(b and not o) for b, o in zip(base, oracle)) / n, 4)}
