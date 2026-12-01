#!/usr/bin/env python3
"""Apply the CV05 card's rules to the numbers in its run folders. No question or answer text.

Usage: python3 scripts/cv05_report.py <run folder> [<run folder> ...] > audits/<first run_id>/report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvset  # noqa: E402
from cv02_report import load_arms, read, void  # noqa: E402
from cv03_report import first_of, mean  # noqa: E402

PRIMARY = "all_facts@10"
METRICS = ("all_facts@5", "all_facts@10", "all_facts@pool", "any_fact@10", "fact_chunks@10", "both_articles@10", "both_articles@5", "answer_hit@10", "n_pool", "n_articles")
MAX_DIFF_SHARE = 0.01
MAX_ARM_SECONDS = 90 * 60
MAX_SUBMISSION_MINUTES = 150
RUN006_MINUTES = 32.0
SUBMISSION_QUESTIONS = 301
BASE_PAIRS_PER_QUESTION = 50
MAX_TO_OFFICIAL = 2
POOL_GAIN = 0.10
TITLE_SCAN_MINUTES = 2.0
EXPECTED_MEASURABLE = {"multi": 195, "comparison": 137, "compositional": 58}
EXPECTED_BASE_PRIMARY = 0.379


def measurable(arm: dict, ids: list) -> list:
    return [q for q in ids if arm["per_question"][q].get("measurable")]


def groups_of(arms: dict) -> dict:
    found = dict(next(iter(arms.values()))["groups"])
    found["multi"] = found["comparison"] + found["compositional"]
    return found


def column(arm: dict, ids: list, metric: str) -> list:
    return [arm["per_question"][q][metric] for q in ids]


def summary_of(arm: dict, ids: list) -> dict:
    rows = [arm["per_question"][q] for q in ids]
    result: dict = {"n": len(rows)}
    for metric in METRICS:
        values = [row[metric] for row in rows if metric in row]
        if values:
            result[metric] = mean(values)
            if len(values) != len(rows):
                result[f"n:{metric}"] = len(values)
    return result


def table_of(arm: dict, groups: dict) -> dict:
    return {name: summary_of(arm, ids) for name, ids in groups.items() if ids}


def estimated_minutes(arm: dict, base: dict, n_questions: int) -> float:
    """RUN006's measured time plus the arm's extra reranking and searching, scaled to the submission. A rough estimate."""
    cost = arm["cost"]
    rate = cost["score_seconds"] / cost["scored_pairs"] if cost["scored_pairs"] else base["cost"]["score_seconds"] / max(base["cost"]["scored_pairs"], 1)
    pairs = cost["requested_pairs"] / n_questions
    extra = (pairs - BASE_PAIRS_PER_QUESTION) * rate * SUBMISSION_QUESTIONS / 60
    search = cost["hop_search_seconds"] * SUBMISSION_QUESTIONS / n_questions / 60
    return round(RUN006_MINUTES + extra + search + (TITLE_SCAN_MINUTES if "hop" in arm["spec"] else 0), 1)


def compare(arm: dict, base: dict, ids: list, metric: str) -> dict:
    measured = [q for q in ids if metric in arm["per_question"][q] and metric in base["per_question"][q]]
    return cvset.paired_ci(column(arm, measured, metric), column(base, measured, metric))


def candidates_of(arms: dict, groups: dict) -> dict:
    base = arms["base"]
    n_questions = len(base["q_ids"])
    rows, chosen = {}, []
    for name, arm in arms.items():
        if name == "base":
            continue
        row = {"multi": compare(arm, base, measurable(base, groups["multi"]), PRIMARY),
               "comparison": compare(arm, base, measurable(base, groups["comparison"]), PRIMARY),
               "compositional": compare(arm, base, measurable(base, groups["compositional"]), PRIMARY),
               "niilc_answer_hit@10": compare(arm, base, groups["niilc"], "answer_hit@10"),
               "minutes": estimated_minutes(arm, base, n_questions)}
        row["passes"] = bool(row["multi"]["low"] > 0 and row["comparison"]["high"] >= 0 and row["compositional"]["high"] >= 0
                             and row["niilc_answer_hit@10"]["high"] >= 0 and row["minutes"] <= MAX_SUBMISSION_MINUTES)
        rows[name] = row
        if row["passes"]:
            chosen.append(name)
    chosen.sort(key=lambda name: -rows[name]["multi"]["diff"])
    verdict = "try_officially" if chosen else "stop_search_go_training"
    return {"verdict": verdict, "to_official": chosen[:MAX_TO_OFFICIAL], "passing": chosen, "rows": rows}


def reading(arms: dict, groups: dict) -> dict:
    base = arms["base"]
    ids = measurable(base, groups["compositional"])
    base_pool = mean(column(base, ids, "all_facts@pool"))
    result: dict = {"base_pool": base_pool, "base_top10": mean(column(base, ids, PRIMARY)), "pools": {}}
    for name, arm in arms.items():
        result["pools"][name] = {"all_facts@pool": mean(column(arm, ids, "all_facts@pool")), "all_facts@10": mean(column(arm, ids, PRIMARY))}
    if "hop10" in arms:
        gain = round(result["pools"]["hop10"]["all_facts@pool"] - base_pool, 4)
        result["hop10_pool_gain"] = gain
        result["following_titles_reaches_the_second_article"] = gain >= POOL_GAIN
    return result


def engineering_failures(runs: list, arms: dict, counts: dict | None) -> list:
    failures = []
    for arm in ("base", "cap3"):
        if arm in arms:
            check = first_of(runs, f"cv03_check_{arm}.json")
            if check is None:
                failures.append(f"{arm} の CV03 との照合がない")
            elif check["share"] is None or check["share"] > MAX_DIFF_SHARE:
                failures.append(f"{arm} の資料が CV03 と違う問題が {check['share']}")
    for group, expected in EXPECTED_MEASURABLE.items():
        found = (counts or {}).get("n_measurable", {}).get(group)
        if found != expected:
            failures.append(f"{group} の測れる問題が EDA02 の {expected} 問と違う: {found}")
    if "base" in arms:
        groups = groups_of(arms)
        ids = measurable(arms["base"], groups["compositional"])
        value = mean(column(arms["base"], ids, PRIMARY))
        if value is None or round(value, 3) != EXPECTED_BASE_PRIMARY:
            failures.append(f"base の compositional の {PRIMARY} が {EXPECTED_BASE_PRIMARY} でない: {value}")
    if len({tuple(arm["q_ids"]) for arm in arms.values()}) > 1:
        failures.append("腕の間で問題の集合か順番が違う")
    for name, arm in arms.items():
        if arm["seconds"] > MAX_ARM_SECONDS:
            failures.append(f"腕 {name} が 90 分を超えた")
    for run in runs:
        ops = read(run / "ops_run.json")
        if ops is not None and ops.get("return_code") != 0:
            failures.append(f"{run.name} の終了コードが {ops.get('return_code')}")
    return failures


def report(runs: list) -> dict:
    all_arms, repeated = load_arms(runs)
    last = read(runs[-1] / "summary.json") or {}
    counts = read(runs[0] / "stage0_counts.json")
    comparable = len({tuple(arm["q_ids"]) for arm in all_arms.values()}) <= 1
    arms = all_arms if comparable else {}
    failures = engineering_failures(runs, all_arms, counts)
    if "base" not in arms:
        chosen, read_out, groups = {"verdict": "missing"}, {}, {}
    else:
        groups = groups_of(arms)
        chosen, read_out = candidates_of(arms, groups), reading(arms, groups)
    if failures:
        chosen = void(chosen, "void_engineering_failure")
    return {
        "runs": [run.name for run in runs], "arms_done": sorted(all_arms), "repeated_arms": repeated, "complete": bool(last.get("complete")),
        "remaining": last.get("remaining"), "n": {name: len(ids) for name, ids in groups.items()},
        "candidates": chosen, "reading": read_out,
        "arm_table": {name: {"seconds": arm["seconds"], "cost": arm["cost"], **table_of(arm, {**groups, **{f"measurable/{g}": measurable(arm, groups[g]) for g in ("multi", "comparison", "compositional")}})}
                      for name, arm in arms.items()},
        "counts": counts, "cv03_checks": {arm: first_of(runs, f"cv03_check_{arm}.json") for arm in ("base", "cap3")},
        "engineering_failures": failures,
    }


if __name__ == "__main__":
    print(json.dumps(report([Path(arg) for arg in sys.argv[1:]]), ensure_ascii=False, indent=1))
