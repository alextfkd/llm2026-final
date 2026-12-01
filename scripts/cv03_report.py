#!/usr/bin/env python3
"""Apply the CV03 card's rules to the numbers in its run folders. No question or answer text.

Give it the Drive runs/ folders, first run first: the audits/ copy leaves out stage1_per_question.json.

Usage: python3 scripts/cv03_report.py <run folder> [<run folder> ...] > audits/<first run_id>/report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvset  # noqa: E402
from cv02_report import load_arms, read, values, void  # noqa: E402

PRIMARY = "answer_exact"
# Ties go to the arm that changes the least.
TIE_ORDER = ("base", "cap3", "cap2", "rerank_cap3", "rerank_cap2")
METRICS = ("answer_exact", "answer_contains", "half", "chunk_has_answer", "abstain", "answer_none", "n_articles",
           "top_article_chunks", "n_support_found")
LOSSES = ("retrieval_short", "abstain", "wording", "wrong_pick", "outside_contexts")
EDA01_ESTIMATES = {"cap2": {"multi/both_articles@10": 0.890, "multi/answer_hit@10": 0.741, "niilc/answer_hit@10": 0.634},
                   "cap3": {"multi/both_articles@10": 0.877, "multi/answer_hit@10": 0.763, "niilc/answer_hit@10": 0.642}}
MIN_SAME_ANSWER = 0.95
MAX_RANK_DIFF_SHARE = 0.01
MAX_ANSWER_NONE = 0.05
MAX_ARM_SECONDS = 90 * 60


def in_contexts(arm: dict, ids: list) -> list:
    return [int(arm["per_question"][q]["gold_position"] is not None) for q in ids]


def mean(values_: list) -> float | None:
    return round(sum(values_) / len(values_), 4) if values_ else None


def funnel(arm: dict, ids: list) -> dict:
    """The two stages: the answer reaches the contexts, and the model gives it."""
    shown = [q for q, flag in zip(ids, in_contexts(arm, ids)) if flag]
    rows = [arm["per_question"][q] for q in ids]
    lost = [row["loss"] for row in rows if row["loss"]]
    return {"n": len(ids), "answer_in_contexts": mean(in_contexts(arm, ids)),
            "exact_given_in_contexts": mean(values(arm, shown, PRIMARY)),
            **{metric: mean([row[metric] for row in rows if metric in row]) for metric in METRICS},
            "n_lost": len(lost), "loss_shares": {name: mean([int(loss == name) for loss in lost]) for name in LOSSES}}


def splits(ids: list) -> dict:
    return {"tune": [q for q in ids if not cvset.holdout_bit(q)], "holdout": [q for q in ids if cvset.holdout_bit(q)]}


def select_arm(arms: dict, groups: dict) -> dict:
    """Pick on the tune side, measure on the holdout side. Needs every arm: one left out could have won."""
    if not set(TIE_ORDER) <= set(arms):
        return {"verdict": "missing", "missing": sorted(set(TIE_ORDER) - set(arms))}
    multi, niilc = splits(groups["multi"]), splits(groups["niilc"])
    tune_means = {name: sum(values(arms[name], multi["tune"], PRIMARY)) / len(multi["tune"]) for name in TIE_ORDER}
    best = max(tune_means.values())
    pick = next(name for name in TIE_ORDER if tune_means[name] == best)
    result = {"pick": pick, "tune_means": {name: round(value, 4) for name, value in tune_means.items()},
              "n": {"tune": len(multi["tune"]), "holdout": len(multi["holdout"])}}
    if pick == "base":
        return {**result, "verdict": "no_cap_go_generation"}
    holdout = cvset.paired_ci(values(arms[pick], multi["holdout"], PRIMARY), values(arms["base"], multi["holdout"], PRIMARY))
    guard = cvset.paired_ci(values(arms[pick], niilc["holdout"], PRIMARY), values(arms["base"], niilc["holdout"], PRIMARY))
    return {**result, "verdict": "do_not_try" if holdout["high"] < 0 else "try_officially", "holdout_difference": holdout,
            "niilc_holdout_difference": guard, "disclose_niilc_lower": bool(guard["diff"] is not None and guard["high"] < 0)}


def reading(arms: dict, groups: dict, selection: dict) -> dict:
    """Did more answers reaching the contexts become more right answers? cap2 stands in when base is picked."""
    target = selection.get("pick")
    if target == "base":
        target = "cap2"
    if not target or target not in arms or "base" not in arms:
        return {"verdict": "missing"}
    ids = groups["multi"]
    reached = cvset.paired_ci(in_contexts(arms[target], ids), in_contexts(arms["base"], ids))
    exact = cvset.paired_ci(values(arms[target], ids, PRIMARY), values(arms["base"], ids, PRIMARY))
    if reached["low"] <= 0:
        verdict = "reach_did_not_grow"
    else:
        verdict = "reach_became_answers" if exact["diff"] > 0 else "reach_without_answers"
    return {"verdict": verdict, "arm": target, "answer_in_contexts_difference": reached, "answer_exact_difference": exact,
            "by_group": {name: {"answer_in_contexts": cvset.paired_ci(in_contexts(arms[target], members), in_contexts(arms["base"], members)),
                                "answer_exact": cvset.paired_ci(values(arms[target], members, PRIMARY), values(arms["base"], members, PRIMARY))}
                         for name, members in groups.items() if name != "multi" and members}}


def retrieval_differences(stage1: dict | None, per_question: dict | None) -> dict:
    if not stage1 or not per_question:
        return {"status": "missing"}
    plain = per_question[stage1["retriever"]]
    multi = sorted(q for q in plain if q.startswith("cv_jem_"))
    niilc = sorted(q for q in plain if q.startswith("cv_nii_"))
    result: dict = {"means": stage1["configs"], "strict": stage1.get("strict"), "against_plain": {}}
    for name, scores in per_question.items():
        if name == stage1["retriever"]:
            continue
        result["against_plain"][name] = {}
        for group, ids, metric in (("multi", multi, "both_articles@10"), ("multi", multi, "answer_hit@10"), ("niilc", niilc, "answer_hit@10")):
            measured = [q for q in ids if metric in plain[q] and metric in scores[q]]
            result["against_plain"][name][f"{group}/{metric}"] = cvset.paired_ci([scores[q][metric] for q in measured], [plain[q][metric] for q in measured])
    return result


def first_of(runs: list, name: str) -> dict | None:
    for run in runs:
        found = read(run / name)
        if found is not None:
            return found
    return None


def engineering_failures(runs: list, arms: dict, stage1: dict | None) -> list:
    failures = []
    same = first_of(runs, "reproduction.json")
    if same is None:
        failures.append("CV02 の base との照合がない")
    elif same["share_same_answer"] is None or same["share_same_answer"] < MIN_SAME_ANSWER:
        failures.append(f"base の回答が CV02 と一致する問題が {same['share_same_answer']}")
    check = read(runs[0] / "rank_check.json") or {"status": "missing"}
    if check["status"] != "ok" or not check["n_common"]:
        failures.append("CV02 の順位と比べられていない")
    elif check["share_diff_top10"] > MAX_RANK_DIFF_SHARE:
        failures.append(f"上位 10 件が CV02 と違う問題が {check['share_diff_top10']:.2%}")
    if not stage1:
        failures.append("stage1_retrieval.json が無く、EDA01 の試算と比べられていない")
    else:
        for arm, expected in EDA01_ESTIMATES.items():
            for key, value in expected.items():
                group, metric = key.split("/")
                found = stage1["configs"].get(arm, {}).get(group, {}).get(metric)
                if found is None or round(found, 3) != value:
                    failures.append(f"{arm} の {key} が EDA01 の試算 {value} と違う: {found}")
    if len({tuple(arm["q_ids"]) for arm in arms.values()}) > 1:
        failures.append("腕の間で問題の集合か順番が違う")
    if "base" in arms:
        rows = arms["base"]["per_question"].values()
        share = sum(row["answer_none"] for row in rows) / len(rows)
        if share > MAX_ANSWER_NONE:
            failures.append(f"base で answer が None の問題が {share:.1%}")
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
    stage1 = read(runs[0] / "stage1_retrieval.json")
    per_question = read(runs[0] / "stage1_per_question.json")
    last = read(runs[-1] / "summary.json") or {}
    comparable = len({tuple(arm["q_ids"]) for arm in all_arms.values()}) <= 1
    arms = all_arms if comparable else {}  # Paired comparisons need the same questions; the failure below says why.
    groups: dict = {}
    cv02_multi: list = []
    if arms:
        first = next(iter(arms.values()))
        groups = dict(first["groups"])
        groups["multi"] = groups["comparison"] + groups["compositional"]
        cv02_multi = [q for q in first["cv02_q_ids"] if q in set(groups["multi"])]
    chosen = select_arm(arms, groups) if arms else {"verdict": "missing"}
    meaning = reading(arms, groups, chosen) if arms else {"verdict": "missing"}
    failures = engineering_failures(runs, all_arms, stage1)
    if failures:
        chosen, meaning = void(chosen, "void_engineering_failure"), void(meaning, "void_engineering_failure")
    tables: dict = {}
    for name, arm in arms.items():
        tables[name] = {"seconds": arm["seconds"], **{group: funnel(arm, ids) for group, ids in groups.items() if ids},
                        "multi_tune": funnel(arm, splits(groups["multi"])["tune"]),
                        "multi_holdout": funnel(arm, splits(groups["multi"])["holdout"]),
                        "cv02_multi": funnel(arm, cv02_multi)}
    n_multi = len(groups.get("multi", []))
    return {
        "runs": [run.name for run in runs], "arms_done": sorted(all_arms), "repeated_arms": repeated,
        "complete": bool(last.get("complete")), "remaining": last.get("remaining"),
        "n": {name: len(ids) for name, ids in groups.items()},
        "ruler": {"generation": cvset.gate_for_count(n_multi), "n_generation": n_multi},
        "selection": chosen,
        "reading": meaning,
        "arm_table": tables,
        "retrieval": retrieval_differences(stage1, per_question),
        "reproduction": first_of(runs, "reproduction.json"),
        "rank_check": read(runs[0] / "rank_check.json"),
        "download": read(runs[0] / "stage_download.json"),
        "counts": read(runs[0] / "stage0_counts.json"),
        "engineering_failures": failures,
    }


if __name__ == "__main__":
    print(json.dumps(report([Path(arg) for arg in sys.argv[1:]]), ensure_ascii=False, indent=1))
