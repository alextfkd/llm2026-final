#!/usr/bin/env python3
"""Apply the CV02 card's rules to the numbers in its run folders. No question or answer text.

A run that hit the time budget continues in a new run folder, so pass every folder of the campaign, first run first.
Give it the Drive runs/ folders: the audits/ copy leaves out stage1_per_question.json, which two checks need.

Usage: python3 scripts/cv02_report.py <run folder> [<run folder> ...] > audits/<first run_id>/report.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvset  # noqa: E402

PRIMARY = "answer_exact"
METRICS = ("answer_exact", "answer_contains", "half", "chunk_has_answer", "chunk_in_support", "abstain", "answer_none")
CV01_COUNTS = {"tier:multi:strict": 139, "tier:niilc": 519}
MAX_RANK_DIFF_SHARE = 0.01
MAX_ANSWER_NONE = 0.05
MAX_ARM_SECONDS = 90 * 60


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_arms(runs: list) -> tuple[dict, list]:
    """A run that died before its answers reached Drive repeats that arm later. The later run is the one that counts."""
    arms: dict = {}
    repeated = []
    for run in runs:
        for path in sorted((run / "arms").glob("*.json")):
            if path.stem in arms:
                repeated.append(path.stem)
            arms[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return arms, repeated


def values(arm: dict, ids: list, metric: str) -> list:
    return [arm["per_question"][q][metric] for q in ids]


def difference(a: dict, b: dict, ids: list, metric: str) -> dict:
    return cvset.paired_ci(values(a, ids, metric), values(b, ids, metric))


def by_group(a: dict, b: dict, groups: dict, metric: str) -> dict:
    return {name: difference(a, b, ids, metric) for name, ids in groups.items() if ids}


def table(arms: dict, groups: dict) -> dict:
    result: dict = {}
    for name, arm in arms.items():
        result[name] = {"seconds": arm["seconds"]}
        for group, ids in groups.items():
            rows = [arm["per_question"][q] for q in ids]
            if rows:
                result[name][group] = {
                    "n": len(rows), "answer_len_median": statistics.median(row["answer_len"] for row in rows),
                    **{m: round(sum(r[m] for r in rows if m in r) / sum(m in r for r in rows), 4)
                       for m in METRICS if any(m in r for r in rows)}}
    return result


def direction(arms: dict, groups: dict) -> dict:
    """base − old_sampling. Officially run001 → run002 gained 14 points."""
    if not {"base", "old_sampling"} <= set(arms):
        return {"verdict": "missing"}
    differences = {m: by_group(arms["base"], arms["old_sampling"], groups, m) for m in (PRIMARY, "answer_contains", "half")}
    primary = differences[PRIMARY]["multi"]
    verdict = "agrees" if primary["low"] > 0 else "reversed" if primary["high"] < 0 else "undetected"
    return {"verdict": verdict, "differences": differences}


def losses(arms: dict, groups: dict, usable: bool) -> dict:
    """R and G from base and oracle. If the two metrics disagree the card treats it as the middle case and discloses it."""
    if not {"base", "oracle"} <= set(arms):
        return {"verdict": "missing"}
    split = {metric: {name: cvset.split_losses(values(arms["base"], ids, metric), values(arms["oracle"], ids, metric))
                      for name, ids in groups.items() if ids} for metric in (PRIMARY, "answer_contains")}
    verdicts = {metric: split[metric]["multi"]["verdict"] for metric in split}
    conflict = len(set(verdicts.values())) > 1
    verdict = "both" if conflict else verdicts[PRIMARY]
    return {"verdict": verdict if usable else "not_usable", "rule_verdict": verdict, "metric_conflict": conflict, "split": split}


def rerank_decision(arms: dict, groups: dict, usable: bool) -> dict:
    """The card uses arm comparisons only once the CV's direction agrees with the official scores."""
    if not {"base", "rerank"} <= set(arms):
        return {"verdict": "missing"}
    differences = by_group(arms["rerank"], arms["base"], groups, PRIMARY)
    niilc = differences.get("niilc")
    verdict = "do_not_try" if differences["multi"]["high"] < 0 else "try_officially"
    return {"verdict": verdict if usable else "not_usable", "rule_verdict": verdict,
            "disclose_niilc_lower": bool(niilc and niilc["high"] < 0), "differences": differences}


def prompt_record(arms: dict, groups: dict) -> dict:
    if not {"base", "prompt_v2"} <= set(arms):
        return {"verdict": "missing"}
    return {"verdict": "record_only", "differences": by_group(arms["prompt_v2"], arms["base"], groups, PRIMARY)}


def retrieval_comparison(stage1: dict | None, per_question: dict | None) -> dict:
    """The reranker against plain retrieval, on every question the job ranked. CV01 had no niilc check for it."""
    if not stage1 or not per_question:
        return {"status": "missing"}
    plain, reranked = per_question[stage1["retriever"]], per_question[stage1["reranker"]]
    multi = sorted(q for q in plain if q.startswith("cv_jem_"))
    niilc = sorted(q for q in plain if q.startswith("cv_nii_"))

    def gain(ids: list, metric: str) -> dict:
        return cvset.paired_ci([reranked[q][metric] for q in ids], [plain[q][metric] for q in ids])

    return {"means": stage1["configs"], "strict": stage1.get("strict"),
            "reranker_multi_both_articles@10": gain(multi, "both_articles@10"),
            "reranker_niilc_answer_hit@10": gain(niilc, "answer_hit@10"), "n": {"multi": len(multi), "niilc": len(niilc)}}


def descriptive(arms: dict, groups: dict, stage1: dict | None, per_question: dict | None) -> dict:
    """Written after seeing the results, outside the card's rules. Nothing here decides anything."""
    if not arms:
        return {}
    multi = groups["multi"]
    result: dict = {"answer_exact_on_301": {name: round(sum(values(arm, multi, PRIMARY)) / len(multi) * 301, 1)
                                            for name, arm in arms.items()}}
    if not stage1 or not per_question:
        return result
    # answer_hit exists only where the answer is rare enough, so these rows are fewer than the arm's questions.
    ranking = {"oracle": "oracle", "rerank": stage1["reranker"]}
    result["given_answer_in_contexts"] = {}
    for name, arm in arms.items():
        ranks = per_question[ranking.get(name, stage1["retriever"])]
        result["given_answer_in_contexts"][name] = {}
        for group in cvset.GEN_GROUPS:
            measured = [q for q in groups[group] if "answer_hit@10" in ranks[q]]
            shown = [q for q in measured if ranks[q]["answer_hit@10"]]
            result["given_answer_in_contexts"][name][group] = {
                "n": len(measured), "n_in_contexts": len(shown),
                **{m: round(sum(values(arm, shown, m)) / len(shown), 3) if shown else None
                   for m in ("answer_exact", "answer_contains", "abstain")}}
    return result


def engineering_failures(runs: list, arms: dict, per_question: dict | None, counts: dict | None) -> list:
    failures = []
    download = read(runs[0] / "stage_download.json") or {}
    if not download.get("fresh_runtime"):
        failures.append("1 回目の実行が新しいランタイムでない")
    check = read(runs[0] / "rank_check.json") or {"status": "missing"}
    if check["status"] != "ok" or not check["n_common"]:
        failures.append("CV01 の順位と比べられていない")
    elif check["share_diff_top10"] > MAX_RANK_DIFF_SHARE:
        failures.append(f"上位 10 件が CV01 と違う問題が {check['share_diff_top10']:.2%}")
    for key, expected in CV01_COUNTS.items():
        found = (counts or {}).get("counts", {}).get(key)
        if found != expected:
            failures.append(f"{key} が CV01 の {expected} 問と違う: {found}")
    if not per_question or "oracle" not in per_question:
        failures.append("stage1_per_question.json が無く、oracle を確認できていない")
    else:
        multi = [row for q, row in per_question["oracle"].items() if q.startswith("cv_jem_")]
        if not multi or any(row["both_articles@10"] != 1 for row in multi):
            failures.append("oracle の both_articles@10 が 1.0 でない")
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


def void(section: dict, reason: str) -> dict:
    return {**section, "verdict": reason, "rule_verdict": section.get("rule_verdict", section["verdict"])}


def report(runs: list) -> dict:
    all_arms, repeated = load_arms(runs)
    counts = read(runs[0] / "stage0_counts.json")
    stage1 = read(runs[0] / "stage1_retrieval.json")
    per_question = read(runs[0] / "stage1_per_question.json")
    last = read(runs[-1] / "summary.json") or {}
    comparable = len({tuple(arm["q_ids"]) for arm in all_arms.values()}) <= 1
    arms = all_arms if comparable else {}  # Paired comparisons need the same questions; the failure below says why.
    groups: dict = {}
    if arms:
        groups = dict(next(iter(arms.values()))["groups"])
        groups["multi"] = groups["comparison"] + groups["compositional"]
    n_multi = len(groups.get("multi", []))
    n_retrieval = (counts or {}).get("counts", {}).get("tier:multi", 0)
    moved = direction(arms, groups)
    split = losses(arms, groups, moved["verdict"] != "reversed")
    rerank = rerank_decision(arms, groups, moved["verdict"] == "agrees")
    failures = engineering_failures(runs, all_arms, per_question, counts)
    ruler = {"generation": cvset.gate_for_count(n_multi), "n_generation": n_multi,
             "retrieval": cvset.gate_for_count(n_retrieval), "n_retrieval": n_retrieval}
    # The card: an engineering failure means no evaluation, and a set under 100 questions is no ruler.
    reason = "void_engineering_failure" if failures else "void_too_few_questions" if arms and n_multi < 100 else None
    if reason:
        moved, split, rerank = void(moved, reason), void(split, reason), void(rerank, reason)
    return {
        "runs": [run.name for run in runs], "arms_done": sorted(all_arms), "repeated_arms": repeated,
        "complete": bool(last.get("complete")), "remaining": last.get("remaining"),
        "n": {name: len(ids) for name, ids in groups.items()},
        "ruler": ruler,
        "direction": moved,
        "losses": split,
        "rerank": rerank,
        "prompt_v2": prompt_record(arms, groups),
        "arm_table": table(arms, groups),
        "retrieval": retrieval_comparison(stage1, per_question),
        "descriptive": descriptive(arms, groups, stage1, per_question),
        "download": read(runs[0] / "stage_download.json"),
        "rank_check": read(runs[0] / "rank_check.json"),
        "counts": counts,
        "engineering_failures": failures,
    }


if __name__ == "__main__":
    print(json.dumps(report([Path(arg) for arg in sys.argv[1:]]), ensure_ascii=False, indent=1))
