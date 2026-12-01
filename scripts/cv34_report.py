#!/usr/bin/env python3
"""Apply the CV34 card's lines to the arms' numbers. Nothing it writes or prints holds a question, a bridge name, a query, a q_id or chunk text.

Usage: python3 scripts/cv34_report.py <runs/<run_id> folder> [<runs/<run_id> folder> ...] > audits/<last run_id>/report.json

The card is prompts/2026-11-12_CV34.md; its lines live here. scripts/cv34_job.py calls readings() and render() and writes
readings.json, summary.json and summary.md into {OUT}. This command reads the arms of one or more run folders (a later
run of the same bundle continues the earlier one; the later copy of an arm counts), applies the lines again and prints
the aggregates: levels, differences with their bootstrap ranges, controls, readings, the overall verdict of each writer
and the stage counts. It also says whether the last folder's readings.json says the same (same_as_job).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cvset  # noqa: E402
from cv02_report import load_arms, read  # noqa: E402
from cv05_report import EXPECTED_MEASURABLE, PRIMARY, groups_of, measurable  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from markdown_table import grid, show  # noqa: E402

CARD = "prompts/2026-11-12_CV34.md"
REFERENCE = "base"
WRITTEN, HOP, GATE, GIVEN, JEM = "written_r2", "hop_r2", "written_gate_r2", "given_r2", "hop_jem_r2"
ARMS = (REFERENCE, WRITTEN, HOP, GATE, GIVEN, JEM)  # In the order they run.
HOP_ARMS = (HOP, JEM)  # The new form: Qwen as distributed, then sft_jem.
WRITERS = {HOP: "qwen", JEM: "sft_jem"}
ARM_LIMIT_SEC = 150 * 60  # The card's engineering failure.
MAX_TRUNCATED = 0.10  # A new-form arm whose outputs end at 128 tokens on more than this share: the limit is set wrong.
N_NIILC = 200
GUARD = "answer_hit@10"
# Each scope: the questions (a group of the reference's) and the measure on them.
SCOPES = {"multi": ("multi", PRIMARY), "C1": ("compositional", PRIMARY), "C2": ("comparison", PRIMARY),
          "cv24_both": (CV24_GROUP, "both@10"), "cv24_gold": (CV24_GROUP, "gold@10"), "niilc": ("niilc", GUARD)}
LINES = {"boots": 2000, "seed": 0,  # CV28's.
         "control1": {"level": 0.754, "width": 0.03},  # base's multi all_facts@10 in CV28.
         "control3": {"share": 0.95, "diff": 0.041, "width": 0.03},  # written_r2's phrases against CV28's saved ones, and its multi gain there.
         "cv31_written": {"n": 88, "in_query": 42}}  # Described only, no line: CV31's count of the bridge in Qwen's phrases (47.7%).
EPS = 1e-9  # ±0.03 includes its ends.
WIN, LOSE, FLAT = "win", "lose", "flat"
NONE = "判定なし"
WORDS = {  # Every word this report can write. Fixed words: nothing of a row.
    "reading1": {WIN: "`hop` の形が勝つ", LOSE: "`hop` の形が負ける", FLAT: "差が見えない"},
    "reading4": {WIN: "`sft_jem` が勝つ", LOSE: "`sft_jem` が負ける", FLAT: "差が見えない"},
    "described": {WIN: "勝つ", LOSE: "負ける", FLAT: "差が見えない"},
    "reading2": {"no_loss": "1 段の損なし", "loss": "1 段の損あり"},
    "reading3": {"candidate": "候補", "hold": "保留", "reject": "不採用（この設定）"},
    "overall": {"candidate": "置き換えは候補", "hold": "保留", "reject": "この設定では採らない"},
    "writer": {"qwen": "素の Qwen", "sft_jem": "sft_jem"},
}
WHY = {  # The card's table, top down: which row gave the overall verdict.
    "controls": "対照 1、2 のどれかが外れる", "not_measured": "差を測れない", "control3": "対照 3 が外れる（読み 1 と 4 は判定なし。読み 3 だけで）",
    "reading1_lose": "読み 1 が「負ける」（written_r2 より悪い）", "candidate_win": "読み 3 が「候補」で、読み 1 が「勝つ」",
    "candidate_flat": "読み 3 が「候補」で、読み 1 が「差が見えない」（written_r2 と区別できない。written_r2 は RUN024 で −0.5 だった）",
    "hold": "読み 3 が「保留」", "reject": "読み 3 が「不採用（この設定）」", "engineering": "engineering 失敗",
}
TREATMENT = {
    WORDS["overall"]["candidate"]: "読み手を動かす前に、資料の並び順の問題（CV31）を片づける。次は、同じ 10 件を元の質問の順位で並べて sft_jem に読ませるカードか、RUN のカードかを本人が決める",
    WORDS["overall"]["hold"]: "段階の数え上げで、どこで落ちたかを記録する。方向は閉じない",
    WORDS["overall"]["reject"]: "段階の数え上げで、どこで落ちたかを記録する。方向は閉じない",
    WORDS["reading3"]["reject"]: "段階の数え上げで、どこで落ちたかを記録する。方向は閉じない",
    NONE: "対照か engineering 失敗を調べる",
}
NO_RUN = "どの判定でも、RUN は自動では作らない。"


def side(ci: dict | None) -> str | None:
    """The card's table for a difference: the 95% range above 0, below 0, or anything else (an end at exactly 0 included)."""
    if not ci or ci.get("diff") is None:
        return None
    return WIN if ci["low"] > 0 else LOSE if ci["high"] < 0 else FLAT


def reading2_of(ci: dict | None) -> str | None:
    """Reading 2 (NIILC): no one-step loss when the upper end is 0 or more."""
    if not ci or ci.get("diff") is None:
        return None
    return "no_loss" if ci["high"] >= 0 else "loss"


def reading3_of(ci: dict | None, reading2: str | None) -> str | None:
    """Reading 3 (multi): candidate, hold or reject, as CV28's second verdict with its two holds made one."""
    if not ci or ci.get("diff") is None or reading2 is None:
        return None
    if ci["low"] > 0 and reading2 == "no_loss":
        return "candidate"
    if ci["high"] < 0 or reading2 == "loss":
        return "reject"
    return "hold"


def overall_of(controls_ok: bool, control3_ok: bool, reading1: str | None, reading3: str | None) -> dict:
    """The card's 総合 for one writer, its rows applied from the top."""
    if not controls_ok:
        return {"row": "controls", "label": NONE}
    if reading3 is None:
        return {"row": "not_measured", "label": NONE}
    if not control3_ok:
        return {"row": "control3", "label": WORDS["overall"]["hold"] if reading3 == "candidate" else WORDS["reading3"][reading3]}
    if reading1 is None:
        return {"row": "not_measured", "label": NONE}
    if reading1 == LOSE:
        return {"row": "reading1_lose", "label": WORDS["overall"]["reject"]}
    if reading3 == "candidate":
        return {"row": "candidate_win", "label": WORDS["overall"]["candidate"]} if reading1 == WIN else {"row": "candidate_flat", "label": WORDS["overall"]["hold"]}
    return {"row": reading3, "label": WORDS["overall"][reading3]}


def writer_of(hop_label: str, jem_label: str, reading4: str | None) -> str | None:
    """The card: one candidate is recorded; two are split by reading 4, sft_jem only when it wins."""
    candidate = WORDS["overall"]["candidate"]
    if hop_label == candidate and jem_label == candidate:
        return "sft_jem" if reading4 == WIN else "qwen"
    if hop_label == candidate:
        return "qwen"
    if jem_label == candidate:
        return "sft_jem"
    return None


def hop_failures(cost: dict) -> list:
    """The card's engineering failures of a new-form arm, from its counts: names and numbers only."""
    n = cost.get("n_questions") or 0
    failures = []
    truncated = cost.get("n_hop_truncated")
    if truncated is None:
        failures.append("128 トークンで切れたかを数えられない")
    elif truncated > MAX_TRUNCATED * n:
        failures.append(f"128 トークンで切れた出力が {truncated} 問（全 {n} 問）")
    if n and cost.get("n_hop_unreadable") == n:
        failures.append(f"読み取りが全 {n} 問で失敗した")
    return failures


def arm_failures(arms: dict) -> dict:
    """The card's engineering failures that the arms show. hop_jem_r2's own void only reading 4 and its own verdict."""
    found: dict = {"global": [], "hop_jem": []}

    def add(arm: str, why: str) -> None:
        found["hop_jem" if arm == JEM else "global"].append(why)

    for arm in ARMS:
        if arm not in arms:
            add(arm, f"腕がない: {arm}")
    reference = arms.get(REFERENCE)
    for name, record in arms.items():
        if reference is not None and list(record["q_ids"]) != list(reference["q_ids"]):
            add(name, f"腕 {name} の問題の ID が {REFERENCE} と違う")
        if record.get("seconds", 0) > ARM_LIMIT_SEC:
            add(name, f"腕 {name} が 150 分を超えた")
        if name in HOP_ARMS:
            for why in hop_failures(record.get("cost", {})):
                add(name, f"腕 {name}: {why}")
    return found


def run_failures(runs: list) -> dict:
    """What the run folders say: a job that stopped names its arm in failure.json; a later run that holds that arm supersedes it."""
    found: dict = {"global": [], "hop_jem": [], "superseded": []}
    for index, run in enumerate(runs):
        failure = read(run / "failure.json")
        if failure is not None:
            arm = failure.get("arm")
            if any((later / "arms" / f"{arm}.json").exists() for later in runs[index + 1:]):
                found["superseded"].append(f"{run.name}: {arm}")
            else:
                found["hop_jem" if arm == JEM else "global"] += [f"腕 {arm}: {why}" for why in failure.get("reasons", [])] or [f"腕 {arm} で止まった"]
            continue
        ops = read(run / "ops_run.json")
        if ops is not None and ops.get("return_code") != 0:
            found["global"].append(f"{run.name} の終了コードが {ops.get('return_code')}")
    return found


def model_failures(jem_model: dict | None) -> list:
    """sft_jem's copy must be the one on Hugging Face at the revision configs/derived_models.json names, when that can be read."""
    hf = (jem_model or {}).get("hf") or {}
    if hf.get("checked") and not hf.get("same_weights"):
        return [f"sft_jem の重みが Hugging Face の revision と違う: {sorted(hf.get('differ', []))}"]
    return []


def scope_ids(reference: dict, groups: dict) -> dict:
    ids = {}
    for scope, (group, _) in SCOPES.items():
        members = groups.get(group, [])
        ids[scope] = measurable(reference, members) if group in ("multi", "comparison", "compositional") else list(members)
    return ids


def level_of(record: dict, ids: list, metric: str) -> float | None:
    found = [record["per_question"][q][metric] for q in ids if record["per_question"][q].get(metric) is not None]
    return round(sum(found) / len(found), 4) if found else None


def difference(arms: dict, a: str, b: str, scope: str, ids: dict, lines: dict) -> dict:
    """a − b over the same questions: the mean and the paired bootstrap's 95% range. None when an arm is missing."""
    metric = SCOPES[scope][1]
    if a not in arms or b not in arms:
        return {"n": 0, "diff": None, "low": None, "high": None}
    first, second = arms[a]["per_question"], arms[b]["per_question"]
    measured = [q for q in ids[scope] if first[q].get(metric) is not None and second[q].get(metric) is not None]
    return cvset.paired_ci([first[q][metric] for q in measured], [second[q][metric] for q in measured], boots=lines["boots"], seed=lines["seed"])


def worded(ci: dict, words: dict) -> dict:
    found = side(ci)
    return {"ci": ci, "side": found, "label": words[found] if found else NONE}


def share_of(numerator: dict, denominator: dict) -> float | None:
    top, bottom = numerator.get("diff"), denominator.get("diff")
    return None if top is None or not bottom else round(top / bottom, 4)


def writer_readings(arms: dict, writer: str, ids: dict, lines: dict) -> dict:
    """Readings 1 to 3 with this writer in hop_r2's place."""
    first = difference(arms, writer, WRITTEN, "C1", ids, lines)
    second = difference(arms, writer, REFERENCE, "niilc", ids, lines)
    third = difference(arms, writer, REFERENCE, "multi", ids, lines)
    r1, r2 = side(first), reading2_of(second)
    r3 = reading3_of(third, r2)
    return {"reading1": {"ci": first, "side": r1, "label": WORDS["reading1"][r1] if r1 else NONE},
            "reading2": {"ci": second, "value": r2, "label": WORDS["reading2"][r2] if r2 else NONE},
            "reading3": {"ci": third, "value": r3, "label": WORDS["reading3"][r3] if r3 else NONE},
            "described": {scope: worded(difference(arms, writer, WRITTEN, scope, ids, lines), WORDS["described"]) for scope in ("multi", "C2", "cv24_both")}}


def written_vs_cv31(record: dict | None, lines: dict) -> dict:
    """The card: written_r2's "in the query" count over the 88 compositional questions, beside CV31's 42 of 88. Described only."""
    cv31 = lines.get("cv31_written", {"n": 88, "in_query": 42})
    found = {"cv31": {**cv31, "share": round(cv31["in_query"] / cv31["n"], 4)}, "n": None, "in_query": None, "share": None, "in_query_cv31_rule": None}
    counts = ((record or {}).get("stages") or {}).get("targets", {}).get("compositional")
    if counts and counts.get("n"):
        found.update(n=counts["n"], in_query=counts.get("in_query"), share=round(counts.get("in_query", 0) / counts["n"], 4), in_query_cv31_rule=counts.get("in_query_cv31"))
    return found


def readings(arms: dict, failures: dict | None = None, control3_phrases: dict | None = None, jem_model: dict | None = None, lines: dict = LINES) -> dict:
    """The card's controls 1 to 3, readings 1 to 4, the overall verdict of each writer and what is only described. No q_id."""
    failures = failures or {}
    found_failures = arm_failures(arms)
    global_failures = [*found_failures["global"], *failures.get("global", [])]
    jem_failures = [*found_failures["hop_jem"], *failures.get("hop_jem", []), *model_failures(jem_model)]
    result = {"card": CARD, "lines": lines, "arms_done": [arm for arm in ARMS if arm in arms], "engineering_failures": list(dict.fromkeys(global_failures)),
              "hop_jem_failures": list(dict.fromkeys(jem_failures)), "warnings": [], "jem_model": jem_model}
    reference = arms.get(REFERENCE)
    usable = {name: record for name, record in arms.items() if reference is not None and list(record["q_ids"]) == list(reference["q_ids"])}
    if reference is None:
        result.update(controls=None, readings=None, overall={writer: {"row": "engineering", "label": NONE, "why": WHY["engineering"], "treatment": TREATMENT[NONE]} for writer in HOP_ARMS},
                      writer={"value": None, "label": "なし"})
        return result
    groups = groups_of({REFERENCE: reference})
    ids = scope_ids(reference, groups)
    result["n"] = {scope: len(members) for scope, members in ids.items()}
    for scope, group in (("multi", "multi"), ("C2", "comparison"), ("C1", "compositional")):
        if len(ids[scope]) != EXPECTED_MEASURABLE[group]:
            result["warnings"].append(f"{scope} の測れる問題が {len(ids[scope])} 問（{EXPECTED_MEASURABLE[group]} 問のはず）")
    if len(ids["niilc"]) != N_NIILC:
        result["warnings"].append(f"NIILC が {len(ids['niilc'])} 問（{N_NIILC} 問のはず）")
    result["levels"] = {name: {scope: level_of(usable[name], ids[scope], SCOPES[scope][1]) for scope in SCOPES} for name in ARMS if name in usable}

    def diff(a: str, b: str, scope: str) -> dict:
        return difference(usable, a, b, scope, ids, lines)

    level = result["levels"][REFERENCE]["multi"]
    one = lines["control1"]
    control1 = {"level": level, "target": one["level"], "width": one["width"], "ok": level is not None and abs(level - one["level"]) <= one["width"] + EPS}
    given = diff(GIVEN, REFERENCE, "multi")
    control2 = {"ci": given, "ok": given["low"] is not None and given["low"] > 0}
    written = diff(WRITTEN, REFERENCE, "multi")
    three = lines["control3"]
    share = (control3_phrases or {}).get("share")
    control3 = {"phrases": control3_phrases, "share_line": three["share"], "ci": written, "target": three["diff"], "width": three["width"],
                "phrases_ok": share is not None and share >= three["share"] - EPS,
                "diff_ok": written["diff"] is not None and abs(written["diff"] - three["diff"]) <= three["width"] + EPS}
    control3["ok"] = control3["phrases_ok"] and control3["diff_ok"]
    result["controls"] = {"1": control1, "2": control2, "3": control3}
    controls_ok = control1["ok"] and control2["ok"]

    by_writer = {writer: writer_readings(usable, writer, ids, lines) for writer in HOP_ARMS}
    fourth = diff(JEM, HOP, "C1")
    r4 = side(fourth)
    jem_void = bool(result["hop_jem_failures"])
    reading4 = {"ci": fourth, "side": r4, "rule_label": WORDS["reading4"][r4] if r4 else NONE}
    reading4["label"] = NONE if global_failures or jem_void or not control3["ok"] else reading4["rule_label"]
    for writer, found in by_writer.items():
        void = bool(global_failures) or (writer == JEM and jem_void)
        if not control3["ok"] or void:
            found["reading1"]["rule_label"], found["reading1"]["label"] = found["reading1"]["label"], NONE
        for name in ("reading2", "reading3"):
            found[name]["rule_label"] = found[name]["label"]
            if void:
                found[name]["label"] = NONE
    result["readings"] = {"1": by_writer[HOP]["reading1"], "2": by_writer[HOP]["reading2"], "3": by_writer[HOP]["reading3"], "4": reading4,
                          "1_described": by_writer[HOP]["described"]}
    result["hop_jem_readings"] = {"1": by_writer[JEM]["reading1"], "2": by_writer[JEM]["reading2"], "3": by_writer[JEM]["reading3"], "1_described": by_writer[JEM]["described"]}

    overall = {}
    for writer, found in by_writer.items():
        rule = overall_of(controls_ok, control3["ok"], found["reading1"]["side"], found["reading3"]["value"])
        void = bool(global_failures) or (writer == JEM and jem_void)
        overall[writer] = {"row": "engineering" if void else rule["row"], "label": NONE if void else rule["label"], "rule_row": rule["row"], "rule_label": rule["label"],
                           "why": WHY["engineering"] if void else WHY[rule["row"]]}
        overall[writer]["treatment"] = TREATMENT.get(overall[writer]["label"], "")
    result["overall"] = overall
    chosen = writer_of(overall[HOP]["label"], overall[JEM]["label"], r4 if reading4["label"] != NONE else None)
    result["writer"] = {"value": chosen, "label": WORDS["writer"][chosen] if chosen else "なし"}

    scopes = ("C1", "C2", "multi", "niilc")
    oracle = {"multi": diff(GIVEN, REFERENCE, "multi"), "cv24_both": diff(GIVEN, REFERENCE, "cv24_both")}
    result["described"] = {
        "hop_minus_gate": {scope: diff(HOP, GATE, scope) for scope in scopes},
        "gate_minus_written": {scope: diff(GATE, WRITTEN, scope) for scope in scopes},
        "minus_base": {name: {scope: diff(name, REFERENCE, scope) for scope in SCOPES} for name in ARMS if name != REFERENCE},
        "share_of_oracle": {name: {scope: share_of(diff(name, REFERENCE, scope), oracle[scope]) for scope in oracle} for name in (WRITTEN, HOP, GATE, JEM)},
        "stages": {name: usable[name].get("stages") for name in (WRITTEN, HOP, GATE, JEM) if name in usable},
        "written_vs_cv31": written_vs_cv31(usable.get(WRITTEN), lines),
        "gate_read": usable[GATE].get("gate_read") if GATE in usable else None,
        "cost": {name: {key: usable[name].get("cost", {}).get(key) for key in ("n_questions", "n_with_llm_queries", "n_hop_unreadable", "n_hop_truncated", "hop_reasons", "llm_seconds", "llm_prompts_run")}
                 for name in ARMS if name in usable and name != REFERENCE},
        "seconds": {name: usable[name].get("seconds") for name in ARMS if name in usable},
    }
    result["no_run"] = NO_RUN
    return result


def signed(value, digits: int = 4) -> str:
    return "—" if value is None else f"{value:+.{digits}f}".replace("-", "−")


def ranged(ci: dict | None) -> str:
    return "—" if not ci or ci.get("diff") is None else f"{signed(ci['diff'])}（{signed(ci['low'])} 〜 {signed(ci['high'])}、{ci['n']} 問）"


def stage_rows(stages: dict) -> list:
    rows = []
    for name, found in stages.items():
        if not found:
            continue
        for group, counts in found.get("targets", {}).items():
            rows.append([name, group, counts.get("n"), counts.get("visible"), counts.get("said"), counts.get("said_exact"), counts.get("gate"), counts.get("in_query"),
                         counts.get("used_with_target")])
    return rows


FUNNEL = ("n", "all_facts@10", "not_said", "said_but_gated_out", "gate_not_top10", "gate_top10", "in_query_top10")


def funnel_rows(stages: dict) -> list:
    """C1's measurable questions: where the bridge fell (B not said, said but the check failed, a query that did not reach the 10)."""
    return [[name, *(found.get("c1_measurable", {}).get(key) for key in FUNNEL)] for name, found in stages.items() if found]


def phrase_rows(stages: dict) -> list:
    rows = []
    for name, found in stages.items():
        for group, counts in (found or {}).get("phrases", {}).items():
            n = counts.get("n") or 0
            rows.append([name, group, n, counts.get("with_phrase"), round(counts.get("with_phrase", 0) / n, 4) if n else None, counts.get("unreadable"), counts.get("truncated")])
    return rows


def render(read: dict, summary: dict | None = None) -> str:
    """The page for the owner and the agent: counts, levels, differences and the readings. No question, bridge name, query, q_id or chunk text."""
    lines = ["# CV34 2 段目の語句を「1 ホップ目の答えを入れた問い」に替えると、2 段の問題の検索は良くなるか（検索だけ）", "",
             f"件数、平均、差だけを書く。問題文、B、問い、資料の本文、q_id は書かない。線と読み方はカード `{CARD}` にあり、線は `scripts/cv34_report.py` にある。", ""]
    if summary:
        lines += [f"終わった腕: {summary.get('done')} / 前の実行で終わった腕: {summary.get('finished_before')} / 残り: {summary.get('remaining')}", ""]
    lines += ["## engineering 失敗", "", f"全体: {read['engineering_failures'] or 'なし'}", "", f"hop_jem_r2 だけ（読み 4 と hop_jem_r2 の判定だけを判定なしにする）: {read['hop_jem_failures'] or 'なし'}", ""]
    if read.get("warnings"):
        lines += [f"注意（線ではない）: {read['warnings']}", ""]
    if read.get("controls") is None:
        return "\n".join(lines + ["base の腕がない。", "", NO_RUN])
    lines += ["## 水準", ""] + grid(["腕", *SCOPES], [[name, *(found[scope] for scope in SCOPES)] for name, found in read["levels"].items()])
    controls = read["controls"]
    phrases = controls["3"]["phrases"] or {}
    lines += ["## 対照", "",
              f"1. base の multi の all_facts@10 = {show(controls['1']['level'])}（{controls['1']['target']} ± {controls['1']['width']}）: {show(controls['1']['ok'])}",
              f"2. given_r2 − base（multi）= {ranged(controls['2']['ci'])}: {show(controls['2']['ok'])}",
              f"3. written_r2 の語句が CV28 と同じ問題 {phrases.get('same')} / {phrases.get('n')}（{show(phrases.get('share'))}、線 {controls['3']['share_line']}）: {show(controls['3']['phrases_ok'])}。"
              f"written_r2 − base（multi）= {ranged(controls['3']['ci'])}（{controls['3']['target']} ± {controls['3']['width']}）: {show(controls['3']['diff_ok'])}", ""]
    for title, found in (("hop_r2", read["readings"]), ("hop_jem_r2（読み 1〜3 の線を hop_r2 の代わりに当てる）", read["hop_jem_readings"])):
        lines += [f"## 読み（{title}）", ""] + grid(["読み", "差（95% の幅）", "読み"], [
            ["1. − written_r2（C1）", ranged(found["1"]["ci"]), found["1"]["label"]],
            ["2. − base（NIILC の answer_hit@10）", ranged(found["2"]["ci"]), found["2"]["label"]],
            ["3. − base（multi）", ranged(found["3"]["ci"]), found["3"]["label"]]]
            + [[f"記述: − written_r2（{scope}）", ranged(one["ci"]), one["label"]] for scope, one in found["1_described"].items()])
    four = read["readings"]["4"]
    lines += [f"**読み 4**（hop_jem_r2 − hop_r2、C1）: {ranged(four['ci'])} → {four['label']}", ""]
    lines += ["## 総合（上から順に当てる）", ""] + grid(["書き手", "総合", "当たった行", "扱い"], [
        [name, found["label"], found["why"], found["treatment"]] for name, found in read["overall"].items()])
    lines += [f"書き手: {read['writer']['label']}", "", NO_RUN, ""]
    described = read["described"]
    lines += ["## 記述（線なし）", ""] + grid(["差", "C1", "C2", "multi", "NIILC"], [
        ["hop_r2 − written_gate_r2", *(ranged(described["hop_minus_gate"][scope]) for scope in ("C1", "C2", "multi", "niilc"))],
        ["written_gate_r2 − written_r2", *(ranged(described["gate_minus_written"][scope]) for scope in ("C1", "C2", "multi", "niilc"))]])
    lines += ["上限に対して届いた割合（[腕 − base] ÷ [given_r2 − base]）", ""] + grid(["腕", "multi", "CV24 both@10"], [
        [name, found["multi"], found["cv24_both"]] for name, found in described["share_of_oracle"].items()])
    lines += ["段階の数え上げ（2 記事をつなぐ問い と CV24。CV31 と同じく、正規化した題名が正規化した文に含まれるか）。written_r2 には B がないので「問いに入る」（語句に書いた）だけ", ""] + grid(
        ["腕", "群", "n", "上位 5 件に見える", "B として言う", "B が題名と同じ", "確かめを通る", "問いに入る", "通った問いに入る"], stage_rows(described["stages"]))
    versus = described["written_vs_cv31"]
    lines += [f"written_r2 の「問いに入る」（2 記事をつなぐ問い）: {show(versus['in_query'])} / {show(versus['n'])}（{show(versus['share'])}）。"
              f"CV31 は {versus['cv31']['in_query']} / {versus['cv31']['n']}（{show(versus['cv31']['share'])}）。CV31 の照合（題名を正規化しない）では {show(versus['in_query_cv31_rule'])} / {show(versus['n'])}", ""]
    lines += ["どこで落ちたか（C1 の測れる問題）: B を言わない、言ったが確かめで落ちた、問いはあるが 10 件に入らない", ""] + grid(
        ["腕", "n", "10 件に入る", "B を言わない", "言ったが確かめで落ちた", "確かめを通ったが 10 件に入らない", "確かめを通って 10 件に入る", "語句に入って 10 件に入る"], funnel_rows(described["stages"]))
    lines += ["語句を出した問題の割合（群ごと）", ""] + grid(["腕", "群", "n", "語句を出した", "割合", "読めない", "128 で切れた"], phrase_rows(described["stages"]))
    gate_read = described.get("gate_read")
    if gate_read:
        lines += [f"written_gate_r2 が written_r2 と同じ 5 件を読んだ問題: {gate_read['same_read']} / {gate_read['n']}（違う {gate_read['differ']}。違えば、前の実行の written_r2 の語句を問題ごとに使った）", ""]
    lines += ["## 語句と Qwen の時間", ""] + grid(["腕", "問題", "語句を出した", "読めない", "128 で切れた", "Qwen の秒", "腕の秒"], [
        [name, found["n_questions"], found["n_with_llm_queries"], found["n_hop_unreadable"], found["n_hop_truncated"], found["llm_seconds"], described["seconds"].get(name)]
        for name, found in described["cost"].items()])
    return "\n".join(lines)


def latest(runs: list, name: str) -> dict | None:
    for run in reversed(runs):
        found = read(run / name)
        if found is not None:
            return found
    return None


def report(runs: list) -> dict:
    arms, repeated = load_arms(runs)
    failures = run_failures(runs)
    result = readings(arms, failures, latest(runs, "control3.json"), latest(runs, "jem_model.json"))
    job = read(runs[-1] / "readings.json") if runs else None
    result.update(runs=[run.name for run in runs], repeated_arms=repeated, superseded_failures=failures["superseded"],
                  same_as_job=None if job is None else {"overall": job.get("overall") == json.loads(json.dumps(result["overall"], ensure_ascii=False)),
                                                        "writer": job.get("writer") == result["writer"]})
    return result


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="runs/<run_id> folders that scripts/cv34_job.py wrote, earliest first")
    args = parser.parse_args(argv)
    print(json.dumps(report(args.runs), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
