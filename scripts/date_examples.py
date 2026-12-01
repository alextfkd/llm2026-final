"""Parse Japanese dates and select the held-out DATE01 examples excluded from training."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import cvset

GROUPS = ("date", "plain")
PER_GROUP = 200
RULES = 1

ERAS = {"明治": 1867, "大正": 1911, "昭和": 1925, "平成": 1988, "令和": 2018}  # The year before each era's first.
DATE = re.compile(  # Match the whole normalized answer.
    r"(?P<bc>紀元前)?(?:(?P<era>明治|大正|昭和|平成|令和)?(?P<year>\d{1,4}|元)年(?:(?P<month>\d{1,2})月(?:(?P<day>\d{1,2})日)?)?"
    r"|(?P<month_only>\d{1,2})月(?:(?P<day_only>\d{1,2})日)?|(?P<century>\d{1,2})世紀)")


def parse_date(text):
    """A date-form string as its parts, or None. A year also gives its century, and an era's year becomes a western year."""
    normalized = cvset.normalize(text) if isinstance(text, str) else ""
    found = DATE.fullmatch(normalized)
    if found is None:
        return None
    sign, parts = (-1 if found["bc"] else 1), {}
    if found["century"]:
        grain, month, day = "century", None, None
        parts["century"] = sign * int(found["century"])
    elif found["year"]:
        month, day = found["month"], found["day"]
        grain = "full" if day else "year_month" if month else "year"
        if found["year"] != "元" or found["era"]:  # 元年 without an era names no year.
            year = (1 if found["year"] == "元" else int(found["year"])) + ERAS.get(found["era"], 0)
            if year:
                parts["year"], parts["century"] = sign * year, sign * ((year - 1) // 100 + 1)
    else:
        month, day = found["month_only"], found["day_only"]
        grain = "month_day" if day else "month"
    parts.update({name: int(value) for name, value in (("month", month), ("day", day)) if value})
    return {"grain": grain + ("_era" if found["era"] else ""), "bc": bool(found["bc"]), "parts": parts}


def relate(said: dict, gold: dict) -> str:
    """One date against another, over the parts both have: century, year, month, day."""
    a, g = said["parts"], gold["parts"]
    shared = a.keys() & g.keys()
    if not shared:
        return "not_comparable"
    if any(a[name] != g[name] for name in shared):
        return "other_date"
    more, less = a.keys() - g.keys(), g.keys() - a.keys()
    return "not_comparable" if more and less else "finer" if more else "coarser" if less else "same_value"


def sha(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def group_of(answer):
    """Classify a normalized answer as a date, plain text without digits, or neither."""
    gold = cvset.normalize(answer) if isinstance(answer, str) else ""
    if not gold:
        return None
    if parse_date(gold):
        return "date"
    if any(character.isdigit() for character in gold):
        return None
    return "plain"


def item_of(row: dict, group: str) -> dict:
    return {"q_id": f"cv_date01_{sha(row['id'])[:12]}", "group": group, "source": "awqa01", "row_id": row["id"], "question": row["question"], "answers": [row["answer"]],
            "gold_norm": [cvset.normalize(row["answer"])], "gold_answer": [int(chunk) for chunk in row["gold"]], "answer_df": int(row["answer_df"]), "match": row["match"]}


def select(rows: list, per_group: int = PER_GROUP) -> tuple:
    """The questions, by rule alone: not in SFT01's training rows, in the order of the SHA-256 of the row id, one row per
    article title, until each group is full. Returns the items, the date group first, and the counts."""
    usable = [row for row in rows if not row["in_sft01"]]
    taken, found = set(), {name: [] for name in GROUPS}
    for row in sorted(usable, key=lambda row: sha(row["id"])):
        group = group_of(row["answer"])
        if group is None or len(found[group]) >= per_group or row["title"] in taken:
            continue
        taken.add(row["title"])
        found[group].append(item_of(row, group))
        if all(len(found[name]) >= per_group for name in GROUPS):
            break
    items = [item for name in GROUPS for item in found[name]]
    if len({item["q_id"] for item in items}) != len(items):
        raise RuntimeError("問題の ID が重なった")
    classes = Counter(group_of(row["answer"]) or "other" for row in usable)
    return items, {"rows": len(rows), "in_sft01": len(rows) - len(usable), "classes": {name: classes[name] for name in GROUPS + ("other",)},
                   "selected": {name: len(found[name]) for name in GROUPS}, "per_group": per_group, "rules": RULES}
