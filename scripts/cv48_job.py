#!/usr/bin/env python3
"""CV48: whether the answers sft7_hint (and sft_jem) got wrong have the gold's type: a date, a number, a place, an article title, or other.
No generation, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv48_job.py --out {OUT}
    python scripts/cv48_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-17_CV48.md. SFT07's evaluation saved the answers (Drive data/sft07eval/62650f77b1db/answers/: hint7_hint is the
current reader and prompt, jem_plain RUN028's). Each answer is sorted by CV41's rule against the ten CV35 saved for RUN028's search, and both
the answer and the gold get a type by mechanical rules (the corpus's article titles for proper nouns). {OUT} is mirrored to Drive
runs/<run_id>/ with counts, and each question's class and type names keyed by q_id only; no question, answer, gold or chunk leaves the VM.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv12_job  # noqa: E402
import cv36_job  # noqa: E402
import cv37_job  # noqa: E402
import cv41_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import start_namespace  # noqa: E402

CV35_COMMIT = cv36_job.CV35_COMMIT
SFT07EVAL_COMMIT = "62650f77b1db"  # The bundle whose run saved SFT07's answers in Drive data/sft07eval/<commit>/answers/.
ARMS = ("hint7_hint", "jem_plain")  # hint7_hint is RUN034's reader and prompt; jem_plain RUN028's.
TYPES = ("empty", "yes_no", "date", "number", "place", "title", "other")
DATE = re.compile(r"\d+(?:年代|年|月|日|世紀)")
PLACE_ENDS = ("都", "道", "府", "県", "市", "区", "町", "村", "郡", "国", "州", "島", "山", "川", "湖", "半島")
ABSTAIN = cvset.normalize(cvset.ABSTAIN_ANSWER)


def answer_type(text: str, titles: set) -> str:
    """One normalized string's type, the first rule that holds. Words only: it says nothing of what the string means."""
    if not text or text == ABSTAIN:
        return "empty"
    if text in cvset.YES_NO:
        return "yes_no"
    if DATE.search(text):
        return "date"
    if any(character.isdigit() for character in text):
        return "number"
    if text.endswith(PLACE_ENDS):
        return "place"
    return "title" if text in titles else "other"


def typed(item: dict, row: dict, ids: list, chunks, titles: set) -> dict:
    """CV41's class with the answer's type and the gold's types. Names and numbers only."""
    found = cv41_job.classify(item, row, ids, chunks)
    answer = row.get("answer")
    predicted = cvset.normalize(answer) if isinstance(answer, str) else ""
    golds = sorted({answer_type(gold, titles) for gold in item["gold_norm"]})
    kind = answer_type(predicted, titles)
    return {"class": found["class"], "answer_exact_alias": found["answer_exact_alias"], "chosen_rank": found["chosen_rank"], "gold_types": golds, "answer_type": kind,
            "type_match": int(kind in golds)}


def describe(records: dict, groups: dict) -> dict:
    """By group and class: how many answers have the gold's type; and, for the wrong answers, the gold's types against the answer's type."""
    found = {}
    for group, ids in groups.items():
        by_class = {}
        for name in cv41_job.CLASSES:
            members = [q for q in ids if records[q]["class"] == name]
            by_class[name] = {"n": len(members), "type_match": sum(records[q]["type_match"] for q in members)}
        wrong = [q for q in ids if records[q]["class"] != "correct"]
        found[group] = {"n": len(ids), "classes": by_class, "confusion": dict(sorted(Counter(f"{'|'.join(records[q]['gold_types'])}>{records[q]['answer_type']}" for q in wrong).items())),
                        "gold_types": dict(sorted(Counter("|".join(records[q]["gold_types"]) for q in ids).items()))}
    return found


def load_answers(sft07eval_pack: Path, items: list) -> dict:
    found = {}
    for arm in ARMS:
        path = Path(sft07eval_pack) / "answers" / f"{arm}.json"
        if not path.exists():
            raise RuntimeError(f"engineering 失敗: SFT07 の回答がない: {arm}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["questions_sha"] != cv02_job.questions_sha(items):
            raise RuntimeError(f"engineering 失敗: SFT07 の {arm} の問題の集合が違う")
        found[arm] = saved["answers"]
    return found


def corpus_titles(chunks_dir: str) -> set:
    return {cvset.normalize(row["title"]) for row in cv01_job.iter_chunks(chunks_dir)}


def run(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, sft07eval_pack: Path, retriever: str = "ruri", **expected) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    STAGE["name"] = "保存物を読む"
    generation, composed, items, ids_of, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    answers = load_answers(sft07eval_pack, items)
    _, namespace = start_namespace("cv48", work, local_data, retriever, items)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    STAGE["name"] = "記事の題名を集める"
    titles = corpus_titles(namespace["CHUNKS_DIR"])
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}

    STAGE["name"] = "分ける"
    records = {arm: {item["q_id"]: typed(item, row, ids_of[item["q_id"]], chunks, titles) for item, row in zip(items, answers[arm])} for arm in ARMS}
    for arm in ARMS:
        write_json(out / "classes" / f"{arm}.json", records[arm])
    summary = {"n": len(items), "n_titles": len(titles), "groups": groups, "arms": {arm: describe(records[arm], groups) for arm in ARMS},
               "class_counts": {arm: {group: cv41_job.kind_counts(records[arm], ids) for group, ids in groups.items()} for arm in ARMS}, "complete": True}
    write_json(out / "summary.json", summary)
    log("分けた:", {arm: sum(record["type_match"] for record in records[arm].values() if record["class"] != "correct") for arm in ARMS}, "問が、外して型が合う")
    return summary


def check_rules() -> None:
    """The types on made-up strings."""
    titles = {"甲山太郎", "乙"}
    cases = {"": "empty", ABSTAIN: "empty", "はい": "yes_no", "1950年1月1日": "date", "19世紀": "date", "1990年代": "date", "3776m": "number", "約100人": "number",
             "長野県": "place", "富士山": "place", "甲山太郎": "title", "丙丁": "other"}
    for text, wanted in cases.items():
        found = answer_type(cvset.normalize(text), titles)
        if found != wanted:
            raise RuntimeError(f"合成データでの確認に失敗: {text!r} が {found}（{wanted} のはず）")
    table = {1: {"chunk_id": 1, "title": "甲", "text": "甲は1900年に乙県で生まれ、1950年に没した。"}, 2: {"chunk_id": 2, "title": "丁", "text": "丁は1800年にできた。"}}
    chunks = eda01_job.Chunks(lambda ids: [table[i] for i in ids])
    item = {"q_id": "a", "question": "甲の生年は", "gold_norm": ["1900年"], "support_norm": []}
    same = typed(item, {"answer": "1950年", "chunk": 1}, [2, 1], chunks, titles)
    other = typed(item, {"answer": "1800年", "chunk": 2}, [2, 1], chunks, titles)
    wrong_type = typed(item, {"answer": "乙県", "chunk": 1}, [2, 1], chunks, titles)
    if (same["class"], same["type_match"], other["class"], other["type_match"], wrong_type["type_match"]) != ("right_chunk_wrong_span", 1, "wrong_chunk_its_span", 1, 0):
        raise RuntimeError("合成データでの確認に失敗: 分類と型の一致")


def smoke(out: Path) -> None:
    cv41_job.check_rules()
    check_rules()
    write_json(out / "smoke_ok.json", {"rules": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv48]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    local_data = "/content/rag_data"
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        run(args.out, args.out.parent / "work", local_data, cv02_pack=drive / "data" / "cv02" / eda01_job.CV02_COMMIT, cv24_pack=drive / "data" / "cv24" / CV24_COMMIT,
            cv35_pack=drive / "data" / "cv35" / CV35_COMMIT, sft07eval_pack=drive / "data" / "sft07eval" / SFT07EVAL_COMMIT)
    finally:
        stop.set()
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The official cells' models must not hold the exit or the log pipe.
