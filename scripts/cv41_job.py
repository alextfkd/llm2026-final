#!/usr/bin/env python3
"""CV41: why sft_jem misses answers whose chunk is in RUN028's ten. No generation, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv41_job.py --out {OUT}
    python scripts/cv41_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-13_CV41.md. CV39's saved answers (plain and oracle_first, Drive data/cv39/<commit>/answers/) are sorted, by
mechanical rules, against the ten CV35 saved for RUN028's search (oracle_first's ten rebuilt by CV39's own rule). {OUT} is mirrored to Drive
runs/<run_id>/ with counts and each question's class and numbers keyed by q_id only; no question, answer or chunk leaves the VM.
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
import cv34_job  # noqa: E402
import cv36_job  # noqa: E402
import cv37_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import eda02_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT  # noqa: E402
from cv27_job import CV24_GROUP  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from cv39_job import answer_position, oracle_first  # noqa: E402

CV35_COMMIT = cv36_job.CV35_COMMIT
CV39_COMMIT = "abf5c0d8621e"  # The bundle whose run saved CV39's answers in Drive data/cv39/<commit>/answers/.
ARMS = ("plain", "oracle_first")
CLASSES = ("correct", "not_in_ten", "abstain", "wording", "no_chunk", "right_chunk_wrong_span", "right_chunk_answer_elsewhere", "wrong_chunk_its_span", "wrong_chunk_answer_elsewhere")
KINDS = {"span": ("right_chunk_wrong_span", "right_chunk_answer_elsewhere"), "pick": ("wrong_chunk_its_span", "wrong_chunk_answer_elsewhere"), "wording": ("wording",),
         "silent": ("abstain", "no_chunk")}
READING_GROUPS = ("niilc", "compositional", CV24_GROUP)  # Reading 1's; comparison's yes and no never show in a chunk.
SENTENCE_END = re.compile(r"[。！？!?\n]")
ABSTAIN = cvset.normalize(cvset.ABSTAIN_ANSWER)


def sentences_of(text: str) -> list:
    return [part for part in SENTENCE_END.split(text) if part]


def classify(item: dict, row: dict, ids: list, chunks, target: str | None = None) -> dict:
    """One answer: its class, and numbers about it. Nothing of the question, the answer or a chunk."""
    golds = item["gold_norm"]
    answer = row.get("answer")
    predicted = cvset.normalize(answer) if isinstance(answer, str) else ""
    chosen = row.get("chunk") if row.get("chunk") in ids else None
    text = chunks.text(chosen) if chosen is not None else ""
    gold_rank = eda01_job.position_of(ids, chunks, golds)
    holds = chosen is not None and any(gold in text for gold in golds)
    in_chosen = bool(predicted) and predicted in text
    exact = cvset.alias_scores(answer, item)["answer_exact_alias"]
    if exact:
        found = "correct"
    elif gold_rank is None:
        found = "not_in_ten"
    elif not predicted or predicted == ABSTAIN:
        found = "abstain"
    elif any(gold in predicted or predicted in gold for gold in golds):
        found = "wording"
    elif chosen is None:
        found = "no_chunk"
    elif holds:
        found = "right_chunk_wrong_span" if in_chosen else "right_chunk_answer_elsewhere"
    else:
        found = "wrong_chunk_its_span" if in_chosen else "wrong_chunk_answer_elsewhere"
    record = {"class": found, "answer_exact_alias": exact, "gold_rank": gold_rank, "chosen_rank": ids.index(chosen) + 1 if chosen is not None else None,
              "answer_rank": eda01_job.position_of(ids, chunks, [predicted]) if predicted and predicted != ABSTAIN else None,
              "gold_kind": cvset.gold_kind({"gold_norm": golds, "support_norm": item.get("support_norm") or []})}
    if found == "right_chunk_wrong_span":
        record["same_sentence"] = int(any(predicted in sentence and any(gold in sentence for gold in golds) for sentence in sentences_of(text)))
        record["longer_than_gold"] = int(len(predicted) > max(len(gold) for gold in golds))
    if target:
        record["answered_bridge"] = int(bool(predicted) and (predicted == target or target in predicted))
    return record


def kind_counts(records: dict, ids: list) -> dict:
    counts = Counter(records[q]["class"] for q in ids)
    lost = sum(counts[name] for kind in KINDS.values() for name in kind)
    return {"n": len(ids), "classes": {name: counts[name] for name in CLASSES}, "reading_lost": lost, "kinds": {kind: sum(counts[name] for name in names) for kind, names in KINDS.items()}}


def describe(records: dict, groups: dict) -> dict:
    """Counts by group, and the numbers the card lists beside them."""
    found = {group: kind_counts(records, ids) for group, ids in groups.items()}
    reading = [q for group in READING_GROUPS for q in groups[group]]
    found["reading"] = kind_counts(records, reading)
    lost = [q for q in reading if records[q]["class"] in {name for names in KINDS.values() for name in names}]
    span = [q for q in lost if records[q]["class"] == "right_chunk_wrong_span"]
    found["lost_ranks"] = {"chosen": eda01_job.histogram([records[q]["chosen_rank"] for q in lost]), "gold": eda01_job.histogram([records[q]["gold_rank"] for q in lost])}
    found["span"] = {"n": len(span), "same_sentence": sum(records[q]["same_sentence"] for q in span), "longer_than_gold": sum(records[q]["longer_than_gold"] for q in span),
                     "gold_kind": dict(Counter(records[q]["gold_kind"] for q in span))}
    found["answered_bridge"] = {group: sum(records[q].get("answered_bridge", 0) for q in groups[group]) for group in ("compositional", CV24_GROUP)}
    return found


def oracle_moves(plain: dict, oracle: dict, moved: list) -> dict:
    """The questions whose answer chunk oracle_first moved to the top: did sft_jem take it, and how did the classes change."""
    took = sum(oracle[q]["chosen_rank"] == 1 for q in moved)
    return {"n": len(moved), "took_first": took, "share_took_first": round(took / len(moved), 4) if moved else None,
            "correct_plain": sum(plain[q]["class"] == "correct" for q in moved), "correct_oracle": sum(oracle[q]["class"] == "correct" for q in moved),
            "transitions": dict(sorted(Counter(f"{plain[q]['class']}>{oracle[q]['class']}" for q in moved).items()))}


def load_answers(cv39_pack: Path, items: list) -> dict:
    found = {}
    for arm in ARMS:
        path = Path(cv39_pack) / "answers" / f"{arm}.json"
        if not path.exists():
            raise RuntimeError(f"engineering 失敗: CV39 の回答がない: {arm}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["questions_sha"] != cv02_job.questions_sha(items):
            raise RuntimeError(f"engineering 失敗: CV39 の {arm} の問題の集合が違う")
        found[arm] = saved["answers"]
    return found


def run(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv35_pack: Path, cv39_pack: Path, retriever: str = "ruri", fetch_bytes=cv01_job.fetch, **expected) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    STAGE["name"] = "保存物を読む"
    generation, composed, items, ids_of, _, _ = cv37_job.load_saved(cv02_pack, cv24_pack, cv35_pack, **expected)
    answers = load_answers(cv39_pack, items)
    rows: list = []
    for split in ("train", "dev"):
        rows += json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))
    facts = eda02_job.parse_facts(rows)
    multi = [item for item in generation if item["tier"] == "multi"]
    _, namespace = start_namespace("cv41", work, local_data, retriever, items)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    targets, _ = cv34_job.stage_targets(multi, composed, facts, {item["gold_answer"][0]: chunks(item["gold_answer"][0])["title"] for item in composed})
    groups = {**cv12_job.groups_of(generation), CV24_GROUP: [item["q_id"] for item in composed]}

    STAGE["name"] = "分ける"
    positions = {item["q_id"]: answer_position(item, ids_of[item["q_id"]], chunks) for item in items}
    contexts = {"plain": ids_of, "oracle_first": {q: oracle_first(ids, positions[q]) for q, ids in ids_of.items()}}
    records = {arm: {item["q_id"]: classify(item, row, contexts[arm][item["q_id"]], chunks, targets.get(item["q_id"])) for item, row in zip(items, answers[arm])} for arm in ARMS}
    moved = [q for q, position in positions.items() if position not in (None, 1)]
    summary = {"n": len(items), "in_ten": {group: sum(positions[q] is not None for q in ids) for group, ids in groups.items()},
               "arms": {arm: describe(records[arm], groups) for arm in ARMS}, "oracle_moves": oracle_moves(records["plain"], records["oracle_first"], moved),
               "moved_by_group": {group: sum(q in set(moved) for q in ids) for group, ids in groups.items()}}
    for arm in ARMS:
        write_json(out / "classes" / f"{arm}.json", records[arm])
    write_json(out / "summary.json", {**summary, "complete": True})
    log("分けた:", {arm: summary["arms"][arm]["reading"]["kinds"] for arm in ARMS}, "/ 1 位に動いた問題で 1 位を選んだ:", summary["oracle_moves"]["took_first"], "/", len(moved))
    return summary


def check_rules() -> None:
    """The classes on made-up rows."""
    table = {1: {"chunk_id": 1, "title": "甲", "text": "甲は1900年に乙で生まれた。丙を書いた。"}, 2: {"chunk_id": 2, "title": "丁", "text": "丁は戊にある。"}}
    chunks = eda01_job.Chunks(lambda ids: [table[i] for i in ids])
    item = {"q_id": "a", "question": "甲はどこで生まれたか", "gold_norm": ["乙"], "support_norm": []}
    cases = {"乙": ("correct", 1), "1900年": ("right_chunk_wrong_span", 1), "戊": ("wrong_chunk_its_span", 2), "己": ("wrong_chunk_answer_elsewhere", 2),
             "乙の町": ("wording", 1), "資料からは特定できません": ("abstain", 1), "丙": ("right_chunk_wrong_span", 1)}
    for answer, (wanted, chunk) in cases.items():
        found = classify(item, {"answer": answer, "chunk": chunk}, [2, 1], chunks)
        if found["class"] != wanted:
            raise RuntimeError(f"合成データでの確認に失敗: {wanted} が {found['class']}")
    span = classify(item, {"answer": "1900年", "chunk": 1}, [2, 1], chunks)
    if (span["same_sentence"], span["gold_rank"], span["chosen_rank"]) != (1, 2, 2) or classify(item, {"answer": "丙", "chunk": 1}, [2, 1], chunks)["same_sentence"] != 0:
        raise RuntimeError("合成データでの確認に失敗: 同じ文")
    if classify({**item, "gold_norm": ["庚"]}, {"answer": "乙", "chunk": 1}, [2, 1], chunks)["class"] != "not_in_ten":
        raise RuntimeError("合成データでの確認に失敗: 10 件にない")
    if classify(item, {"answer": "甲", "chunk": 9}, [2, 1], chunks)["class"] != "no_chunk" or classify(item, {"answer": "甲", "chunk": 1}, [2, 1], chunks, "甲")["answered_bridge"] != 1:
        raise RuntimeError("合成データでの確認に失敗: 資料なしか橋")


def smoke(out: Path) -> None:
    check_rules()
    write_json(out / "smoke_ok.json", {"rules": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv41]"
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
            cv35_pack=drive / "data" / "cv35" / CV35_COMMIT, cv39_pack=drive / "data" / "cv39" / CV39_COMMIT)
    finally:
        stop.set()
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The official cells' models must not hold the exit or the log pipe.
