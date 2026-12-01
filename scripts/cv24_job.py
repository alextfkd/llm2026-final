#!/usr/bin/env python3
"""CV24: two-hop questions whose first hop comes only from the first sentence of article A. A small trial. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv24_job.py --out {OUT}
    python scripts/cv24_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-08_CV24.md. CV23's attributes held and its first hop did not: a role phrase in any chunk does
not make A its subject. Here A is the subject of the sentence by construction. Comparison and yes/no questions pair two
people from their lead chunks. No LLM writes anything. {OUT} is mirrored to Drive runs/<run_id>/ with counts only; the
questions and the evidence for the owner's check stay in the pack, Drive data/cv24/<commit>/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv21_data  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import ROWS, sha  # noqa: E402
from cv21_gen import pack_folder  # noqa: E402
from cv22_job import base_name  # noqa: E402
from cv23_job import BIRTH_DATE, PREFECTURES, attributes, nfkc, snippet, title_before  # noqa: E402
from sft01_common import data_folder  # noqa: E402

AUTHOR, SINGER = "作者", "歌手"
AFTER_NAME = {AUTHOR: re.compile(r"による|の(?:長編|短編|中編)?(?:小説|漫画|詩集|随筆|絵本|戯曲|著書)"),
              SINGER: re.compile(r"の(?:[0-9]+枚目の)?(?:メジャー|オリジナル|ファースト|セカンド|サード)?(?:シングル|アルバム|楽曲)")}
# A sentence with one of these may tie the name to something other than A itself.
OTHER_WORK = re.compile(r"原作|作画|映画|アニメ|ドラマ|ゲーム|翻案|翻訳|編集|監修|脚本|カバー|トリビュート|ベスト|コンピレーション")
JOINED = set("と・&＆/／")  # Right before the name: more than one author.
ASKED = {"birth_date": "生年月日はいつか。", "birthplace": "出身地はどこか。"}
HOW = {AUTHOR: "作者", SINGER: "を発表した歌手"}
COMBOS = ((AUTHOR, "birth_date"), (AUTHOR, "birthplace"), (SINGER, "birth_date"), (SINGER, "birthplace"))
PER_COMBO, PER_PAIR_KIND = 75, 100
MAX_GOLD = 3
AVAILABLE_LINE = 150
COMPOSED, COMPARE, SAME = "composed", "compare_birth", "same_pref"
PACK_ITEMS, PACK_REVIEW, DONE = "items.json", "review.json", "done.json"


def first_sentence(text: str, title: str) -> str | None:
    """The chunk's first sentence, when it opens with the article's name."""
    sentence = nfkc(text).split("。", 1)[0]
    opened = sentence.lstrip("『「 　")
    return sentence if cvset.normalize(opened).startswith(cvset.normalize(base_name(nfkc(title)))) else None


def lead_relation(text: str, title: str, titles: set, lengths: list) -> dict | None:
    """The one person the first sentence names as A's author or singer, or None."""
    sentence = first_sentence(text, title)
    if sentence is None or OTHER_WORK.search(sentence) or BIRTH_DATE.search(nfkc(text)):
        return None
    found = set()
    for kind, pattern in AFTER_NAME.items():
        for match in pattern.finditer(sentence):
            name = title_before(sentence, match.start(), titles, lengths)
            if not name or name == nfkc(title):
                continue
            start = match.start() - len(name)
            if start > 0 and sentence[start - 1] in JOINED:
                return None
            found.add((kind, name))
    if len(found) != 1:
        return None
    kind, name = next(iter(found))
    return {"kind": kind, "b": name, "sentence": sentence}


def person_of(text: str, title: str) -> dict:
    """What a lead chunk says of its own subject: empty unless it gives a birth date. A parent's birthplace does not count."""
    found = attributes(text, title)
    if "birth_date" not in found:
        return {}
    plain, kept = nfkc(text), {}
    for name in ("birth_date", "birthplace"):
        if name in found:
            value, at, _ = found[name]
            if name == "birthplace" and any(c in plain[max(0, at - 2):at] for c in "父母親"):
                continue
            kept[name] = {"value": value, "evidence": snippet(text, at)}
    return kept


def born(value: str) -> int:
    return int(value.split("年", 1)[0])


def prefecture_of(value: str) -> str:
    return next(p for p in PREFECTURES if value.startswith(p))


def ordered_people(people: dict) -> list:
    return [{"key": key, **people[key]} for key in sorted(people, key=sha)]


def pair_row(kind: str, question: str, answer: str, gold: dict, other: dict, evidence: list) -> dict:
    return {"kind": kind, "group": kind, "question": question, "answer": answer, "gold_answer": [gold["lead"]], "gold_bridge": [other["lead"]],
            "id": [gold["lead"], other["lead"], kind], "evidence": evidence}


def compare_rows(people: list, limit: int, counts: Counter) -> list:
    """Two people at a time, in hash order; born in different years, so the answer has no doubt in it."""
    rows = []
    for x, y in zip(people[::2], people[1::2]):
        if len(rows) >= limit:
            break
        first, second = born(x["birth_date"]["value"]), born(y["birth_date"]["value"])
        if first == second:
            counts[f"{COMPARE}:same_year"] += 1
            continue
        earlier, later = (x, y) if first < second else (y, x)
        rows.append(pair_row(COMPARE, f"『{x['title']}』と『{y['title']}』では、どちらが先に生まれたか。", earlier["title"], earlier, later, [x["birth_date"], y["birth_date"]]))
    counts[f"{COMPARE}:usable"] = len(rows)
    return rows


def same_pref_rows(people: list, limit: int, counts: Counter) -> list:
    """As many pairs from one prefecture as from two. Nobody is used twice."""
    placed = [p for p in people if "birthplace" in p]
    by_pref: dict = {}
    for person in placed:
        by_pref.setdefault(prefecture_of(person["birthplace"]["value"]), []).append(person)
    used, same, other = set(), [], []
    pairs = [pair for group in by_pref.values() for pair in zip(group[::2], group[1::2])]
    for x, y in sorted(pairs, key=lambda pair: sha(pair[0]["key"] + pair[1]["key"])):
        if len(same) < limit // 2:
            same.append((x, y))
            used |= {x["key"], y["key"]}
    rest = [p for p in placed if p["key"] not in used]
    waiting = None
    for person in rest:
        if waiting is None:
            waiting = person
        elif len(other) < limit - limit // 2 and prefecture_of(waiting["birthplace"]["value"]) != prefecture_of(person["birthplace"]["value"]):
            other.append((waiting, person))
            waiting = None
    def row(x: dict, y: dict, answer: str) -> dict:
        return pair_row(SAME, f"『{x['title']}』と『{y['title']}』は同じ都道府県の出身か。", answer, y, x, [x["birthplace"], y["birthplace"]])

    counts[f"{SAME}:usable"] = len(same) + len(other)
    return [*(row(x, y, "はい") for x, y in same), *(row(x, y, "いいえ") for x, y in other)]


def composed_paths(relations: list, people: dict) -> list:
    return [{**relation, "combo": (relation["kind"], name), "value": people[relation["b"]][name]["value"], "evidence_b": people[relation["b"]][name]["evidence"], "b_lead": people[relation["b"]]["lead"]}
            for relation in relations for name in ASKED if relation["b"] in people and name in people[relation["b"]]]


def question_of(path: dict) -> str:
    kind, name = path["combo"]
    return f"『{path['title_a']}』{'の' if kind == AUTHOR else ''}{HOW[kind]}の{ASKED[name]}"


def composed_rows(paths: list, df: Counter, b_chunks: dict, taboo: set, counts: Counter, per_combo: int) -> tuple:
    """CV23's checks, then each combination's head in hash order. Returns the rows and how many each combination could use."""
    usable: dict = {combo: {} for combo in COMBOS}
    for path in paths:
        label, value, question = "×".join(path["combo"]), cvset.normalize(path["value"]), question_of(path)
        gold = [chunk_id for chunk_id, text in b_chunks.get(path["b"], []) if value in text]
        reason = ("answer_in_a" if value in path["a_text"] else "answer_too_common" if df[value] > cvset.MAX_ANSWER_DF else "gold_count" if not 1 <= len(gold) <= MAX_GOLD
                  else "seen_question" if cvset.normalize(question) in taboo else None)
        counts[f"{label}:{reason or 'usable'}"] += 1
        if reason is None:
            usable[path["combo"]].setdefault(cvset.normalize(question), {**path, "question": question, "gold_answer": sorted(gold)})
    rows, available = [], {}
    for combo, found in usable.items():
        available["×".join(combo)] = len(found)
        chosen = sorted(found.values(), key=lambda p: sha(f"{p['a']}:{p['b']}:{p['value']}"))[:per_combo]
        rows += [{"kind": "×".join(combo), "group": COMPOSED, "question": p["question"], "answer": p["value"], "gold_answer": p["gold_answer"], "gold_bridge": [p["a"]], "id": [p["a"], p["b"], p["value"], list(combo)],
                  "evidence": [{"value": p["sentence"]}, {"value": p["evidence_b"]}]} for p in chosen]
    return rows, available


def items_and_review(rows: list) -> tuple:
    items = sorted(({"q_id": f"cv_24c_{sha(json.dumps(row['id'], ensure_ascii=False))[:12]}", "part": "C", "source": "typed_first_sentence", "kind": row["kind"], "group": row["group"], "question": row["question"],
                     "answers": [row["answer"]], "gold_norm": [cvset.normalize(row["answer"])], "gold_answer": row["gold_answer"], "gold_bridge": row["gold_bridge"], "evidence": row["evidence"]} for row in rows),
                   key=lambda item: (item["group"] != COMPOSED, item["q_id"]))
    review = [{key: item[key] for key in ("q_id", "group", "kind", "question", "evidence")} | {"answer": item["answers"][0]} for item in items]
    for item in items:
        item.pop("evidence")
    return items, review


def read_candidates(chunks_dir: str, cv21_chunks: set, taboo: set, counts: Counter, per_combo: int, per_pair_kind: int) -> tuple:
    """The rows the corpus gives by rule, from the lead chunks of articles no CV21 question uses, and how many each composed combination could use."""

    STAGE["name"] = "全チャンクの索引"
    index = cv21_data.index_corpus(cv01_job.iter_chunks(chunks_dir))
    titles = {nfkc(title) for title in cv21_data.hop_titles(index["lead"])}
    lengths = sorted({len(title) for title in titles}, reverse=True)
    off_limits = {index["title_of"][chunk_id] for chunk_id in cv21_chunks if chunk_id in index["title_of"]}

    STAGE["name"] = "先頭のチャンクを読む"
    people, relations = {}, []
    for chunk in cv01_job.iter_chunks(chunks_dir):
        title = chunk.get("title") or ""
        if index["lead"].get(title) != chunk["chunk_id"] or title in off_limits or "一覧" in title:
            continue
        text = chunk.get("text") or ""
        person = person_of(text, title)
        if person:
            people[nfkc(title)] = {"title": title, "lead": chunk["chunk_id"], **person}
        found = lead_relation(text, title, titles, lengths)
        if found:
            relations.append({**found, "a": chunk["chunk_id"], "title_a": title, "a_text": cvset.normalize(nfkc(text))})
    counts.update({"people": len(people), **{f"relations:{kind}": n for kind, n in Counter(row["kind"] for row in relations).items()}})

    paths = composed_paths(relations, people)
    wanted = {path["b"] for path in paths}
    counts.update({f"with_attribute:{'×'.join(c)}": sum(p["combo"] == c for p in paths) for c in COMBOS})
    STAGE["name"] = "B の記事を読む"
    b_chunks: dict = {}
    for chunk in cv01_job.iter_chunks(chunks_dir):
        if nfkc(chunk.get("title") or "") in wanted:
            b_chunks.setdefault(nfkc(chunk["title"]), []).append((chunk["chunk_id"], cvset.normalize(nfkc(chunk.get("text") or ""))))

    STAGE["name"] = "答えの語の数え上げ"
    df = cv21_data.answer_df(cv01_job.iter_chunks(chunks_dir), {cvset.normalize(path["value"]) for path in paths})
    composed, available = composed_rows(paths, df, b_chunks, taboo, counts, per_combo)
    ordered = ordered_people(people)
    return [*composed, *compare_rows(ordered, per_pair_kind, counts), *same_pref_rows(ordered, per_pair_kind, counts)], available


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, sft01_rows: Path, cv21_pack: Path, retriever: str = "ruri", mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    taboo = {cvset.normalize(item["question"]) for item in cvset.select_cv03_items(prepared[0])}
    cv21_items = json.loads((Path(cv21_pack) / cv21_data.ITEMS).read_text(encoding="utf-8"))["items"]
    taboo |= {cvset.normalize(item["question"]) for item in cv21_items}
    cv21_chunks = {chunk_id for item in cv21_items for chunk_id in [*item["gold_answer"], *item.get("gold_bridge", [])]}
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]

    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv24", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    counts: Counter = Counter()
    rows, available = read_candidates(namespace["CHUNKS_DIR"], cv21_chunks, taboo, counts, PER_COMBO, PER_PAIR_KIND)
    seen = cv21_data.sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in rows})
    counts["dropped_train_question"] = sum(cvset.normalize(row["question"]) in seen for row in rows)
    rows = [row for row in rows if cvset.normalize(row["question"]) not in seen and cvset.normalize(row["question"]) not in taboo]
    counts.update({f"available:{name}": n for name, n in available.items()})
    kinds = Counter(row["kind"] for row in rows)
    write_json(out / "counts.json", dict(sorted(counts.items())))
    empty = [name for name in (*available, COMPARE, SAME) if not kinds[name]]
    if empty:
        mirror()
        raise RuntimeError(f"engineering 失敗: 使える問題が 0 の組がある: {empty}")

    items, review = items_and_review(rows)
    write_json(pack / PACK_ITEMS, {"items": items})
    write_json(pack / PACK_REVIEW, review)
    write_json(pack / DONE, {"n_items": len(items)})
    total = sum(available.values())
    write_json(out / "lines.json", {"available_composed": total, "available_line": AVAILABLE_LINE, "n_items": len(items), "by_kind": dict(sorted(kinds.items()))})
    summary = {"complete": True, "n_items": len(items), "available_composed": total, "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("型 1 の使える経路", total, "/ 問題", len(items), dict(kinds))
    return summary


def check_rules() -> None:
    """The rules on made-up text."""
    titles = {"記事乙"}
    found = lead_relation("『記事甲』は、記事乙による小説である。次の文。", "記事甲", titles, [3])
    if not found or (found["kind"], found["b"]) != (AUTHOR, "記事乙"):
        raise RuntimeError(f"合成データでの確認に失敗: {found}")
    if lead_relation("『記事甲』は、記事乙の小説を原作とする映画である。", "記事甲", titles, [3]) is not None:
        raise RuntimeError("合成データでの確認に失敗: 映画を拾った")
    person = person_of("記事乙（きじおつ、1950年1月1日 - ）は、神奈川県横浜市出身の作家。", "記事乙")
    if (person["birth_date"]["value"], person["birthplace"]["value"]) != ("1950年1月1日", "神奈川県横浜市"):
        raise RuntimeError(f"合成データでの確認に失敗: {person}")


def smoke(out: Path) -> None:
    check_rules()
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv24]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, sft01_rows=data_folder(data / "sft01", cv02_job.bundle_commit()),
        cv21_pack=pack_folder(data / "cv21", cv02_job.bundle_commit()), mirror_dest=destination, pack_dest=data / "cv24" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
