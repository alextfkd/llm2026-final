#!/usr/bin/env python3
"""SFT10's new rows: several auto-wiki-qa questions on one saved ten, with RUN031's evidence line. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft10_data.py --out {OUT}
    python scripts/sft10_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-24_SFT10.md. The packs, rules and saved searches are SFT05's and SFT07's (no new search). A host is a searched
question whose ten holds its gold chunk; a rider is an unsearched question on a host's ten: with the host's own answer chunk and another answer
(a pair on the ten as it is), or, for a date, with another chunk of the ten moved to the host's answer place (revision 1). Types (CV48's rule) and date grains (SUB02's rule) tag the rows: same type and another value, another type, a date of
another grain, a year with a finer date in its chunk, a title in the question that is not the answer. The evidence sentence is the
submission's [step5.1] evidence_sentence with the distributed reranker, as SFT07 made it. {OUT} is mirrored to Drive runs/<run_id>/ and holds
only counts; the rows stay in Drive data/sft10/<commit>/, which the agent never reads.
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
import cv03_job  # noqa: E402
import cv21_gen  # noqa: E402
import cv36_job  # noqa: E402
import cv37_job  # noqa: E402
import cv43_job  # noqa: E402
import cv48_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from date_examples import parse_date, relate  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from cv21_data import sft_questions_in  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from sft01_common import DATA_RULES, DONE, MAX_TOKENS, ROWS, data_folder, target_of  # noqa: E402
from sft04_data import CONTEXTS, choose, saved_searches, titles_of, without_banned, without_seen  # noqa: E402
from sft05_data import PACKS, read_pack  # noqa: E402
from sft07_common import SFT05_COMMIT  # noqa: E402
from sft07_data import load_tokenizer, prompt_namespace, prompts_of  # noqa: E402
from sft10_common import (ARM, COMMON_SOURCES, FEW, GRAIN_RELATIONS, HINT_SOURCE, HOST_SALT, MANIFEST, MIN_NEW_ROWS, MIN_PAIRED_ROWS, N_NEW, NAME_TYPES, NEW_SOURCE, SELECT_SALT,  # noqa: E402
                          SFT07_ARM, SFT07_COMMIT, TAGS, keyed, keys_of, split_of_host)

ZERO_CHECKS = ("cv_questions_in_rows", "banned_articles_in_rows", "sft07_ids_in_new", "rider_ten_differs", "repeated_new_ids", "repeated_questions", "common_dropped_long")


def hosts_of(pool: list, searched: dict, text_of, counts: Counter, first: frozenset = frozenset()) -> dict:
    """The searched questions SFT04's rule 7 keeps, each with its ten as saved. The two packs are searched apart, so a question both hold is
    a host once: `first` (SFT07's own rows) before the others, then the pool's order."""
    found, seen = {}, set()
    for row in sorted(pool, key=lambda row: row["id"] not in first):
        if row["id"] not in searched or row["id"] in found:
            continue
        question = cvset.normalize(row["question"])
        if question in seen:
            counts["hosts:repeated_question"] += 1
            continue
        kept = choose(row, searched[row["id"]], text_of, counts)
        if kept:
            seen.add(question)
            found[row["id"]] = {**kept, "host": row["id"], "ids": list(searched[row["id"]])}
    return found


def moved_ids(ids: list, host_gold: int, gold: int) -> list:
    """The ten with two chunks' places exchanged: the rider's answer chunk goes where the host's was."""
    moved = list(ids)
    first, second = moved.index(host_gold), moved.index(gold)
    moved[first], moved[second] = moved[second], moved[first]
    return moved


def is_date(answer: str) -> bool:
    """CV48's type of the answer is a date (its rule needs no titles for that)."""
    return cv48_job.answer_type(cvset.normalize(answer), set()) == "date"


def riders_of(pool: list, searched: dict, hosts: dict, text_of, counts: Counter) -> list:
    """Unsearched questions on a host's ten (revision 1). A question rides once, on the first host by a key of the two ids.
    same chunk: the host's answer chunk is one of the rider's gold chunks and shows its answer as written, and the answer is another than
    the host's. The ten is the host's, unchanged: the two are a pair.
    moved: only when no host gives a pair, and only for an answer that is a date. The rider's answer chunk is another chunk of the ten
    (SFT04's rule 7); it and the host's answer chunk exchange places, so the answer sits where a search of its own would mostly put it.
    A row of its own, not a pair: its host is itself, and ten_of names the ten it took."""
    by_chunk: dict = {}
    for host in hosts.values():
        for chunk_id in host["ids"]:
            by_chunk.setdefault(chunk_id, []).append(host["id"])
    seen = {cvset.normalize(host["question"]) for host in hosts.values()}
    found, ridden = [], set()
    for row in pool:
        question = cvset.normalize(row["question"])
        if row["id"] in searched or row["id"] in ridden or question in seen:
            continue
        names = sorted({host_id for chunk_id in row["gold_answer"] for host_id in by_chunk.get(chunk_id, ())}, key=lambda host_id: keyed(HOST_SALT, f"{row['id']}\n{host_id}"))
        counts["riders:gold_in_some_ten"] += bool(names)
        answer = row["answer"].strip()
        same, moved = None, None
        for host_id in names:
            host = hosts[host_id]
            if host["gold"] in row["gold_answer"] and answer in text_of(host["gold"]):
                if cvset.normalize(answer) != cvset.normalize(host["answer"]):
                    same = {**row, "answer": answer, "gold": host["gold"], "rank": host["rank"], "host": host_id, "ids": list(host["ids"])}
                    break
                continue  # The host's own answer under other words: neither a pair nor a row to move.
            if moved is None and is_date(answer):
                kept = choose(row, host["ids"], text_of, Counter())
                if kept:
                    ids = moved_ids(host["ids"], host["gold"], kept["gold"])
                    moved = {**kept, "rank": ids.index(kept["gold"]), "host": row["id"], "ten_of": host_id, "ids": ids}
        chosen = same or moved
        if chosen:
            seen.add(question)
            ridden.add(row["id"])
            found.append(chosen)
            counts["riders:same_chunk" if same else "riders:moved_date"] += 1
    counts["riders:kept"] = len(found)
    return found


def year_only(member: dict, text_of) -> bool:
    """The gold is a western year alone, and its chunk writes that year with a month."""
    date = member["date"]
    if not date or date["grain"] != "year" or date["bc"] or "year" not in date["parts"]:
        return False
    return re.search(rf"(?<!\d){date['parts']['year']}年\d{{1,2}}月", cvset.normalize(text_of(member["gold"]))) is not None


def echo_trap(member: dict, title_of: dict) -> bool:
    """The question names the gold chunk's article, and the answer is a name-like phrase that is not in the question."""
    question, title = cvset.normalize(member["question"]), cvset.normalize(title_of.get(member["gold"]) or "")
    return member["type"] in NAME_TYPES and len(title) >= 2 and title in question and member["answer_norm"] not in question


def tag_groups(members: list, titles: set, title_of: dict, text_of) -> None:
    """Each member's type, date and tags, in place. A group is the members of one ten; its partners are the members with another answer."""
    groups: dict = {}
    for member in members:
        member["answer_norm"] = cvset.normalize(member["answer"])
        member["type"] = cv48_job.answer_type(member["answer_norm"], titles)
        member["date"] = parse_date(member["answer"]) if member["type"] == "date" else None
        groups.setdefault(member["host"], []).append(member)
    for group in groups.values():
        for member in group:
            others = [other for other in group if other["answer_norm"] != member["answer_norm"]]
            tags = {"same_type": any(other["type"] == member["type"] for other in others), "type_shift": any(other["type"] != member["type"] for other in others),
                    "grain_pair": bool(member["date"]) and any(other["date"] and relate(member["date"], other["date"]) in GRAIN_RELATIONS for other in others),
                    "year_only": year_only(member, text_of), "echo": echo_trap(member, title_of)}
            member["paired"], member["tags"] = bool(others), [tag for tag in TAGS if tags[tag]]


def select(members: list, sft07_ids: set, n_new: int = N_NEW) -> list:
    """The new rows (revision 1): whole tens with two answers or more first, in the order of their hosts' keys; then single rows whose
    answer is a date, a year alone with a finer date in its chunk before the other dates; then single rows with a tag; then the rest.
    SFT07's own rows are never new (they are among the common rows)."""
    fresh = [member for member in members if member["id"] not in sft07_ids]
    order = lambda member: keyed(SELECT_SALT, member["id"])  # noqa: E731
    by_host: dict = {}
    for member in fresh:
        if member["paired"]:
            by_host.setdefault(member["host"], []).append(member)
    chosen: list = []
    for host in sorted(by_host, key=lambda host: keyed(SELECT_SALT, host)):
        if len(chosen) + len(by_host[host]) <= n_new:
            chosen += sorted(by_host[host], key=order)
    single = [member for member in fresh if not member["paired"]]
    dated = [member for member in single if member["type"] == "date"]
    other = [member for member in single if member["type"] != "date"]
    for part in ([member for member in dated if "year_only" in member["tags"]], [member for member in dated if "year_only" not in member["tags"]],
                 [member for member in other if member["tags"]], [member for member in other if not member["tags"]]):
        chosen += sorted(part, key=order)[:max(0, n_new - len(chosen))]
    return chosen


def build_rows(chosen: list, chunks, pieces: dict, prompt: dict, sft07_split: dict, counts: Counter, source: str = NEW_SOURCE) -> tuple:
    """One row per chosen member in the evidence-line form, and what is known of its sentence (kept on the VM, for the counts).
    source: the name the new rows carry (SFT11 makes its own with these rules)."""
    rows, info = [], {}
    for member in chosen:
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in member["ids"]]
        sentence = pieces["evidence_sentence"](member["question"], contexts)
        _, hint = prompts_of(prompt, member["question"], contexts, sentence)
        ten = member.get("ten_of") or member["host"]  # A moved rider is on the side of the ten it took, so a dev ten stays unseen.
        rows.append({"id": member["id"], "source": source, "origin": member["source"], "host": member["host"], **({"ten_of": ten} if member.get("ten_of") else {}),
                     "split": sft07_split.get(ten) or split_of_host(ten), "prompt": hint, "target": target_of(member["answer"], member["gold"])})
        info[member["id"]] = {"with_sentence": bool(sentence), "sentence_holds_answer": bool(sentence) and cvset.normalize(member["answer"]) in cvset.normalize(sentence),
                              "sentence_in_gold_chunk": bool(sentence) and sentence in chunks(member["gold"])["text"]}
        counts[f"gold_rank:{member['ids'].index(member['gold']) + 1}"] += 1
    return rows, info


def fitting(rows: list, tokenizer, counts: Counter, max_tokens: int | None = None, source: str = NEW_SOURCE) -> list:
    """Lengths as SFT01's training counts them (chat template, target and end): a row over the limit is left out here, not by the training."""
    from sft01_train import encode_row
    limit = MAX_TOKENS if max_tokens is None else max_tokens
    kept = []
    for row in rows:
        if len(encode_row(tokenizer, row)["ids"]) > limit:
            counts["new_dropped_long" if row["source"] == source else "common_dropped_long"] += 1
        else:
            kept.append(row)
    return kept


def data_check(rows: list, final: list, hosts: dict, info: dict, counts: Counter, taboo: set, banned: set, title_of: dict, sft07_ids: set, common_keys: dict, sft07_keys: dict | None,
               min_new: int = MIN_NEW_ROWS, min_paired: int = MIN_PAIRED_ROWS) -> dict:
    """Counted again on the rows written, apart from the rules that should have made the bad counts zero. final: the members the arm holds
    (the new rows and SFT07's hosts), tagged among themselves."""
    new_rows = [row for row in rows if row["source"] == NEW_SOURCE]
    new_ids = {row["id"] for row in new_rows}
    new = [member for member in final if member["id"] in new_ids]
    answers: dict = {}
    for member in final:
        answers.setdefault(member["host"], set()).add(member["answer_norm"])
    tags = {tag: sum(tag in member["tags"] for member in new) for tag in TAGS}
    questions = [cvset.normalize(member["question"]) for member in new]
    n = len(new_rows)
    def ten_wrong(member: dict) -> bool:
        """A same-chunk rider holds its host's ten and answer chunk as they are; a moved one the same ten with its date's chunk in the host's answer place."""
        host = hosts[member.get("ten_of") or member["host"]]
        if member.get("ten_of"):
            return sorted(member["ids"]) != sorted(host["ids"]) or member["ids"].index(member["gold"]) != host["rank"] or member["type"] != "date" or member["gold"] == host["gold"]
        return member["ids"] != host["ids"] or (member["id"] != member["host"] and member["gold"] != host["gold"])

    top = sum(member["ids"][0] == member["gold"] for member in new)
    found = {"n_new": n, "n_common": len(rows) - n, "hosts_new": sum(member["id"] in hosts for member in new), "riders_same_chunk": sum(member["id"] != member["host"] for member in new),
             "riders_moved_date": sum(bool(member.get("ten_of")) for member in new), "gold_on_top": top, "share_gold_on_top": round(top / n, 4) if n else None,
             "paired_rows": sum(member["paired"] for member in new), "tens_with_two_answers": sum(len(answers[host]) >= 2 for host in {member["host"] for member in new}),
             "tens": len({member["host"] for member in new}), "tags": tags, "few": [tag for tag in TAGS if tags[tag] < FEW],
             "by_type": dict(sorted(Counter(member["type"] for member in new).items())), "date_grains": dict(sorted(Counter(member["date"]["grain"] for member in new if member["date"]).items())),
             "by_origin": dict(sorted(Counter(member["source"] for member in new).items())), "by_split": dict(sorted(Counter(row["split"] for row in new_rows).items())),
             **{key: sum(info.get(row["id"], {}).get(key, False) for row in new_rows) for key in ("with_sentence", "sentence_holds_answer", "sentence_in_gold_chunk")},
             "cv_questions_in_rows": sum(question in taboo for question in questions), "banned_articles_in_rows": sum(title_of.get(member["gold"]) in banned for member in new),
             "sft07_ids_in_new": len(new_ids & sft07_ids), "rider_ten_differs": sum(ten_wrong(member) for member in new), "repeated_new_ids": n - len(new_ids),
             "repeated_questions": len(questions) - len(set(questions)), "members_without_a_row": len(new_ids) - len(new), "new_dropped_long": counts["new_dropped_long"],
             "common_dropped_long": counts["common_dropped_long"], "common_matches_sft07": same_rows(common_keys, sft07_keys),
             "min_new_rows": min_new, "min_paired_rows": min_paired}
    found["passes_min_rows"] = n >= min_new and found["paired_rows"] >= min_paired
    found["keys"] = {ARM: keys_of(rows)}
    return found


def same_rows(found: dict | None, wanted: dict | None) -> bool:
    """The same ids, splits, targets, order and prompts. The experiment key also hashes the training settings, which are not SFT10's claim."""
    return bool(found) and bool(wanted) and all(found.get(name) == wanted.get(name) for name in ("rows", "order", "prompts"))


def failed(check: dict) -> bool:
    return any(check[key] for key in (*ZERO_CHECKS, "members_without_a_row")) or not check["common_matches_sft07"] or not check["passes_min_rows"]


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, cv21_pack: Path, cv24_pack: Path, sft01_rows: Path, packs: dict, sft05_pack: Path, sft07_pack: Path,
               cv35_pack: Path | None = None, retriever: str = "ruri", reranker_factory=None, tokenizer_factory=load_tokenizer, expected_cv24: int = CV24_ITEMS, n_new: int = N_NEW,
               min_new: int = MIN_NEW_ROWS, min_paired: int = MIN_PAIRED_ROWS, mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    """packs: each source's AWQA folder and its count, as SFT05 read them."""
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    if pack_dest and (pack_dest / DONE).exists():
        log("学習データはもうある:", pack_dest)
        summary = {"complete": True, "finished_before": True, "seconds": 0}
        write_json(out / "summary.json", summary)
        mirror(final=True)
        return summary

    def fail(message: str) -> None:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: {message}")

    STAGE["name"] = "トークナイザ"  # First, so a failure to fetch it stops the job before the long stages.
    tokenizer = tokenizer_factory()
    STAGE["name"] = "保存物を読む"  # SFT07's reading of SFT05's rules, step by step.
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    saved = cv03_job.load_contexts(Path(cv12_pack), generation)
    if saved is None or CONTEXTS not in saved:
        raise RuntimeError(f"CV12 の {CONTEXTS} の資料がない")
    cv21_items, _ = cv21_gen.load_pack(Path(cv21_pack))
    cv24 = cv24_items(Path(cv24_pack), expected_cv24)
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    taboo = {cvset.normalize(item["question"]) for item in (*generation, *cv21_items, *cv24)}
    banned_ids = {chunk_id for item in (*cv21_items, *cv24) for chunk_id in (*item["gold_answer"], *(item.get("gold_bridge") or []))}
    banned_ids |= {chunk_id for ids in saved[CONTEXTS].values() for chunk_id in ids}
    if cv35_pack is not None:  # The evaluation's ten (RUN028's, 668 questions), as RR04 and RR05 leave them out.
        path = Path(cv35_pack) / "contexts" / f"{cv37_job.SOURCE}.json"
        if not path.exists():
            raise RuntimeError(f"engineering 失敗: CV35 の資料がない: {cv37_job.SOURCE}")
        banned_ids |= {chunk_id for ids in json.loads(path.read_text(encoding="utf-8")).values() if isinstance(ids, list) for chunk_id in ids}
    common = [row for row in map(json.loads, (Path(sft07_pack) / ROWS).read_text(encoding="utf-8").splitlines()) if row["source"] in COMMON_SOURCES]
    manifest_path = Path(sft07_pack) / MANIFEST
    sft07_keys = json.loads(manifest_path.read_text(encoding="utf-8"))["keys"].get(SFT07_ARM) if manifest_path.exists() else None
    common_keys = keys_of(common)
    if not same_rows(common_keys, sft07_keys):
        raise RuntimeError("engineering 失敗: SFT07 の行が manifest の sft7_hint と合わない")
    sft07_split = {row["id"]: row["split"] for row in common if row["source"] == HINT_SOURCE}
    counts: Counter = Counter()
    by_source = {source: read_pack(Path(folder), source, expected, counts) for source, (folder, expected) in packs.items()}
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for rows in by_source.values() for row in rows})
    del sft_prompts
    by_source = {source: without_seen(rows, taboo, counts) for source, rows in by_source.items()}
    searched = saved_searches([Path(sft05_pack)])
    if not searched:
        fail("SFT05 の保存した検索がない")
    log("読んだ行:", {source: len(rows) for source, rows in by_source.items()}, "/ SFT05 の保存した検索:", len(searched), "/ 共通の行:", len(common))

    _, namespace = start_namespace("sft10data", work / "cells", local_data, retriever, generation)

    STAGE["name"] = "記事で捨てる"
    gold_ids = {chunk_id for rows in by_source.values() for row in rows for chunk_id in row["gold_answer"]}
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), banned_ids | gold_ids)
    banned = {title_of[chunk_id] for chunk_id in banned_ids if chunk_id in title_of}
    pool = [row for rows in by_source.values() for row in without_banned(rows, title_of, banned, counts)]
    titles = cv48_job.corpus_titles(namespace["CHUNKS_DIR"])
    counts.update({"pool": len(pool), "pool_searched": sum(row["id"] in searched for row in pool), "banned_articles": len(banned)})

    STAGE["name"] = "宿主と相乗り"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    text_of = lambda chunk_id: chunks(chunk_id)["text"]  # noqa: E731
    hosts = hosts_of(pool, searched, text_of, counts, frozenset(sft07_split))
    riders = riders_of(pool, searched, hosts, text_of, counts)
    members = [*hosts.values(), *riders]
    counts.update({"hosts": len(hosts), "hosts_in_sft07": sum(host_id in sft07_split for host_id in hosts), "sft07_new_rows": len(sft07_split)})
    tag_groups(members, titles, title_of, text_of)
    chosen = select(members, set(sft07_split), n_new)
    counts.update({"members": len(members), "members_paired": sum(member["paired"] for member in members), "members_date": sum(member["type"] == "date" for member in members),
                   "chosen": len(chosen), "chosen_paired": sum(member["paired"] for member in chosen), "chosen_date": sum(member["type"] == "date" for member in chosen),
                   **{f"chosen_tag:{tag}": sum(tag in member["tags"] for member in chosen) for tag in TAGS}})
    log("宿主:", len(hosts), "/ 相乗り:", len(riders), "/ 選んだ行:", len(chosen), "/ うち対の行:", counts["chosen_paired"])
    write_json(out / "data_counts_chosen.json", {"counts": dict(sorted(counts.items())), "caps": {"n_new": n_new}})  # Its own file: the mirror never rewrites one on Drive.
    if len(chosen) < min_new or counts["chosen_paired"] < min_paired:  # Before the reranker's minutes: the lines cannot be met any more.
        fail(f"選んだ行 {len(chosen)}（線 {min_new}）、対の行 {counts['chosen_paired']}（線 {min_paired}）")
    mirror()

    STAGE["name"] = "根拠の文と行"
    reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    new_rows, info = build_rows(chosen, chunks, cv43_job.evidence_namespace(reranker), prompt_namespace(), sft07_split, counts)

    STAGE["name"] = "長さで捨てる"
    rows = fitting(common + new_rows, tokenizer, counts)
    kept_ids = {row["id"] for row in rows if row["source"] == NEW_SOURCE}
    final = [member for member in members if member["id"] in kept_ids or (member["id"] in sft07_split and member["id"] == member["host"])]
    tag_groups(final, titles, title_of, text_of)  # Again among what the arm really holds: a row dropped for its length is nobody's partner.
    check = data_check(rows, final, hosts, info, counts, taboo, banned, title_of, set(sft07_split), common_keys, sft07_keys, min_new, min_paired)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "caps": {"n_new": n_new}})
    write_json(out / "data_check.json", check)
    if failed(check):
        fail(str({key: value for key, value in check.items() if key != "keys"}))
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(pack / MANIFEST, {"keys": check["keys"], "n_new": check["n_new"], "n_common": check["n_common"], "tags": check["tags"]})
    # Written last: its presence tells the training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "n_new": check["n_new"]})
    summary = {"complete": True, "finished_before": False, "n_new": check["n_new"], "paired_rows": check["paired_rows"], "riders_moved_date": check["riders_moved_date"], "by_type": check["by_type"],
               "share_gold_on_top": check["share_gold_on_top"], "tags": check["tags"], "few": check["few"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ: 新しい行", check["n_new"], "/ 対の行", check["paired_rows"], "/ 印", check["tags"])
    return summary


def check_rules() -> None:
    """Hosts, riders of both kinds, tags and the order on made-up rows."""
    texts = {1: "甲山太郎は1901年2月3日に乙町で生まれた。1925年に丙川賞を受けた。", 2: "関係のない資料である。", 3: "丁野次郎は戊市の出身である。", 4: "丁野次郎は1930年に己社を作った。"}
    row = lambda name, question, answer, gold: {"id": name, "source": "awqa_mx", "question": question, "answer": answer, "gold_answer": gold}  # noqa: E731
    pool = [row("h1", "甲山太郎が生まれた町は", "乙町", [1]), row("r1", "甲山太郎が生まれた年は", "1901年", [1]), row("r2", "甲山太郎の誕生日は", "1901年2月3日", [1]),
            row("r3", "甲山太郎の受賞の年は", "1925年", [1]), row("same", "甲山太郎の生地は", "乙町", [1]), row("h2", "丁野次郎の出身は", "戊市", [3]),
            row("m1", "丁野次郎が会社を作った年は", "1930年", [4]), row("n1", "丁野次郎が作った会社は", "己社", [4]), row("far", "どこにもない問い", "己", [9])]
    searched = {"h1": [2, 1], "h2": [3, 4, 2]}
    counts: Counter = Counter()
    hosts = hosts_of(pool, searched, texts.__getitem__, counts)
    riders = riders_of(pool, searched, hosts, texts.__getitem__, counts)
    found = [(rider["id"], rider["host"], rider.get("ten_of"), rider["ids"], rider["gold"], rider["rank"]) for rider in riders]
    wanted = [*((name, "h1", None, [2, 1], 1, 1) for name in ("r1", "r2", "r3")), ("m1", "m1", "h2", [4, 3, 2], 4, 0)]
    if sorted(hosts) != ["h1", "h2"] or found != wanted or (counts["riders:same_chunk"], counts["riders:moved_date"]) != (3, 1):
        raise RuntimeError(f"合成データでの確認に失敗: 宿主と相乗り {found}")
    members = [*hosts.values(), *riders]
    tag_groups(members, set(), {1: "甲山太郎", 3: "丁野次郎", 4: "丁野次郎"}, texts.__getitem__)
    tags = {member["id"]: (member["type"], member["paired"], member["tags"]) for member in members}
    wanted = {"h1": ("place", True, ["type_shift", "echo"]), "r1": ("date", True, ["same_type", "type_shift", "grain_pair", "year_only"]), "r2": ("date", True, ["same_type", "type_shift", "grain_pair"]),
              "r3": ("date", True, ["same_type", "type_shift"]), "h2": ("place", False, ["echo"]), "m1": ("date", False, [])}
    if tags != wanted:
        raise RuntimeError(f"合成データでの確認に失敗: 印 {tags}")
    chosen = [member["id"] for member in select(members, {"h1"}, 10)]
    if set(chosen[:3]) != {"r1", "r2", "r3"} or chosen[3:] != ["m1", "h2"] or {member["id"] for member in select(members, {"h1"}, 3)} != {"r1", "r2", "r3"} or [member["id"] for member in select(members, set(), 3)] != ["m1", "h2"]:
        raise RuntimeError(f"合成データでの確認に失敗: 選ぶ順 {chosen}")


def smoke(out: Path) -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    check_rules()
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft10data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit),
        cv24_pack=data / "cv24" / CV24_COMMIT, sft01_rows=data_folder(data / "sft01", commit), packs={source: (data / name / pin, expected) for source, (name, pin, expected) in PACKS.items()},
        sft05_pack=data / "sft05" / SFT05_COMMIT, sft07_pack=data / "sft07" / SFT07_COMMIT, cv35_pack=data / "cv35" / cv36_job.CV35_COMMIT, mirror_dest=destination, pack_dest=data / "sft10" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The reranker must not hold the exit or the log pipe.
