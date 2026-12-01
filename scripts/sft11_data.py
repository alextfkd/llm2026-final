#!/usr/bin/env python3
"""SFT11's new rows: auto-wiki-qa questions searched anew with SFT05's search, then SFT10's hosts, riders and evidence line among them.
Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft11_data.py --out {OUT}
    python scripts/sft11_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-25_SFT11.md. SFT10 used up the searches SFT05 had saved; this job searches more of the same pool (SFT05's
packs and rules, SFT10's bans), by a key of its own, a share of awqa_mx's being rows whose answer is a year alone while their gold chunk
writes that year with a month. The search is SFT05's (RUN010's, hop5: the distributed cells and [step5.1]'s cell, no LLM) and is saved
every thousand questions, so a cut run goes on from there. Hosts, riders of both kinds, tags, the order of choice, the evidence sentence
and the rows are SFT10's (revision 1), among the newly searched questions only. The common rows are sft10_pair's, as its manifest hashes
them. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts; the searches and the rows stay in Drive data/sft11/<commit>/,
which the agent never reads.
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
import sft10_common  # noqa: E402
import sft10_data as ten  # noqa: E402  Its hosts, riders, tags, order and rows (revision 1).
from date_examples import parse_date  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv14_job import arm_cell  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from cv21_data import sft_questions_in  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from sft01_common import DATA_RULES, DONE, ROWS, data_folder  # noqa: E402
from sft01_data import SEARCHED as SEARCHED_NAME, search  # noqa: E402,F401  The file a cut run leaves its searches in.
from sft04_data import CONTEXTS, saved_searches, titles_of, without_banned, without_seen  # noqa: E402
from sft05_data import PACKS, read_pack  # noqa: E402
from sft07_common import SFT05_COMMIT  # noqa: E402
from sft07_data import load_tokenizer, prompt_namespace  # noqa: E402
from sft11_common import (ARM, COMMON_SOURCES, FEW, MANIFEST, MIN_NEW_ROWS, MIN_PAIRED_ROWS, N_NEW, N_SEARCH, NEW_SOURCE, SEARCH_SALT, SFT10_ARM, TAGS, YEAR_FIRST, YEAR_SOURCE,  # noqa: E402
                          keyed, keys_of)

ZERO_CHECKS = ("cv_questions_in_rows", "banned_articles_in_rows", "old_ids_in_new", "old_questions_in_new", "rider_ten_differs", "repeated_new_ids", "repeated_questions",
               "common_dropped_long", "members_without_a_row")
SEARCH_CELLS = ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline")  # SFT05's, in its order.
SAVED_CELLS = ("step3.1 bm25", "step3.2 embedding", "step4.2 reranker")  # When every search is saved: the reranker's class for the evidence sentence.


def year_form(row: dict, text_of) -> bool:
    """The answer is a western year alone, and one of the row's gold chunks writes that year with a month: SFT10's year_only, known before any search."""
    date = parse_date(row["answer"])
    if not date or date["grain"] != "year" or date["bc"] or "year" not in date["parts"]:
        return False
    finer = re.compile(rf"(?<!\d){date['parts']['year']}年\d{{1,2}}月")
    return any(finer.search(cvset.normalize(text_of(chunk_id))) for chunk_id in row["gold_answer"])


def fresh_of(pool: list, old_ids: set, searched_old: dict) -> tuple:
    """The pool without what SFT05 searched and what sft10_pair learned from, and without any other row that asks one of their questions.
    Returns the rows and those questions (normalized)."""
    taken = {row["id"] for row in pool if row["id"] in old_ids or row["id"] in searched_old}
    asked = {cvset.normalize(row["question"]) for row in pool if row["id"] in taken}
    return [row for row in pool if row["id"] not in taken and cvset.normalize(row["question"]) not in asked], asked


def candidates_of(fresh: list, text_of, counts: Counter, n_search: dict | None = None, year_first: int = YEAR_FIRST) -> list:
    """The rows to search (the card's table): each source's first by the key of SEARCH_SALT, awqa_mx's year-alone rows before its others."""
    chosen = []
    for source, n in (N_SEARCH if n_search is None else n_search).items():
        mine = sorted((row for row in fresh if row["source"] == source), key=lambda row: keyed(SEARCH_SALT, row["id"]))
        years = [row for row in mine if year_form(row, text_of)] if source == YEAR_SOURCE else []
        first = years[:min(year_first, n)]
        taken = {row["id"] for row in first}
        rest = [row for row in mine if row["id"] not in taken][:n - len(first)]
        counts.update({f"{source}:fresh": len(mine), f"{source}:year_form": len(years), f"{source}:year_first": len(first), f"{source}:to_search": len(first) + len(rest)})
        chosen += first + rest
    return chosen


def data_check(rows: list, final: list, hosts: dict, info: dict, counts: Counter, taboo: set, banned: set, title_of: dict, old_ids: set, old_questions: set, common_keys: dict,
               sft10_keys: dict | None, min_new: int = MIN_NEW_ROWS, min_paired: int = MIN_PAIRED_ROWS) -> dict:
    """Counted again on the rows written, apart from the rules that should have made the bad counts zero. final: the new members the arm
    holds, tagged among themselves."""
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
        """SFT10's: a same-chunk rider holds its host's ten and answer chunk as they are; a moved one the same ten with its date's chunk in the host's answer place."""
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
             "old_ids_in_new": len(new_ids & old_ids), "old_questions_in_new": sum(question in old_questions for question in questions), "rider_ten_differs": sum(ten_wrong(member) for member in new),
             "repeated_new_ids": n - len(new_ids), "repeated_questions": len(questions) - len(set(questions)), "members_without_a_row": len(new_ids) - len(new),
             "new_dropped_long": counts["new_dropped_long"], "common_dropped_long": counts["common_dropped_long"], "common_matches_sft10": ten.same_rows(common_keys, sft10_keys),
             "min_new_rows": min_new, "min_paired_rows": min_paired}
    found["passes_min_rows"] = n >= min_new and found["paired_rows"] >= min_paired
    found["keys"] = {ARM: keys_of(rows)}
    return found


def failed(check: dict) -> bool:
    return any(check[key] for key in ZERO_CHECKS) or not check["common_matches_sft10"] or not check["passes_min_rows"]


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, cv21_pack: Path, cv24_pack: Path, sft01_rows: Path, packs: dict, sft05_pack: Path, sft10_pack: Path,
               cv35_pack: Path | None = None, retriever: str = "ruri", reranker_factory=None, search_stub=None, tokenizer_factory=load_tokenizer, expected_cv24: int = CV24_ITEMS,
               n_search: dict | None = None, year_first: int = YEAR_FIRST, n_new: int = N_NEW, min_new: int = MIN_NEW_ROWS, min_paired: int = MIN_PAIRED_ROWS, mirror_dest: Path | None = None,
               pack_dest: Path | None = None, clock=time.time) -> dict:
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
    STAGE["name"] = "保存物を読む"  # SFT10's reading of SFT05's rules, step by step.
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
    if cv35_pack is not None:  # The evaluation's ten (RUN028's, 668 questions), as SFT10 leaves them out.
        path = Path(cv35_pack) / "contexts" / f"{cv37_job.SOURCE}.json"
        if not path.exists():
            raise RuntimeError(f"engineering 失敗: CV35 の資料がない: {cv37_job.SOURCE}")
        banned_ids |= {chunk_id for ids in json.loads(path.read_text(encoding="utf-8")).values() if isinstance(ids, list) for chunk_id in ids}
    common = [row for row in map(json.loads, (Path(sft10_pack) / ROWS).read_text(encoding="utf-8").splitlines()) if row["source"] in COMMON_SOURCES]
    manifest_path = Path(sft10_pack) / MANIFEST
    sft10_keys = json.loads(manifest_path.read_text(encoding="utf-8"))["keys"].get(SFT10_ARM) if manifest_path.exists() else None
    common_keys = keys_of(common)
    if not ten.same_rows(common_keys, sft10_keys):
        raise RuntimeError("engineering 失敗: SFT10 の行が manifest の sft10_pair と合わない")
    old_ids = {row["id"] for row in common}
    counts: Counter = Counter()
    by_source = {source: read_pack(Path(folder), source, expected, counts) for source, (folder, expected) in packs.items()}
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for rows in by_source.values() for row in rows})
    del sft_prompts
    by_source = {source: without_seen(rows, taboo, counts) for source, rows in by_source.items()}
    searched_old = saved_searches([Path(sft05_pack)])
    if not searched_old:
        fail("SFT05 の保存した検索がない")
    log("読んだ行:", {source: len(rows) for source, rows in by_source.items()}, "/ SFT05 の保存した検索:", len(searched_old), "/ 共通の行:", len(common))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets. The cells and their order are SFT05's.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft11data", [retriever], work / "cells", local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)

    STAGE["name"] = "記事で捨てる"
    gold_ids = {chunk_id for rows in by_source.values() for row in rows for chunk_id in row["gold_answer"]}
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), banned_ids | gold_ids)
    if gold_ids - set(title_of):
        fail(f"AWQA の正解のチャンクがコーパスにない（{len(gold_ids - set(title_of))} 個）")
    banned = {title_of[chunk_id] for chunk_id in banned_ids if chunk_id in title_of}
    pool = [row for rows in by_source.values() for row in without_banned(rows, title_of, banned, counts)]
    titles = cv48_job.corpus_titles(namespace["CHUNKS_DIR"])

    STAGE["name"] = "検索にかける行"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    text_of = lambda chunk_id: chunks(chunk_id)["text"]  # noqa: E731
    fresh, old_questions = fresh_of(pool, old_ids, searched_old)
    candidates = candidates_of(fresh, text_of, counts, n_search, year_first)
    counts.update({"pool": len(pool), "pool_searched_by_sft05": sum(row["id"] in searched_old for row in pool), "pool_in_sft10": sum(row["id"] in old_ids for row in pool),
                   "fresh": len(fresh), "banned_articles": len(banned), "to_search": len(candidates)})
    found = saved_searches([pack_dest, pack])
    counts["searched_before"] = sum(candidate["id"] in found for candidate in candidates)
    write_json(out / "data_counts_search.json", {"counts": dict(sorted(counts.items())), "caps": {"n_search": N_SEARCH if n_search is None else n_search, "year_first": year_first}})
    log("元の行:", len(pool), "/ 新しく使える行:", len(fresh), "/ 検索にかける行:", len(candidates), "/ 保存済み:", counts["searched_before"])
    if not candidates:
        fail("検索にかける行がない")
    mirror()

    STAGE["name"] = "検索"
    if any(candidate["id"] not in found for candidate in candidates):
        for name in SEARCH_CELLS:
            run_cell(namespace, cells, name)
        if search_stub is not None:
            namespace["search_dense_index"] = search_stub
        else:
            namespace["search_dense_index"], _ = cached_search(namespace["search_dense_index"])
        namespace["reranker"] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
        run_cell(namespace, {PIPELINE_CELL: arm_cell(CONTEXTS)}, PIPELINE_CELL)
        found = search(namespace, candidates, found, pack, mirror, clock, counts)
        reranker = namespace["reranker"].model  # The same distributed reranker, without the search's cache of pairs.
    else:
        log("すべての行の検索が保存されている。検索のセルは動かさない")
        for name in SAVED_CELLS:
            run_cell(namespace, cells, name)
        reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    searched = {candidate["id"]: found[candidate["id"]] for candidate in candidates}
    counts["searched"] = len(searched)
    counts["search_seconds"] = round(clock() - started)

    STAGE["name"] = "宿主と相乗り"  # SFT10's rules (revision 1), among the newly searched questions only.
    hosts = ten.hosts_of(fresh, searched, text_of, counts)
    riders = ten.riders_of(fresh, searched, hosts, text_of, counts)
    members = [*hosts.values(), *riders]
    ten.tag_groups(members, titles, title_of, text_of)
    chosen = ten.select(members, set(), n_new)
    counts.update({"hosts": len(hosts), "members": len(members), "members_paired": sum(member["paired"] for member in members), "members_date": sum(member["type"] == "date" for member in members),
                   "chosen": len(chosen), "chosen_paired": sum(member["paired"] for member in chosen), "chosen_date": sum(member["type"] == "date" for member in chosen),
                   **{f"chosen_tag:{tag}": sum(tag in member["tags"] for member in chosen) for tag in TAGS}})
    log("宿主:", len(hosts), "/ 相乗り:", len(riders), "/ 選んだ行:", len(chosen), "/ うち対の行:", counts["chosen_paired"])
    write_json(out / "data_counts_chosen.json", {"counts": dict(sorted(counts.items())), "caps": {"n_new": n_new}})  # Its own file: the mirror never rewrites one on Drive.
    if len(chosen) < min_new or counts["chosen_paired"] < min_paired:  # Before the reranker's minutes: the lines cannot be met any more.
        fail(f"選んだ行 {len(chosen)}（線 {min_new}）、対の行 {counts['chosen_paired']}（線 {min_paired}）")
    mirror()

    STAGE["name"] = "根拠の文と行"
    new_rows, info = ten.build_rows(chosen, chunks, cv43_job.evidence_namespace(reranker), prompt_namespace(), {}, counts, source=NEW_SOURCE)

    STAGE["name"] = "長さで捨てる"
    rows = ten.fitting(common + new_rows, tokenizer, counts, source=NEW_SOURCE)
    kept_ids = {row["id"] for row in rows if row["source"] == NEW_SOURCE}
    final = [member for member in members if member["id"] in kept_ids]
    ten.tag_groups(final, titles, title_of, text_of)  # Again among what the arm really holds: a row dropped for its length is nobody's partner.
    check = data_check(rows, final, hosts, info, counts, taboo, banned, title_of, old_ids, old_questions, common_keys, sft10_keys, min_new, min_paired)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "caps": {"n_new": n_new}})
    write_json(out / "data_check.json", check)
    if failed(check):
        fail(str({key: value for key, value in check.items() if key != "keys"}))
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(pack / MANIFEST, {"keys": check["keys"], "n_new": check["n_new"], "n_common": check["n_common"], "tags": check["tags"]})
    # Written last: its presence tells the training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "n_new": check["n_new"]})
    summary = {"complete": True, "finished_before": False, "searched": len(searched), "n_new": check["n_new"], "paired_rows": check["paired_rows"], "riders_moved_date": check["riders_moved_date"],
               "by_type": check["by_type"], "share_gold_on_top": check["share_gold_on_top"], "tags": check["tags"], "few": check["few"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ: 新しい行", check["n_new"], "/ 対の行", check["paired_rows"], "/ 印", check["tags"])
    return summary


def check_rules() -> None:
    """The rows to search on made-up rows, then SFT10's own rules."""
    texts = {1: "甲山太郎は1901年2月に乙町で生まれた。", 2: "丁野次郎は1930年に己社を作った。", 3: "戊川三郎は昭和5年4月に庚市へ移った。"}
    row = lambda name, answer, gold, source="awqa_mx", question=None: {"id": name, "source": source, "question": question or f"{name}の問い", "answer": answer, "gold_answer": gold}  # noqa: E731
    found = [year_form(row("a", answer, gold), texts.__getitem__) for answer, gold in (("1901年", [1]), ("1901年2月", [1]), ("1930年", [2]), ("1930年", [2, 1]), ("昭和5年", [3]), ("乙町", [1]))]
    if found != [True, False, False, False, False, False]:
        raise RuntimeError(f"合成データでの確認に失敗: 年だけの答え {found}")
    pool = [row("old", "乙町", [1]), row("searched", "己社", [2]), row("again", "乙町", [1], question="oldの問い"), row("y1", "1901年", [1]), row("p1", "乙町", [1]), row("p2", "己社", [2]),
            row("n1", "庚市", [3], "awqa_nemo"), row("n2", "己社", [2], "awqa_nemo")]
    fresh, asked = fresh_of(pool, {"old"}, {"searched": [2]})
    if [item["id"] for item in fresh] != ["y1", "p1", "p2", "n1", "n2"] or asked != {cvset.normalize("oldの問い"), cvset.normalize("searchedの問い")}:
        raise RuntimeError("合成データでの確認に失敗: 新しく使える行")
    counts: Counter = Counter()
    chosen = [item["id"] for item in candidates_of(fresh, texts.__getitem__, counts, {"awqa_nemo": 1, "awqa_mx": 2}, 1)]
    order = lambda names: sorted(names, key=lambda name: keyed(SEARCH_SALT, name))  # noqa: E731
    if chosen != [order(["n1", "n2"])[0], "y1", order(["p1", "p2"])[0]] or (counts["awqa_mx:year_form"], counts["awqa_mx:year_first"], counts["awqa_mx:to_search"], counts["awqa_nemo:to_search"]) != (1, 1, 2, 1):
        raise RuntimeError(f"合成データでの確認に失敗: 検索にかける行 {chosen}")
    if [item["id"] for item in candidates_of(fresh, texts.__getitem__, Counter(), {"awqa_mx": 9}, 0)] != order(["y1", "p1", "p2"]):
        raise RuntimeError("合成データでの確認に失敗: 年の枠がないときの順")
    ten.check_rules()


def smoke(out: Path) -> None:
    """Dependencies, a GPU and the rules on made-up rows. No network, no real data."""
    import pyarrow.parquet  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if cv02_job.gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が処理を止めてしまう")
    arm_cell(CONTEXTS)
    check_rules()
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft11data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    drive = destination.parents[1]
    data = drive / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit),
        cv24_pack=data / "cv24" / CV24_COMMIT, sft01_rows=data_folder(data / "sft01", commit), packs={source: (data / name / pin, expected) for source, (name, pin, expected) in PACKS.items()},
        sft05_pack=data / "sft05" / SFT05_COMMIT, sft10_pack=sft10_common.pinned_rows(drive), cv35_pack=data / "cv35" / cv36_job.CV35_COMMIT, mirror_dest=destination, pack_dest=data / "sft11" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search's models must not hold the exit or the log pipe.
