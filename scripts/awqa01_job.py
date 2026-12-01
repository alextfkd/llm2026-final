#!/usr/bin/env python3
"""AWQA01: auto-wiki-qa's questions with the distributed chunks that hold their answer sentence. No LLM, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/awqa01_job.py --out {OUT}
    python scripts/awqa01_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-10_AWQA01.md. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts.
The rows stay in Drive data/awqa01/<commit>/rows.parquet; the agent never reads them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv21_data  # noqa: E402
import cv21_gen  # noqa: E402
import cv29_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import awqa_key, sentence_with, sha  # noqa: E402
from cv23_job import nfkc  # noqa: E402
from sft01_common import AWQA_URL, ROWS, data_folder  # noqa: E402

WINDOW = 10  # Characters kept on each side of the answer.
MAX_GOLD = 3
COMMON = 20  # A sentence in this many chunks or more is boilerplate.
N_BUCKETS = 100
LINES = {"usable": 20_000, "small": 5_000}  # The card's lines on the rows with a gold chunk.
EXPECTED_DRIFT = {"n_passages": 11_648, "title_in_corpus": 478, "head_found": 401, "mid_found": 394, "n_questions": 1_158, "answer_in_article": 1_126}  # CV29's drift.json.
RULES = 1
PACK_ROWS, DONE = "rows.parquet", "done.json"
COLUMNS = ("id", "passage_id", "question", "answer", "title", "gold", "match", "sentence", "window", "answer_df", "answer_chunks_in_article", "answer_once", "in_sft01", "cv21_article", "bucket")


def patterns_of(text: str, answer: str) -> tuple:
    """The normalized sentence of the passage that holds the answer's first place, and the answer with WINDOW characters on each side.
    The window is None when it is the whole sentence or too short to be specific."""
    text, answer = nfkc(text), nfkc(answer)
    start = text.find(answer) if answer else -1
    sentence = sentence_with(text, start, answer) if start >= 0 else None
    if sentence is None:
        return None, None
    wanted = cvset.normalize(answer)
    at = sentence.find(wanted)
    window = sentence[max(0, at - WINDOW):at + len(wanted) + WINDOW]
    return sentence, window if window != sentence and len(window) >= cv21_data.MIN_SENTENCE_CHARS else None


def candidate_of(record: dict, corpus_titles: set, counts: Counter) -> dict | None:
    query, answer, title, text = (record.get(key) for key in ("query", "answer", "title", "text"))
    if not all(isinstance(value, str) for value in (query, answer, title, text)):
        counts["drop:not_text"] += 1
        return None
    article = cvset.normalize(title)
    if article not in corpus_titles:
        counts["drop:title_not_in_corpus"] += 1
        return None
    if not 1 <= len(cvset.normalize(answer)) <= cv21_data.MAX_ANSWER_CHARS:
        counts["drop:answer_length"] += 1
        return None
    sentence, window = patterns_of(text, answer)
    if sentence is None:
        counts["drop:no_sentence"] += 1
        return None
    return {"id": f"awqa_{awqa_key(record)[:16]}", "passage_id": str(record.get("passage_id")), "question": query, "answer": answer, "title": title, "article": article,
            "sentence": sentence, "window": window, "answer_once": nfkc(text).count(nfkc(answer)) == 1}


def scan(chunks, patterns: set, answer_titles: dict, keep_titles: set) -> dict:
    """One pass: the chunks (with their titles) each pattern is in, how many chunks hold each answer, in the whole corpus and in each article
    the answer is asked about, and the chunks of the articles CV29's sample needs."""
    find_patterns, find_answers = cvset.pattern_finder(patterns), cvset.pattern_finder(set(answer_titles))
    postings, total, df, in_article, articles = {}, Counter(), Counter(), Counter(), {}
    for chunk in chunks:
        chunk_id, title, text = chunk["chunk_id"], cvset.normalize(chunk.get("title") or ""), cvset.normalize(chunk.get("text") or "")
        for pattern in find_patterns(text):
            total[pattern] += 1
            found = postings.setdefault(pattern, [])
            if len(found) < COMMON:
                found.append((chunk_id, title))
        for answer in find_answers(text):
            df[answer] += 1
            if title in answer_titles[answer]:
                in_article[(answer, title)] += 1
        if title in keep_titles:
            articles.setdefault(title, []).append((chunk_id, text))
    return {"postings": postings, "total": total, "df": df, "in_article": in_article, "articles": articles}


def gold_of(row: dict, postings: dict, total: Counter, counts: Counter) -> tuple | None:
    """The chunks of the row's own article that hold its sentence, else its window. None, with the reason counted, when neither gives 1 to MAX_GOLD."""
    for kind, pattern in (("sentence", row["sentence"]), ("window", row["window"])):
        if pattern is None:
            continue
        if total[pattern] >= COMMON:
            counts[f"drop:{kind}_common"] += 1
            return None
        same = sorted({chunk_id for chunk_id, title in postings.get(pattern, ()) if title == row["article"]})
        if len(same) > MAX_GOLD:
            counts[f"drop:{kind}_ambiguous"] += 1
            return None
        if same:
            return same, kind
    elsewhere = any(postings.get(pattern) for pattern in (row["sentence"], row["window"]) if pattern)
    counts["drop:elsewhere" if elsewhere else "drop:not_found"] += 1
    return None


def verify(chunks, rows: list) -> dict:
    """Another pass: every gold chunk exists, has the row's title and holds the matched pattern and the answer."""
    wanted: dict = {}
    for index, row in enumerate(rows):
        for chunk_id in row["gold"]:
            wanted.setdefault(chunk_id, []).append(index)
    seen, bad = set(), Counter()
    for chunk in chunks:
        if chunk["chunk_id"] not in wanted:
            continue
        seen.add(chunk["chunk_id"])
        title, text = cvset.normalize(chunk.get("title") or ""), cvset.normalize(chunk.get("text") or "")
        for index in wanted[chunk["chunk_id"]]:
            row = rows[index]
            bad["title"] += title != row["article"]
            bad["pattern"] += row[row["match"]] not in text
            bad["answer"] += cvset.normalize(row["answer"]) not in text
    return {"gold_chunks": len(wanted), "missing": len(set(wanted) - seen), **{f"bad_{key}": bad[key] for key in ("title", "pattern", "answer")},
            "too_many": sum(not 1 <= len(row["gold"]) <= MAX_GOLD for row in rows)}


def spread(value: int) -> str:
    return "0" if value == 0 else "1" if value == 1 else "2-3" if value <= 3 else "4+"


def lines_of(rows: list, n_candidates: int, lines: dict | None = None) -> dict:
    """Counts only. By how many chunks of the article hold the answer (RR01's positives): the rows with gold, and those whose gold is one chunk."""
    lines = lines or LINES
    by_spread: dict = {}
    for row in rows:
        entry = by_spread.setdefault(spread(row["answer_chunks_in_article"]), {"rows": 0, "one_gold": 0})
        entry["rows"] += 1
        entry["one_gold"] += len(row["gold"]) == 1
    n = len(rows)
    verdict = "usable" if n >= lines["usable"] else "small" if n >= lines["small"] else "too_few"
    return {"rows": n, "verdict": verdict, "lines": lines, "candidates": n_candidates, "by_match": dict(sorted(Counter(row["match"] for row in rows).items())),
            "articles": len({row["article"] for row in rows}), "passages": len({row["passage_id"] for row in rows}), "by_answer_chunks_in_article": dict(sorted(by_spread.items())),
            "answer_once": sum(row["answer_once"] for row in rows), "answer_common": sum(row["answer_df"] > cvset.MAX_ANSWER_DF for row in rows),
            "in_sft01": sum(row["in_sft01"] for row in rows), "cv21_article": sum(row["cv21_article"] for row in rows)}


def write_rows(path: Path, rows: list) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([{key: row[key] for key in COLUMNS} for row in rows]), path)


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv21_pack: Path, sft01_rows: Path, fetch_bytes=cv01_job.fetch, awqa_reader=cv29_job.read_awqa, retriever: str = "ruri",
               expected_rows: int = cv29_job.AWQA_ROWS, expected_drift: dict | None = EXPECTED_DRIFT, mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    def fail(message: str) -> None:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: {message}")

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    cv21_items, _ = cv21_gen.load_pack(Path(cv21_pack))
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    taboo = {cvset.normalize(item["question"]) for item in (*generation, *cv21_items)}
    cv21_chunks = {chunk_id for item in cv21_items for chunk_id in (*item["gold_answer"], *item.get("gold_bridge", []))}
    counts: Counter = Counter()

    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("awqa01", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    chunks_dir = namespace["CHUNKS_DIR"]

    STAGE["name"] = "題名の一覧"
    index = cv21_data.index_corpus(cv01_job.iter_chunks(chunks_dir))
    corpus_titles = {cvset.normalize(title) for title in index["lead"]}
    off_limits = {cvset.normalize(index["title_of"][chunk_id]) for chunk_id in cv21_chunks if chunk_id in index["title_of"]}
    del index
    log("題名:", len(corpus_titles))

    STAGE["name"] = "元の問題を読む"
    candidates, probes, sample, by_shard = {}, [], {}, {}
    n_awqa = 0
    for shard in range(cv29_job.N_SHARDS):
        path = work / f"awqa_{shard}.parquet"
        path.write_bytes(fetch_bytes(AWQA_URL.replace("00000-of", f"{shard:05d}-of")))
        before = n_awqa
        for record in awqa_reader(path):
            n_awqa += 1
            if isinstance(record.get("query"), str) and isinstance(record.get("answer"), str) and isinstance(record.get("title"), str) and isinstance(record.get("text"), str) and cv29_job.sampled(record.get("passage_id")):
                cv29_job.add_to_sample(sample, record)  # CV29's rule, so its drift.json must come out again.
                if cvset.normalize(record["title"]) not in corpus_titles:
                    sentence, _ = patterns_of(record["text"], record["answer"])
                    probes.append(sentence)
            row = candidate_of(record, corpus_titles, counts)
            if row is None:
                continue
            if row["id"] in candidates:
                counts["drop:duplicate"] += 1
                continue
            candidates[row["id"]] = row
        by_shard[shard] = n_awqa - before
        path.unlink()
    counts["read:awqa"] = n_awqa
    write_json(out / "read.json", {"awqa": n_awqa, "expected": expected_rows, "by_shard": by_shard})
    if abs(n_awqa - expected_rows) > cv29_job.MAX_ROW_GAP * expected_rows:
        fail(f"auto-wiki-qa の行が {n_awqa} 行（{expected_rows} 行のはず）")
    for row_id in [row_id for row_id, row in candidates.items() if cvset.normalize(row["question"]) in taboo]:
        del candidates[row_id]
        counts["drop:cv_question"] += 1
    counts["candidates"] = len(candidates)
    log("照合する問題:", len(candidates))
    mirror()

    STAGE["name"] = "チャンクと照合"
    patterns = {pattern for row in candidates.values() for pattern in (row["sentence"], row["window"]) if pattern} | {probe for probe in probes if probe}
    answer_titles: dict = {}
    for row in candidates.values():
        answer_titles.setdefault(cvset.normalize(row["answer"]), set()).add(row["article"])
    sample_titles = {entry["title"] for entry in sample.values() if entry["title"] in corpus_titles}
    scanned = scan(cv01_job.iter_chunks(chunks_dir), patterns, answer_titles, sample_titles)
    del patterns, answer_titles
    drift = cv29_job.drift_of(sample, corpus_titles, scanned["articles"])
    write_json(out / "drift.json", drift)
    if expected_drift is not None and {key: drift[key] for key in expected_drift} != expected_drift:
        fail("CV29 の drift.json と数が違う")
    write_json(out / "probe.json", {"sampled_rows_title_not_in_corpus": len(probes), "with_sentence": sum(probe is not None for probe in probes),
                                    "sentence_anywhere": sum(probe is not None and scanned["total"][probe] > 0 for probe in probes)})
    del probes, sample

    STAGE["name"] = "正解を決める"
    sft_questions = cv21_data.sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in candidates.values()})
    rows = []
    for row in candidates.values():
        found = gold_of(row, scanned["postings"], scanned["total"], counts)
        if found is None:
            continue
        wanted = cvset.normalize(row["answer"])
        rows.append({**row, "gold": found[0], "match": found[1], "answer_df": scanned["df"][wanted], "answer_chunks_in_article": scanned["in_article"][(wanted, row["article"])],
                     "in_sft01": cvset.normalize(row["question"]) in sft_questions, "cv21_article": row["article"] in off_limits, "bucket": int(sha(row["article"])[:8], 16) % N_BUCKETS})
    n_candidates = len(candidates)
    del candidates, scanned
    rows.sort(key=lambda row: row["id"])

    STAGE["name"] = "確かめ"
    checks = verify(cv01_job.iter_chunks(chunks_dir), rows)
    checks["cv_question_left"] = sum(cvset.normalize(row["question"]) in taboo for row in rows)
    write_json(out / "checks.json", checks)
    if any(checks[key] for key in ("missing", "bad_title", "bad_pattern", "bad_answer", "too_many", "cv_question_left")):
        fail(f"確かめに通らない: {checks}")

    write_rows(pack / PACK_ROWS, rows)
    write_json(pack / DONE, {"rules": RULES, "n_rows": len(rows)})
    lines = lines_of(rows, n_candidates)
    write_json(out / "counts.json", dict(sorted(counts.items())))
    write_json(out / "lines.json", lines)
    summary = {"complete": True, "rows": len(rows), "verdict": lines["verdict"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("正解の付いた行:", len(rows), lines["by_match"])
    return summary


def check_rules() -> None:
    """The rules on made-up rows."""
    sentence, window = patterns_of("前置き。『甲作品』は乙作家による長い小説で、多くの読者を得た作品である。後書き。", "乙作家")
    if sentence != "『甲作品』は乙作家による長い小説で、多くの読者を得た作品である。" or window != "『甲作品』は乙作家による長い小説で、多":
        raise RuntimeError("合成データでの確認に失敗: 文と窓")
    if patterns_of("短い。乙作家。", "乙作家") != (None, None) or patterns_of("答えのない本文である。", "乙作家") != (None, None):
        raise RuntimeError("合成データでの確認に失敗: 文が取れない本文")
    row = {"article": "甲作品", "sentence": sentence, "window": window}
    counts: Counter = Counter()
    if gold_of(row, {sentence: [(5, "甲作品"), (9, "別の記事")]}, Counter({sentence: 2}), counts) != ([5], "sentence"):
        raise RuntimeError("合成データでの確認に失敗: 同じ記事のチャンク")
    if gold_of(row, {sentence: [(9, "別の記事")], window: [(6, "甲作品")]}, Counter({sentence: 1, window: 1}), counts) != ([6], "window"):
        raise RuntimeError("合成データでの確認に失敗: 窓")
    if gold_of(row, {sentence: [(9, "別の記事")]}, Counter({sentence: 1}), counts) is not None or counts["drop:elsewhere"] != 1:
        raise RuntimeError("合成データでの確認に失敗: 別の記事だけ")


def smoke(out: Path) -> None:
    """Dependencies and the rules on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    check_rules()
    write_json(out / "smoke_ok.json", {"ok": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[awqa01]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit), sft01_rows=data_folder(data / "sft01", commit),
        mirror_dest=destination, pack_dest=data / "awqa01" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
