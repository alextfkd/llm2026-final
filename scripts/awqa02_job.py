#!/usr/bin/env python3
"""AWQA02: AWQA01's gold chunks for auto-wiki-qa-nemotron (Nemotron-4 340B's questions). No LLM, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/awqa02_job.py --out {OUT}
    python scripts/awqa02_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-10_AWQA02.md. The matching rules are AWQA01's (scripts/awqa01_job.py), unchanged.
{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts. The rows stay in Drive data/awqa02/<commit>/rows.parquet; the agent never reads them.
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
import awqa01_job  # noqa: E402
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv21_data  # noqa: E402
import cv21_gen  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from awqa01_job import candidate_of, gold_of, patterns_of, scan, verify  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import awqa_key, sha  # noqa: E402
from sft01_common import ROWS, data_folder  # noqa: E402

NEMO_REVISION = "5d7cfe57c4d3a91243f4988d188760444758f542"
NEMO_URL = f"https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa-nemotron/resolve/{NEMO_REVISION}/data/train-00000-of-00001.parquet"
NEMO_ROWS = 156_089  # The card's and the dataset server's count.
MAX_ROW_GAP = 0.01
AWQA01_COMMIT = "b7d7f2cf5739"  # The bundle that wrote Drive data/awqa01/<commit>/.
AWQA01_ROWS = 82_611  # AWQA01's lines.json.
LINES = {"usable": 3_000, "small": 1_000}  # The card's lines on the rows with a gold chunk.
RULES = 1
PACK_ROWS, DONE = awqa01_job.PACK_ROWS, awqa01_job.DONE
COLUMNS = (*awqa01_job.COLUMNS, "section_title", "awqa01_question", "awqa01_sentence", "awqa01_gold")


def read_nemo(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["passage_id", "query", "answer", "title", "section_title", "text"]).to_pylist()


def load_awqa01(pack: Path, expected_rows: int) -> dict:
    """AWQA01's normalized questions, matched sentences and gold chunks, on Colab only. None of it leaves the job but counts."""
    import pyarrow.parquet as pq
    done = pack / DONE
    if not done.exists() or json.loads(done.read_text(encoding="utf-8")).get("n_rows") != expected_rows:
        raise RuntimeError(f"engineering 失敗: AWQA01 の行が {pack} にない（{expected_rows} 行のはず）")
    table = pq.read_table(pack / PACK_ROWS, columns=["question", "sentence", "gold"]).to_pylist()
    if len(table) != expected_rows:
        raise RuntimeError(f"engineering 失敗: AWQA01 の行が {len(table)} 行（{expected_rows} 行のはず）")
    return {"questions": {cvset.normalize(row["question"]) for row in table}, "sentences": {row["sentence"] for row in table},
            "gold": {chunk_id for row in table for chunk_id in row["gold"]}}


def nemo_candidate(record: dict, corpus_titles: set, counts: Counter) -> dict | None:
    row = candidate_of(record, corpus_titles, counts)
    if row is None:
        return None
    section = record.get("section_title")
    return {**row, "id": f"nemo_{awqa_key(record)[:16]}", "section_title": section if isinstance(section, str) else None}


def overlap_of(rows: list) -> dict:
    return {key: sum(row[key] for row in rows) for key in ("awqa01_question", "awqa01_sentence", "awqa01_gold")}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv21_pack: Path, sft01_rows: Path, awqa01_pack: Path, fetch_bytes=cv01_job.fetch, nemo_reader=read_nemo,
               retriever: str = "ruri", expected_rows: int = NEMO_ROWS, expected_awqa01_rows: int = AWQA01_ROWS, mirror_dest: Path | None = None, pack_dest: Path | None = None,
               clock=time.time) -> dict:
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
    awqa01 = load_awqa01(Path(awqa01_pack), expected_awqa01_rows)
    taboo = {cvset.normalize(item["question"]) for item in (*generation, *cv21_items)}
    cv21_chunks = {chunk_id for item in cv21_items for chunk_id in (*item["gold_answer"], *item.get("gold_bridge", []))}
    counts: Counter = Counter()

    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("awqa02", [retriever], work, local_data)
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
    path = work / "nemotron.parquet"
    path.write_bytes(fetch_bytes(NEMO_URL))
    candidates, probes = {}, []
    n_nemo = 0
    for record in nemo_reader(path):
        n_nemo += 1
        if all(isinstance(record.get(key), str) for key in ("query", "answer", "title", "text")) and cvset.normalize(record["title"]) not in corpus_titles:
            probes.append(patterns_of(record["text"], record["answer"])[0])  # Every such row: the file is small.
        row = nemo_candidate(record, corpus_titles, counts)
        if row is None:
            continue
        if row["id"] in candidates:
            counts["drop:duplicate"] += 1
            continue
        candidates[row["id"]] = row
    path.unlink()
    counts["read:nemotron"] = n_nemo
    write_json(out / "read.json", {"nemotron": n_nemo, "expected": expected_rows})
    if abs(n_nemo - expected_rows) > MAX_ROW_GAP * expected_rows:
        fail(f"auto-wiki-qa-nemotron の行が {n_nemo} 行（{expected_rows} 行のはず）")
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
    scanned = scan(cv01_job.iter_chunks(chunks_dir), patterns, answer_titles, set())
    del patterns, answer_titles
    write_json(out / "probe.json", {"rows_title_not_in_corpus": len(probes), "with_sentence": sum(probe is not None for probe in probes),
                                    "sentence_anywhere": sum(probe is not None and scanned["total"][probe] > 0 for probe in probes)})
    del probes

    STAGE["name"] = "正解を決める"
    sft_questions = cv21_data.sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in candidates.values()})
    rows = []
    for row in candidates.values():
        found = gold_of(row, scanned["postings"], scanned["total"], counts)
        if found is None:
            continue
        wanted, question = cvset.normalize(row["answer"]), cvset.normalize(row["question"])
        rows.append({**row, "gold": found[0], "match": found[1], "answer_df": scanned["df"][wanted], "answer_chunks_in_article": scanned["in_article"][(wanted, row["article"])],
                     "in_sft01": question in sft_questions, "cv21_article": row["article"] in off_limits, "bucket": int(sha(row["article"])[:8], 16) % awqa01_job.N_BUCKETS,
                     "awqa01_question": question in awqa01["questions"], "awqa01_sentence": row["sentence"] in awqa01["sentences"],
                     "awqa01_gold": any(chunk_id in awqa01["gold"] for chunk_id in found[0])})
    n_candidates = len(candidates)
    del candidates, scanned, awqa01
    rows.sort(key=lambda row: row["id"])

    STAGE["name"] = "確かめ"
    checks = verify(cv01_job.iter_chunks(chunks_dir), rows)
    checks["cv_question_left"] = sum(cvset.normalize(row["question"]) in taboo for row in rows)
    write_json(out / "checks.json", checks)
    if any(checks[key] for key in ("missing", "bad_title", "bad_pattern", "bad_answer", "too_many", "cv_question_left")):
        fail(f"確かめに通らない: {checks}")

    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([{key: row[key] for key in COLUMNS} for row in rows]), pack / PACK_ROWS)
    write_json(pack / DONE, {"rules": RULES, "n_rows": len(rows)})
    lines = {**awqa01_job.lines_of(rows, n_candidates, LINES), "awqa01_overlap": overlap_of(rows)}
    write_json(out / "counts.json", dict(sorted(counts.items())))
    write_json(out / "lines.json", lines)
    summary = {"complete": True, "rows": len(rows), "verdict": lines["verdict"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("正解の付いた行:", len(rows), lines["by_match"])
    return summary


def smoke(out: Path) -> None:
    """Dependencies and AWQA01's rules on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    awqa01_job.check_rules()
    row = nemo_candidate({"passage_id": 1, "query": "問い", "answer": "乙作家", "title": "甲作品", "section_title": "概要",
                          "text": "前置き。『甲作品』は乙作家による長い小説で、多くの読者を得た作品である。後書き。"}, {"甲作品"}, Counter())
    if row is None or not row["id"].startswith("nemo_") or row["section_title"] != "概要":
        raise RuntimeError("合成データでの確認に失敗: Nemotron の行")
    write_json(out / "smoke_ok.json", {"ok": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[awqa02]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit), sft01_rows=data_folder(data / "sft01", commit),
        awqa01_pack=data / "awqa01" / AWQA01_COMMIT, mirror_dest=destination, pack_dest=data / "awqa02" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
