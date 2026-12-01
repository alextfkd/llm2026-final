#!/usr/bin/env python3
"""SFT05's training rows: AWQA01's and AWQA02's questions (Swallow-MX's and Nemotron-4 340B's), with the contexts the search returns. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft05_data.py --out {OUT}
    python scripts/sft05_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-10_SFT05.md, and the rules below carry its numbers. Every rule is mechanical and nobody reads a row.
The gold chunks are AWQA01's and AWQA02's; the search, the choice of the target and the rows are SFT04's.
{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts. The rows stay in Drive data/sft05/<commit>/.
A later run of the same bundle continues from what that folder holds.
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
import awqa02_job  # noqa: E402
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv03_job  # noqa: E402
import cv21_gen  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv14_job import arm_cell  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from date_examples import PER_GROUP as DATE01_PER_GROUP, select as select_date_examples  # noqa: E402
from cv21_data import sft_questions_in, sha  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from sft01_common import DATA_RULES, DONE, ROWS, data_folder  # noqa: E402
from sft01_data import SEARCHED, row_of, search  # noqa: E402
from sft04_data import CONTEXTS, choose, saved_searches, titles_of, without_banned, without_seen  # noqa: E402
from sft05_common import MIN_ROWS, N_ROWS, SOURCES  # noqa: E402

AWQA02_COMMIT, AWQA02_ROWS = "43d6a502c663", 5_675  # AWQA02's bundle and lines.json.
PACKS = {"awqa_mx": ("awqa01", awqa02_job.AWQA01_COMMIT, awqa02_job.AWQA01_ROWS), "awqa_nemo": ("awqa02", AWQA02_COMMIT, AWQA02_ROWS)}
HELD_OUT = 90  # Rule 2: the articles whose bucket is this or more stay out of training, for an evaluation later.
SEARCH_PER_SOURCE = 3_000  # Rule 5.


def date01_articles(table: list) -> set:
    """Rule 2: the articles of DATE01's questions, chosen by DATE01's own rule from AWQA01's rows, stay out of training."""
    items, _ = select_date_examples(table, DATE01_PER_GROUP)
    chosen = {item["row_id"] for item in items}
    return {cvset.normalize(row["title"]) for row in table if row["id"] in chosen}


AVOID = {"awqa_mx": date01_articles}  # DATE01 chooses from AWQA01 only.


def read_pack(folder: Path, source: str, expected: int, counts: Counter) -> list:
    """Rules 1 and 2: one AWQA pack's rows, all of them checked against its count, without the articles kept for evaluations, in the order of the SHA-256 of their ids."""
    import pyarrow.parquet as pq
    done = folder / awqa02_job.DONE
    if not done.exists() or json.loads(done.read_text(encoding="utf-8")).get("n_rows") != expected:
        raise RuntimeError(f"engineering 失敗: {source} の行が {folder} にない（{expected} 行のはず）")
    table = pq.read_table(folder / awqa02_job.PACK_ROWS, columns=["id", "question", "answer", "title", "gold", "match", "answer_df", "in_sft01", "bucket"]).to_pylist()
    if len(table) != expected:
        raise RuntimeError(f"engineering 失敗: {source} の行が {len(table)} 行（{expected} 行のはず）")
    counts[f"{source}:read"] = len(table)
    avoided = AVOID[source](table) if source in AVOID else set()
    counts[f"{source}:date01_articles"] = len(avoided)
    rows = []
    for row in table:
        if row["bucket"] >= HELD_OUT:
            counts[f"{source}:dropped_held_out_article"] += 1
            continue
        if cvset.normalize(row["title"]) in avoided:
            counts[f"{source}:dropped_date01_article"] += 1
            continue
        rows.append({"id": row["id"], "source": source, "question": row["question"], "answer": row["answer"], "gold_answer": list(row["gold"])})
    return sorted(rows, key=lambda row: sha(row["id"]))


def build_rows(kept: dict, n_rows: int, searched: dict, chunks, answer_prompt) -> tuple:
    """Rule 7 and the rows: the first n_rows kept of each source. Only numbers about them leave."""
    rows, ranks, articles = [], Counter(), {}
    for source in SOURCES:
        for candidate in kept[source][:n_rows]:
            contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in searched[candidate["id"]]]
            rows.append(row_of(candidate, answer_prompt(candidate["question"], contexts), candidate["answer"], candidate["gold"]))
            ranks[f"{source}:{candidate['rank']}"] += 1
            articles.setdefault(source, set()).add(chunks(candidate["gold"])["title"])
    lengths = [len(row["prompt"]) for row in rows]
    return rows, {"target_rank": dict(sorted(ranks.items())), "by_source": dict(sorted(Counter(row["source"] for row in rows).items())),
                  "target_articles": {source: len(found) for source, found in sorted(articles.items())},
                  "prompt_chars": {"mean": round(sum(lengths) / len(lengths)) if lengths else None, "max": max(lengths, default=None)}}


def data_check(rows: list, candidates: list, taboo: set, banned: set, title_of: dict, n_rows: int) -> dict:
    """Counted again on the rows written, apart from the filters that should have made these zero."""
    written = {row["id"] for row in rows}
    used = [candidate for candidate in candidates if candidate["id"] in written]
    by_source = {source: sum(row["source"] == source for row in rows) for source in SOURCES}
    return {"n_rows": len(rows), "rows_per_source": n_rows, "by_source": by_source, "same_rows_per_source": len(set(by_source.values())) == 1,
            "cv_or_train_questions_in_rows": sum(cvset.normalize(c["question"]) in taboo for c in used),
            "banned_articles_in_rows": sum(title_of[chunk_id] in banned for c in used for chunk_id in c["gold_answer"]), "rows_without_a_source_row": len(rows) - len(used),
            "min_rows": MIN_ROWS, "passes_min_rows": n_rows >= MIN_ROWS}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, cv21_pack: Path, cv24_pack: Path, sft01_rows: Path, packs: dict, retriever: str = "ruri",
               reranker_factory=None, search_stub=None, mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    """packs: each source's AWQA folder and its count."""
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

    # Everything that can fail in seconds comes before the download of the corpus.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    saved = cv03_job.load_contexts(Path(cv12_pack), generation)
    if saved is None or CONTEXTS not in saved:
        raise RuntimeError(f"CV12 の {CONTEXTS} の資料がない")
    cv21_items, _ = cv21_gen.load_pack(Path(cv21_pack))
    cv24 = cv24_items(Path(cv24_pack), CV24_ITEMS)
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    taboo = {cvset.normalize(item["question"]) for item in (*generation, *cv21_items, *cv24)}
    banned_ids = {chunk_id for item in (*cv21_items, *cv24) for chunk_id in (*item["gold_answer"], *(item.get("gold_bridge") or []))}
    banned_ids |= {chunk_id for ids in saved[CONTEXTS].values() for chunk_id in ids}
    counts: Counter = Counter()

    STAGE["name"] = "行を読む"
    by_source = {source: read_pack(Path(folder), source, expected, counts) for source, (folder, expected) in packs.items()}
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for rows in by_source.values() for row in rows})
    del sft_prompts
    by_source = {source: without_seen(rows, taboo, counts) for source, rows in by_source.items()}  # Each source on its own: the arms do not share rows.
    counts.update({f"{source}:after_questions": len(rows) for source, rows in by_source.items()})
    log("読んだ行:", {source: len(rows) for source, rows in by_source.items()}, "/ 使わない記事を決めるチャンク:", len(banned_ids))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft05data", [retriever], work, local_data)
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
    missing = sorted(banned_ids - set(title_of))
    if missing:
        fail(f"CV の資料のチャンクがコーパスにない（{len(missing)} 個）")
    if gold_ids - set(title_of):
        fail(f"AWQA の正解のチャンクがコーパスにない（{len(gold_ids - set(title_of))} 個）")
    banned = {title_of[chunk_id] for chunk_id in banned_ids}
    candidates = [row for rows in by_source.values() for row in without_banned(rows, title_of, banned, counts)[:SEARCH_PER_SOURCE]]
    counts["banned_articles"] = len(banned)
    counts.update({f"{source}:to_search": n for source, n in Counter(row["source"] for row in candidates).items()})
    log("使わない記事:", len(banned), "/ 検索にかける行:", len(candidates))

    STAGE["name"] = "検索"
    found = saved_searches([pack_dest, pack])
    if any(candidate["id"] not in found for candidate in candidates):
        for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
            run_cell(namespace, cells, name)
        if search_stub is not None:
            namespace["search_dense_index"] = search_stub
        else:
            namespace["search_dense_index"], _ = cached_search(namespace["search_dense_index"])
        namespace["reranker"] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
        run_cell(namespace, {PIPELINE_CELL: arm_cell(CONTEXTS)}, PIPELINE_CELL)
    else:
        log("すべての行の検索が保存されている。検索のセルは動かさない")
    searched = search(namespace, candidates, found, pack, mirror, clock, counts)
    # For answer_prompt only: the official prompt, set by RUN002's generation cell.
    run_cell(namespace, {cv02_job.GENERATION_CELL: cv02_job.arm_cell("base")}, cv02_job.GENERATION_CELL)

    STAGE["name"] = "行を作る"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    kept: dict = {source: [] for source in SOURCES}
    for candidate in candidates:
        chosen = choose(candidate, searched[candidate["id"]], lambda chunk_id: chunks(chunk_id)["text"], counts)
        if chosen:
            kept[candidate["source"]].append(chosen)
    counts.update({f"{source}:kept": len(rows) for source, rows in kept.items()})
    n_rows = min(N_ROWS, *(len(rows) for rows in kept.values()))  # Rule 7: the same number for both arms.
    rows, shape = build_rows(kept, n_rows, searched, chunks, namespace["answer_prompt"])
    check = data_check(rows, candidates, taboo, banned, title_of, n_rows)
    by_split = Counter(row["split"] for row in rows)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "by_split": dict(sorted(by_split.items())), **shape})
    write_json(out / "data_check.json", check)
    if check["cv_or_train_questions_in_rows"] or check["banned_articles_in_rows"] or check["rows_without_a_source_row"] or not check["same_rows_per_source"] or not check["passes_min_rows"]:
        fail(str(check))
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    # Written last: its presence tells the training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "by_split": dict(sorted(by_split.items()))})
    summary = {"complete": True, "finished_before": False, "n_rows": len(rows), "rows_per_source": n_rows, "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", len(rows), "行", dict(by_split), shape["by_source"])
    return summary


def check_rules() -> None:
    """The row rules on made-up rows."""
    rows = {"awqa_mx": [{"id": "awqa_a", "source": "awqa_mx", "question": "甲は何か", "answer": "語", "gold": 1, "rank": 0}],
            "awqa_nemo": [{"id": "nemo_b", "source": "awqa_nemo", "question": "乙は何か", "answer": "語", "gold": 2, "rank": 1},
                          {"id": "nemo_c", "source": "awqa_nemo", "question": "丙は何か", "answer": "語", "gold": 2, "rank": 0}]}
    text = {1: {"chunk_id": 1, "title": "記事甲", "text": "甲は語である。"}, 2: {"chunk_id": 2, "title": "記事乙", "text": "乙は語である。"}}
    built, shape = build_rows(rows, 1, {"awqa_a": [1], "nemo_b": [1, 2], "nemo_c": [2]}, text.__getitem__, lambda question, contexts: question)
    if [row["id"] for row in built] != ["awqa_a", "nemo_b"] or json.loads(built[1]["target"]) != {"answer": "語", "chunk_id": 2} or shape["by_source"] != {"awqa_mx": 1, "awqa_nemo": 1}:
        raise RuntimeError("合成データでの確認に失敗: 行")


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
    cv01_job.LOG_PREFIX["text"] = "[sft05data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit),
        cv24_pack=data / "cv24" / CV24_COMMIT, sft01_rows=data_folder(data / "sft01", commit), packs={source: (data / name / pin, expected) for source, (name, pin, expected) in PACKS.items()},
        mirror_dest=destination, pack_dest=data / "sft05" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search's models must not hold the exit or the log pipe.
