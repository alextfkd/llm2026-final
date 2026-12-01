#!/usr/bin/env python3
"""SFT04's training rows: one-hop questions people wrote (JSQuAD, JaQuAD), with the contexts the search returns. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft04_data.py --out {OUT}
    python scripts/sft04_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-10_SFT04.md, and the rules below carry its numbers. Every rule is mechanical and nobody reads a row.
{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts. The rows stay in Drive data/sft04/<commit>/.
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
from cv21_data import JSQUAD_URL, link, scan_corpus, sft_questions_in, sha, squad_rows  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from sft01_common import DATA_RULES, DONE, ROWS, data_folder  # noqa: E402
from sft01_data import SEARCHED, row_of, search  # noqa: E402
from sft04_common import CORE, MIN_CORE, MIN_MORE, MORE, PARTS  # noqa: E402

JAQUAD_COMMIT = "23f5d72cc273c49b35e2d9efe0f51757aa1770bd"
JAQUAD_TRAIN_URLS = tuple(f"https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/{JAQUAD_COMMIT}/data/train/jaquad_train_{index:04d}.json" for index in range(30))
FILES = {"jsquad": (JSQUAD_URL,), "jaquad": JAQUAD_TRAIN_URLS}  # The training files only: CV21 holds the dev files.
SEARCH_ROWS = 5_000  # Rule 5.
N_CORE, N_MORE = 1_500, 1_500  # Rule 8.
CONTEXTS = "hop5"  # RUN010's search: the one the existing one-hop rows and the evaluation's contexts come from.


def read_rows(fetch_bytes, counts: Counter) -> list:
    """Rule 1: the usable rows of the two training sets, in the order of the SHA-256 of their ids, which every later rule keeps."""
    rows = []
    for source, urls in FILES.items():
        found = [row for url in urls for row in squad_rows(json.loads(fetch_bytes(url)), source, counts)]
        if not found:
            raise RuntimeError(f"engineering 失敗: {source} から 1 行も読めない（ファイルの形が見込みと違う）")
        counts[f"{source}:read"] = len(found)
        rows += found
    return sorted(rows, key=lambda row: sha(row["id"]))


def without_seen(rows: list, taboo: set, counts: Counter) -> list:
    """Rule 2: no question of a CV or of SFT01's rows, and each question once (the first in the order)."""
    kept, seen = [], set()
    for row in rows:
        question = cvset.normalize(row["question"])
        if question in taboo:
            counts[f"{row['source']}:dropped_cv_or_train_question"] += 1
        elif question in seen:
            counts[f"{row['source']}:dropped_duplicate"] += 1
        else:
            seen.add(question)
            kept.append(row)
    return kept


def titles_of(chunks, wanted: set) -> dict:
    """The article of each wanted chunk, in one pass over the corpus."""
    return {chunk["chunk_id"]: chunk.get("title") or "" for chunk in chunks if chunk["chunk_id"] in wanted}


def without_banned(rows: list, title_of: dict, banned: set, counts: Counter) -> list:
    """Rule 4: no row whose answer could sit in an article the CVs use."""
    kept = []
    for row in rows:
        if any(title_of[chunk_id] in banned for chunk_id in row["gold_answer"]):
            counts[f"{row['source']}:dropped_banned_article"] += 1
        else:
            kept.append(row)
    return kept


def choose(candidate: dict, ids: list, text_of, counts: Counter) -> dict | None:
    """Rule 7: the highest of the ten that holds the answer's sentence and shows the answer as written. The ten stay as searched."""
    answer = candidate["answer"].strip()
    in_ten = [chunk_id for chunk_id in ids if chunk_id in candidate["gold_answer"]]
    gold = next((chunk_id for chunk_id in in_ten if answer in text_of(chunk_id)), None)
    if not in_ten:
        counts[f"{candidate['source']}:dropped_gold_not_in_ten"] += 1
    elif gold is None:
        counts[f"{candidate['source']}:dropped_answer_not_in_text"] += 1
    else:
        return {**candidate, "answer": answer, "gold": gold, "rank": ids.index(gold)}
    return None


def build_rows(kept: list, searched: dict, chunks, answer_prompt) -> tuple:
    """Rule 8 and the rows, and only numbers about them: where the target sits in the ten, how many articles, how long the prompts are."""
    rows, ranks, articles = [], Counter(), {part: set() for part in PARTS}
    for index, candidate in enumerate(kept[:N_CORE + N_MORE]):
        part = PARTS[0] if index < N_CORE else PARTS[1]
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in searched[candidate["id"]]]
        rows.append(row_of({**candidate, "source": f"{candidate['source']}_{part}"}, answer_prompt(candidate["question"], contexts), candidate["answer"], candidate["gold"]))
        ranks[f"{part}:{candidate['rank']}"] += 1
        articles[part].add(chunks(candidate["gold"])["title"])
    lengths = [len(row["prompt"]) for row in rows]
    return rows, {"target_rank": dict(sorted(ranks.items())), "by_source": dict(sorted(Counter(row["source"] for row in rows).items())),
                  "target_articles": {**{part: len(found) for part, found in articles.items()}, "all": len(set().union(*articles.values()))},
                  "prompt_chars": {"mean": round(sum(lengths) / len(lengths)) if lengths else None, "max": max(lengths, default=None)}}


def saved_searches(folders: list) -> dict:
    """Every search saved before. Drive keeps a file rewritten under one name as conflict copies, so all of them are read: each is the same cell's."""
    found: dict = {}
    for folder in folders:
        for path in sorted(Path(folder).glob(f"{SEARCHED}*")) if folder else ():
            if path.name == SEARCHED or (path.name.startswith(f"{SEARCHED}.conflict-") and not path.name.endswith(".partial")):
                found.update(json.loads(path.read_text(encoding="utf-8")))
    return found


def data_check(rows: list, kept: list, taboo: set, banned: set, title_of: dict) -> dict:
    """Counted again on the rows written, apart from the filters that should have made both zero."""
    written = {row["id"] for row in rows}
    used = [candidate for candidate in kept if candidate["id"] in written]
    n_core, n_more = (sum(row["source"] in names for row in rows) for names in (CORE, MORE))
    return {"n_rows": len(rows), "n_core": n_core, "n_more": n_more, "cv_or_train_questions_in_rows": sum(cvset.normalize(c["question"]) in taboo for c in used),
            "banned_articles_in_rows": sum(title_of[chunk_id] in banned for c in used for chunk_id in c["gold_answer"]), "rows_without_a_source_row": len(rows) - len(used),
            "min_core": MIN_CORE, "passes_min_core": n_core >= MIN_CORE, "min_more": MIN_MORE, "more_is_enough": n_more >= MIN_MORE}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, cv21_pack: Path, cv24_pack: Path, sft01_rows: Path, fetch_bytes=cv01_job.fetch, retriever: str = "ruri",
               reranker_factory=None, search_stub=None, mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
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
    rows = read_rows(fetch_bytes, counts)
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in rows})
    del sft_prompts
    rows = without_seen(rows, taboo, counts)
    counts.update({f"{name}:after_questions": n for name, n in Counter(row["source"] for row in rows).items()})
    log("読んだ行:", len(rows), "/ 使わない記事を決めるチャンク:", len(banned_ids))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft04data", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)

    STAGE["name"] = "コーパスと結び付ける"
    scan = scan_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), {row["sentence"] for row in rows}, set(), set())
    linked = link(rows, scan["postings"], counts)
    del scan, rows
    counts.update({f"{name}:linked": n for name, n in Counter(row["source"] for row in linked).items()})
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), banned_ids | {chunk_id for row in linked for chunk_id in row["gold_answer"]})
    missing = sorted(banned_ids - set(title_of))
    if missing:
        raise RuntimeError(f"engineering 失敗: CV の資料のチャンクがコーパスにない（{len(missing)} 個）")
    banned = {title_of[chunk_id] for chunk_id in banned_ids}
    candidates = without_banned(linked, title_of, banned, counts)[:SEARCH_ROWS]
    counts["banned_articles"] = len(banned)
    counts.update({f"{name}:to_search": n for name, n in Counter(row["source"] for row in candidates).items()})
    log("結び付いた行:", len(linked), "/ 使わない記事:", len(banned), "/ 検索にかける行:", len(candidates))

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
    kept = [chosen for candidate in candidates if (chosen := choose(candidate, searched[candidate["id"]], lambda chunk_id: chunks(chunk_id)["text"], counts))]
    counts.update({f"{name}:kept": n for name, n in Counter(row["source"] for row in kept).items()})
    rows, shape = build_rows(kept, searched, chunks, namespace["answer_prompt"])
    check = data_check(rows, kept, taboo, banned, title_of)
    by_split = Counter(row["split"] for row in rows)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "by_split": dict(sorted(by_split.items())), **shape})
    write_json(out / "data_check.json", check)
    if check["cv_or_train_questions_in_rows"] or check["banned_articles_in_rows"] or check["rows_without_a_source_row"] or not check["passes_min_core"]:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: {check}")
    if not check["more_is_enough"]:
        log(f"more が {check['n_more']} 行で {MIN_MORE} 行に届かない。カードのとおり sft4_3k は学習しない")
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    # Written last: its presence tells the training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "by_split": dict(sorted(by_split.items()))})
    summary = {"complete": True, "finished_before": False, "n_rows": len(rows), "n_core": check["n_core"], "n_more": check["n_more"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", len(rows), "行", dict(by_split), shape["by_source"])
    return summary


def check_rules() -> None:
    """The row rules on made-up rows."""
    counts: Counter = Counter()
    rows = [{"id": "jsquad_a", "source": "jsquad", "question": "甲は何か", "answer": " 語 ", "sentence": "甲は語である", "gold_answer": [1]},
            {"id": "jaquad_b", "source": "jaquad", "question": "乙は何か", "answer": "語", "sentence": "乙は語である", "gold_answer": [2]},
            {"id": "jaquad_c", "source": "jaquad", "question": "甲 は何か", "answer": "語", "sentence": "丙は語である", "gold_answer": [3]}]
    if [row["id"] for row in without_seen(rows, {cvset.normalize("乙は何か")}, counts)] != ["jsquad_a"]:
        raise RuntimeError("合成データでの確認に失敗: 問題文で捨てる")
    if without_banned(rows[:2], {1: "記事甲", 2: "記事乙"}, {"記事乙"}, counts) != rows[:1]:
        raise RuntimeError("合成データでの確認に失敗: 記事で捨てる")
    text = {1: {"chunk_id": 1, "title": "記事甲", "text": "甲は語である。"}, 5: {"chunk_id": 5, "title": "他", "text": "無関係"}}
    chosen = choose(rows[0], [5, 1], lambda chunk_id: text[chunk_id]["text"], counts)
    if chosen is None or (chosen["answer"], chosen["gold"], chosen["rank"]) != ("語", 1, 1) or choose(rows[0], [5], lambda chunk_id: text[chunk_id]["text"], counts) is not None:
        raise RuntimeError("合成データでの確認に失敗: 残す")
    built, _ = build_rows([chosen], {"jsquad_a": [5, 1]}, text.__getitem__, lambda question, contexts: question)
    if built[0]["source"] != CORE[0] or json.loads(built[0]["target"]) != {"answer": "語", "chunk_id": 1}:
        raise RuntimeError("合成データでの確認に失敗: 行")


def smoke(out: Path) -> None:
    """Dependencies, a GPU and the rules on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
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
    cv01_job.LOG_PREFIX["text"] = "[sft04data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit),
        cv24_pack=data / "cv24" / CV24_COMMIT, sft01_rows=data_folder(data / "sft01", commit), mirror_dest=destination, pack_dest=data / "sft04" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search's models must not hold the exit or the log pipe.
