#!/usr/bin/env python3
"""SFT01's training rows: allowed data, RUN010's ten contexts and the official prompt. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft01_data.py --out {OUT}
    python scripts/sft01_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_SFT01.md. NIILC's dev questions outside CV, the head of one auto-wiki-qa shard in SHA-256
order and JEMHopQA's questions outside CV are searched with RUN010's hop5. NIILC and auto-wiki-qa keep a question only
when an answer sits in its ten contexts; JEMHopQA's articles are mostly missing from the corpus, so contexts written from
its derivations take the bottom of the ten. Every rule is mechanical and nobody reads a row. {OUT} is mirrored to Drive
runs/<run_id>/ and holds only counts. The rows stay in the pack, Drive data/sft01/<commit>/, which scripts/sft01_train.py
reads. A later run of the same bundle continues from the search it saved.
"""
from __future__ import annotations

import argparse
import hashlib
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
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv14_job import arm_cell  # noqa: E402
from sft01_common import AWQA_SEARCH, AWQA_URL, DATA_RULES, DONE, PSEUDO_ID_START, ROWS, split_of, target_of  # noqa: E402

MAX_ANSWER_CHARS = 30
MAX_QUESTION_CHARS = 200
SAVE_EVERY = 1000
SEARCHED = "searched.json"
# An earlier bundle whose search is this one's: the hop5 cell has not changed since (tests pin its SHA-256). Its rows were
# made under older rules and are never trained on, but its saved search spares hours of Colab.
REUSE_SEARCH = "d71a03b34611"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def niilc_candidates(items: list, cv_ids: set) -> list:
    """NIILC's dev questions CV02 kept (answer in the corpus, not too common) that CV does not use, with those answers."""
    found = []
    for item in items:
        if item["tier"] != "niilc" or item["q_id"] in cv_ids:
            continue
        usable = set(item["answers_norm"])
        found.append({"id": "niilc_" + item["q_id"].removeprefix("cv_nii_"), "source": "niilc", "question": item["question"],
                      "answers": [answer for answer in item["answers"] if cvset.normalize(answer) in usable]})
    return found


def jem_candidates(rows: list, cv_ids: set, counts: Counter) -> list:
    """JEMHopQA's questions outside CV whose answer does not move with time."""
    found = []
    for row in rows:
        if f"cv_jem_{row['qid']}" in cv_ids:
            continue
        if row["time_dependent"]:
            counts["jemhopqa:dropped_time_dependent"] += 1
            continue
        found.append({"id": f"jem_{row['qid']}", "source": "jemhopqa", "question": row["question"], "answers": [row["answer"]], "derivations": row["derivations"]})
    return found


def awqa_candidates(records, counts: Counter) -> list:
    """The head of the shard in SHA-256 order of a row id, after length and duplicate filters."""
    rows = []
    for record in records:
        query, answer = record.get("query"), record.get("answer")
        if not isinstance(query, str) or not isinstance(answer, str):
            counts["awqa:dropped_not_text"] += 1
            continue
        if not 1 <= len(cvset.normalize(answer)) <= MAX_ANSWER_CHARS or not 1 <= len(query) <= MAX_QUESTION_CHARS:
            counts["awqa:dropped_length"] += 1
            continue
        rows.append({"id": "awqa_" + sha(f"{record['passage_id']}\n{query}\n{answer}")[:16], "source": "awqa", "question": query, "answers": [answer]})
    rows.sort(key=lambda row: row["id"])
    seen, kept = set(), []
    for row in rows:
        key = cvset.normalize(row["question"])
        if key in seen:
            counts["awqa:dropped_duplicate"] += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept


def without_cv_questions(candidates: list, cv_questions: set, counts: Counter) -> list:
    kept = []
    for row in candidates:
        if cvset.normalize(row["question"]) in cv_questions:
            counts[f"{row['source']}:dropped_cv_question"] += 1
        else:
            kept.append(row)
    return kept


def answer_chunk(answers: list, ids: list, text_of) -> tuple:
    """The first answer the ten hold, and the highest of the ten that holds it."""
    for answer in answers:
        wanted = cvset.normalize(answer)
        for chunk_id in ids:
            if wanted and wanted in text_of(chunk_id):
                return answer, chunk_id
    return None, None


def pseudo_contexts(row: dict, contexts: list) -> tuple:
    """One context per derivation article, put at places the row id picks, in place of the lowest of the ten."""
    first = PSEUDO_ID_START + int(sha(row["id"])[:8], 16) % 10 ** 6 * 10
    titles = list(dict.fromkeys(step[0] for step in row["derivations"]))
    pseudo = {title: {"chunk_id": first + index, "title": title,
                      "text": "".join(f"{title}の{step[1]}は{'、'.join(step[2])}。" for step in row["derivations"] if step[0] == title)}
              for index, title in enumerate(titles)}
    placed = list(contexts[:max(0, len(contexts) - len(pseudo))])
    for index, title in enumerate(titles):
        placed.insert(int(sha(f"{row['id']}\n{index}")[:8], 16) % (len(placed) + 1), pseudo[title])
    wanted = cvset.normalize(row["answers"][0])
    holding = [title for title in titles if wanted and wanted in cvset.normalized_chunk(pseudo[title])]
    if holding:
        return placed, pseudo[holding[-1]]["chunk_id"]
    # A yes/no answer is never written in a context; the facts it compares are. Any other answer must come from them.
    return placed, pseudo[row["derivations"][-1][0]]["chunk_id"] if wanted in cvset.YES_NO else None


def row_of(candidate: dict, prompt: str, answer: str, chunk_id: int) -> dict:
    return {"id": candidate["id"], "source": candidate["source"], "split": split_of(candidate["id"]), "prompt": prompt, "target": target_of(answer, chunk_id)}


def build_rows(candidates: list, searched: dict, chunks, answer_prompt, counts: Counter, too_common: set = frozenset()) -> tuple:
    """The rows, and only numbers about them: where the target sits in the ten and how long the prompts are.

    The dataset list warns that a row whose answer is not in its contexts teaches the reader to answer anyway. So an
    auto-wiki-qa answer found in too many chunks to mean anything (CV02's rule for NIILC) is dropped, and a JEMHopQA
    answer must be in the contexts its derivations wrote.
    """
    rows, ranks = [], Counter()

    def text_of(chunk_id) -> str:
        return cvset.normalized_chunk(chunks(chunk_id))

    for candidate in candidates:
        ids = searched[candidate["id"]]
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids]
        if candidate["source"] == "jemhopqa":
            contexts, chunk_id = pseudo_contexts(candidate, contexts)
            answer = candidate["answers"][0]
            if chunk_id is None:
                counts["jemhopqa:dropped_answer_not_in_derivations"] += 1
                continue
        elif candidate["source"] == "awqa" and cvset.normalize(candidate["answers"][0]) in too_common:
            counts["awqa:dropped_answer_too_common"] += 1
            continue
        else:
            answer, chunk_id = answer_chunk(candidate["answers"], ids, text_of)
            if answer is None:
                counts[f"{candidate['source']}:dropped_answer_not_in_ten"] += 1
                continue
        rows.append(row_of(candidate, answer_prompt(candidate["question"], contexts), answer, chunk_id))
        ranks[f"{candidate['source']}:{[c['chunk_id'] for c in contexts].index(chunk_id)}"] += 1
    lengths = [len(row["prompt"]) for row in rows]
    return rows, {"target_rank": dict(sorted(ranks.items())), "prompt_chars": {"mean": round(sum(lengths) / len(lengths)) if lengths else None, "max": max(lengths, default=None)}}


def data_check(candidates: list, rows: list, cv_ids: set, cv_questions: set) -> dict:
    """Counted again on the rows written, apart from the filters that should have made both zero."""
    question_of = {candidate["id"]: candidate["question"] for candidate in candidates}
    source_ids = {"niilc": lambda row_id: "cv_nii_" + row_id.removeprefix("niilc_"), "jemhopqa": lambda row_id: "cv_jem_" + row_id.removeprefix("jem_"), "awqa": lambda row_id: row_id}
    return {"n_rows": len(rows), "cv_ids_in_rows": sum(source_ids[row["source"]](row["id"]) in cv_ids for row in rows),
            "cv_questions_in_rows": sum(cvset.normalize(question_of[row["id"]]) in cv_questions for row in rows)}


def read_parquet(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["passage_id", "query", "answer"]).to_pylist()


def prepare_questions(namespace: dict, questions: list) -> int:
    """The official cells search the first stage and plan the second ahead of time, for the questions file only.

    Do the same for these with the cells' own functions, or the first stage has no results for them and the second stage
    is silently empty. Returns how many questions got a second-stage plan.
    """
    questions = [question for question in dict.fromkeys(questions) if question not in namespace["SECOND_PLANS"]]
    for name in namespace["DENSE_NAMES"]:
        missing = [question for question in questions if question not in namespace["DENSE_RESULTS"][name]]
        if missing:
            namespace["DENSE_RESULTS"][name].update(namespace["search_dense_index"](name, missing))
    plans, _ = namespace["prepare_second_stage"](questions)
    namespace["SECOND_PLANS"].update(plans)
    return len(plans)


def search(namespace: dict, candidates: list, searched: dict, pack: Path, mirror, clock, counts: Counter) -> dict:
    """RUN010's ten for each question, a batch at a time, saved as it goes so a cut session loses little."""
    started, todo = clock(), [candidate for candidate in candidates if candidate["id"] not in searched]
    log("検索する問題:", len(todo), "/ 保存済み:", len(searched))
    for start in range(0, len(todo), SAVE_EVERY):
        batch = todo[start:start + SAVE_EVERY]
        counts["planned"] += prepare_questions(namespace, [candidate["question"] for candidate in batch])
        for candidate in batch:
            searched[candidate["id"]] = cv02_job.ranked_ids(namespace, candidate["question"])
        reranker = namespace.get("reranker")
        if reranker is not None and hasattr(reranker, "scores"):
            reranker.scores.clear()  # Its cache holds every passage it read; a batch never needs another's pairs.
        write_json(pack / SEARCHED, searched)
        mirror()
        log("検索:", start + len(batch), "/", len(todo), "問 / %.0f s" % (clock() - started))
    return searched


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, fetch_bytes=cv01_job.fetch, awqa_reader=read_parquet, retriever: str = "ruri", reranker_factory=None, search_stub=None,
               mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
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

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物とデータを読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    items = prepared[0]
    generation = cvset.select_cv03_items(items)
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    cv_ids, cv_questions = {item["q_id"] for item in generation}, {cvset.normalize(item["question"]) for item in generation}
    counts: Counter = Counter()
    jem_rows = [row for split in ("train", "dev") for row in json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))]
    awqa_path = work / "awqa.parquet"
    awqa_path.write_bytes(fetch_bytes(AWQA_URL))
    records = awqa_reader(awqa_path)
    counts.update({"niilc:read": sum(item["tier"] == "niilc" for item in items), "jemhopqa:read": len(jem_rows), "awqa:read": len(records)})
    awqa = awqa_candidates(records, counts)
    candidates = [*niilc_candidates(items, cv_ids), *jem_candidates(jem_rows, cv_ids, counts), *awqa]
    candidates = without_cv_questions(candidates, cv_questions, counts)
    awqa_ids = [candidate["id"] for candidate in candidates if candidate["source"] == "awqa"][:AWQA_SEARCH]
    kept_awqa = set(awqa_ids)
    candidates = [candidate for candidate in candidates if candidate["source"] != "awqa" or candidate["id"] in kept_awqa]
    counts.update({f"{source}:searched": n for source, n in Counter(candidate["source"] for candidate in candidates).items()})
    del records, awqa
    log("候補:", dict(counts))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft01data", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "gb": round(cv01_job.folder_gb(local_data), 1)})
    mirror()

    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)

    STAGE["name"] = "答えの語の数え上げ"
    scan_started = time.time()
    df = cvset.scan_chunks(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), [candidate for candidate in candidates if candidate["source"] == "awqa"],
                           progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - scan_started)))["df"]
    too_common = {answer for answer, n in df.items() if n > cvset.MAX_ANSWER_DF}
    counts["awqa:answers_too_common"] = len(too_common)

    STAGE["name"] = "検索"
    # Every saved search is the same hop5 cell's, so all of them count; a run cut short leaves only part of one.
    saved: dict = {}
    for folder in (Path(pack_dest).parent / REUSE_SEARCH if pack_dest else None, pack_dest, pack):
        if folder and (folder / SEARCHED).exists():
            saved.update(json.loads((folder / SEARCHED).read_text(encoding="utf-8")))
    if any(candidate["id"] not in saved for candidate in candidates):
        for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
            run_cell(namespace, cells, name)
        if search_stub is not None:
            namespace["search_dense_index"] = search_stub
        else:
            namespace["search_dense_index"], _ = cached_search(namespace["search_dense_index"])
        namespace["reranker"] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
        run_cell(namespace, {PIPELINE_CELL: arm_cell("hop5")}, PIPELINE_CELL)
    else:
        log("すべての問題の検索が保存されている。検索のセルは動かさない")
    searched = search(namespace, candidates, saved, pack, mirror, clock, counts)
    # For answer_prompt only: RUN010's prompt is the official one, set by RUN002's generation cell.
    run_cell(namespace, {cv02_job.GENERATION_CELL: cv02_job.arm_cell("base")}, cv02_job.GENERATION_CELL)

    STAGE["name"] = "行を作る"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, shape = build_rows(candidates, searched, chunks, namespace["answer_prompt"], counts, too_common)
    counts.update({f"{source}:kept": n for source, n in Counter(row["source"] for row in rows).items()})
    check = data_check(candidates, rows, cv_ids, cv_questions)
    if check["cv_ids_in_rows"] or check["cv_questions_in_rows"]:
        raise RuntimeError(f"学習データに CV の問題が入っている: {check}")
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    by_split = Counter(f"{row['source']}:{row['split']}" for row in rows)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "by_split": dict(sorted(by_split.items())), **shape})
    write_json(out / "data_check.json", check)
    # Written last: its presence tells the training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "by_split": dict(sorted(by_split.items()))})
    summary = {"complete": True, "finished_before": False, "n_rows": len(rows), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", len(rows), "行", dict(by_split))
    return summary


def smoke(out: Path) -> None:
    """Dependencies and the row rules on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import pyarrow  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if cv02_job.gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が処理を止めてしまう")
    arm_cell("hop5")
    texts = {1: "記事甲\n別の語", 2: "記事乙\n答えの語がある"}
    if answer_chunk(["無い", "答えの語"], [1, 2], texts.get) != ("答えの語", 2):
        raise RuntimeError("合成データでの確認に失敗")
    row = {"id": "jem_x", "answers": ["値乙"], "derivations": [["甲", "関係", ["値甲"]], ["乙", "関係", ["値乙"]]]}
    placed, chunk_id = pseudo_contexts(row, [{"chunk_id": i, "title": "他", "text": "本文"} for i in range(10)])
    if len(placed) != 10 or next(c["title"] for c in placed if c["chunk_id"] == chunk_id) != "乙":
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft01data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, mirror_dest=destination, pack_dest=data / "sft01" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
