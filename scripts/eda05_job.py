#!/usr/bin/env python3
"""EDA05: how many of the final ten chunks did the second stage bring? No GPU, no model, no new retrieval.

Usage (from the generated notebook):
    python scripts/eda05_job.py --out {OUT}
    python scripts/eda05_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-05_EDA05.md. It compares the contexts CV06 saved for "base" and "hop5". {OUT} is mirrored to
Drive runs/<run_id>/ and holds only counts and means. The chunk ids, the questions and the bodies stay on Colab.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cvset  # noqa: E402
import eda02_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from eda01_job import CV02_COMMIT  # noqa: E402
from ops_mirror import mirror_tree  # noqa: E402

CV06_COMMIT = "18a524ab0bcb"
CV06_RUN = "cv06_20261105T042907Z"
FIRST, FINAL = "base", "hop5"
TOP_K = 10
EXPECTED_CHUNKS = 1_003_139
EXPECTED_QUESTIONS = 500
EXPECTED_MEASURABLE = 195
DOWNLOAD_PATTERNS = ["data/chunks/chunks-*.jsonl"]


def split_final(first: list, final: list) -> tuple[list, list]:
    """The final chunks already in the first-stage contexts, and the ones only the second stage found."""
    seen = set(first)
    return [chunk_id for chunk_id in final if chunk_id in seen], [chunk_id for chunk_id in final if chunk_id not in seen]


def groups_of(items: list) -> dict:
    multi = [item for item in items if item["tier"] == "multi"]
    return {"multi": multi, "comparison": [i for i in multi if i["type"] == "comparison"], "compositional": [i for i in multi if i["type"] == "compositional"],
            "niilc": [item for item in items if item["tier"] == "niilc"]}


def mix_table(items: list, first_of: dict, final_of: dict, title_of: dict) -> dict:
    n_final, n_new, new_at_rank, other_article = 0, [], [0] * TOP_K, 0
    for item in items:
        first, final = first_of[item["q_id"]], final_of[item["q_id"]]
        _, new = split_final(first, final)
        new_set, articles = set(new), {title_of.get(chunk_id) for chunk_id in first}
        n_final += len(final)
        n_new.append(len(new))
        other_article += sum(title_of.get(chunk_id) not in articles for chunk_id in new)
        for rank, chunk_id in enumerate(final[:TOP_K]):
            new_at_rank[rank] += chunk_id in new_set
    total_new = sum(n_new)
    return {"n": len(items), "mean_final": eda02_job.mean([len(final_of[i["q_id"]]) for i in items]), "mean_new": eda02_job.mean(n_new),
            "new_share_of_final": round(total_new / n_final, 4) if n_final else None,
            "share_with_new": eda02_job.mean([int(count > 0) for count in n_new]),
            "new_histogram": {str(count): n_new.count(count) for count in range(TOP_K + 1)},
            "new_at_rank": [round(count / len(items), 4) if items else None for count in new_at_rank],
            "new_from_other_article": round(other_article / total_new, 4) if total_new else None}


def fact_table(items: list, first_of: dict, final_of: dict, sets_of: dict) -> dict:
    measurable = [item for item in items if eda02_job.is_measurable(sets_of.get(item["q_id"], []))]
    counts = {"kept": 0, "kept_with_fact": 0, "new": 0, "new_with_fact": 0, "all_first": 0, "all_final": 0, "needs_new": 0}
    for item in measurable:
        sets = sets_of[item["q_id"]]
        first, final = first_of[item["q_id"]], final_of[item["q_id"]]
        kept, new = split_final(first, final)
        union = set().union(*sets)
        all_final = eda02_job.fact_scores(final, sets, (TOP_K,))[f"all_facts@{TOP_K}"]
        all_kept = eda02_job.fact_scores(kept, sets, (TOP_K,))[f"all_facts@{TOP_K}"]
        counts["kept"] += len(kept)
        counts["kept_with_fact"] += sum(chunk_id in union for chunk_id in kept)
        counts["new"] += len(new)
        counts["new_with_fact"] += sum(chunk_id in union for chunk_id in new)
        counts["all_first"] += eda02_job.fact_scores(first, sets, (TOP_K,))[f"all_facts@{TOP_K}"]
        counts["all_final"] += all_final
        counts["needs_new"] += int(all_final and not all_kept)
    return {"n_measurable": len(measurable), **counts,
            "kept_fact_share": round(counts["kept_with_fact"] / counts["kept"], 4) if counts["kept"] else None,
            "new_fact_share": round(counts["new_with_fact"] / counts["new"], 4) if counts["new"] else None}


def check_against_cv06(items: list, contexts: dict, sets_of: dict, records: dict) -> dict:
    """Both arms must give back the numbers CV06 recorded, or these are not the contexts it measured."""
    differing = {}
    for arm, ids_of in contexts.items():
        per_question, count = records[arm]["per_question"], 0
        for item in items:
            row, ids = per_question[item["q_id"]], ids_of[item["q_id"]]
            same = row["n_chunks"] == len(ids)
            sets = sets_of.get(item["q_id"], [])
            if row.get("measurable"):
                same = same and eda02_job.is_measurable(sets) and row[f"all_facts@{TOP_K}"] == eda02_job.fact_scores(ids, sets, (TOP_K,))[f"all_facts@{TOP_K}"]
                same = same and row["fact_best_rank"] == eda02_job.best_ranks(ids, sets)
            count += not same
        differing[arm] = count
    return differing


def read_results(mix: dict, facts: dict) -> dict:
    mean_new = mix["multi"]["mean_new"]
    band = None if mean_new is None else "under_1" if mean_new < 1 else "1_to_3" if mean_new < 3 else "3_or_more"
    kept, new = facts["multi"]["kept_fact_share"], facts["multi"]["new_fact_share"]
    return {"multi_new_band": band, "new_chunks_rarely_hold_facts": None if kept is None or new is None else new < kept / 2}


def engineering_failures(n_chunks: int, n_questions: int, facts: dict, differing: dict, expected_chunks: int, expected_questions: int, expected_measurable: int) -> list:
    failures = []
    if n_chunks != expected_chunks:
        failures.append(f"チャンクの数が {n_chunks} 件で、{expected_chunks} 件でない")
    if n_questions != expected_questions:
        failures.append(f"問題が {n_questions} 問で、{expected_questions} 問でない")
    if facts["multi"]["n_measurable"] != expected_measurable:
        failures.append(f"事実を測れる問題が {facts['multi']['n_measurable']} 問で、{expected_measurable} 問でない")
    failures += [f"{arm} の {count} 問が CV06 の記録と違う" for arm, count in differing.items() if count]
    return failures


def read_contexts(root: Path, q_ids: set) -> dict:
    contexts = {}
    for arm in (FIRST, FINAL):
        contexts[arm] = json.loads((root / f"{arm}.json").read_text(encoding="utf-8"))
        if set(contexts[arm]) != q_ids:
            raise RuntimeError(f"{arm} の資料の問題が CV の問題と合わない")
    return contexts


def load_generation(cv02_pack: Path) -> list:
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    return cvset.select_cv03_items(prepared[0])


def download(namespace: dict) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=namespace["HF_REPO"], repo_type="dataset", revision=namespace["HF_REVISION"], local_dir=namespace["LOCAL_DATA"],
                      allow_patterns=DOWNLOAD_PATTERNS, token=os.environ["HF_READ_TOKEN"])


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv06_pack: Path, cv06_arms: Path, load_items=load_generation, fetch=download, fetch_bytes=cv01_job.fetch,
               expected_chunks: int = EXPECTED_CHUNKS, expected_questions: int = EXPECTED_QUESTIONS, expected_measurable: int = EXPECTED_MEASURABLE, mirror_dest: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物と derivations を読む"
    generation = load_items(cv02_pack)
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    contexts = read_contexts(cv06_pack / "contexts", {item["q_id"] for item in generation})
    records = {arm: json.loads((cv06_arms / f"{arm}.json").read_text(encoding="utf-8")) for arm in contexts}
    groups = groups_of(generation)
    facts: dict = {}
    for split in ("train", "dev"):
        facts.update(eda02_job.parse_facts(json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))))
    missing = [item["q_id"] for item in groups["multi"] if item["q_id"] not in facts]
    if missing:
        raise RuntimeError(f"JEMHopQA と対応しない問題が {len(missing)} 問ある")
    log("保存物を読んだ:", len(generation), "問")

    cells, namespace = cv01_job.official_namespace("eda05", ["ruri"], work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    STAGE["name"] = "配布データの取得"
    fetch(namespace)

    STAGE["name"] = "全チャンクの走査"
    needed = {step["title"] for item in groups["multi"] for step in facts[item["q_id"]]}
    title_of, article_chunks, bodies = eda02_job.read_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), needed, progress=lambda count: log("走査中:", count, "チャンク"))
    sets_of = {item["q_id"]: eda02_job.fact_chunk_sets(facts[item["q_id"]], article_chunks, bodies) for item in groups["multi"]}

    STAGE["name"] = "集計"
    first_of, final_of = contexts[FIRST], contexts[FINAL]
    mix = {name: mix_table(items, first_of, final_of, title_of) for name, items in groups.items()}
    fact_rows = {name: fact_table(items, first_of, final_of, sets_of) for name, items in groups.items() if name != "niilc"}
    differing = check_against_cv06(generation, contexts, sets_of, records)
    result = {"first": FIRST, "final": FINAL, "mix": mix, "facts": fact_rows, "differing_from_cv06": differing, "readings": read_results(mix, fact_rows),
              "engineering_failures": engineering_failures(len(title_of), len(generation), fact_rows, differing, expected_chunks, expected_questions, expected_measurable)}
    write_json(out / "eda05.json", result)
    if mirror_dest:
        mirror_tree(out, mirror_dest, skip=("run.log",))
    log("読み方:", result["readings"])
    log("engineering 失敗:", result["engineering_failures"])
    return result


def smoke(out: Path) -> None:
    """Dependencies and the mechanical steps on made-up rows. No network, no real data."""
    from huggingface_hub import constants
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    items = [{"q_id": "cv_a", "tier": "multi", "type": "compositional"}]
    table = mix_table(items, {"cv_a": [1, 2]}, {"cv_a": [3, 1]}, {1: "甲", 2: "甲", 3: "乙"})
    if table["mean_new"] != 1 or table["new_at_rank"][0] != 1 or table["new_from_other_article"] != 1:
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"ok": True})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[eda05]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / CV02_COMMIT, cv06_pack=data / "cv06" / CV06_COMMIT, cv06_arms=destination.parent / CV06_RUN / "arms", mirror_dest=destination)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
