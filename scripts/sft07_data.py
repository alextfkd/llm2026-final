#!/usr/bin/env python3
"""SFT07's new rows: auto-wiki-qa questions SFT05 searched, as the official prompt and with RUN031's evidence line. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft07_data.py --out {OUT}
    python scripts/sft07_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-14_SFT07.md. The questions, rules and saved searches are SFT05's (Drive data/sft05/e73faafbdec9/): no new search.
Rows are chosen in an order of their own and split by a key of their own. The evidence sentence is the submission's [step5.1] evidence_sentence
on the top three of the ten, scored by the question with the distributed reranker; the evidence line is the [step7.1] hint cell's. {OUT} is
mirrored to Drive runs/<run_id>/ and holds only counts; the rows stay in Drive data/sft07/<commit>/, which the agent never reads.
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
import cv43_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv15_job import CV12_COMMIT  # noqa: E402
from cv21_data import sft_questions_in  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from cv31_job import start_namespace  # noqa: E402
from sft01_common import DATA_RULES, DONE, MAX_TOKENS, ROWS, data_folder, target_of  # noqa: E402
from sft04_data import CONTEXTS, choose, saved_searches, titles_of, without_banned, without_seen  # noqa: E402
from sft05_data import PACKS, SEARCH_PER_SOURCE, read_pack  # noqa: E402
from sft07_common import (ARMS, HINT_SOURCE, MANIFEST, MIN_NEW_ROWS, MIN_WITH_SENTENCE, N_PER_SOURCE, PLAIN_SOURCE, SELECT_SALT, SFT05_COMMIT, SFT_JEM,  # noqa: E402
                          SOURCES, keyed, keys_of, split_of)

HINT_CELL = ROOT / "src" / "cells" / "step7_1_prompt_hop_hint.py"
MAX_MISSING_SEARCH = 0.01  # Same rules on the same packs: SFT05 searched every candidate; a few gone is noise, more is a broken pack.


def prompt_namespace() -> dict:
    """The [step7.1] hint cell's answer_prompt, its name hint off: the official prompt, and with READ_EVIDENCE RUN031's."""
    namespace: dict = {}
    exec(HINT_CELL.read_text(encoding="utf-8").split("\nprint(")[0], namespace)
    namespace["HOP_HINT"] = "none"
    return namespace


def prompts_of(prompt: dict, question: str, contexts: list, sentence: str | None) -> tuple:
    prompt.update(READ_EVIDENCE=False, EVIDENCE={})
    plain = prompt["answer_prompt"](question, contexts)
    prompt.update(READ_EVIDENCE=True, EVIDENCE={question: sentence} if sentence else {})
    return plain, prompt["answer_prompt"](question, contexts)


def selected(kept: dict, n: int = N_PER_SOURCE) -> list:
    """Each source's first n in the order of SELECT_SALT."""
    return [row for source in SOURCES for row in sorted(kept[source], key=lambda row: keyed(SELECT_SALT, row["id"]))[:n]]


def build_rows(chosen: list, searched: dict, chunks, pieces: dict, prompt: dict, counts: Counter) -> tuple:
    """Both rows of each chosen question, and what is known of its sentence (kept on the VM, for the counts)."""
    rows, info = [], {}
    for candidate in chosen:
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in searched[candidate["id"]]]
        sentence = pieces["evidence_sentence"](candidate["question"], contexts)
        plain, hint = prompts_of(prompt, candidate["question"], contexts, sentence)
        target, split = target_of(candidate["answer"], candidate["gold"]), split_of(candidate["id"])
        rows.append({"id": candidate["id"], "source": PLAIN_SOURCE, "origin": candidate["source"], "split": split, "prompt": plain, "target": target})
        rows.append({"id": candidate["id"], "source": HINT_SOURCE, "origin": candidate["source"], "split": split, "prompt": hint, "target": target})
        info[candidate["id"]] = {"with_sentence": bool(sentence), "sentence_holds_answer": bool(sentence) and cvset.normalize(candidate["answer"]) in cvset.normalize(sentence),
                                 "sentence_in_gold_chunk": bool(sentence) and sentence in chunks(candidate["gold"])["text"]}
        counts[f"gold_rank:{searched[candidate['id']].index(candidate['gold']) + 1}"] += 1
    return rows, info


def load_tokenizer():
    """The very folder SFT01's training loads its tokenizer from: the same files at the pinned revision (the chat template included)."""
    from sft01_train import download_base
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(download_base())


def fitting(rows: list, tokenizer, counts: Counter, max_tokens: int | None = None) -> list:
    """Revision 1: lengths as SFT01's training counts them (chat template, target and end). A new question stays only when both of
    its rows fit, and an SFT01 row only when it fits, so the training drops nothing and the two arms keep the same ids."""
    from sft01_train import encode_row
    limit = MAX_TOKENS if max_tokens is None else max_tokens
    length = {(row["id"], row["source"]): len(encode_row(tokenizer, row)["ids"]) for row in rows}
    new = {row["id"] for row in rows if row["source"] in (PLAIN_SOURCE, HINT_SOURCE)}
    over = {q for q in new if any(length.get((q, source), 0) > limit for source in (PLAIN_SOURCE, HINT_SOURCE))}
    counts["new_dropped_long"] = len(over)
    counts["new_dropped_long_hint_only"] = sum(length[(q, PLAIN_SOURCE)] <= limit < length[(q, HINT_SOURCE)] for q in over)
    kept = []
    for row in rows:
        if row["source"] in (PLAIN_SOURCE, HINT_SOURCE):
            if row["id"] not in over:
                kept.append(row)
        elif length[(row["id"], row["source"])] > limit:
            counts["common_dropped_long"] += 1
        else:
            kept.append(row)
    return kept


def data_check(rows: list, counts: Counter, info: dict | None = None) -> dict:
    """Counted again on the rows written, apart from the filters that should have made the bad counts zero."""
    info = info or {}
    plain = {row["id"]: row for row in rows if row["source"] == PLAIN_SOURCE}
    hint = {row["id"]: row for row in rows if row["source"] == HINT_SOURCE}
    line = "\n\n手がかり: 次の文に答えが書かれているかもしれません。"
    pairs_same = sum(plain[q]["target"] == hint[q]["target"] and plain[q]["split"] == hint[q]["split"] and (hint[q]["prompt"] == plain[q]["prompt"] or
                                                                                                           hint[q]["prompt"].split(line)[0] == plain[q]["prompt"].rsplit("\n\n質問: ", 1)[0])
                     for q in plain if q in hint)
    n = len(plain)
    found = {"n_new": n, "by_origin": dict(sorted(Counter(row["origin"] for row in plain.values()).items())), "by_split": dict(sorted(Counter(row["split"] for row in plain.values()).items())),
            "pairs": len(set(plain) & set(hint)), "pairs_same_but_the_line": pairs_same, **{key: sum(info.get(q, {}).get(key, False) for q in plain) for key in ("with_sentence", "sentence_holds_answer", "sentence_in_gold_chunk")},
            "n_common": sum(row["source"] in SFT_JEM for row in rows), "new_dropped_long": counts["new_dropped_long"], "new_dropped_long_hint_only": counts["new_dropped_long_hint_only"],
            "common_dropped_long": counts["common_dropped_long"], "min_new_rows": MIN_NEW_ROWS, "passes_min_rows": n >= MIN_NEW_ROWS}
    found["share_with_sentence"] = round(found["with_sentence"] / n, 4) if n else None
    found["passes_with_sentence"] = bool(n) and found["with_sentence"] / n >= MIN_WITH_SENTENCE
    keys = {arm: keys_of([row for row in rows if row["source"] in set(sources)]) for arm, sources in ARMS.items()}
    found["keys"] = keys
    found["arms_share_rows"] = len({(found_keys["rows"], found_keys["order"]) for found_keys in keys.values()}) == 1
    return found


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv12_pack: Path, cv21_pack: Path, cv24_pack: Path, sft01_rows: Path, packs: dict, sft05_pack: Path,
               retriever: str = "ruri", reranker_factory=None, tokenizer_factory=load_tokenizer, expected_cv24: int = CV24_ITEMS, mirror_dest: Path | None = None,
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
    STAGE["name"] = "保存物を読む"  # SFT05's rules, step by step.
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
    counts: Counter = Counter()
    by_source = {source: read_pack(Path(folder), source, expected, counts) for source, (folder, expected) in packs.items()}
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for rows in by_source.values() for row in rows})
    del sft_prompts
    by_source = {source: without_seen(rows, taboo, counts) for source, rows in by_source.items()}
    searched = saved_searches([Path(sft05_pack)])
    if not searched:
        fail("SFT05 の保存した検索がない")
    log("読んだ行:", {source: len(rows) for source, rows in by_source.items()}, "/ SFT05 の保存した検索:", len(searched))

    _, namespace = start_namespace("sft07data", work / "cells", local_data, retriever, generation)

    STAGE["name"] = "記事で捨てる"
    gold_ids = {chunk_id for rows in by_source.values() for row in rows for chunk_id in row["gold_answer"]}
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), banned_ids | gold_ids)
    banned = {title_of[chunk_id] for chunk_id in banned_ids if chunk_id in title_of}
    candidates = [row for rows in by_source.values() for row in without_banned(rows, title_of, banned, counts)[:SEARCH_PER_SOURCE]]
    missing = [row for row in candidates if row["id"] not in searched]
    counts["missing_search"] = len(missing)
    if len(missing) > MAX_MISSING_SEARCH * max(1, len(candidates)):
        fail(f"SFT05 の保存した検索にない問題が {len(missing)} / {len(candidates)}")

    STAGE["name"] = "行を選ぶ"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    kept: dict = {source: [] for source in SOURCES}
    for candidate in candidates:
        if candidate["id"] in searched:
            found = choose(candidate, searched[candidate["id"]], lambda chunk_id: chunks(chunk_id)["text"], counts)
            if found:
                kept[candidate["source"]].append(found)
    counts.update({f"{source}:kept": len(rows) for source, rows in kept.items()})
    chosen = selected(kept)

    STAGE["name"] = "根拠の文と行"
    reranker = (reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"])
    new_rows, info = build_rows(chosen, searched, chunks, cv43_job.evidence_namespace(reranker), prompt_namespace(), counts)
    common = [row for row in map(json.loads, (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines()) if row["source"] in SFT_JEM]

    STAGE["name"] = "長さで捨てる"
    rows = fitting(common + new_rows, tokenizer, counts)
    check = data_check(rows, counts, info)
    check["cv_questions_in_rows"] = sum(cvset.normalize(row["question"]) in taboo for row in chosen)
    check["banned_articles_in_rows"] = sum(title_of.get(row["gold"]) in banned for row in chosen)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items()))})
    write_json(out / "data_check.json", check)
    if (check["cv_questions_in_rows"] or check["banned_articles_in_rows"] or not check["passes_min_rows"] or not check["passes_with_sentence"]
            or check["pairs_same_but_the_line"] != check["n_new"] or not check["arms_share_rows"]):
        fail(str({key: value for key, value in check.items() if key != "keys"}))
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(pack / MANIFEST, {"keys": check["keys"], "n_new": check["n_new"], "n_common": check["n_common"]})
    # Written last: its presence tells the training jobs, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": len(rows), "n_new": check["n_new"]})
    summary = {"complete": True, "finished_before": False, "n_new": check["n_new"], "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", check["n_new"], "問（2 つの形）/ 根拠の文が選べた", check["with_sentence"])
    return summary


def check_rules() -> None:
    """The order, the split and the prompts on made-up rows."""
    rows = [{"id": f"awqa_{i}", "source": source} for i in range(400) for source in SOURCES]
    kept = {source: [row for row in rows if row["source"] == source] for source in SOURCES}
    chosen = selected(kept, 100)
    if len(chosen) != 200 or sum(split_of(row["id"]) == "dev" for row in chosen) > 30:
        raise RuntimeError("合成データでの確認に失敗: 選ぶ順か検証の分け方")
    prompt = prompt_namespace()
    contexts = [{"chunk_id": 1, "title": "甲", "text": "甲は1900年に乙で生まれた。"}]
    plain, hint = prompts_of(prompt, "甲の生地は", contexts, "甲は1900年に乙で生まれた。")
    if "手がかり" in plain or hint.replace("\n\n手がかり: 次の文に答えが書かれているかもしれません。「甲は1900年に乙で生まれた。」", "") != plain:
        raise RuntimeError("合成データでの確認に失敗: 手がかりの行")
    if prompts_of(prompt, "甲の生地は", contexts, None) != (plain, plain):
        raise RuntimeError("合成データでの確認に失敗: 文がないときの行")

    class Characters:
        """One token per character: lengths the rule can be checked with."""
        def apply_chat_template(self, messages, **_):
            return list(range(len(messages[0]["content"])))

        def __call__(self, text, **_):
            return {"input_ids": list(range(len(text)))}

    rows = [{"id": "a", "source": PLAIN_SOURCE, "split": "train", "prompt": "短い", "target": "x"}, {"id": "a", "source": HINT_SOURCE, "split": "train", "prompt": "とても長い手がかりつき", "target": "x"},
            {"id": "b", "source": PLAIN_SOURCE, "split": "train", "prompt": "短い", "target": "x"}, {"id": "b", "source": HINT_SOURCE, "split": "train", "prompt": "短い手がかり", "target": "x"},
            {"id": "c", "source": "niilc", "split": "train", "prompt": "とても長い共通の行です", "target": "x"}]
    counts: Counter = Counter()
    kept = fitting(rows, Characters(), counts, max_tokens=len("短い手がかり") + len("x<|im_end|>"))
    if sorted((row["id"], row["source"]) for row in kept) != sorted([("b", PLAIN_SOURCE), ("b", HINT_SOURCE)]) or (counts["new_dropped_long"], counts["new_dropped_long_hint_only"], counts["common_dropped_long"]) != (1, 1, 1):
        raise RuntimeError("合成データでの確認に失敗: 長さで捨てるのは問題ごと")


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
    cv01_job.LOG_PREFIX["text"] = "[sft07data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv12_pack=data / "cv12" / CV12_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit),
        cv24_pack=data / "cv24" / CV24_COMMIT, sft01_rows=data_folder(data / "sft01", commit), packs={source: (data / name / pin, expected) for source, (name, pin, expected) in PACKS.items()},
        sft05_pack=data / "sft05" / SFT05_COMMIT, mirror_dest=destination, pack_dest=data / "sft07" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The reranker must not hold the exit or the log pipe.
