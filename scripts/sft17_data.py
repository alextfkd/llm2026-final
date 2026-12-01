#!/usr/bin/env python3
"""SFT17's training rows: JaQuAD's paragraphs as made-up tens (no search, no corpus). Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft17_data.py --out {OUT}           (the other articles' paragraphs by hashes; a CPU is enough)
    python scripts/sft17_data.py --near --out {OUT}    (revision 1: the target's nearest by the dense retriever's embedding; a T4)
    python scripts/sft17_data.py --near --all --out {OUT}   (revision 2: every paragraph that can be a target, not the first 4,000 rows)
    python scripts/sft17_data.py --dataset jsquad --near --rows 12000 --out {OUT}   (revision 3: JSQuAD's rows, made the same way)
    python scripts/sft17_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-27_SFT17.md and scripts/sft17_common.py holds its rules. Every rule is mechanical and nobody reads a row.
{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts. The rows go to Drive data/sft17/<commit>/, or with --near to
data/sft17near/<commit>/ (JaQuAD) or data/sft17jsquad/<commit>/ (JSQuAD) (rows.jsonl, manifest.json, done.json). A later run of the same
bundle finds them and does nothing.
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
import cv21_gen  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from cv25_job import CV24_COMMIT, N_ITEMS as CV24_ITEMS, load_items as cv24_items  # noqa: E402
from sft01_common import DATA_RULES, DONE, MAX_TOKENS, ROWS  # noqa: E402
from sft07_common import keys_of  # noqa: E402
from sft17_common import (DATASETS, EMBED, MANIFEST, MIN_ROWS, MIN_WITH_SEP, N_NEW, NEAR_SOURCE, SOURCE, build, data_check, fitting, neighbors_from, pool_of,  # noqa: E402
                          read_paragraphs, shape_of, without_seen)

PACKS = {False: ("sft17", SOURCE), True: ("sft17near", NEAR_SOURCE)}  # JaQuAD: where the rows go on Drive (data/<name>/<commit>/) and their source name.
ALL_ROWS = 10 ** 9  # Revision 2 (--all): rule 8 without its limit.


def official_prompt():
    """The official answer_prompt (RUN002's generation cell), as SFT01's and SFT04's rows were written with."""
    scope = {"__name__": "sft17_prompt", "print": lambda *args, **kwargs: None}
    exec(compile(cv02_job.arm_cell("base"), cv02_job.GENERATION_CELL, "exec"), scope)
    return scope["answer_prompt"]


def token_lengths(rows: list, tokenizer) -> dict:
    """Each row's length as SFT01's training counts it (chat template, target and end). Only lengths leave this function."""
    from sft01_train import encode_row
    return {row["id"]: len(encode_row(tokenizer, row)["ids"]) for row in rows}


def cv_questions(cv02_pack: Path, cv21_pack: Path, cv24_pack: Path) -> set:
    """Rule 2's questions: the current CV's 500, CV21's and CV24's, normalized."""
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    generation = cvset.select_cv03_items(prepared[0])
    cv21_items, _ = cv21_gen.load_pack(Path(cv21_pack))
    cv24 = cv24_items(Path(cv24_pack), CV24_ITEMS)
    return {cvset.normalize(item["question"]) for item in (*generation, *cv21_items, *cv24)}


def embed_texts(texts: list, spec: dict = EMBED):
    """Unit vectors of the texts by the submission's dense retriever (mean pooling, as its index was made), on a GPU when there is one."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    STAGE["name"] = "段落を埋め込む"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Loaded as the official [step3.2 embedding] loads it (dtype, attention, padding side).
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], trust_remote_code=False)
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(spec["model"], revision=spec["revision"], trust_remote_code=False, dtype=torch.float16 if device == "cuda" else torch.float32,
                                      attn_implementation="sdpa").to(device).eval()
    found = None
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # Batches of like lengths.
    with torch.inference_mode():
        for start in range(0, len(order), spec["batch_size"]):
            batch = order[start:start + spec["batch_size"]]
            encoded = tokenizer([spec["doc_prefix"] + texts[i] for i in batch], padding=True, truncation=True, max_length=spec["max_length"], return_tensors="pt").to(device)
            hidden = model(**encoded).last_hidden_state.float()
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0), dim=-1).cpu().numpy().astype(np.float32)
            if found is None:
                found = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
            found[batch] = vectors
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return found


def source_of(dataset: str, near: bool) -> str:
    """The rows' source name. JSQuAD's rows are only made as near rows (revision 3)."""
    if dataset not in DATASETS or (dataset != "jaquad" and not near):
        raise RuntimeError(f"知らないデータセットか、--near のない JSQuAD: {dataset}")
    return DATASETS[dataset]["near_source"] if near else SOURCE


def make(payloads: list, taboo: set, answer_prompt, lengths_of, counts: Counter, n_new: int = N_NEW, max_tokens: int = MAX_TOKENS, min_rows: int = MIN_ROWS, embedder=None,
         dataset: str = "jaquad") -> tuple:
    """Rules 1 to 10 on the files' contents: the rows, the tens, the shape and the check. lengths_of gives each row's token length. With an
    embedder (revision 1), the other articles' paragraphs are the target's nearest by its vectors and the rows carry the near source's name.
    dataset (revision 3): whose files these are; JSQuAD's paragraphs lose their "title [SEP]" and its questions must have a question's form."""
    source, spec = source_of(dataset, embedder is not None), DATASETS[dataset]
    paragraphs = without_seen(read_paragraphs(payloads, counts, source, spec["sep"], spec["asking_only"]), taboo, counts)
    if not paragraphs or not counts["questions_kept"]:
        raise RuntimeError(f"engineering 失敗: {dataset} から段落か問いが読めない（ファイルの形が見込みと違う）: {dict(sorted(counts.items()))}")
    if spec["sep"] and counts["paragraphs_with_sep"] < MIN_WITH_SEP * (counts["paragraphs_with_sep"] + counts["paragraphs_without_sep"]):
        raise RuntimeError(f"engineering 失敗: {dataset} の段落に区切り {spec['sep']} がない（{counts['paragraphs_with_sep']} / {counts['paragraphs_without_sep']}）")
    neighbors = None
    if embedder is not None:
        pool = pool_of(paragraphs)
        vectors = embedder([f"{paragraph['title']}\n{paragraph['context']}" for paragraph in pool])
        if getattr(vectors, "shape", (0,))[0] != len(pool):
            raise RuntimeError("engineering 失敗: 埋め込みの数が段落の数と合わない")
        counts["paragraphs_embedded"] = len(pool)
        neighbors = neighbors_from(vectors, pool)
    rows, tens = build(paragraphs, answer_prompt, counts, n_new, neighbors, source)
    length_of = lengths_of(rows)
    rows, tens = fitting(rows, tens, length_of, max_tokens, counts)
    return rows, tens, shape_of(rows, tens, length_of), data_check(rows, tens, taboo, min_rows)


def run_stages(out: Path, work: Path, cv02_pack: Path, cv21_pack: Path, cv24_pack: Path, fetch_bytes=cv01_job.fetch, tokenizer=None, mirror_dest: Path | None = None,
               pack_dest: Path | None = None, clock=time.time, embedder=None, dataset: str = "jaquad", **limits) -> dict:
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

    STAGE["name"] = "保存物を読む"  # Everything that can fail in seconds comes before the downloads.
    taboo = cv_questions(cv02_pack, cv21_pack, cv24_pack)
    answer_prompt = official_prompt()
    log("CV の問題文:", len(taboo))

    STAGE["name"] = "JaQuAD を読む"
    source = source_of(dataset, embedder is not None)
    payloads = [json.loads(fetch_bytes(url)) for url in DATASETS[dataset]["urls"]]
    mirror()

    STAGE["name"] = "10 件と行を作る"
    counts: Counter = Counter()
    if tokenizer is None:
        from sft07_data import load_tokenizer
        tokenizer = load_tokenizer()
    rows, tens, shape, check = make(payloads, taboo, answer_prompt, lambda found: token_lengths(found, tokenizer), counts, embedder=embedder, dataset=dataset, **limits)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), **shape})
    write_json(out / "data_check.json", check)
    log("行:", shape["n_rows"], "/ 10 件:", shape["n_tens"], "/ 分け方:", shape["by_split"], "/ 正解の位置の割合:", check["rank_share"], "/ 確かめ:", "OK" if check["passes"] else check["failures"])
    if not check["passes"]:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: {check}")
    (pack / ROWS).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(pack / MANIFEST, {"keys": {source: keys_of(rows)}, "n_rows": shape["n_rows"], "n_tens": shape["n_tens"], "by_split": shape["by_split"], "near": embedder is not None,
                                 "all": limits.get("n_new", N_NEW) >= ALL_ROWS, "dataset": dataset})
    # Written last: its presence tells a training job, and a later run of this one, that the rows are complete.
    write_json(pack / DONE, {"rules": DATA_RULES, "n_rows": shape["n_rows"], "by_split": shape["by_split"]})
    summary = {"complete": True, "finished_before": False, "n_rows": shape["n_rows"], "n_tens": shape["n_tens"], "source": source, "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    return summary


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, **kwargs)
    finally:
        stop.set()


def made_up_jsquad(n_articles: int = 12, n_paragraphs: int = 6) -> list:
    """made_up() in JSQuAD's layout: every paragraph is "title [SEP] text", and the third question of each is a noun phrase, not a question."""
    found = made_up(n_articles, n_paragraphs)
    for payload in found:
        for article in payload["data"]:
            for paragraph in article["paragraphs"]:
                paragraph["context"] = f"{article['title']} [SEP] {paragraph['context']}"
                paragraph["qas"][2]["question"] = paragraph["qas"][2]["question"].replace("は何と呼ばれるか", "の呼び名")
    return found


def made_up(n_articles: int = 12, n_paragraphs: int = 6) -> list:
    """JaQuAD's layout with made-up text: articles of several paragraphs, each with three questions whose answers appear nowhere else."""
    data = []
    for a in range(n_articles):
        paragraphs = []
        for p in range(n_paragraphs):
            names = [f"作り物{a:02d}{p}{q}号" for q in range(3)]
            context = f"記事{a:02d}の段落{p}である。" + "".join(f"項目{q}は{name}と呼ばれる。" for q, name in enumerate(names))
            qas = [{"id": f"q{a:02d}{p}{q}", "question": f"記事{a:02d}の段落{p}の項目{q}は何と呼ばれるか", "answers": [{"text": f" {name} ", "answer_start": 0}]} for q, name in enumerate(names)]
            paragraphs.append({"context": context, "qas": qas})
        data.append({"title": f"作り物の記事{a:02d}", "paragraphs": paragraphs})
    return [{"data": data[:n_articles // 2]}, {"data": data[n_articles // 2:]}]


def check_rules() -> None:
    """The rules end to end on made-up paragraphs: the rows pass the check, a ten is shared by its questions, and nothing of a CV question stays."""
    answer_prompt = official_prompt()
    payloads = made_up()
    taboo = {cvset.normalize("記事00の段落0の項目0は何と呼ばれるか")}
    counts: Counter = Counter()
    rows, tens, shape, check = make(payloads, taboo, answer_prompt, lambda found: {row["id"]: len(row["prompt"]) for row in found}, counts, n_new=60, max_tokens=10 ** 6, min_rows=40)
    if check["failures"] or not check["passes_min_rows"] or shape["n_rows"] < 60 or shape["n_rows"] > 62 or counts["questions_dropped_cv"] != 1:
        raise RuntimeError(f"合成データでの確認に失敗: 行の数か、CV の問題文 {check} {dict(counts)}")
    if set(shape["questions_per_ten"]) - {"2", "3"} or set(shape["same_article_mixed"]) != {"4"} or any("記事00の段落0の項目0は" in row["prompt"].rsplit("\n\n質問: ", 1)[1] for row in rows):
        raise RuntimeError(f"合成データでの確認に失敗: 10 件の形 {shape}")
    again = make(payloads, taboo, answer_prompt, lambda found: {row["id"]: len(row["prompt"]) for row in found}, Counter(), n_new=60, max_tokens=10 ** 6, min_rows=40)[0]
    if again != rows or keys_of(again) != keys_of(rows):
        raise RuntimeError("合成データでの確認に失敗: 同じ入力から同じ行にならない")
    # A ten whose row is too long goes whole; an answer shown by another material, or a CV question, fails the check.
    long_id = tens[0]["ids"][0]
    kept = make(payloads, taboo, answer_prompt, lambda found: {row["id"]: 10 ** 7 if row["id"] == long_id else 1 for row in found}, Counter(), n_new=60, max_tokens=10 ** 6, min_rows=1)[0]
    if {row["id"] for row in kept} & set(tens[0]["ids"]) or len(kept) != len(rows) - len(tens[0]["ids"]):
        raise RuntimeError("合成データでの確認に失敗: 長すぎる行の 10 件")
    target = json.loads(rows[0]["target"])
    spoiled = [{**rows[0], "prompt": rows[0]["prompt"].replace("である。", "である。" + target["answer"] + "。")}, *rows[1:]]
    asked = rows[0]["prompt"].rsplit("\n\n質問: ", 1)[1]
    for bad, name in ((data_check(spoiled, tens, taboo, 1), "rows_answer_in_another_material"), (data_check(rows, tens, {cvset.normalize(asked)}, 1), "rows_cv_question"),
                      (data_check(rows[1:], tens, taboo, 1), "tens_not_one_ten")):
        if bad["passes"] or name not in bad["failures"]:
            raise RuntimeError(f"合成データでの確認に失敗: 確かめが {name} を見つけない")
    if data_check(rows, tens, taboo, len(rows) + 1)["passes"]:
        raise RuntimeError("合成データでの確認に失敗: 行の数の下限")
    # Revision 1: with vectors, the other articles' paragraphs are the nearest ones, the ten is ordered by nearness, and the questions stay the same.
    near, near_tens, near_shape, near_check = make(payloads, taboo, answer_prompt, lambda found: {row["id"]: len(row["prompt"]) for row in found}, Counter(), n_new=60, max_tokens=10 ** 6, min_rows=40,
                                                   embedder=made_up_vectors)
    asked = lambda found: sorted(row["prompt"].rsplit("\n\n質問: ", 1)[1] for row in found)  # noqa: E731
    if near_check["failures"] or {row["source"] for row in near} != {NEAR_SOURCE} or asked(near) != asked(rows) or [row["prompt"] for row in near] == [row["prompt"] for row in rows]:
        raise RuntimeError(f"合成データでの確認に失敗: 近い段落の行 {near_check}")
    found = near_shape.get("nearness_other_articles") or {}
    # Paragraphs drawn by hashes would be about 0.16 near on average here; the nearest ones are the articles next to the target's (0.55 and 0.25).
    if not found or found["mean"] < 0.4 or any(ten["nearness"] != sorted(ten["nearness"], reverse=True) for ten in near_tens) or set(near_shape["same_article_mixed"]) != {"4"}:
        raise RuntimeError(f"合成データでの確認に失敗: 近さの順 {found}")


def check_jsquad() -> None:
    """Revision 3: JSQuAD's layout gives rows of the same form, without the separator and without the questions that do not ask."""
    counts: Counter = Counter()
    rows, tens, shape, check = make(made_up_jsquad(), set(), official_prompt(), lambda found: {row["id"]: len(row["prompt"]) for row in found}, counts, n_new=60, max_tokens=10 ** 6, min_rows=40,
                                    embedder=made_up_vectors, dataset="jsquad")
    if check["failures"] or {row["source"] for row in rows} != {"jsquad17_near"} or any("[SEP]" in row["prompt"] or row["prompt"].endswith("の呼び名") for row in rows):
        raise RuntimeError(f"合成データでの確認に失敗: JSQuAD の行 {check}")
    if (counts["questions_dropped_not_asking"], counts["paragraphs_with_sep"], counts["paragraphs_without_sep"], set(shape["questions_per_ten"])) != (72, 72, 0, {"2"}):
        raise RuntimeError(f"合成データでの確認に失敗: JSQuAD の数 {dict(counts)} {shape}")
    for bad_payloads, kwargs in ((made_up(), {"embedder": made_up_vectors, "dataset": "jsquad"}), (made_up_jsquad(), {"dataset": "jsquad"})):
        try:
            make(bad_payloads, set(), official_prompt(), lambda found: {row["id"]: len(row["prompt"]) for row in found}, Counter(), n_new=60, max_tokens=10 ** 6, min_rows=40, **kwargs)
        except RuntimeError:
            continue
        raise RuntimeError("合成データでの確認に失敗: 区切りのない JSQuAD か、--near のない JSQuAD を止めない")


def made_up_vectors(texts: list):
    """Unit vectors for made_up()'s paragraphs: an article is nearest to itself, then to the articles next to it. No model."""
    import numpy as np
    found = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        article = int(text[6:8])  # "作り物の記事NN\n…"
        for step, weight in ((0, 1.0), (1, 0.6), (2, 0.3), (3, 0.1)):
            found[i, (article + step) % 64] += weight
        found[i, 32 + i % 32] += 0.02
    return found / np.linalg.norm(found, axis=1, keepdims=True)


def smoke(out: Path) -> None:
    """Dependencies and the rules on made-up paragraphs. No network, no real data, no GPU."""
    import transformers  # noqa: F401  The tokenizer the real run counts lengths with.
    check_rules()
    check_jsquad()
    write_json(out / "smoke_ok.json", {"transformers": transformers.__version__})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--near", action="store_true")
    parser.add_argument("--all", action="store_true", help="revision 2: no limit on the rows (rule 8); every paragraph with two questions or more is a target")
    parser.add_argument("--rows", type=int, help="revision 3: rule 8's limit, when it is not the card's 4,000")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="jaquad", help="revision 3: whose training files to read")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = "[sft17data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit), cv24_pack=data / "cv24" / CV24_COMMIT,
        mirror_dest=destination, pack_dest=data / (DATASETS[args.dataset]["pack"] if args.near else PACKS[False][0]) / commit, embedder=embed_texts if args.near else None,
        dataset=args.dataset, **({"n_new": ALL_ROWS} if args.all else {"n_new": args.rows} if args.rows else {}))
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
