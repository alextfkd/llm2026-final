#!/usr/bin/env python3
"""CV29: two one-step questions joined into one two-step question, by rule. No LLM, no search. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv29_job.py --out {OUT}
    python scripts/cv29_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-09_CV29.md. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts.
The questions and the 30 for the owner to read stay in Drive data/cv29/<commit>/review.json and items.json; the agent never reads them.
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
import cv21_data  # noqa: E402
import cv21_gen  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import sha  # noqa: E402
from cv23_job import BIRTH_DATE, nfkc  # noqa: E402
from sft01_common import AWQA_URL, ROWS, data_folder  # noqa: E402
from sft01_data import niilc_candidates  # noqa: E402

N_SHARDS = 4
AWQA_ROWS = 2_377_503  # The dataset list's count.
MAX_ROW_GAP = 0.01
ASK_END = re.compile(r"^(?P<stem>.+?)は(?P<ask>誰|だれ|何|なに|どこ|どなた)(?:です|でしょう|でした|だった)?か?[?。]?$")
PERSON_ASK = {"誰", "だれ", "どなた"}
# CV30: the owner's three points as rules.
MANY_WORDS = re.compile(r"の一人|のひとり|の一つ|のひとつ|の一部|のうち|など|代表的|主な|いずれか|ある人|ある場所")
QUALIFIER = re.compile(r"[0-9]{3,4}年|第[0-9]+|[0-9]+代目|初代")
CONDITION_WINDOW = 40
EXPECTED_USABLE = 141  # CV29's run: the same rules must give the same questions.
MAX_STEM, MAX_TAIL, MAX_LEAD, MAX_ANSWER = 80, 80, 40, 30
PER_BRIDGE = 5
MAX_GOLD = 3
SNIPPET = 60
USABLE_LINE = 500  # The card's line.
ITEM_CAP = 20_000
N_REVIEW = 30
SAMPLE_MOD = 100  # About 1% of the passages are compared with the corpus.
PROBE = 30
PACK_ITEMS, PACK_REVIEW, DONE = "items.json", "review.json", "done.json"
PACK_ITEMS_STRICT, PACK_REVIEW_STRICT = "items_strict.json", "review_strict.json"


def read_awqa(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["passage_id", "query", "answer", "title", "text"]).to_pylist()


def first_parts(question: str, answer: str, titles: dict, counts: Counter, title: str | None = None) -> dict | None:
    """A question that asks who, what or where, whose answer is the name of an article. Where the source names the article it came from, the phrase must name it too."""
    match = ASK_END.match(nfkc(question).strip())
    if match is None:
        counts["first:not_who_what_where"] += 1
        return None
    bridge = cvset.normalize(answer)
    if bridge not in titles:
        counts["first:answer_not_a_title"] += 1
        return None
    stem = match["stem"].strip()
    if len(stem) > MAX_STEM or bridge in cvset.normalize(stem):
        counts["first:bad_stem"] += 1
        return None
    article_a = None
    if title is not None:
        article_a = cvset.normalize(title)
        if article_a not in titles or article_a == bridge or article_a not in cvset.normalize(stem):
            counts["first:title_not_in_stem"] += 1
            return None
    counts["first:passed"] += 1
    return {"question": question, "answer": answer, "stem": stem, "bridge": bridge, "article_a": article_a, "ask": match["ask"]}


def second_parts(question: str, answer: str, bridges: set, counts: Counter, title: str | None = None) -> dict | None:
    """A question that opens with one of the bridge words and の: the longest such opening. Where the source names the article it came from, that must be the bridge word's."""
    wanted = cvset.normalize(answer)
    if not 1 <= len(wanted) <= MAX_ANSWER or wanted in cvset.YES_NO or wanted in cvset.normalize(question):
        counts["second:bad_answer"] += 1
        return None
    opened = nfkc(question).strip().lstrip("『「")
    best = None
    for found in re.finditer("の", opened[:MAX_LEAD + 1]):
        head = cvset.normalize(opened[:found.start()].rstrip("』」"))
        if head in bridges:
            best = (head, opened[found.end():].strip())
    if best is None or not best[1] or len(best[1]) > MAX_TAIL:
        counts["second:no_bridge_opening"] += 1
        return None
    if title is not None and cvset.normalize(title) != best[0]:
        counts["second:title_is_not_the_bridge"] += 1
        return None
    counts["second:passed"] += 1
    return {"question": question, "answer": answer, "bridge": best[0], "tail": best[1]}


def join(firsts: list, seconds: list, counts: Counter) -> list:
    """Up to PER_BRIDGE pairs for each bridge word, in hash order. A question joined twice over counts once."""
    by_bridge: dict = {}
    for row in firsts:
        by_bridge.setdefault(row["bridge"], ([], []))[0].append(row)
    for row in seconds:
        by_bridge.setdefault(row["bridge"], ([], []))[1].append(row)
    chains, seen = [], set()
    for bridge, (ones, twos) in sorted(by_bridge.items()):
        if not ones or not twos:
            continue
        counts["join:bridges"] += 1
        counts["join:pairs_possible"] += len(ones) * len(twos)
        ones, twos = sorted(ones, key=lambda row: sha(row["question"])), sorted(twos, key=lambda row: sha(row["question"]))
        for index in range(min(PER_BRIDGE, max(len(ones), len(twos)))):
            one, two = ones[index % len(ones)], twos[index % len(twos)]
            question = f"{one['stem']}の{two['tail']}"
            if cvset.normalize(question) in seen:
                counts["join:duplicate"] += 1
                continue
            seen.add(cvset.normalize(question))
            chains.append({"question": question, "answer": two["answer"], "bridge": bridge, "stem": one["stem"], "first": one, "second": two})
    counts["join:kept"] = len(chains)
    return chains


def title_in_stem(stem: str, bridge: str, find) -> str | None:
    """The longest article name in the phrase, other than the bridge word."""
    found = [title for title in find(cvset.normalize(stem)) if title != bridge]
    return max(found, key=lambda title: (len(title), title)) if found else None


def checked(chain: dict, article_a: str, articles: dict, df: Counter, counts: Counter) -> dict | None:
    """The card's evidence rules. Returns the chain with its chunks, or None."""
    bridge, answer = chain["bridge"], cvset.normalize(chain["answer"])
    a_chunks = [(chunk_id, text) for chunk_id, text in articles.get(article_a, []) if bridge in text]
    b_chunks = [(chunk_id, text) for chunk_id, text in articles.get(bridge, []) if answer in text]
    reason = ("bridge_not_in_a" if not a_chunks else "too_many_bridge_chunks" if len(a_chunks) > MAX_GOLD else "gold_count" if not 1 <= len(b_chunks) <= MAX_GOLD
              else "answer_in_a" if any(answer in text for _, text in a_chunks) else "answer_too_common" if df[answer] > cvset.MAX_ANSWER_DF else None)
    if reason:
        counts[f"evidence:{reason}"] += 1
        return None
    counts["evidence:passed"] += 1
    return {**chain, "article_a": article_a, "a_chunks": a_chunks, "b_chunks": b_chunks}


def stem_answers_of(rows: list) -> dict:
    """Each who-what-where phrase in the data and the answers it has."""
    found: dict = {}
    for _, question, answer, _ in rows:
        match = ASK_END.match(nfkc(question).strip())
        if match:
            found.setdefault(cvset.normalize(match["stem"].strip()), set()).add(cvset.normalize(answer))
    return found


def strict_reasons(row: dict, articles: dict, stem_answers: dict) -> list:
    """The owner's three points as rules. Names of the rules a joined question breaks; nothing of its text."""
    stem, bridge, reasons = cvset.normalize(row["stem"]), row["bridge"], []
    if len(stem_answers.get(stem, ())) > 1:
        reasons.append("unique:stem_has_several_answers")
    if MANY_WORDS.search(stem):
        reasons.append("unique:stem_names_many")
    b_chunks = articles.get(bridge, [])
    if not any(row["article_a"] in text for _, text in b_chunks):
        reasons.append("same:a_not_named_in_b")
    if row["first"]["ask"] in PERSON_ASK and (not b_chunks or not BIRTH_DATE.search(min(b_chunks)[1])):
        reasons.append("same:bridge_not_a_person")
    text = row["a_chunks"][0][1]
    at = text.index(bridge)
    window = text[max(0, at - CONDITION_WINDOW):at + len(bridge) + CONDITION_WINDOW]
    if any(found not in stem for found in QUALIFIER.findall(window)):
        reasons.append("conditions:lost_from_first")
    return reasons


def sampled(passage_id) -> bool:
    return int(sha(str(passage_id))[:8], 16) % SAMPLE_MOD == 0


def add_to_sample(sample: dict, record: dict) -> None:
    """A passage's title, two short pieces of its text and its answers, normalized."""
    text = cvset.normalize(record["text"])
    if len(text) < 2 * PROBE:
        return
    middle = len(text) // 2
    entry = sample.setdefault(record["passage_id"], {"title": cvset.normalize(record["title"]), "head": text[:PROBE], "mid": text[middle:middle + PROBE], "answers": []})
    entry["answers"].append(cvset.normalize(record["answer"]))


def drift_of(sample: dict, corpus_titles: set, articles: dict) -> dict:
    """Counts only: how much of auto-wiki-qa's passages the distributed chunks hold."""
    known = [entry for entry in sample.values() if entry["title"] in corpus_titles]

    def has(entry: dict, piece: str) -> bool:
        return any(piece in text for _, text in articles.get(entry["title"], []))

    def share(count: int, total: int) -> float | None:
        return round(count / total, 4) if total else None

    heads, mids = sum(has(entry, entry["head"]) for entry in known), sum(has(entry, entry["mid"]) for entry in known)
    n_questions = sum(len(entry["answers"]) for entry in known)
    answered = sum(has(entry, answer) for entry in known for answer in entry["answers"])
    return {"n_passages": len(sample), "title_in_corpus": len(known), "title_in_corpus_share": share(len(known), len(sample)), "head_found": heads, "head_found_share": share(heads, len(known)), "mid_found": mids, "mid_found_share": share(mids, len(known)),
            "n_questions": n_questions, "answer_in_article": answered, "answer_in_article_share": share(answered, n_questions)}


def around(text: str, word: str) -> str:
    at = text.index(word)
    return text[max(0, at - SNIPPET):at + len(word) + SNIPPET]


def item_of(row: dict) -> dict:
    one, two = row["first"], row["second"]
    return {"q_id": f"cv_29c_{sha(row['question'])[:12]}", "part": "C", "source": "chain", "kind": f"{one['source']}>{two['source']}", "group": "composed", "question": row["question"], "answers": [row["answer"]],
            "gold_norm": [cvset.normalize(row["answer"])], "gold_answer": [chunk_id for chunk_id, _ in row["b_chunks"]], "gold_bridge": [chunk_id for chunk_id, _ in row["a_chunks"]],
            "sub_questions": [one["question"], two["question"]], "sub_answers": [one["answer"], two["answer"]]}


def review_of(row: dict) -> dict:
    """What the owner reads for one question: the two original questions and where each fact is written."""
    return {"question": row["question"], "answer": row["answer"], "first": {"question": row["first"]["question"], "answer": row["first"]["answer"]}, "second": {"question": row["second"]["question"], "answer": row["second"]["answer"]},
            "article_a": row["article_a"], "evidence_a": around(row["a_chunks"][0][1], row["bridge"]), "evidence_b": around(row["b_chunks"][0][1], cvset.normalize(row["answer"]))}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv21_pack: Path, sft01_rows: Path, fetch_bytes=cv01_job.fetch, awqa_reader=read_awqa, retriever: str = "ruri", expected_rows: int = AWQA_ROWS, expected_usable: int | None = EXPECTED_USABLE,
               mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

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
    cells, namespace = cv01_job.official_namespace("cv29", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    chunks_dir = namespace["CHUNKS_DIR"]

    STAGE["name"] = "全チャンクの索引"
    index = cv21_data.index_corpus(cv01_job.iter_chunks(chunks_dir))
    off_limits = {cvset.normalize(index["title_of"][chunk_id]) for chunk_id in cv21_chunks if chunk_id in index["title_of"]}
    titles = {cvset.normalize(title) for title in cv21_data.hop_titles(index["lead"])} - off_limits
    log("題名:", len(titles))

    STAGE["name"] = "元の問題を読む"
    rows = []
    sample: dict = {}
    n_awqa = 0
    for shard in range(N_SHARDS):
        path = work / f"awqa_{shard}.parquet"
        path.write_bytes(fetch_bytes(AWQA_URL.replace("00000-of", f"{shard:05d}-of")))
        for record in awqa_reader(path):
            n_awqa += 1
            if isinstance(record.get("query"), str) and isinstance(record.get("answer"), str):
                title = record.get("title") if isinstance(record.get("title"), str) else None
                rows.append(("awqa", record["query"], record["answer"], title))
                if title is not None and isinstance(record.get("text"), str) and sampled(record.get("passage_id")):
                    add_to_sample(sample, record)
        path.unlink()
    counts["read:awqa"] = n_awqa
    write_json(out / "read.json", {"awqa": n_awqa, "expected": expected_rows})
    if abs(n_awqa - expected_rows) > MAX_ROW_GAP * expected_rows:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: auto-wiki-qa の行が {n_awqa} 行（{expected_rows} 行のはず）")
    cv_ids = {item["q_id"] for item in generation}
    for candidate in niilc_candidates(prepared[0], cv_ids):
        counts["read:niilc"] += 1
        rows += [("niilc", candidate["question"], answer, None) for answer in candidate["answers"]]

    STAGE["name"] = "連結"
    stem_answers = stem_answers_of(rows)
    firsts = []
    for source, question, answer, title in rows:
        parts = first_parts(question, answer, titles, counts, title)
        if parts:
            firsts.append({**parts, "source": source})
    bridges = {row["bridge"] for row in firsts}
    seconds = []
    for source, question, answer, title in rows:
        parts = second_parts(question, answer, bridges, counts, title)
        if parts:
            seconds.append({**parts, "source": source})
    del rows
    chains = join(firsts, seconds, counts)
    del firsts, seconds

    STAGE["name"] = "A の記事を決める"
    find = cvset.pattern_finder(titles)
    placed = []
    for chain in chains:
        article_a = chain["first"]["article_a"] or title_in_stem(chain["stem"], chain["bridge"], find)
        if article_a is None:
            counts["place:no_title_in_stem"] += 1
            continue
        placed.append((chain, article_a))
    counts["place:passed"] = len(placed)
    del chains

    STAGE["name"] = "根拠を確かめる"
    corpus_titles = {cvset.normalize(title) for title in index["lead"]}
    needed = {title for chain, article_a in placed for title in (chain["bridge"], article_a)} | {entry["title"] for entry in sample.values() if entry["title"] in corpus_titles}
    articles: dict = {}
    for chunk in cv01_job.iter_chunks(chunks_dir):
        title = cvset.normalize(chunk.get("title") or "")
        if title in needed:
            articles.setdefault(title, []).append((chunk["chunk_id"], cvset.normalize(chunk.get("text") or "")))
    write_json(out / "drift.json", drift_of(sample, corpus_titles, articles))
    df = cv21_data.answer_df(cv01_job.iter_chunks(chunks_dir), {cvset.normalize(chain["answer"]) for chain, _ in placed})
    usable = [row for row in (checked(chain, article_a, articles, df, counts) for chain, article_a in placed) if row]
    reasons_of = {row["question"]: strict_reasons(row, articles, stem_answers) for row in usable}
    del articles, df, stem_answers

    STAGE["name"] = "除く問題"
    questions = {cvset.normalize(text) for row in usable for text in (row["question"], row["first"]["question"], row["second"]["question"])}
    taboo |= cv21_data.sft_questions_in(sft_prompts, questions)
    kept = []
    for row in usable:
        if any(cvset.normalize(text) in taboo for text in (row["question"], row["first"]["question"], row["second"]["question"])):
            counts["taboo:dropped"] += 1
        else:
            kept.append(row)
    kept.sort(key=lambda row: sha(row["question"]))
    counts["usable"] = len(kept)
    if any(cvset.normalize(row["question"]) in taboo for row in kept):
        mirror(final=True)
        raise RuntimeError("engineering 失敗: 使えない問題が残っている")

    if expected_usable is not None and len(kept) != expected_usable:
        mirror(final=True)
        raise RuntimeError(f"engineering 失敗: 使える問題が {len(kept)} 問（CV29 は {expected_usable} 問）")
    write_json(out / "checks_on_first30.json", [{"index": index, "failed": reasons_of[row["question"]]} for index, row in enumerate(kept[:N_REVIEW], 1)])
    passed = [row for row in kept if not reasons_of[row["question"]]]
    fresh = [row for row in kept[N_REVIEW:] if not reasons_of[row["question"]]]
    counts["strict:passed"] = len(passed)
    counts["strict:fresh"] = len(fresh)
    counts.update(Counter(f"strict:{reason}" for row in kept for reason in reasons_of[row["question"]]))
    write_json(pack / PACK_ITEMS_STRICT, {"items": [item_of(row) for row in passed]})
    write_json(pack / PACK_REVIEW_STRICT, [review_of(row) for row in fresh[:N_REVIEW]])
    items = [item_of(row) for row in kept[:ITEM_CAP]]
    kinds = Counter(item["kind"] for item in items)
    write_json(pack / PACK_ITEMS, {"items": items})
    write_json(pack / PACK_REVIEW, [review_of(row) for row in kept[:N_REVIEW]])
    write_json(pack / DONE, {"n_items": len(items)})
    write_json(out / "counts.json", dict(sorted(counts.items())))
    write_json(out / "lines.json", {"usable": len(kept), "usable_line": USABLE_LINE, "n_items": len(items), "by_kind": dict(sorted(kinds.items())), "strict_passed": len(passed), "strict_fresh_to_read": min(len(fresh), N_REVIEW)})
    summary = {"complete": True, "usable": len(kept), "n_items": len(items), "strict_passed": len(passed), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("使える問題:", len(kept), dict(kinds))
    return summary


def check_rules() -> None:
    """The rules on made-up questions."""
    counts: Counter = Counter()
    one = first_parts("『甲作品』の作者は誰ですか?", "乙作家", {"乙作家": "乙作家", "甲作品": "甲作品"}, counts, "甲作品")
    two = second_parts("乙作家の出身地はどこですか?", "東京都", {"乙作家"}, counts, "乙作家")
    if not one or not two or join([{**one, "source": "s"}], [{**two, "source": "s"}], counts)[0]["question"] != "『甲作品』の作者の出身地はどこですか?":
        raise RuntimeError("合成データでの確認に失敗")
    if first_parts("甲作品の作者はいつですか", "乙作家", {"乙作家": "乙作家"}, counts) or first_parts("甲作品の作者は誰", "丙", {"乙作家": "乙作家"}, counts):
        raise RuntimeError("合成データでの確認に失敗: 問題 1 の条件")
    if second_parts("乙作家の出身地はどこですか?", "東京都", {"乙作家"}, counts, "別の記事"):
        raise RuntimeError("合成データでの確認に失敗: 問題 2 の題名")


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
    cv01_job.LOG_PREFIX["text"] = "[cv29]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    commit = cv02_job.bundle_commit()
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv21_pack=cv21_gen.pack_folder(data / "cv21", commit), sft01_rows=data_folder(data / "sft01", commit),
        mirror_dest=destination, pack_dest=data / "cv29" / commit)
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)
