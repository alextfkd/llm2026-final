#!/usr/bin/env python3
"""CV22: two-hop questions from two one-hop questions joined by rule, a small trial. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv22_job.py --out {OUT}
    python scripts/cv22_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-07_CV22.md. The fact path comes first: a chunk a that names article B's title, and an answer
picked by rule from a chunk b of B. Qwen3.5-0.8B then writes one question from a whose answer is B, and one from b whose
answer is the picked span and which names B; a rule puts a referent in B's place and joins the two. The reader's
answers on a and b, a, b and no context are a diagnosis only and never pick a question. {OUT} is mirrored to Drive
runs/<run_id>/ with counts only; the questions stay in the pack, Drive data/cv22/<commit>/, for the owner to read.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv21_data  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import ROWS, sha  # noqa: E402
from cv21_gen import pack_folder  # noqa: E402
from sft01_common import data_folder  # noqa: E402

TYPES = ("year", "date", "count", "title", "quote")
PER_TYPE = 60
PAIR_TRIES = 4000  # Pairs looked at for answer spans, in SHA-256 order.
MAX_GOLD = 3
MAX_JOINED_CHARS = 300
COUNTERS = "人|回|位|曲|冊|話|本|校|km|メートル|試合|勝|作品|件|か国|カ国"
PATTERNS = {
    "date": re.compile(r"(?<![0-9])[0-9]{3,4}年[0-9]{1,2}月[0-9]{1,2}日"),
    "year": re.compile(r"(?<![0-9])[0-9]{3,4}年(?![0-9代度])"),
    "count": re.compile(rf"(?<![0-9.,])[0-9][0-9,]*(?:{COUNTERS})"),
    "quote": re.compile(r"(?<=「)[^「」]{2,20}(?=」)"),
}
QUESTION_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}
DIAG_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "chunk_id": {"type": ["integer", "null"]}}, "required": ["answer", "chunk_id"], "additionalProperties": False}
QUESTION_FORMAT = 'JSON だけを返してください。形式: {{"question":"質問"}}'
PROMPT_TO_B = ("次の資料は「{title_a}」の記事の一部です。資料に書かれている事実だけを使い、答えが「{title_b}」になる質問を1つ書いてください。"
               "質問の文には「{title_a}」を含め、「{title_b}」は書かないでください。\n" + QUESTION_FORMAT + "\n\n資料:\n{title_a}\n{text_a}")
PROMPT_FROM_B = ("次の資料は「{title_b}」の記事の一部です。資料に書かれている事実だけを使い、答えが「{span}」になる質問を1つ書いてください。"
                 "質問の文には「{title_b}」をそのまま1回だけ含め、「{span}」は書かないでください。\n" + QUESTION_FORMAT + "\n\n資料:\n{title_b}\n{text_b}")
REFERENTS = (("誰|だれ|何者", "その人物"), ("どこ", "その場所"))
DIAG_ARMS = ("both", "a_only", "b_only", "none")
PACK_ITEMS, PACK_PATHS, CACHE, DONE = "items.json", "paths.json", "synth_cache.json", "done.json"


def base_name(title: str) -> str:
    """RUN010's: 「名前 (分類)」 without its brackets."""
    return re.sub(r"\s*[(（][^()（）]*[)）]\s*$", "", title)


def spans_of(text: str, titles_in: set, avoid: set) -> dict:
    """Each answer kind's candidates in a chunk, by rule. NFKC first, so full-width digits count."""
    plain = unicodedata.normalize("NFKC", text)
    found = {kind: [m.group(0) for m in pattern.finditer(plain)] for kind, pattern in PATTERNS.items()}
    found["title"] = sorted(title for title in titles_in if title not in avoid)
    return {kind: list(dict.fromkeys(spans)) for kind, spans in found.items()}


def pick(kind: str, chunk_id: int, spans: list) -> str | None:
    return min(spans, key=lambda span: sha(f"{kind}\n{chunk_id}\n{span}")) if spans else None


def candidates(pairs: list, chunks_of: dict, text_of, find_titles, title_df: Counter) -> list:
    """For each pair, the first chunk of B in SHA-256 order that holds a span of each kind, and that span."""
    found = []
    for pair in pairs:
        a_text = cvset.normalize(text_of(pair["a"]))
        options = {}
        for b in sorted(chunks_of.get(pair["title_b"], []), key=lambda chunk_id: sha(str(chunk_id))):
            spans = spans_of(text_of(b), find_titles(text_of(b)), {pair["title_a"], pair["title_b"]})
            for kind in TYPES:
                usable = [s for s in spans[kind] if cvset.normalize(s) not in a_text and (kind != "title" or title_df[s] <= cvset.MAX_ANSWER_DF)]
                if kind not in options and usable:
                    options[kind] = (b, pick(kind, b, usable))
        if options:
            found.append({**pair, "options": options})
    return found


def assign(found: list, chunks_of: dict, text_of, df: Counter, per_type: int = PER_TYPE) -> list:
    """The card's fixed numbers of paths per kind, in pair order, each pair used once. A span must be rare and in 1 to 3 of B's chunks."""
    used, paths = set(), []
    for kind in TYPES:
        taken = 0
        for pair in found:
            if taken == per_type:
                break
            if (pair["a"], pair["title_b"]) in used or kind not in pair["options"]:
                continue
            b, span = pair["options"][kind]
            wanted = cvset.normalize(span)
            gold = [chunk_id for chunk_id in chunks_of[pair["title_b"]] if wanted in cvset.normalize(text_of(chunk_id))]
            if df[wanted] > cvset.MAX_ANSWER_DF or not 1 <= len(gold) <= MAX_GOLD:
                continue
            used.add((pair["a"], pair["title_b"]))
            paths.append({"kind": kind, "a": pair["a"], "b": b, "title_a": pair["title_a"], "title_b": pair["title_b"], "span": span, "gold_answer": sorted(gold)})
            taken += 1
    return paths


def parse_question(raw) -> str | None:
    try:
        found = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return found["question"].strip() if isinstance(found, dict) and isinstance(found.get("question"), str) and found["question"].strip() else None


def names(text: str, title: str) -> bool:
    plain = cvset.normalize(text)
    return cvset.normalize(title) in plain or cvset.normalize(base_name(title)) in plain


def referent(first: str) -> str:
    return next((word for pattern, word in REFERENTS if re.search(pattern, first)), "その答え")


def join(path: dict, raw_first, raw_second) -> tuple:
    """The card's checks and the rule that joins the two questions. Returns (question, None) or (None, the reason)."""
    first, second = parse_question(raw_first), parse_question(raw_second)
    if first is None or second is None:
        return None, "unparsable"
    if not names(first, path["title_a"]):
        return None, "first_without_a"
    if names(first, path["title_b"]):
        return None, "first_names_b"
    if second.count(path["title_b"]) != 1:
        return None, "second_not_naming_b_once"
    if cvset.normalize(path["span"]) in cvset.normalize(second):
        return None, "answer_in_second"
    if max(len(first), len(second)) > cv21_data.MAX_QUESTION_CHARS:
        return None, "length"
    joined = first + ("" if first.endswith(("？", "?", "。")) else "。") + second.replace(path["title_b"], referent(first))
    if names(joined, path["title_b"]):
        return None, "joined_names_b"
    if cvset.normalize(path["span"]) in cvset.normalize(joined):
        return None, "answer_in_joined"
    if not names(joined, path["title_a"]) or len(joined) > MAX_JOINED_CHARS:
        return None, "joined_shape"
    return joined, None


def item_of(path: dict, question: str) -> dict:
    return {"q_id": f"cv_22c_{sha(json.dumps([path['a'], path['b'], path['span']], ensure_ascii=False))[:12]}", "part": "C", "source": "chain", "kind": path["kind"],
            "question": question, "answers": [path["span"]], "gold_norm": [cvset.normalize(path["span"])], "gold_answer": path["gold_answer"], "gold_bridge": [path["a"]]}


def diag_rates(items: list, outputs: dict) -> dict:
    """The exact-answer share for each set of contexts, overall and by kind."""
    found = {}
    for arm in DIAG_ARMS:
        right = [cvset.alias_scores(answer_of(raw), item)["answer_exact_alias"] for item, raw in zip(items, outputs[arm])]
        by_kind = {kind: [r for r, item in zip(right, items) if item["kind"] == kind] for kind in TYPES}
        found[arm] = {"all": round(sum(right) / len(right), 4) if right else None, **{kind: round(sum(v) / len(v), 4) for kind, v in by_kind.items() if v}}
    return found


def answer_of(raw):
    try:
        found = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return found.get("answer") if isinstance(found, dict) else None


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, sft01_rows: Path, cv21_pack: Path, llm_command: list | None = None, retriever: str = "ruri",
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
    taboo = {cvset.normalize(item["question"]) for item in cvset.select_cv03_items(prepared[0])}
    cv21_items = json.loads((Path(cv21_pack) / cv21_data.ITEMS).read_text(encoding="utf-8"))["items"]
    taboo |= {cvset.normalize(item["question"]) for item in cv21_items}
    cv21_chunks = {chunk_id for item in cv21_items for chunk_id in [*item["gold_answer"], *item.get("gold_bridge", [])]}
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]

    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv22", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    chunks_dir = namespace["CHUNKS_DIR"]
    counts: Counter = Counter()

    STAGE["name"] = "全チャンクの索引と題名の走査"
    index = cv21_data.index_corpus(cv01_job.iter_chunks(chunks_dir))
    titles = cv21_data.hop_titles(index["lead"])
    scan = cv21_data.scan_corpus(cv01_job.iter_chunks(chunks_dir), set(), titles, set(index["pool_c"]))
    off_limits = {index["title_of"][chunk_id] for chunk_id in cv21_chunks if chunk_id in index["title_of"]}
    pairs = []
    for a in index["pool_c"]:
        own = index["title_of"][a]
        options = [t for t in scan["named"].get(a, ()) if t != own and scan["title_df"][t] <= cvset.MAX_ANSWER_DF and t not in off_limits and own not in off_limits]
        if options:
            title = min(options, key=lambda t: sha(f"{a}\n{t}"))
            pairs.append({"a": a, "title_a": own, "title_b": title})
    pairs = sorted(pairs, key=lambda pair: sha(f"{pair['a']}:{pair['title_b']}"))[:PAIR_TRIES]
    counts["pairs"] = len(pairs)

    STAGE["name"] = "B の記事のチャンクを読む"
    wanted_titles = {pair["title_b"] for pair in pairs}
    wanted_ids = {pair["a"] for pair in pairs}
    texts, chunks_of = {}, {}
    for chunk in cv01_job.iter_chunks(chunks_dir):
        if chunk["chunk_id"] in wanted_ids or chunk.get("title") in wanted_titles:
            texts[chunk["chunk_id"]] = chunk
            if chunk.get("title") in wanted_titles:
                chunks_of.setdefault(chunk["title"], []).append(chunk["chunk_id"])
    find_titles = cvset.pattern_finder(titles)
    found = candidates(pairs, chunks_of, lambda c: texts[c]["text"], find_titles, scan["title_df"])
    counts.update({f"pairs_with:{kind}": sum(kind in pair["options"] for pair in found) for kind in TYPES})
    del scan

    STAGE["name"] = "答えの語の数え上げ"
    df = cv21_data.answer_df(cv01_job.iter_chunks(chunks_dir), {cvset.normalize(span) for pair in found for _, span in pair["options"].values()})
    paths = assign(found, chunks_of, lambda c: texts[c]["text"], df, PER_TYPE)
    counts.update({f"paths:{kind}": n for kind, n in Counter(path["kind"] for path in paths).items()})
    short = [kind for kind in TYPES if counts[f"paths:{kind}"] < PER_TYPE]
    write_json(out / "counts.json", dict(sorted(counts.items())))
    if short:
        mirror()
        raise RuntimeError(f"engineering 失敗: 答えの候補を持つ経路が {PER_TYPE} に満たない種類がある: {short}")

    STAGE["name"] = "質問を書かせる"
    cache = cv21_data.saved(pack, pack_dest, CACHE) or {}

    def save() -> None:
        write_json(pack / CACHE, cache)

    prompts = [PROMPT_TO_B.format(title_a=p["title_a"], title_b=p["title_b"], text_a=texts[p["a"]]["text"]) for p in paths]
    prompts += [PROMPT_FROM_B.format(title_b=p["title_b"], span=p["span"], text_b=texts[p["b"]]["text"]) for p in paths]
    outputs = cv21_data.cached_run(prompts, cache, llm_command, QUESTION_SCHEMA, save)
    unparsable = sum(parse_question(raw) is None for raw in outputs)
    items, records = [], []
    for path, first, second in zip(paths, outputs[:len(paths)], outputs[len(paths):]):
        question, reason = join(path, first, second)
        if question is not None and (cvset.normalize(question) in taboo or cv21_data.sft_questions_in(sft_prompts, {cvset.normalize(question)})):
            question, reason = None, "seen_question"
        counts[f"{path['kind']}:{reason or 'passed'}"] += 1
        records.append({"kind": path["kind"], "a": path["a"], "b": path["b"], "reason": reason})
        if question is not None:
            items.append(item_of(path, question))
    items.sort(key=lambda item: item["q_id"])  # The owner reads the first 30 of this order.
    counts.update({"written": len(outputs), "unparsable_outputs": unparsable, "passed": len(items)})

    STAGE["name"] = "診断"
    run_cell(namespace, {cv02_job.GENERATION_CELL: cv02_job.arm_cell("base")}, cv02_job.GENERATION_CELL)
    contexts_of = {item["q_id"]: {"both": [item["gold_bridge"][0], item["gold_answer"][0]], "a_only": [item["gold_bridge"][0]], "b_only": [item["gold_answer"][0]], "none": []} for item in items}

    def shown(chunk_id: int) -> dict:
        return {key: texts[chunk_id][key] for key in ("chunk_id", "title", "text")}

    diag_prompts = {arm: [namespace["answer_prompt"](item["question"], [shown(c) for c in contexts_of[item["q_id"]][arm]]) for item in items] for arm in DIAG_ARMS}
    flat = cv21_data.cached_run([p for arm in DIAG_ARMS for p in diag_prompts[arm]], cache, llm_command, DIAG_SCHEMA, save)
    outputs_of, at = {}, 0
    for arm in DIAG_ARMS:
        outputs_of[arm], at = flat[at:at + len(items)], at + len(items)
    diag = diag_rates(items, outputs_of) if items else {}

    write_json(pack / PACK_ITEMS, {"items": items})
    write_json(pack / PACK_PATHS, records)
    write_json(out / "counts.json", dict(sorted(counts.items())))
    write_json(out / "diag.json", diag)
    lines = {"passed": len(items), "passed_line": 75, "unparsable_share": round(unparsable / len(outputs), 4) if outputs else None, "unparsable_line": 0.10}
    write_json(out / "lines.json", lines)
    write_json(pack / DONE, {"n_items": len(items)})
    summary = {"complete": True, "n_paths": len(paths), "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("経路", len(paths), "/ 通った", len(items), "/ 診断", diag.get("both", {}).get("all") if diag else None)
    return summary


def smoke(out: Path) -> None:
    """The rules on made-up rows, and one real start of the reader in its own process."""
    import ahocorasick  # noqa: F401
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    spans = spans_of("乙は１９８５年４月１日に「春の歌」を出し、2001年に3回目の公演をした。", {"記事丙"}, set())
    if (spans["date"], spans["year"], spans["count"], spans["quote"], spans["title"]) != (["1985年4月1日"], ["2001年"], ["3回"], ["春の歌"], ["記事丙"]):
        raise RuntimeError(f"合成データでの確認に失敗: {spans}")
    path = {"title_a": "甲", "title_b": "乙", "span": "大阪"}
    if join(path, '{"question":"甲の監督は誰か"}', '{"question":"乙の生地はどこか"}') != ("甲の監督は誰か。その人物の生地はどこか", None):
        raise RuntimeError("合成データでの確認に失敗")
    raw = cv21_data.run_worker([PROMPT_TO_B.format(title_a="合成の記事", title_b="架空の人物", text_a="合成の記事の作者は架空の人物である。" * 4)], schema=QUESTION_SCHEMA)
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0), "worker_parsed": parse_question(raw[0]) is not None})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv22]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, sft01_rows=data_folder(data / "sft01", cv02_job.bundle_commit()),
        cv21_pack=pack_folder(data / "cv21", cv02_job.bundle_commit()), mirror_dest=destination, pack_dest=data / "cv22" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
