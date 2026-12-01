#!/usr/bin/env python3
"""CV21's questions and contexts. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv21_data.py --out {OUT}
    python scripts/cv21_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_CV21.md (revision 1). Part A ties JSQuAD, JaQuAD, TyDi QA and auto-wiki-qa rows to the
chunks that hold the sentence with their answer. Part B has Qwen3.5-0.8B write a question from one chunk; part C from a
chunk and the lead chunk of an article whose title it names, the way RUN010's second stage follows titles. Each question
then gets RUN015's ten contexts (CV09's expand10) and RUN006's (CV09's base). Every rule is mechanical and nobody reads a
row. {OUT} is mirrored to Drive runs/<run_id>/ and holds only counts. The questions, answers, gold chunk ids and contexts
stay in the pack, Drive data/cv21/<commit>/, which scripts/cv21_gen.py reads. A later run of the same bundle continues
from what the pack holds.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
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
from cv09_job import arm_cell as retrieval_cell  # noqa: E402
from cv12_job import TEMPLATE_MARGIN, fit_contexts, official_token_counter  # noqa: E402
from sft01_common import AWQA_REVISION, ROWS, data_folder  # noqa: E402

# The dataset list's sources (使用可能データセット一覧, 2026-11-02), pinned to the commits of 2026-11-07.
JSQUAD_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/train-v1.3.json"
JAQUAD_URLS = tuple(f"https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/23f5d72cc273c49b35e2d9efe0f51757aa1770bd/data/dev/jaquad_dev_{i:04d}.json" for i in range(4))
# The train shards are 2.8 GB with Japanese spread over all twelve; the one validation shard has enough.
TYDI_URL = "https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f9119363459acbaf46bf89426ff26c259/primary_task/validation-00000-of-00001.parquet"
AWQA_URL = f"https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa/resolve/{AWQA_REVISION}/data/train-00001-of-00004.parquet"  # SFT01 used 00000.

SOURCES = ("jsquad", "jaquad", "tydi", "awqa")
PARTS = {"A": 50, "B": 100, "C": 200}  # A per source.
LINES = {"A": 50, "B": 75, "C": 150}  # The card's engineering failures: fewer usable rows than these.
LINK_CANDIDATES = 4000  # Rows of each source tried, in SHA-256 order of a row id.
B_TRIES, C_TRIES = 400, 3000  # Prompts written for part B, and pairs tried for part C (revision 2: 1,200 in one step gave 3).
BRIDGE_POOL = 30_000  # Chunks looked at for the titles they name, in SHA-256 order of the chunk id.
CHUNK_CHARS = (200, 1000)  # Normalized length of a chunk the reader writes from.
TITLE_CHARS = (3, 30)  # RUN010's HOP_MIN_TITLE_LEN and HOP_MAX_TITLE_LEN.
MAX_ANSWER_CHARS, MAX_QUESTION_CHARS = 30, 200
MIN_SENTENCE_CHARS = 15
MAX_GOLD = 3
RETRIEVAL_ARMS = {"expand10": "expand10", "base_r006": "base"}  # CV21's name -> CV09's arm.
ITEMS, CONTEXTS, DONE = "items.json", "contexts.json", "done.json"
SYNTH_CACHE = "synth_cache.json"  # The reader's outputs by prompt and settings; temperature 0, so a later run reuses them.
RULES = 3  # The version of the rules a pack was made under; a pack from other rules is never used. 2: part C in two steps. 3: A's title put in front of a phrase without it.

LLM_SPEC = {"model": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17", "max_model_len": 8192, "gpu_memory_utilization": 0.5,
            "dtype": "float16", "enforce_eager": True, "seed": 42, "max_new_tokens": 256}
QA_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}}, "required": ["question", "answer"], "additionalProperties": False}
PHRASE_SCHEMA = {"type": "object", "properties": {"phrase": {"type": "string"}}, "required": ["phrase"], "additionalProperties": False}
FORMAT = 'JSON だけを返してください。形式: {{"question":"質問","answer":"答え"}}'  # Doubled braces: the prompts go through str.format.
PROMPT_B = ("次の資料だけを読み、資料に書かれている事実を問う質問を1つと、その答えを書いてください。"
            "答えは、資料にそのまま書かれている短い語句（30文字以内）にしてください。質問の文には答えの語句を書かないでください。\n"
            + FORMAT + "\n\n資料:\n{title}\n{text}")
# Part C in two steps (the card's revision 2): one written question about B that names B, then a phrase that names B
# through A; the phrase takes B's place in the question. Asked in one step, the reader wrote 3 usable questions in 1,200.
PROMPT_C1 = ("次の資料は「{title_b}」の記事です。資料だけを読み、「{title_b}」について資料に書かれている事実を問う質問を1つと、その答えを書いてください。"
             "質問の文には「{title_b}」という名前をそのまま含めてください。答えは、資料にそのまま書かれている短い語句（30文字以内）にしてください。"
             "質問の文には答えの語句を書かないでください。\n" + FORMAT + "\n\n資料:\n{title_b}\n{text_b}")
PROMPT_C2 = ("次の資料は「{title_a}」の記事の一部で、「{title_b}」が出てきます。"
             "資料の中で「{title_b}」が「{title_a}」の何にあたるかを、「{title_a}の」で始まる短い語句（30文字以内）で書いてください。"
             "「{title_b}」という名前は書かないでください。\n"
             'JSON だけを返してください。形式: {{"phrase":"語句"}}\n\n資料:\n{title_a}\n{text_a}')
# The reader runs in a process of its own, as RUN010's search LLM does: when it ends, the GPU is free for the search.
WORKER = r'''
import json, os, sys

def main(spec_path, input_path, output_path):
    import torch
    torch.cuda.get_device_name(0)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    with open(input_path, encoding="utf-8") as f:
        prompts = json.load(f)
    llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"], max_model_len=spec["max_model_len"],
              gpu_memory_utilization=spec["gpu_memory_utilization"], enforce_eager=spec["enforce_eager"], seed=spec["seed"],
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(max_tokens=spec["max_new_tokens"], seed=spec["seed"], temperature=0.0, top_p=1.0, top_k=20, min_p=0.0,
                            presence_penalty=0.0, repetition_penalty=1.0, structured_outputs=StructuredOutputsParams(json=spec["schema"]))
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts], [params] * len(prompts), use_tqdm=False,
                       chat_template_kwargs={"enable_thinking": False})
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([o.outputs[0].text for o in outputs], f, ensure_ascii=False)
    os._exit(0)

if __name__ == "__main__":
    main(*sys.argv[1:4])
'''
WORKER_TIMEOUT_SEC = 60 * 60


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Part A ---------------------------------------------------------------------------------------------------------

def sentence_with(context: str, start: int, answer: str) -> str | None:
    """The normalized sentence of the context that holds the answer at start (or at its first place)."""
    if not answer or context[start:start + len(answer)] != answer:
        start = context.find(answer) if answer else -1
        if start < 0:
            return None
    left = max((at + len(mark) for mark in ("。", "\n", "[SEP]") if (at := context.rfind(mark, 0, start)) >= 0), default=0)
    after = start + len(answer)
    right = min((at + (1 if mark == "。" else 0) for mark in ("。", "\n") if (at := context.find(mark, after)) >= 0), default=len(context))
    sentence = cvset.normalize(context[left:right])
    return sentence if len(sentence) >= MIN_SENTENCE_CHARS and cvset.normalize(answer) in sentence else None


def a_row(source: str, question, answer, sentence: str | None, key: str, counts: Counter) -> dict | None:
    if not isinstance(question, str) or not isinstance(answer, str):
        counts[f"{source}:dropped_not_text"] += 1
        return None
    if not 1 <= len(cvset.normalize(answer)) <= MAX_ANSWER_CHARS or not 1 <= len(question) <= MAX_QUESTION_CHARS:
        counts[f"{source}:dropped_length"] += 1
        return None
    if sentence is None:
        counts[f"{source}:dropped_no_sentence"] += 1
        return None
    return {"id": f"{source}_{sha(key)[:16]}", "source": source, "question": question, "answer": answer, "sentence": sentence}


def squad_rows(payload: dict, source: str, counts: Counter) -> list:
    """JSQuAD and JaQuAD: SQuAD 1.1's layout, the first answer of each question."""
    found = []
    for article in payload.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context") or ""
            for qa in paragraph.get("qas", []):
                answers = qa.get("answers") or []
                if not answers or qa.get("is_impossible"):
                    counts[f"{source}:dropped_no_answer"] += 1
                    continue
                text, start = answers[0].get("text"), answers[0].get("answer_start", -1)
                sentence = sentence_with(context, start, text) if isinstance(text, str) else None
                row = a_row(source, qa.get("question"), text, sentence, f"{qa.get('id')}\n{qa.get('question')}\n{text}", counts)
                if row:
                    found.append(row)
    return found


def answer_spans(annotations) -> list:
    """TyDi's minimal answers as (start byte, end byte), from either shape Arrow gives a sequence of structs."""
    if isinstance(annotations, dict):
        starts, ends = annotations.get("minimal_answers_start_byte") or [], annotations.get("minimal_answers_end_byte") or []
    else:
        starts = [a.get("minimal_answers_start_byte", -1) for a in annotations or []]
        ends = [a.get("minimal_answers_end_byte", -1) for a in annotations or []]
    return [(s, e) for s, e in zip(starts, ends) if s is not None and e is not None and 0 <= s < e]


def tydi_rows(records: list, counts: Counter) -> list:
    found = []
    for record in records:
        if record.get("language") != "japanese":
            continue
        counts["tydi:japanese"] += 1
        plain = record.get("document_plaintext") or ""
        raw = plain.encode("utf-8")
        row = None
        for start, end in answer_spans(record.get("annotations")):
            try:
                answer = raw[start:end].decode("utf-8")
            except UnicodeDecodeError:
                continue
            sentence = sentence_with(plain, len(raw[:start].decode("utf-8", errors="ignore")), answer)
            row = a_row("tydi", record.get("question_text"), answer, sentence, f"{record.get('question_text')}\n{start}\n{answer}", counts)
            break
        if row:
            found.append(row)
        elif not answer_spans(record.get("annotations")):
            counts["tydi:dropped_no_answer"] += 1
    return found


def awqa_key(record: dict) -> str:
    return sha(f"{record.get('passage_id')}\n{record.get('query')}\n{record.get('answer')}")


def awqa_rows(records: list, counts: Counter) -> list:
    found = []
    for record in records:
        text, answer = record.get("text") or "", record.get("answer")
        sentence = sentence_with(text, text.find(answer), answer) if isinstance(answer, str) and answer in text else None
        row = a_row("awqa", record.get("query"), answer, sentence, f"{record.get('passage_id')}\n{record.get('query')}\n{answer}", counts)
        if row:
            found.append(row)
    return found


def read_tydi(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["language", "question_text", "document_plaintext", "annotations"], filters=[("language", "=", "japanese")]).to_pylist()


def read_awqa(path: Path, keep: int = 3 * LINK_CANDIDATES) -> list:
    """The head of the shard in SHA-256 order of a row id. Only those rows' passages leave Arrow."""
    import pyarrow.parquet as pq
    keys = pq.read_table(path, columns=["passage_id", "query", "answer"]).to_pylist()
    order = sorted(range(len(keys)), key=lambda index: awqa_key(keys[index]))[:keep]
    texts = pq.read_table(path, columns=["text"]).column("text").take(order).to_pylist()
    return [{**keys[index], "text": text} for index, text in zip(order, texts)]


def head_of_each(rows: list, taboo: set, counts: Counter, per_source: int = LINK_CANDIDATES) -> list:
    """Each source in id order, without questions seen before in it or in CV and SFT01, up to per_source."""
    kept = []
    for source in SOURCES:
        seen = set()
        mine = sorted((row for row in rows if row["source"] == source), key=lambda row: row["id"])
        for row in mine:
            key = cvset.normalize(row["question"])
            if key in taboo:
                counts[f"{source}:dropped_cv_or_sft01_question"] += 1
            elif key in seen:
                counts[f"{source}:dropped_duplicate"] += 1
            else:
                seen.add(key)
                kept.append(row)
                if len(seen) == per_source:
                    break
    return kept


def link(rows: list, postings: dict, counts: Counter) -> list:
    """A row whose sentence sits in 1 to MAX_GOLD chunks, with those as its gold. The sentence holds the answer."""
    linked = []
    for row in rows:
        found = postings.get(row["sentence"], [])
        if not found:
            counts[f"{row['source']}:dropped_not_in_corpus"] += 1
        elif len(found) > MAX_GOLD:
            counts[f"{row['source']}:dropped_too_many_chunks"] += 1
        else:
            linked.append({**row, "gold_answer": sorted(found)})
    return linked


# --- Parts B and C --------------------------------------------------------------------------------------------------

class Smallest:
    """The k chunk ids of smallest SHA-256, from a stream."""

    def __init__(self, k: int) -> None:
        self.k, self.heap = k, []

    def add(self, chunk_id: int) -> None:
        key = int(sha(str(chunk_id))[:16], 16)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (-key, chunk_id))
        elif -self.heap[0][0] > key:
            heapq.heapreplace(self.heap, (-key, chunk_id))

    def ordered(self) -> list:
        return [chunk_id for _, chunk_id in sorted(self.heap, key=lambda pair: -pair[0])]


def writable(chunk: dict) -> bool:
    return CHUNK_CHARS[0] <= len(cvset.normalize(chunk.get("text") or "")) <= CHUNK_CHARS[1] and "一覧" not in (chunk.get("title") or "")


def index_corpus(chunks) -> dict:
    """One pass: every title, each article's lead chunk, and the chunks parts B and C may start from."""
    first, pool_b, pool_c, titles = {}, Smallest(B_TRIES), Smallest(BRIDGE_POOL), {}
    for chunk in chunks:
        chunk_id, title = chunk["chunk_id"], chunk.get("title") or ""
        titles[chunk_id] = title
        if title not in first or chunk_id < first[title][0]:
            first[title] = (chunk_id, writable(chunk))
        if writable(chunk):
            pool_b.add(chunk_id)
            pool_c.add(chunk_id)
    return {"title_of": titles, "lead": {title: chunk_id for title, (chunk_id, _) in first.items()},
            "lead_ok": {title for title, (_, ok) in first.items() if ok}, "pool_b": pool_b.ordered(), "pool_c": pool_c.ordered()}


def hop_titles(titles) -> set:
    return {title for title in titles if TITLE_CHARS[0] <= len(title) <= TITLE_CHARS[1] and "一覧" not in title}


def scan_corpus(chunks, sentences: set, titles: set, pool: set) -> dict:
    """One pass: the chunks holding each part A sentence, how many chunks name each title, and what the pool chunks name."""
    find_sentences, find_titles = cvset.pattern_finder(sentences), cvset.pattern_finder(titles)
    postings, title_df, named = {}, Counter(), {}
    for chunk in chunks:
        chunk_id, text = chunk["chunk_id"], chunk.get("text") or ""
        for sentence in find_sentences(cvset.normalize(text)):
            found = postings.setdefault(sentence, [])
            if len(found) <= MAX_GOLD:
                found.append(chunk_id)
        found_titles = find_titles(text)
        title_df.update(found_titles)
        if chunk_id in pool:
            named[chunk_id] = found_titles
    return {"postings": postings, "title_df": title_df, "named": named}


def bridge_pairs(pool: list, named: dict, index: dict, title_df: Counter) -> list:
    """At most one pair per pool chunk a: the lead chunk b of an article it names, the pick by SHA-256. In SHA-256 order of the pair."""
    pairs = []
    for a in pool:
        own = index["title_of"][a]
        options = [title for title in named.get(a, ()) if title != own and title in index["lead_ok"] and title_df[title] <= cvset.MAX_ANSWER_DF and index["lead"][title] != a]
        if options:
            title = min(options, key=lambda t: sha(f"{a}\n{t}"))
            pairs.append({"a": a, "b": index["lead"][title], "title_a": own, "title_b": title})
    return sorted(pairs, key=lambda pair: sha(f"{pair['a']}:{pair['b']}"))


def parse_qa(raw) -> tuple:
    try:
        found = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(found, dict) or not isinstance(found.get("question"), str) or not isinstance(found.get("answer"), str):
        return None, None
    return found["question"].strip(), found["answer"].strip()


def synth_check(raw, text_b: str) -> tuple:
    """The card's filters on one written pair from one chunk. Returns (question, answer) or (None, the reason)."""
    question, answer = parse_qa(raw)
    if question is None:
        return None, "unparsable"
    q, a = cvset.normalize(question), cvset.normalize(answer)
    if not 1 <= len(a) <= MAX_ANSWER_CHARS or not 1 <= len(question) <= MAX_QUESTION_CHARS:
        return None, "length"
    if a in q:
        return None, "answer_in_question"
    if a not in cvset.normalize(text_b):
        return None, "answer_not_in_chunk"
    return question, answer


def c1_check(raw, text_b: str, title_b: str) -> tuple:
    """Step 1 of part C: part B's filters, and B's title as written in the question, for step 2's phrase to replace."""
    question, answer = synth_check(raw, text_b)
    if question is not None and title_b not in question:
        return None, "no_title_b"
    return question, answer


def parse_phrase(raw) -> str | None:
    try:
        found = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return found["phrase"].strip() if isinstance(found, dict) and isinstance(found.get("phrase"), str) else None


def compose(question: str, answer: str, raw_phrase, text_a: str, title_a: str, title_b: str) -> tuple:
    """Step 2 of part C: the phrase in B's place. Returns (question, answer) or (None, the reason)."""
    phrase = parse_phrase(raw_phrase)
    if phrase is None:
        return None, "unparsable_phrase"
    ta, tb = cvset.normalize(title_a), cvset.normalize(title_b)
    if ta not in cvset.normalize(phrase):
        # Revision 3: the reader mostly wrote the relation alone; A's title goes in front of it mechanically.
        phrase = f"{title_a}の{phrase.removeprefix('の')}"
    p = cvset.normalize(phrase)
    if len(p) <= len(ta) + 1:
        return None, "phrase_too_short"
    if len(p) > MAX_ANSWER_CHARS + len(ta) + 1:
        return None, "phrase_too_long"
    if tb in p:
        return None, "title_b_in_phrase"
    composed = question.replace(title_b, phrase)
    q, a = cvset.normalize(composed), cvset.normalize(answer)
    if len(composed) > MAX_QUESTION_CHARS:
        return None, "length"
    if tb in q:
        return None, "title_b_in_question"
    if a in q:
        return None, "answer_in_question"
    if a in cvset.normalize(text_a):
        return None, "answer_in_bridge"
    return composed, answer


def run_worker(prompts: list, command: list | None = None, schema: dict = QA_SCHEMA) -> list:
    """The reader in a process of its own. Its log stays on the VM; only the kinds of error it hit come back."""
    if not prompts:
        return []
    with tempfile.TemporaryDirectory() as folder:
        paths = {name: os.path.join(folder, name) for name in ("worker.py", "spec.json", "input.json", "output.json", "worker.log")}
        Path(paths["worker.py"]).write_text(WORKER, encoding="utf-8")
        Path(paths["spec.json"]).write_text(json.dumps({**LLM_SPEC, "schema": schema}), encoding="utf-8")
        Path(paths["input.json"]).write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
        with open(paths["worker.log"], "w", encoding="utf-8") as stream:
            process = subprocess.Popen([*(command or [sys.executable, paths["worker.py"]]), paths["spec.json"], paths["input.json"], paths["output.json"]],
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=WORKER_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                code = "時間切れ"
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        if code != 0 or not os.path.exists(paths["output.json"]):
            kinds = sorted(set(re.findall(r"^(\w*(?:Error|Exception))\b", Path(paths["worker.log"]).read_text(encoding="utf-8", errors="replace"), re.MULTILINE)))
            raise RuntimeError(f"合成の LLM が止まった（終了コード {code}）: {kinds}")
        outputs = json.loads(Path(paths["output.json"]).read_text(encoding="utf-8"))
    if len(outputs) != len(prompts):
        raise RuntimeError("合成の LLM の出力の数がプロンプトと違う")
    return outputs


def prompt_key(prompt: str, schema: dict) -> str:
    return sha(json.dumps({**LLM_SPEC, "schema": schema}, sort_keys=True) + "\n" + prompt)


def cached_run(prompts: list, cache: dict, command: list | None = None, schema: dict = QA_SCHEMA, save=None) -> list:
    """run_worker for the prompts the cache does not hold. The cache keys hold the model, its settings and the schema."""
    missing = [prompt for prompt in dict.fromkeys(prompts) if prompt_key(prompt, schema) not in cache]
    if missing:
        cache.update({prompt_key(prompt, schema): raw for prompt, raw in zip(missing, run_worker(missing, command, schema))})
        if save:
            save()
    return [cache[prompt_key(prompt, schema)] for prompt in prompts]


def synthesize(index: dict, pairs: list, chunks, counts: Counter, command: list | None = None, cache: dict | None = None, save=None) -> tuple:
    """Parts B and C. Part B and part C's first step go through one start of the reader, part C's second through another."""
    b_ids, c_pairs = index["pool_b"][:B_TRIES], pairs[:C_TRIES]
    prompts = [PROMPT_B.format(title=chunks(b)["title"], text=chunks(b)["text"]) for b in b_ids]
    prompts += [PROMPT_C1.format(title_b=p["title_b"], text_b=chunks(p["b"])["text"]) for p in c_pairs]
    cache = {} if cache is None else cache
    outputs = cached_run(prompts, cache, command, QA_SCHEMA, save)
    rows_b, rows_c, first = [], [], []
    for b, raw in zip(b_ids, outputs[:len(b_ids)]):
        question, answer = synth_check(raw, chunks(b)["text"])
        counts[f"B:{'passed' if question else answer}"] += 1
        if question:
            rows_b.append({"id": f"synth_one_{b}", "source": "synth_one", "question": question, "answer": answer, "gold_answer": [b]})
    for pair, raw in zip(c_pairs, outputs[len(b_ids):]):
        question, answer = c1_check(raw, chunks(pair["b"])["text"], pair["title_b"])
        counts[f"C1:{'passed' if question else answer}"] += 1
        if question:
            first.append((pair, question, answer))
    phrases = cached_run([PROMPT_C2.format(title_a=p["title_a"], title_b=p["title_b"], text_a=chunks(p["a"])["text"]) for p, _, _ in first], cache, command, PHRASE_SCHEMA, save)
    for (pair, question, answer), raw in zip(first, phrases):
        phrase = parse_phrase(raw)
        if phrase is not None and cvset.normalize(pair["title_a"]) not in cvset.normalize(phrase):
            counts["C2:title_a_added"] += 1
        composed, answer_or_reason = compose(question, answer, raw, chunks(pair["a"])["text"], pair["title_a"], pair["title_b"])
        counts[f"C2:{'passed' if composed else answer_or_reason}"] += 1
        if composed:
            rows_c.append({"id": f"synth_two_{pair['a']}_{pair['b']}", "source": "synth_two", "question": composed, "answer": answer_or_reason,
                           "gold_answer": [pair["b"]], "gold_bridge": [pair["a"]]})
    counts.update({"B:written": len(b_ids), "C1:written": len(c_pairs), "C2:written": len(first), "C:pairs": len(pairs)})
    return rows_b, rows_c


# --- The questions --------------------------------------------------------------------------------------------------

def answer_df(chunks, answers: set) -> Counter:
    find = cvset.pattern_finder(answers)
    df: Counter = Counter()
    for chunk in chunks:
        df.update(find(cvset.normalize(chunk.get("text") or "")))
    return df


def item_of(part: str, row: dict) -> dict:
    return {"q_id": f"cv_21{part.lower()}_{sha(row['id'])[:12]}", "part": part, "source": row["source"], "question": row["question"],
            "answers": [row["answer"]], "gold_norm": [cvset.normalize(row["answer"])], "gold_answer": row["gold_answer"], "gold_bridge": row.get("gold_bridge", [])}


def choose(linked: list, rows_b: list, rows_c: list, df: Counter, taboo: set, counts: Counter, parts: dict = PARTS) -> tuple:
    """The heads of each part after the answer and question filters, and how many were usable against the card's lines."""
    def usable(row: dict, label: str) -> bool:
        if df[cvset.normalize(row["answer"])] > cvset.MAX_ANSWER_DF:
            counts[f"{label}:dropped_answer_too_common"] += 1
            return False
        if cvset.normalize(row["question"]) in taboo:
            counts[f"{label}:dropped_cv_or_sft01_question"] += 1
            return False
        return True

    items, seen, usable_counts = [], set(), {}
    for part, label, rows in [*[("A", source, [r for r in linked if r["source"] == source]) for source in SOURCES], ("B", "B", rows_b), ("C", "C", rows_c)]:
        kept = []
        for row in rows:
            key = cvset.normalize(row["question"])
            if key in seen:
                counts[f"{label}:dropped_duplicate"] += 1
            elif usable(row, label):
                seen.add(key)
                kept.append(row)
        usable_counts[label] = len(kept)
        items += [item_of(part, row) for row in kept[:parts[part]]]
    lines = {label: {"usable": n, "line": LINES["A" if label in SOURCES else label], "passes": n >= LINES["A" if label in SOURCES else label]} for label, n in usable_counts.items()}
    return items, lines


def data_check(items: list, cv_questions: set, sft_questions: set) -> dict:
    """Counted again on the items written, apart from the filters that should have made both zero."""
    return {"n_items": len(items), "by_part": dict(Counter(item["part"] for item in items)), "by_source": dict(Counter(item["source"] for item in items)),
            "cv_questions_in_items": sum(cvset.normalize(item["question"]) in cv_questions for item in items),
            "sft01_questions_in_items": sum(cvset.normalize(item["question"]) in sft_questions for item in items),
            "not_cv21_items": sum(not item["q_id"].startswith("cv_21") for item in items)}


def sft_questions_in(prompts: list, questions: set) -> set:
    """Which of the questions appear inside SFT01's training prompts."""
    find = cvset.pattern_finder(questions)
    found: set = set()
    for prompt in prompts:
        found |= find(cvset.normalize(prompt))
    return found


def gold_numbers(items: list, ids_of: dict) -> dict:
    """gold@10 for each part, and for C both chunks; numbers only."""
    found = {}
    for part in PARTS:
        mine = [item for item in items if item["part"] == part]
        if not mine:
            continue
        at = [bool(set(item["gold_answer"]) & set(ids_of[item["q_id"]])) for item in mine]
        found[part] = {"n": len(mine), "gold@10": round(sum(at) / len(mine), 4)}
        if part == "C":
            both = [a and bool(set(item["gold_bridge"]) & set(ids_of[item["q_id"]])) for a, item in zip(at, mine)]
            found[part]["gold@10_both"] = round(sum(both) / len(mine), 4)
    return found


# --- The job --------------------------------------------------------------------------------------------------------

def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def saved(pack: Path, pack_dest: Path | None, name: str):
    for folder in (pack_dest, pack):
        if folder and (Path(folder) / name).exists():
            return json.loads((Path(folder) / name).read_text(encoding="utf-8"))
    return None


def make_items(namespace: dict, cv_questions: set, sft_prompts: list, fetch_bytes, tydi_reader, awqa_reader, llm_command, work: Path, out: Path, counts: Counter,
               cache: dict | None = None, save_cache=None) -> list:
    STAGE["name"] = "部分 A の行を読む"
    rows = [*squad_rows(json.loads(fetch_bytes(JSQUAD_URL)), "jsquad", counts)]
    for url in JAQUAD_URLS:
        rows += squad_rows(json.loads(fetch_bytes(url)), "jaquad", counts)
    for name, url, reader, parse in (("tydi", TYDI_URL, tydi_reader, tydi_rows), ("awqa", AWQA_URL, awqa_reader, awqa_rows)):
        path = work / f"{name}.parquet"
        path.write_bytes(fetch_bytes(url))
        rows += parse(reader(path), counts)
        path.unlink()
    counts.update({f"{source}:parsed": n for source, n in Counter(row["source"] for row in rows).items()})
    sft_questions = sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in rows})
    taboo = cv_questions | sft_questions
    rows = head_of_each(rows, taboo, counts)
    log("部分 A の候補:", dict(Counter(row["source"] for row in rows)))

    STAGE["name"] = "全チャンクの索引"
    started = time.time()
    index = index_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]))
    log("索引: %d チャンク / %.0f s" % (len(index["title_of"]), time.time() - started))
    STAGE["name"] = "全チャンクの走査（文と題名）"
    started = time.time()
    scan = scan_corpus(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), {row["sentence"] for row in rows}, hop_titles(index["lead"]), set(index["pool_c"]))
    log("走査: %.0f s" % (time.time() - started))
    linked = link(rows, scan["postings"], counts)
    pairs = bridge_pairs(index["pool_c"], scan["named"], index, scan["title_df"])
    del scan

    STAGE["name"] = "部分 B と C の合成"
    # The official get_chunks comes with [step2.1], which needs the questions; one more pass reads the few chunks needed.
    needed = {*index["pool_b"][:B_TRIES], *(pair[key] for pair in pairs[:C_TRIES] for key in ("a", "b"))}
    chunks = {chunk["chunk_id"]: chunk for chunk in cv01_job.iter_chunks(namespace["CHUNKS_DIR"]) if chunk["chunk_id"] in needed}.__getitem__
    started = time.time()
    rows_b, rows_c = synthesize(index, pairs, chunks, counts, llm_command, cache, save_cache)
    log("合成: %.0f s" % (time.time() - started), {key: n for key, n in counts.items() if key.split(":")[0] in ("B", "C", "C1", "C2")})

    STAGE["name"] = "答えの語の数え上げ"
    candidates = [*linked, *rows_b, *rows_c]
    df = answer_df(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), {cvset.normalize(row["answer"]) for row in candidates})
    taboo |= sft_questions_in(sft_prompts, {cvset.normalize(row["question"]) for row in candidates})
    items, lines = choose(linked, rows_b, rows_c, df, taboo, counts, PARTS)
    check = data_check(items, cv_questions, sft_questions_in(sft_prompts, {cvset.normalize(item["question"]) for item in items}))
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "lines": lines})
    write_json(out / "data_check.json", check)
    failed = [label for label, line in lines.items() if not line["passes"]]
    if failed or check["cv_questions_in_items"] or check["sft01_questions_in_items"] or check["not_cv21_items"]:
        raise RuntimeError(f"engineering 失敗: 線に届かない {failed} / 照合 {check}")
    return items


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, sft01_rows: Path, fetch_bytes=cv01_job.fetch, tydi_reader=read_tydi, awqa_reader=read_awqa,
               llm_command: list | None = None, retriever: str = "ruri", reranker_factory=None, search_stub=None, count_tokens=None,
               mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    done = saved(pack, pack_dest, DONE)
    if done and done.get("rules") == RULES:
        log("問題と資料はもうある:", pack_dest)
        summary = {"complete": True, "finished_before": True, "seconds": 0}
        write_json(out / "summary.json", summary)
        mirror(final=True)
        return summary

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    cv_questions = {cvset.normalize(item["question"]) for item in cvset.select_cv03_items(prepared[0])}
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    log("照合に使う問題: CV", len(cv_questions), "問 / SFT01 の学習", len(sft_prompts), "行")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv21data", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    run_cell(namespace, cells, "step1.1 config")
    run_cell(namespace, cells, "step1.2 env-check")
    download_started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    write_json(out / "stage_download.json", {"seconds": round(time.time() - download_started), "gb": round(cv01_job.folder_gb(local_data), 1)})
    mirror()

    found = saved(pack, pack_dest, ITEMS)
    if found and found.get("rules") == RULES:
        items = found["items"]
        log("保存した問題を使う:", len(items), "問")
    else:
        counts: Counter = Counter()
        # Any bundle's cache serves: its keys hold the prompt, the model and its settings.
        cache: dict = {}
        for path in sorted(Path(pack_dest).parent.glob(f"*/{SYNTH_CACHE}")) if pack_dest else []:
            cache.update(json.loads(path.read_text(encoding="utf-8")))
        cache.update(saved(pack, pack_dest, SYNTH_CACHE) or {})
        log("保存した合成の出力:", len(cache))

        def save_cache() -> None:
            write_json(pack / SYNTH_CACHE, cache)
            mirror()

        items = make_items(namespace, cv_questions, sft_prompts, fetch_bytes, tydi_reader, awqa_reader, llm_command, work, out, counts, cache, save_cache)
        write_json(pack / ITEMS, {"rules": RULES, "items": items})
        mirror()

    STAGE["name"] = "検索"
    cv02_job.write_cv_questions(namespace, items)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, items)
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)
    namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
    reranker = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
    namespace["reranker"] = reranker
    namespace["RETRIEVERS"] = [retriever]
    contexts = {}
    for name, cv09_arm in RETRIEVAL_ARMS.items():
        STAGE["name"] = f"検索 {name}"
        arm_started = time.time()
        run_cell(namespace, {PIPELINE_CELL: retrieval_cell(cv09_arm)}, PIPELINE_CELL)
        contexts[name] = {item["q_id"]: cv02_job.ranked_ids(namespace, item["question"]) for item in items}
        log(f"検索 {name}: %.0f s" % (time.time() - arm_started))
    namespace["reranker"] = None
    reranker.model = None
    namespace["free_gpu"]()

    STAGE["name"] = "入力の長さの確認"
    run_cell(namespace, {cv02_job.GENERATION_CELL: cv02_job.arm_cell("base")}, cv02_job.GENERATION_CELL)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    spec = namespace["GENERATOR"]
    limit = spec["max_model_len"] - spec["max_new_tokens"] - TEMPLATE_MARGIN

    def render(question: str, ids: list) -> str:
        return namespace["answer_prompt"](question, [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in ids])

    counter = count_tokens or official_token_counter(namespace)
    lengths = {}
    for name in RETRIEVAL_ARMS:
        contexts[name], lengths[name] = fit_contexts(contexts[name], items, render, counter, limit)
    write_json(out / "prompt_lengths.json", {"limit": limit, **lengths})
    write_json(out / "retrieval.json", {name: gold_numbers(items, contexts[name]) for name in RETRIEVAL_ARMS})
    write_json(pack / CONTEXTS, {"questions_sha": cv02_job.questions_sha(items), **contexts})
    # Written last: its presence tells the generation job, and a later run of this one, that the pack is complete.
    write_json(pack / DONE, {"rules": RULES, "n_items": len(items), "by_part": dict(Counter(item["part"] for item in items))})
    summary = {"complete": True, "finished_before": False, "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("問題:", len(items), "問", dict(Counter(item["part"] for item in items)))
    return summary


def smoke(out: Path) -> None:
    """Dependencies, the rules on made-up rows, and one real start of the reader in its own process."""
    import ahocorasick  # noqa: F401
    import pyarrow  # noqa: F401
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if cv02_job.gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が処理を止めてしまう")
    for cv09_arm in RETRIEVAL_ARMS.values():
        retrieval_cell(cv09_arm)
    if sentence_with("題 [SEP] 前の文。甲は東京都の生まれで、のちに大阪へ移った。次の文", 10, "東京都") != cvset.normalize("甲は東京都の生まれで、のちに大阪へ移った。"):
        raise RuntimeError("合成データでの確認に失敗")
    if compose("乙の生地は", "大阪", '{"phrase":"甲の監督"}', "甲の監督は乙である。", "甲", "乙") != ("甲の監督の生地は", "大阪"):
        raise RuntimeError("合成データでの確認に失敗")
    raw = run_worker([PROMPT_B.format(title="合成の記事", text="合成の記事は、2001年に東京で作られた架空の記事である。" * 4)])
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0), "worker_parsed": parse_qa(raw[0])[0] is not None})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv21data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, sft01_rows=data_folder(data / "sft01", cv02_job.bundle_commit()), mirror_dest=destination,
        pack_dest=data / "cv21" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
