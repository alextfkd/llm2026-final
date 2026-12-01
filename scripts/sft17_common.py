"""SFT17: JaQuAD's paragraphs as made-up tens for the answer model's training. The card is prompts/2026-11-27_SFT17.md.

No search and no corpus: a paragraph with two or three of its questions is the target, nine other paragraphs that show none of those answers
are mixed in (up to four of the same article, the rest of other articles), the ten get made-up chunk ids, and every question of the paragraph
is asked over the same ten. Every choice is a hash of ids and texts; nobody reads a row. This module is the rules; scripts/sft17_data.py runs
them on Colab.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

import cvset
from sft01_common import DEV_SHARE, target_of
from sft08_common import CV_RANKS, QUESTION, block_id, drawn_rank, split_prompt

SOURCE = "jaquad17_mix"  # The rows' source name.
NEAR_SOURCE = "jaquad17_near"  # Revision 1: the rows whose other-article paragraphs are the target's nearest by embedding.
EMBED = {"model": "cl-nagoya/ruri-v3-310m", "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3", "doc_prefix": "検索文書: ", "max_length": 512, "batch_size": 32}  # The submission's dense retriever.
JAQUAD_COMMIT = "23f5d72cc273c49b35e2d9efe0f51757aa1770bd"  # SFT04's: the training files only (CV21 holds the dev files).
JAQUAD_TRAIN_URLS = tuple(f"https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/{JAQUAD_COMMIT}/data/train/jaquad_train_{index:04d}.json" for index in range(30))
JSQUAD_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/train-v1.3.json"  # CV21's and SFT04's: the training file.
JSQUAD_SOURCE = "jsquad17_near"  # Revision 3: JSQuAD's rows, made as JaQuAD's near rows.
# Revision 3: what differs between the two datasets. sep: JSQuAD writes a paragraph as "title [SEP] text". asking_only: the dataset list says about a fifth of
# JSQuAD's questions are definitions or noun phrases, not questions; only those of a question's form are kept.
DATASETS = {"jaquad": {"urls": JAQUAD_TRAIN_URLS, "sep": None, "asking_only": False, "near_source": NEAR_SOURCE, "pack": "sft17near"},
            "jsquad": {"urls": (JSQUAD_URL,), "sep": "[SEP]", "asking_only": True, "near_source": JSQUAD_SOURCE, "pack": "sft17jsquad"}}
ASKING = re.compile(r"[？?]\s*$|か[。．]?\s*$|何|誰|だれ|どこ|いつ|どの|どれ|どちら|どんな|どう|いくつ|いくら|なぜ|何故")  # A question's form: its ending, or a question word.
MIN_WITH_SEP = 0.90  # Revision 3: fewer of JSQuAD's paragraphs with the separator means another file layout.
MAX_ANSWER_CHARS, MAX_QUESTION_CHARS = 30, 200  # Rule 1: CV21's and SFT04's.
MAX_CONTEXT_CHARS = 2_000  # Rule 4: a longer paragraph is neither a target nor mixed in.
MIN_QUESTIONS, MAX_QUESTIONS = 2, 3  # Rule 3: the questions of one ten, with different answers.
N_MATERIALS = 10
N_SAME = 4  # Rule 4: paragraphs of the target's own article, at most.
MAX_PER_OTHER_ARTICLE = 2  # Rule 4: of any other article, at most (the submission's limit for an article).
MAX_DRAWS = 2_000  # Rule 4: tries for the other articles' paragraphs before the ten is given up.
N_NEW = 4_000  # Rule 8: the rows wanted. The last ten may pass it by two.
MIN_ROWS = 2_000  # The card: fewer is an engineering failure.
N_CHUNKS = 1_003_139  # Rule 6: the made-up ids come from the corpus's range of ids.
SHARE_TOLERANCE = 0.05  # The card: the target's share at rank 1 and at rank 2, against CV_RANKS.
SELECT_SALT, PICK_SALT, ORDER_SALT, ID_SALT, SPLIT_SALT = "sft17-select", "sft17-pick", "sft17-order", "sft17-id", "sft17-split"
MANIFEST = "manifest.json"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def keyed(salt: str, *names: str) -> str:
    return sha("\n".join((salt, *names)))


def is_asking(question: str) -> bool:
    """Revision 3: the question has a question's form (it ends as one, or holds a question word)."""
    return bool(ASKING.search(question))


def read_paragraphs(payloads: list, counts: Counter, source: str = SOURCE, sep: str | None = None, asking_only: bool = False) -> list:
    """Rule 1: every paragraph with its article's title and its usable questions (the first answer of each, stripped, short, and written in
    the paragraph as it is). A paragraph without text or title, or the second of the same title and text, is left out. Revision 3: with sep,
    the text is what follows the separator (JSQuAD's "title [SEP] text"), and with asking_only, a question not of a question's form is left out."""
    found, seen = [], set()
    for payload in payloads:
        for article in payload.get("data", []):
            counts["articles_read"] += 1
            for paragraph in article.get("paragraphs", []):
                counts["paragraphs_read"] += 1
                title, context = article.get("title") or paragraph.get("title"), paragraph.get("context")
                if sep and isinstance(context, str):
                    if sep in context:
                        head, context = (part.strip() for part in context.split(sep, 1))
                        title = title if isinstance(title, str) and title.strip() else head
                        counts["paragraphs_with_sep"] += 1
                    else:
                        counts["paragraphs_without_sep"] += 1
                if not isinstance(title, str) or not title.strip() or not isinstance(context, str) or not context.strip():
                    counts["paragraphs_dropped_not_text"] += 1
                    continue
                key = sha(f"{title}\n{context}")
                if key in seen:
                    counts["paragraphs_dropped_duplicate"] += 1
                    continue
                seen.add(key)
                qas = []
                for qa in paragraph.get("qas", []):
                    counts["questions_read"] += 1
                    answers = qa.get("answers") or []
                    if not answers or qa.get("is_impossible"):
                        counts["questions_dropped_no_answer"] += 1
                        continue
                    question, answer = qa.get("question"), answers[0].get("text")
                    if not isinstance(question, str) or not isinstance(answer, str):
                        counts["questions_dropped_not_text"] += 1
                        continue
                    answer = answer.strip()
                    if not 1 <= len(cvset.normalize(answer)) <= MAX_ANSWER_CHARS or not 1 <= len(question) <= MAX_QUESTION_CHARS:
                        counts["questions_dropped_length"] += 1
                        continue
                    if answer not in context:
                        counts["questions_dropped_answer_not_in_context"] += 1
                        continue
                    if asking_only and not is_asking(question):
                        counts["questions_dropped_not_asking"] += 1
                        continue
                    row_id = sha(f"{qa.get('id')}\n{question}\n{answer}")[:16]
                    qas.append({"id": f"{source}_{row_id}", "question": question, "answer": answer})
                found.append({"key": key, "title": title, "context": context, "norm": cvset.normalize(context), "qas": qas})
    counts["paragraphs_kept"] = len(found)
    return found


def without_seen(paragraphs: list, taboo: set, counts: Counter) -> list:
    """Rule 2: no question of a CV, and each question once (the first in the files' order). The paragraphs stay, with fewer questions."""
    kept, seen = [], set()
    for paragraph in paragraphs:
        qas = []
        for qa in paragraph["qas"]:
            question = cvset.normalize(qa["question"])
            if question in taboo:
                counts["questions_dropped_cv"] += 1
            elif question in seen:
                counts["questions_dropped_duplicate"] += 1
            else:
                seen.add(question)
                qas.append(qa)
        kept.append({**paragraph, "qas": qas})
    counts["questions_kept"] = sum(len(paragraph["qas"]) for paragraph in kept)
    return kept


def chosen_questions(paragraph: dict) -> list:
    """Rule 3: up to MAX_QUESTIONS questions whose answers differ, in the order of the hashes of their ids. The hash is of the id as the
    first pack writes it, so the near rows (revision 1) ask the same questions in the same order."""
    found, answers = [], set()
    for qa in sorted(paragraph["qas"], key=lambda qa: keyed(SELECT_SALT, f"{SOURCE}_{qa['id'].rsplit('_', 1)[-1]}")):
        answer = cvset.normalize(qa["answer"])
        if answer in answers:
            continue
        answers.add(answer)
        found.append(qa)
        if len(found) == MAX_QUESTIONS:
            break
    return found


def distractors(host: dict, answers: list, by_title: dict, pool: list, nearest=None) -> list | None:
    """Rule 4: nine other paragraphs, none of which shows any of the host's answers: up to N_SAME of the host's article, then other articles'
    (two of one article at most). By hashes of the keys, or, when nearest is given (revision 1), the other articles' paragraphs in that
    order: the host's nearest first. None when nine cannot be found."""
    texts = {host["norm"]}

    def allowed(paragraph: dict) -> bool:
        return paragraph["norm"] not in texts and not any(answer in paragraph["norm"] for answer in answers)

    found = []
    for paragraph in sorted(by_title[host["title"]], key=lambda paragraph: keyed(PICK_SALT, host["key"], paragraph["key"])):
        if len(found) == N_SAME:
            break
        if allowed(paragraph):
            texts.add(paragraph["norm"])
            found.append(paragraph)
    per_title: Counter = Counter()
    drawn = nearest if nearest is not None else (pool[int(keyed(PICK_SALT, host["key"], str(draw))[:12], 16) % len(pool)] for draw in range(MAX_DRAWS))
    for paragraph in drawn:
        if len(found) == N_MATERIALS - 1:
            break
        if paragraph["title"] == host["title"] or per_title[paragraph["title"]] >= MAX_PER_OTHER_ARTICLE or not allowed(paragraph):
            continue
        texts.add(paragraph["norm"])
        per_title[paragraph["title"]] += 1
        found.append(paragraph)
    return found if len(found) == N_MATERIALS - 1 else None


def ten_of(host: dict, others: list, score=None) -> tuple:
    """Rules 5 and 6: the host at a rank drawn from the CV's histogram, the others in the order of their hashes (or, revision 1, the nearest
    to the host first when score gives each key's nearness), and ten different made-up chunk ids from the corpus's range. Returns (contexts,
    the host's id, the host's rank)."""
    rank = drawn_rank(host["key"], len(others) + 1, CV_RANKS, ORDER_SALT)
    rest = sorted(others, key=lambda paragraph: keyed(ORDER_SALT, host["key"], paragraph["key"]))
    if score is not None:
        rest = sorted(rest, key=lambda paragraph: -score[paragraph["key"]])  # Stable: equal scores keep the hashes' order.
    placed = [*rest[:rank - 1], host, *rest[rank - 1:]]
    ids, draw = [], 0
    while len(ids) < len(placed):
        chunk_id = int(keyed(ID_SALT, host["key"], str(draw))[:12], 16) % N_CHUNKS
        draw += 1
        if chunk_id not in ids:
            ids.append(chunk_id)
    contexts = [{"chunk_id": chunk_id, "title": paragraph["title"], "text": paragraph["context"]} for chunk_id, paragraph in zip(ids, placed, strict=True)]
    return contexts, ids[rank - 1], rank


def split_of_ten(key: str) -> str:
    """Rule 10: the dev share by the ten, so every row of a ten is on one side."""
    return "dev" if int(keyed(SPLIT_SALT, key)[:8], 16) < DEV_SHARE * 16 ** 8 else "train"


def pool_of(paragraphs: list) -> list:
    """Rule 4: the paragraphs that may be a target or be mixed in."""
    return [paragraph for paragraph in paragraphs if len(paragraph["context"]) <= MAX_CONTEXT_CHARS]


def build(paragraphs: list, answer_prompt, counts: Counter, n_new: int = N_NEW, neighbors=None, source: str = SOURCE) -> tuple:
    """Rules 3 to 8: the tens in the order of the hashes of their paragraphs, until the rows reach n_new. Returns the rows and, for each ten,
    its key, its rows' ids and numbers about it. neighbors (revision 1): for a host of the pool, the pool's paragraphs nearest first and
    each key's nearness; the other articles' paragraphs then come from that order and the ten is ordered by nearness."""
    pool = pool_of(paragraphs)
    counts["paragraphs_dropped_long"] = len(paragraphs) - len(pool)
    by_title = defaultdict(list)
    for paragraph in pool:
        by_title[paragraph["title"]].append(paragraph)
    counts["articles_in_pool"] = len(by_title)
    rows, tens = [], []
    for host in sorted(pool, key=lambda paragraph: keyed(SELECT_SALT, paragraph["key"])):
        if len(rows) >= n_new:
            break
        questions = chosen_questions(host)
        if len(questions) < MIN_QUESTIONS:
            counts["hosts_skipped_few_questions"] += 1
            continue
        nearest, score = neighbors(host) if neighbors is not None else (None, None)
        others = distractors(host, [cvset.normalize(qa["answer"]) for qa in questions], by_title, pool, nearest) if len(pool) >= N_MATERIALS else None
        if others is None:
            counts["hosts_dropped_no_distractors"] += 1
            continue
        contexts, gold, rank = ten_of(host, others, score)
        split = split_of_ten(host["key"])
        made = [{"id": qa["id"], "source": source, "split": split, "prompt": answer_prompt(qa["question"], contexts), "target": target_of(qa["answer"], gold)} for qa in questions]
        rows += made
        tens.append({"key": host["key"], "ids": [row["id"] for row in made], "rank": rank, "n_same": sum(paragraph["title"] == host["title"] for paragraph in others),
                     "context_chars": [len(context["text"]) for context in contexts],
                     **({"nearness": [round(float(score[paragraph["key"]]), 4) for paragraph in others if paragraph["title"] != host["title"]]} if score is not None else {})})
    counts["tens_built"] = len(tens)
    return rows, tens


def fitting(rows: list, tens: list, length_of: dict, max_tokens: int, counts: Counter) -> tuple:
    """Rule 9: a ten stays only when every row of it fits the training's limit."""
    over = {ten["key"] for ten in tens if any(length_of[row_id] > max_tokens for row_id in ten["ids"])}
    counts["tens_dropped_long"] = len(over)
    kept = [ten for ten in tens if ten["key"] not in over]
    ids = {row_id for ten in kept for row_id in ten["ids"]}
    return [row for row in rows if row["id"] in ids], kept


def shape_of(rows: list, tens: list, length_of: dict) -> dict:
    """Numbers only: how the tens and the rows came out."""
    chars = [n for ten in tens for n in ten["context_chars"]]
    prompts = [len(row["prompt"]) for row in rows]
    tokens = [length_of[row["id"]] for row in rows]
    mean = lambda values: round(sum(values) / len(values), 1) if values else None  # noqa: E731
    near = [value for ten in tens for value in ten.get("nearness", [])]
    nearness = {"nearness_other_articles": {"n": len(near), "mean": round(sum(near) / len(near), 4), "min": min(near), "max": max(near),
                                            "share_at_least_0.8": round(sum(value >= 0.8 for value in near) / len(near), 4)}} if near else {}
    return {**nearness, "n_rows": len(rows), "n_tens": len(tens), "by_split": dict(sorted(Counter(row["split"] for row in rows).items())),
            "questions_per_ten": {str(n): count for n, count in sorted(Counter(len(ten["ids"]) for ten in tens).items())},
            "same_article_mixed": {str(n): count for n, count in sorted(Counter(ten["n_same"] for ten in tens).items())},
            "target_rank": {str(rank): count for rank, count in sorted(Counter(ten["rank"] for ten in tens).items())},
            "context_chars": {"mean": mean(chars), "max": max(chars, default=None)}, "prompt_chars": {"mean": mean(prompts), "max": max(prompts, default=None)},
            "tokens": {"mean": mean(tokens), "max": max(tokens, default=None)}}


def text_of(block: str) -> str:
    """A material's text: what follows its first line ([chunk_id=N] and the title)."""
    return block.split("\n", 1)[1] if "\n" in block else ""


def data_check(rows: list, tens: list, taboo: set, min_rows: int = MIN_ROWS) -> dict:
    """The card's engineering failures, counted again on the rows as written (from their prompts and targets, not from the builder's notes)."""
    by_id = {row["id"]: row for row in rows}
    bad = Counter()
    questions = Counter()
    for row in rows:
        target = json.loads(row["target"])
        try:
            head, blocks, tail = split_prompt(row["prompt"])
        except ValueError:
            bad["rows_unreadable"] += 1
            continue
        ids = [block_id(block) for block in blocks]
        question = tail[tail.rindex(QUESTION) + len(QUESTION):]
        questions[cvset.normalize(question)] += 1
        if len(blocks) != N_MATERIALS or None in ids or len(set(ids)) != len(ids):
            bad["rows_not_ten_distinct_ids"] += 1
        if ids.count(target["chunk_id"]) != 1:
            bad["rows_target_not_once"] += 1
            continue
        if tail != QUESTION + question or head + "\n\n".join(blocks) + tail != row["prompt"]:
            bad["rows_with_extra_lines"] += 1
        answer = cvset.normalize(target["answer"])
        place = ids.index(target["chunk_id"])
        if target["answer"] not in text_of(blocks[place]):
            bad["rows_answer_not_in_target"] += 1
        if any(answer in cvset.normalize(text_of(block)) for index, block in enumerate(blocks) if index != place):
            bad["rows_answer_in_another_material"] += 1
        if cvset.normalize(question) in taboo:
            bad["rows_cv_question"] += 1
    for ten in tens:
        found = [by_id[row_id] for row_id in ten["ids"] if row_id in by_id]
        materials = {row["prompt"][:row["prompt"].rindex(QUESTION)] for row in found}
        if len(found) != len(ten["ids"]) or len(materials) != 1 or len({row["split"] for row in found}) != 1 or len({row["target"] for row in found}) != len(found):
            bad["tens_not_one_ten"] += 1
    in_tens = Counter(row_id for ten in tens for row_id in ten["ids"])
    bad["rows_not_in_one_ten"] = sum(in_tens[row["id"]] != 1 for row in rows)
    bad["duplicate_ids"] = len(rows) - len(by_id)
    bad["duplicate_questions"] = sum(count - 1 for count in questions.values())
    total = sum(CV_RANKS.values())
    shares = {rank: round(sum(ten["rank"] == rank for ten in tens) / max(len(tens), 1), 4) for rank in (1, 2)}
    wanted = {rank: round(CV_RANKS[rank] / total, 4) for rank in (1, 2)}
    failures = {name: count for name, count in sorted(bad.items()) if count}
    return {"n_rows": len(rows), "n_tens": len(tens), "min_rows": min_rows, "passes_min_rows": len(rows) >= min_rows, "failures": failures,
            "rank_share": {str(rank): share for rank, share in shares.items()}, "rank_share_wanted": {str(rank): share for rank, share in wanted.items()},
            "passes_rank_share": all(abs(shares[rank] - wanted[rank]) <= SHARE_TOLERANCE for rank in (1, 2)),
            "passes": not failures and len(rows) >= min_rows and all(abs(shares[rank] - wanted[rank]) <= SHARE_TOLERANCE for rank in (1, 2))}


def neighbors_from(vectors, pool: list):
    """Revision 1: for a host of the pool, the pool's paragraphs nearest first (by the inner product of unit vectors, ties by key) and each
    key's nearness. vectors[i] is pool[i]'s."""
    import numpy as np
    index = {paragraph["key"]: i for i, paragraph in enumerate(pool)}
    keys = [paragraph["key"] for paragraph in pool]
    order_of_keys = np.argsort(np.array(keys))  # A fixed tie-break: the keys' own order.
    place = np.empty(len(keys), dtype=np.int64)
    place[order_of_keys] = np.arange(len(keys))

    def neighbors(host: dict) -> tuple:
        scores = vectors @ vectors[index[host["key"]]]
        ranked = np.lexsort((place, -scores))
        return (pool[i] for i in ranked if i != index[host["key"]]), {keys[i]: float(scores[i]) for i in range(len(keys))}

    return neighbors
