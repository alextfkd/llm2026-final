"""What SFT09's data job, training job, evaluation and report share. The card is prompts/2026-11-19_SFT09.md.

SFT09 trains on sft7_hint's own rows (SFT07's pack: the same ids, splits, targets and order) with each prompt's materials and evidence line
built as RUN034 builds them: the ten of RUN034's search (PAIR01's base arm) and RUN031's evidence sentence, which only questions whose query
generation model's question passed its checks get, chosen by that question. A row whose target chunk is not among the new ten gets it at a
rank its id draws from the CV's histogram (SFT08's revision 1), in place of the lowest; a JEMHopQA row's contexts written from its derivations
go back in by SFT01's rule (sft01_data.pseudo_contexts).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from sft01_common import PSEUDO_ID_START, ROWS
from sft07_common import ARMS as SFT07_ARMS, digest, keys_of  # noqa: F401  keys_of: the same keys SFT07's training checks.
from sft08_common import CV_RANKS, QUESTION, SFT07_COMMIT, drawn_rank, split_prompt  # noqa: F401

ARM = "sft9_search"
SFT07_ARM = "sft7_hint"
SOURCES = SFT07_ARMS[SFT07_ARM]  # niilc, awqa, jemhopqa (SFT01's rows) and awqa7_hint (SFT07's new rows with the evidence line).
KEY_FILE = "sft09_key.json"  # weights/sft01/sft9_search/sft09_key.json: the experiment the arm's checkpoint and merged model belong to.
MANIFEST = "manifest.json"
ORDER_SALT = "sft09-order"
EVIDENCE_VALUES = {"EVIDENCE_SENTENCE": True, "EVIDENCE_SCOPE": "passed"}  # RUN031's [step5.1]; the ten do not change.
EVIDENCE_LINE = "\n\n手がかり: 次の文に答えが書かれているかもしれません。「"  # The [step7.1] hint cell's evidence_hint, as it follows the materials.
HINT_START = "\n\n手がかり: "
TEN = 10
# The card's engineering lines. round_trip: rows read back exactly; reproduced: CV24's composed questions whose ten match CV35's; the rest are
# shares of rows (inserted: of the rows that are not JEMHopQA's; sentence_differs: of the passed rows whose ten stayed as searched).
LINES = {"round_trip": 0.99, "reproduced": 0.95, "max_inserted": 0.50, "max_kept_old": 0.01, "max_sentence_differs": 0.01}
EXPECTED = {"reproduced_n": 168}
BATCH = 250  # Rows per saved batch of the search: a cut VM loses at most this many.
ARM_LIMIT_MIN = 900  # SFT07's.
RUN_LIMIT_MIN = 23 * 60
Q_PREFIX = "cv_sft09_"  # The official [step2.1] runs only questions whose q_id starts with cv_ (cv02_job.check_only_cv_questions).
BLOCK_HEAD = re.compile(r"\[chunk_id=(\d+)\] ([^\n]*)\n")


def row_key(row: dict) -> str:
    return f"{row['source']}\t{row['id']}"


def q_id_of(question: str) -> str:
    return Q_PREFIX + hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_prompt(prompt: str) -> dict | None:
    """The question, the contexts and the evidence sentence of an SFT07 prompt, or None when it cannot be read this way. Whether the parts
    give the prompt back is the caller's check (the data job builds it again with the hint cell)."""
    try:
        _, blocks, tail = split_prompt(prompt)
    except ValueError:
        return None
    contexts = []
    for block in blocks:
        found = BLOCK_HEAD.match(block)
        if found is None:
            return None
        contexts.append({"chunk_id": int(found.group(1)), "title": found.group(2), "text": block[found.end():]})
    end = tail.rindex(QUESTION)
    hints, question = tail[:end], tail[end + len(QUESTION):]
    sentence = None
    if hints:
        if not (hints.startswith(EVIDENCE_LINE) and hints.endswith("」")) or hints.count(HINT_START) != 1:
            return None
        sentence = hints[len(EVIDENCE_LINE):-1]
    if not question or not contexts:
        return None
    return {"question": question, "contexts": contexts, "sentence": sentence}


def pseudo_of(contexts: list) -> list:
    """The contexts SFT01 wrote from a JEMHopQA row's derivations (their ids start at PSEUDO_ID_START), in the order of their ids."""
    return sorted((c for c in contexts if c["chunk_id"] >= PSEUDO_ID_START), key=lambda c: c["chunk_id"])


def pseudo_placed(row_id: str, contexts: list, pseudo: list) -> list:
    """SFT01's rule with the pseudo contexts already written: as many of the lowest go, and each pseudo context goes in at the place the
    row id and its index pick (sft01_data.pseudo_contexts)."""
    placed = list(contexts[:max(0, len(contexts) - len(pseudo))])
    for index, context in enumerate(pseudo):
        placed.insert(int(sha(f"{row_id}\n{index}")[:8], 16) % (len(placed) + 1), context)
    return placed


def materials(row_id: str, target: dict | None, searched: list, pseudo: list) -> tuple:
    """(contexts, info): the new ten as the row shows them. A JEMHopQA row (pseudo) gets its pseudo contexts back by SFT01's rule; any other
    row keeps the ten when they hold its target, or gets the target at a drawn rank in place of the lowest. info holds numbers only."""
    if pseudo:
        return pseudo_placed(row_id, searched, pseudo), {"kind": "pseudo", "found_rank": None, "inserted_at": None}
    ids = [c["chunk_id"] for c in searched]
    if target["chunk_id"] in ids:
        return list(searched), {"kind": "found", "found_rank": ids.index(target["chunk_id"]) + 1, "inserted_at": None}
    others = list(searched[:TEN - 1]) if len(searched) >= TEN else list(searched)
    rank = drawn_rank(row_id, len(others) + 1, CV_RANKS, ORDER_SALT)
    return [*others[:rank - 1], target, *others[rank - 1:]], {"kind": "inserted", "found_rank": None, "inserted_at": rank}


def problems_of(check: dict, expected: dict = EXPECTED) -> list:
    """The card's data lines that the data job's record misses, by name (the job stops on any; the report reads them again)."""
    reproduction = check.get("reproduction") or {}
    tests = (("round_trip", (check.get("share_round_trip") or 0) >= LINES["round_trip"]),
             ("reproduced", reproduction.get("n") == expected["reproduced_n"] and (reproduction.get("share") or 0) >= LINES["reproduced"]),
             ("inserted", check.get("share_inserted") is not None and check["share_inserted"] <= LINES["max_inserted"]),
             ("kept_old", (check.get("share_kept_old") or 0) <= LINES["max_kept_old"]),
             ("sentence_differs", (check.get("share_sentence_differs") or 0) <= LINES["max_sentence_differs"]),
             ("same_rows_as_sft07", bool(check.get("same_rows_as_sft07"))), ("same_order_as_sft07", bool(check.get("same_order_as_sft07"))),
             ("prompts_differ_from_sft07", bool(check.get("prompts_differ_from_sft07"))))
    return [name for name, ok in tests if not ok]


def rows_for(sft09_folder: Path) -> list:
    lines = (Path(sft09_folder) / ROWS).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]
