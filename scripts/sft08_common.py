"""What SFT08's data job, training job, evaluation and report share. The card is prompts/2026-11-17_SFT08.md.

SFT08 trains on sft7_hint's own rows (SFT07's pack) with only the place of each prompt's target chunk changed: the rows, targets, hint
lines, questions and settings stay SFT07's. Revision 1 (before any run, the owner's decision): the target goes to a place drawn from the
CV's own distribution of the answer chunk's rank, not a uniform shuffle; the other chunks keep their order.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from sft01_common import ROWS
from sft07_common import ARMS as SFT07_ARMS, digest, keys_of  # noqa: F401  keys_of: the same keys SFT07's training checks.

ARM = "sft8_shuffle"
SFT07_ARM = "sft7_hint"
SOURCES = SFT07_ARMS[SFT07_ARM]  # niilc, awqa, jemhopqa (SFT01's rows) and awqa7_hint (SFT07's new rows with the evidence line).
SFT07_COMMIT = "62650f77b1db"  # SFT07's bundle: Drive data/sft07/<commit>/rows.jsonl, the rows sft7_hint learned.
KEY_FILE = "sft08_key.json"  # weights/sft01/sft8_shuffle/sft08_key.json: the experiment the arm's checkpoint and merged model belong to.
MANIFEST = "manifest.json"
ORDER_SALT = "sft08-order"
MAX_FAILED = 0.01  # Rows whose chunks cannot be told apart keep their order; more than this is an engineering failure.
# Revision 1: where RUN028's ten put the first chunk holding the answer, on the 316 current-CV questions (NIILC and multi) that have one in
# the ten. CV46's base arm (runs/cv46_20261117T062330Z/arms/base.json, gold_rank). CV24's template questions (99% first) are left out.
CV_RANKS = {1: 219, 2: 44, 3: 18, 4: 12, 5: 8, 6: 7, 7: 3, 8: 1, 9: 2, 10: 2}
SHARE_TOLERANCE = 0.05  # After the move, the shares at rank 1 and rank 2 must each be this close to the histogram's.
ARM_LIMIT_MIN = 900  # SFT07's.
RUN_LIMIT_MIN = 23 * 60

MATERIALS, QUESTION = "資料:\n", "\n\n質問: "
BLOCK = re.compile(r"\n\n(?=\[chunk_id=\d+\] )")
BLOCK_ID = re.compile(r"\[chunk_id=(\d+)\] ")
HINT = "\n\n手がかり: "


def split_prompt(prompt: str) -> tuple:
    """(head, chunk blocks, tail): head ends with 「資料:」, each block is one [chunk_id=N] title and text, tail holds the hint lines and the
    question. Joining head, the blocks with blank lines, and tail gives the prompt back."""
    start = prompt.index(MATERIALS) + len(MATERIALS)
    end = prompt.rindex(QUESTION)
    body = prompt[start:end]
    blocks = BLOCK.split(body)
    hint = blocks[-1].find(HINT)  # The hint lines follow the last block (the hint cell's order).
    tail = prompt[end:]
    if hint >= 0:
        blocks[-1], tail = blocks[-1][:hint], blocks[-1][hint:] + tail
    return prompt[:start], blocks, tail


def block_id(block: str) -> int | None:
    found = BLOCK_ID.match(block)
    return int(found.group(1)) if found else None


def drawn_rank(row_id: str, n_blocks: int, ranks: dict = CV_RANKS, salt: str = ORDER_SALT) -> int:
    """A rank for the row's target, drawn from the histogram by the SHA-256 of the salt and the row id (no random state). Ranks past the
    row's blocks are left out and the rest weigh as before. A later card passes its own salt (RL03: rl03-order)."""
    weights = {rank: count for rank, count in ranks.items() if rank <= n_blocks}
    total = sum(weights.values())
    point = int(hashlib.sha256(f"{salt}\n{row_id}".encode("utf-8")).hexdigest()[:16], 16) / 16 ** 16 * total
    for rank in sorted(weights):
        point -= weights[rank]
        if point < 0:
            return rank
    return max(weights)


def placed(row: dict) -> tuple:
    """The row with its target chunk moved to a drawn rank and the other chunks in their order, and what the move did (numbers only). A
    row whose blocks cannot be told apart, or whose target is not exactly one of them, keeps its prompt; the reason says why."""
    target = json.loads(row["target"])["chunk_id"]
    try:
        head, blocks, tail = split_prompt(row["prompt"])
    except ValueError:
        return row, {"reason": "no_materials"}
    ids = [block_id(block) for block in blocks]
    before = ids.index(target) + 1 if target in ids else None
    if len(blocks) < 2 or None in ids or len(set(ids)) != len(ids):
        return row, {"reason": "blocks", "before": before}
    if ids.count(target) != 1:
        return row, {"reason": "target", "before": before}
    if head + "\n\n".join(blocks) + tail != row["prompt"]:
        return row, {"reason": "round_trip", "before": before}
    after = drawn_rank(row["id"], len(blocks))
    others = [block for block in blocks if block_id(block) != target]
    moved = [*others[:after - 1], blocks[before - 1], *others[after - 1:]]
    return {**row, "prompt": head + "\n\n".join(moved) + tail}, {"reason": None, "before": before, "after": after, "n_blocks": len(blocks)}


def expected_shares(ranks: dict = CV_RANKS) -> dict:
    total = sum(ranks.values())
    return {rank: round(count / total, 4) for rank, count in ranks.items()}


def sft07_rows(sft07_folder: Path) -> list:
    """sft7_hint's rows, as SFT07's pack holds them."""
    lines = (Path(sft07_folder) / ROWS).read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, filter(None, lines)) if row["source"] in SOURCES]


def rows_for(sft08_folder: Path) -> list:
    lines = (Path(sft08_folder) / ROWS).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]
