"""SFT22: stage 2 again, on stage 1's weights. The card is prompts/2026-11-28_SFT22.md.

SFT21's first stage (sft21_squad: the base model on SFT17's JaQuAD and JSQuAD rows) is trained and merged. Each arm here is another second
stage on those weights over sft11_more's own rows, about two hours on an A100:
  sft22_cid   the rows with the chunk id in the evidence line (SFT20's rewriting), SFT01's settings. Inference is RUN053's.
  sft22_soft  the rows as they are, at half of SFT01's learning rate (SFT13's second pass). Inference is RUN048's.
SFT21's own second stage (sft21_two) is the rows as they are with SFT01's settings: each arm differs from it in one thing.
"""
from __future__ import annotations

import sft01_common
import sft13_common
import sft20_common
import sft21_common
from sft07_common import digest, keys_of as row_keys_of

FIRST = sft21_common.FIRST  # weights/sft01/sft21_squad/: the weights every arm starts from.
FIRST_KEY_FILE = sft21_common.KEY_FILE
FIRST_EXPERIMENT = "8b1476e3bf393f87f9885637e1812f88c3a1a37435a70585c17c90eb489971eb"  # audits/sft21train_20261128T005431Z/keys_sft21_squad.json.
KEY_FILE = "sft22_key.json"  # In the arm's folder: the experiment its checkpoint and merged model belong to.
DATA = sft20_common.DATA  # Drive data/sft11/e8fd98db3d52/: sft11_more's rows.
ROWS_OF = sft20_common.ROWS_OF
ROWS_EXPERIMENT = sft20_common.ROWS_EXPERIMENT
ROW_KEYS = ("rows", "order", "prompts")
PLAIN, HALF = sft01_common.TRAIN, sft13_common.TRAIN  # SFT01's settings, and the same at half the learning rate (5e-5).
ARMS = {"sft22_cid": {"line": sft20_common.LINE, "train": PLAIN}, "sft22_soft": {"line": None, "train": HALF}}  # The arm is its folder's name: weights/sft01/<arm>/.
ARM_LIMIT_MIN, RUN_LIMIT_MIN = sft21_common.ARM_LIMIT_MIN, sft21_common.RUN_LIMIT_MIN


def spec_of(arm: str) -> dict:
    if arm not in ARMS:
        raise RuntimeError(f"知らない腕: {arm}")
    return ARMS[arm]


def rows_for(arm: str, rows: list) -> tuple:
    """The arm's rows and, when its prompts are rewritten, the counts of the rewriting (numbers only). The card's engineering failures on
    the rewriting stop in the caller, after the counts are written."""
    if spec_of(arm)["line"] is None:
        return list(rows), None
    return sft20_common.name_rows(rows)


def keys_of(rows: list, arm: str) -> dict:
    """Hashes only: the rows as they are trained, and this training's own experiment on stage 1's weights."""
    spec = spec_of(arm)
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": spec["train"], "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": FIRST_EXPERIMENT, "stage": "task", "line": spec["line"],
                                  "rows_of": ROWS_EXPERIMENT})
    return found
