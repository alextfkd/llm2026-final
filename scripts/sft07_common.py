"""What SFT07's data job, training jobs, evaluation and report share. The card is prompts/2026-11-14_SFT07.md."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sft01_common import DEV_SHARE, ROWS

KEY_FILE = "sft07_key.json"  # weights/sft01/<arm>/sft07_key.json: the experiment the arm's checkpoint and merged model belong to.
MANIFEST = "manifest.json"  # data/sft07/<commit>/manifest.json: each arm's keys, and the counts.

SFT_JEM = ("niilc", "awqa", "jemhopqa")  # SFT01's rows, as sft_jem learned them.
PLAIN_SOURCE, HINT_SOURCE = "awqa7", "awqa7_hint"  # The same new rows, without and with the evidence line.
ARMS = {"sft7_plain": (*SFT_JEM, PLAIN_SOURCE), "sft7_hint": (*SFT_JEM, HINT_SOURCE)}
SOURCES = ("awqa_mx", "awqa_nemo")  # SFT05's packs: AWQA01's and AWQA02's rows.
N_PER_SOURCE = 750
MIN_NEW_ROWS = 1_000  # The card: fewer is an engineering failure.
MIN_WITH_SENTENCE = 0.90
SELECT_SALT, SPLIT_SALT = "sft07", "sft07-split"  # Two keys, neither the SHA-256 of the id that SFT05 chose and split by.
SFT05_COMMIT = "e73faafbdec9"  # The bundle whose run saved the searches in Drive data/sft05/<commit>/.
ARM_LIMIT_MIN = 900  # SFT05's.
RUN_LIMIT_MIN = 23 * 60


def keyed(salt: str, row_id: str) -> str:
    return hashlib.sha256(f"{salt}\n{row_id}".encode("utf-8")).hexdigest()


def split_of(row_id: str) -> str:
    """The dev share by a key of its own."""
    return "dev" if int(keyed(SPLIT_SALT, row_id)[:8], 16) < DEV_SHARE * 16 ** 8 else "train"


def rows_for(arm: str, sft07_folder: Path) -> list:
    """An arm's rows, all from SFT07's pack (revision 1): SFT01's rows that fit, then its own new rows. Both arms hold the same ids."""
    sources = set(ARMS[arm])
    rows = (json.loads(line) for line in (Path(sft07_folder) / ROWS).read_text(encoding="utf-8").splitlines() if line)
    found = [row for row in rows if row["source"] in sources]
    own = sum(row["source"] in (PLAIN_SOURCE, HINT_SOURCE) for row in found)
    if own < MIN_NEW_ROWS:
        raise RuntimeError(f"{arm} の新しい行が {own} 行で {MIN_NEW_ROWS} 行に届かない")
    return found


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def keys_of(rows: list) -> dict:
    """Hashes only. rows: what the arm trains on (ids, splits and targets), the order SFT01's training walks, the prompts, and the
    experiment: all of them with the training settings, the token limit and the base revision. The two arms share rows and order."""
    from sft01_common import BASE_REVISION, LORA, MAX_TOKENS, TRAIN
    from sft01_train import train_order
    found = {"rows": digest(sorted((row["id"], row["split"], digest(row["target"])) for row in rows)),
             "order": digest([row["id"] for row in train_order([{"id": row["id"], "split": row["split"]} for row in rows])]),
             "prompts": digest(sorted((row["id"], digest(row["prompt"])) for row in rows))}
    found["experiment"] = digest({**found, "train": TRAIN, "lora": LORA, "max_tokens": MAX_TOKENS, "base": BASE_REVISION})
    return found
