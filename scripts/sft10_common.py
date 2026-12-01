"""What SFT10's data job and training job share. The card is prompts/2026-11-24_SFT10.md.

SFT10 trains on sft7_hint's own rows and on new rows in the same form (the saved ten of SFT05's search and RUN031's evidence line): the
searched questions SFT07 left unused (hosts), and unsearched questions put on a host's ten when it holds their gold chunk (riders). A ten with
two answers or more teaches the reader to choose a value by the question; rows are tagged by rule for the three failures the owner named.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sft01_common import DEV_SHARE, ROWS, finished_under_rules
from sft07_common import ARMS as SFT07_ARMS, HINT_SOURCE, digest, keys_of  # noqa: F401  keys_of: the same keys SFT07's training checks.
from sft08_common import SFT07_COMMIT  # noqa: F401

ARM = "sft10_pair"
SFT07_ARM = "sft7_hint"
COMMON_SOURCES = SFT07_ARMS[SFT07_ARM]  # niilc, awqa, jemhopqa (SFT01's rows) and awqa7_hint (SFT07's new rows with the evidence line).
NEW_SOURCE = "awqa10_hint"
SOURCES = (*COMMON_SOURCES, NEW_SOURCE)
KEY_FILE = "sft10_key.json"  # weights/sft01/sft10_pair/sft10_key.json: the experiment the arm's checkpoint and merged model belong to.
DATA_COMMIT = "a80740346d77"  # The bundle whose data job writes Drive data/sft10/<commit>/ (revision 1's; the evaluation is a later bundle).
MANIFEST = "manifest.json"
FOLDER = "sft10_pair_r1"  # weights/sft01/<FOLDER>/: revision 1's rows. weights/sft01/sft10_pair/ holds the stopped run on the first rows (sft10train_20261124T073511Z).
SELECT_SALT, SPLIT_SALT, HOST_SALT = "sft10", "sft10-split", "sft10-host"  # The order of rows, the dev share of tens, and which host a rider takes.
N_NEW = 6_000
MIN_NEW_ROWS, MIN_PAIRED_ROWS = 2_000, 500  # The card's engineering failures.
FEW = 200  # A tag on fewer rows is written as "few"; the training goes on.
TAGS = ("same_type", "type_shift", "grain_pair", "year_only", "echo")
NAME_TYPES = ("place", "title", "other")  # CV48's types an echoed phrase of the question could pass for.
GRAIN_RELATIONS = ("finer", "coarser")  # SUB02's relations between two dates that agree but differ in grain.
ARM_LIMIT_MIN = 1_800  # Revision 2: a T4 needs about 22 hours for some 9,500 rows (sft7_hint: 3,517 rows in 29,723 s), in runs that continue from the checkpoint. SFT07's was 900.
RUN_LIMIT_MIN = 23 * 60


def keyed(salt: str, name: str) -> str:
    return hashlib.sha256(f"{salt}\n{name}".encode("utf-8")).hexdigest()


def split_of_host(host_id: str) -> str:
    """The dev share by the ten, so every row of a ten is on one side."""
    return "dev" if int(keyed(SPLIT_SALT, host_id)[:8], 16) < DEV_SHARE * 16 ** 8 else "train"


def pinned_rows(drive: Path) -> Path:
    """Revision 1's pack, finished, or nothing: a later bundle must never fall back to the first run's rows, which are still on Drive."""
    folder = Path(drive) / "data" / "sft10" / DATA_COMMIT
    if not finished_under_rules(folder):
        raise RuntimeError(f"engineering 失敗: 改訂 1 のデータがまだない（{folder}）。261 が終わってから実行する")
    return folder


def rows_for(folder: Path) -> list:
    """The arm's rows, all from SFT10's pack: sft7_hint's rows, then the new ones."""
    rows = [json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    found = [row for row in rows if row["source"] in SOURCES]
    own = sum(row["source"] == NEW_SOURCE for row in found)
    if own < MIN_NEW_ROWS:
        raise RuntimeError(f"{ARM} の新しい行が {own} 行で {MIN_NEW_ROWS} 行に届かない")
    return found
