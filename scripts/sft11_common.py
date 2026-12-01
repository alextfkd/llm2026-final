"""What SFT11's data job and training job share. The card is prompts/2026-11-25_SFT11.md.

SFT11 trains on sft10_pair's own rows and on new rows made by SFT10's rules (revision 1) from questions searched anew: SFT10 used up the
searches SFT05 had saved, so more rows need more searches. The search is SFT05's (RUN010's, hop5), the form is the evidence line's.
"""
from __future__ import annotations

import json
from pathlib import Path

import sft10_common
from sft01_common import ROWS, finished_under_rules
from sft07_common import keys_of  # noqa: F401  The same keys SFT07's and SFT10's training check.
from sft10_common import keyed  # noqa: F401

ARM = "sft11_more"
SFT10_ARM = sft10_common.ARM
FOLDER = "sft11_more"  # weights/sft01/<FOLDER>/.
KEY_FILE = "sft11_key.json"  # The experiment the folder's checkpoint and merged model belong to.
COMMON_SOURCES = sft10_common.SOURCES  # Every row sft10_pair learned from: SFT01's, SFT07's and SFT10's.
NEW_SOURCE = "awqa11_hint"
SOURCES = (*COMMON_SOURCES, NEW_SOURCE)
SFT10_DATA_COMMIT = sft10_common.DATA_COMMIT
DATA_COMMIT = None  # The bundle whose data job wrote Drive data/sft11/<commit>/. None: this bundle's own (the two jobs are built from one commit).
MANIFEST = sft10_common.MANIFEST
N_SEARCH = {"awqa_nemo": 2_000, "awqa_mx": 5_000}  # The card's new searches, by source.
YEAR_SOURCE, YEAR_FIRST = "awqa_mx", 600  # Of awqa_mx's: first the rows whose answer is a year alone and whose gold chunk writes that year with a month.
SEARCH_SALT = "sft11-search"  # The order of the rows to search: no other key of this repository.
N_NEW = 6_000
MIN_NEW_ROWS, MIN_PAIRED_ROWS = 3_000, 500  # The card's engineering failures.
FEW = sft10_common.FEW
TAGS = sft10_common.TAGS
ARM_LIMIT_MIN = 2_400  # About 15 hours on an A100 and 33 on a T4 for some 14,900 rows, in runs that continue from the checkpoint.
RUN_LIMIT_MIN = 23 * 60


def pack_folder(drive: Path, commit: str) -> Path:
    """The pack this arm trains on, finished, or nothing: never another bundle's rows by fallback (SFT10's revision 3)."""
    folder = Path(drive) / "data" / "sft11" / (DATA_COMMIT or commit)
    if not finished_under_rules(folder):
        raise RuntimeError(f"engineering 失敗: SFT11 のデータがまだない（{folder}）。データの notebook が終わってから実行する")
    return folder


def rows_for(folder: Path) -> list:
    """The arm's rows, all from SFT11's pack: sft10_pair's rows, then the new ones."""
    rows = [json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    found = [row for row in rows if row["source"] in SOURCES]
    own = sum(row["source"] == NEW_SOURCE for row in found)
    if own < MIN_NEW_ROWS:
        raise RuntimeError(f"{ARM} の新しい行が {own} 行で {MIN_NEW_ROWS} 行に届かない")
    return found
