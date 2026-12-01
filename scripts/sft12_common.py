"""What SFT12's data job and training job share. The card is prompts/2026-11-26_SFT12.md.

SFT12 folds the questions the CV holds out (JEMHopQA's 300 and NIILC's 200) into the answer model's training rows, made as SFT01 made its
rows of those two sources. One pack holds two arms: sft12_fold (sft10_pair's rows and the new ones) and sft12_fold11 (sft11_more's rows
and the new ones). A model trained on them cannot be measured on those 500 questions any more; CV24's 168 stay outside.
"""
from __future__ import annotations

import json
from pathlib import Path

import sft10_common
import sft11_common
from sft01_common import ROWS, finished_under_rules
from sft07_common import keys_of  # noqa: F401  The same keys SFT07's, SFT10's and SFT11's training check.

NEW_SOURCE_OF = {"jemhopqa": "jem12_fold", "niilc": "niilc12_fold"}  # SFT01's source of a held-out question, and the name its row carries here.
NEW_SOURCES = tuple(NEW_SOURCE_OF.values())
# The arm, the model whose rows it keeps, and those rows' sources. The arm's name is also its folder: weights/sft01/<arm>/.
ARMS = {"sft12_fold": {"base": sft10_common.ARM, "sources": (*sft10_common.SOURCES, *NEW_SOURCES)},
        "sft12_fold11": {"base": sft11_common.ARM, "sources": (*sft11_common.SOURCES, *NEW_SOURCES)}}
MAIN_ARM = "sft12_fold"
KEY_FILE = "sft12_key.json"  # In each arm's folder: the experiment its checkpoint and merged model belong to.
SFT10_DATA_COMMIT = sft10_common.DATA_COMMIT
SFT11_DATA_COMMIT = "e8fd98db3d52"  # Drive data/sft11/<commit>/: sft11data_20261125T134251Z's rows (14,876; sft10_pair's 8,876 among them).
DATA_COMMIT = None  # The bundle whose data job wrote Drive data/sft12/<commit>/. None: this bundle's own (the jobs are built from one commit).
MANIFEST = sft10_common.MANIFEST
MIN_NEW_ROWS, MIN_JEM_ROWS = 300, 200  # The card's engineering failures.
ARM_LIMIT_MIN = 2_400  # sft12_fold11 is about 16 hours on an A100 and 36 on a T4, in runs that continue from the checkpoint.
RUN_LIMIT_MIN = 23 * 60


def pinned_pack(drive: Path, name: str, commit: str) -> Path:
    """An earlier data job's pack, finished, or nothing."""
    folder = Path(drive) / "data" / name / commit
    if not finished_under_rules(folder):
        raise RuntimeError(f"engineering 失敗: {name} のデータがない（{folder}）")
    return folder


def pack_folder(drive: Path, commit: str) -> Path:
    """The pack the arms train on, finished, or nothing: never another bundle's rows by fallback (SFT10's revision 3)."""
    folder = Path(drive) / "data" / "sft12" / (DATA_COMMIT or commit)
    if not finished_under_rules(folder):
        raise RuntimeError(f"engineering 失敗: SFT12 のデータがまだない（{folder}）。データの notebook が終わってから実行する")
    return folder


def rows_of(rows: list, arm: str) -> list:
    """The arm's rows among the pack's, in the pack's order: its base model's rows, then the new ones."""
    sources = set(ARMS[arm]["sources"])
    return [row for row in rows if row["source"] in sources]


def rows_for(folder: Path, arm: str) -> list:
    rows = [json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    found = rows_of(rows, arm)
    own = sum(row["source"] in NEW_SOURCES for row in found)
    if own < MIN_NEW_ROWS:
        raise RuntimeError(f"{arm} の新しい行が {own} 行で {MIN_NEW_ROWS} 行に届かない")
    return found
