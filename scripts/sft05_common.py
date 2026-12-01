"""What SFT05's data job, training job and report share. The card is prompts/2026-11-10_SFT05.md."""
from __future__ import annotations

import json
from pathlib import Path

from sft01_common import ROWS

SOURCES = ("awqa_mx", "awqa_nemo")  # AWQA01's rows (Swallow-MX's questions) and AWQA02's (Nemotron-4 340B's).
SFT_JEM = ("niilc", "awqa", "jemhopqa")
ARMS = {"sft5_mx": (*SFT_JEM, "awqa_mx"), "sft5_nemo": (*SFT_JEM, "awqa_nemo")}
REFERENCE_OF = {arm: "sft_jem" for arm in ARMS}
PAIR = ("sft5_nemo", "sft5_mx")  # The card's main comparison: the first minus the second.
ARM_LIMIT_MIN = 900  # The card: the same as SFT03's and SFT04's.
RUN_LIMIT_MIN = 23 * 60  # Run to the end in one go, inside Colab's longest session; checkpoints still go to Drive, so a cut session continues.
N_ROWS = 1_500  # The card: each arm gets this many rows of its own source, or fewer when either source keeps fewer.
MIN_ROWS = 1_000  # The card: fewer is an engineering failure.


def rows_for(arm: str, sft01_folder: Path, sft05_folder: Path) -> list:
    """An arm's rows: SFT01's for the sources it names, then its own source's rows."""
    sources, found = set(ARMS[arm]), []
    for folder in (sft01_folder, sft05_folder):
        rows = (json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line)
        found += [row for row in rows if row["source"] in sources]
    own = sum(row["source"] in SOURCES for row in found)
    if own < MIN_ROWS:
        raise RuntimeError(f"{arm} の行が {own} 行で {MIN_ROWS} 行に届かない")
    return found
