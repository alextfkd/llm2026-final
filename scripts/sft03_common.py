"""What SFT03's data job, training job and report share. The card is prompts/2026-11-09_SFT03.md."""
from __future__ import annotations

import json
from pathlib import Path

from sft01_common import ROWS

CORE, MORE = "multi_core", "multi_more"  # The rows made by rule: all arms' and only the larger arm's.
SFT_JEM = ("niilc", "awqa", "jemhopqa")
ARMS = {"sft3_1k": (*SFT_JEM, CORE), "sft3_3k": (*SFT_JEM, CORE, MORE)}
REFERENCE_OF = {arm: "sft_jem" for arm in ARMS}
ARM_LIMIT_MIN = 900  # The card: an arm has more rows than SFT02's.
RUN_LIMIT_MIN = 23 * 60  # Run to the end in one go, inside Colab's longest session; checkpoints still go to Drive, so a cut session continues.


def rows_for(arm: str, sft01_folder: Path, sft03_folder: Path) -> list:
    """An arm's rows: SFT01's for the sources it names, then the ones made by rule."""
    sources, found = set(ARMS[arm]), []
    for folder in (sft01_folder, sft03_folder):
        rows = (json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line)
        found += [row for row in rows if row["source"] in sources]
    return found
