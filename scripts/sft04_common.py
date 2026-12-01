"""What SFT04's data job, training job and report share. The card is prompts/2026-11-10_SFT04.md."""
from __future__ import annotations

import json
from pathlib import Path

from sft01_common import ROWS

DATASETS = ("jsquad", "jaquad")
PARTS = ("core", "more")  # The rows every arm gets, and the ones only the larger arm gets.
CORE, MORE = (tuple(f"{name}_{part}" for name in DATASETS) for part in PARTS)
SFT_JEM = ("niilc", "awqa", "jemhopqa")
ARMS = {"sft4_1k5": (*SFT_JEM, *CORE), "sft4_3k": (*SFT_JEM, *CORE, *MORE)}
REFERENCE_OF = {arm: "sft_jem" for arm in ARMS}
ARM_LIMIT_MIN = 900  # The card: the same as SFT03's.
RUN_LIMIT_MIN = 23 * 60  # Run to the end in one go, inside Colab's longest session; checkpoints still go to Drive, so a cut session continues.
MIN_CORE = 1_000  # The card: fewer `core` rows are an engineering failure.
MIN_MORE = 750  # The card: with fewer `more` rows, sft4_3k is not trained.


def rows_for(arm: str, sft01_folder: Path, sft04_folder: Path) -> list:
    """An arm's rows: SFT01's for the sources it names, then the one-hop rows. The larger arm refuses too few `more` rows."""
    sources, found = set(ARMS[arm]), []
    for folder in (sft01_folder, sft04_folder):
        rows = (json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line)
        found += [row for row in rows if row["source"] in sources]
    n_more = sum(row["source"] in MORE for row in found)
    if sources & set(MORE) and n_more < MIN_MORE:
        raise RuntimeError(f"more が {n_more} 行で {MIN_MORE} 行に届かない。カードのとおり {arm} は学習しない")
    return found
