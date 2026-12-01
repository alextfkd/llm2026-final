#!/usr/bin/env python3
"""Upload SFT21's first stage (sft21_squad) to Hugging Face: scripts/hfupload_job.py as it is, with this arm added to its tables.
Runs on Colab (CPU) from a bundle; the owner runs it.

Usage (from the generated notebook):
    python scripts/hfupload21_job.py --arm sft21_squad --out {OUT}
    python scripts/hfupload21_job.py --arm sft21_squad --smoke --out {OUT}/smoke

The card is prompts/2026-12-01_HFPUB.md. sft21_squad is the base model trained on SFT17's JaQuAD and JSQuAD rows: the weights the answer
model of the final submission (sft22_cid) was trained from, and no model of any submission itself. It was never uploaded (SFT21 sent only
its second stage); it goes up after the course's deadline so that the second stage can be trained again by someone else. The two
submitted models' repositories are not touched. The arm is added here, not in hfupload_job.py, so that file stays as the earlier uploads
ran it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hfupload_job  # noqa: E402
import cv01_job  # noqa: E402
from sft21_common import FIRST, JAQUAD_SOURCE, JSQUAD_SOURCE  # noqa: E402

CARD = "HFPUB"
TRAINED_FROM_IT = "sft22_cid"  # The submission's answer model.
PURPOSE = ("It is an intermediate model, the first of two training stages: reading comprehension over sets of ten passages, one of which holds the answer. "
           f"{hfupload_job.repo_name(TRAINED_FROM_IT)} was trained from these weights. It answered no question of any submission itself.\n\n")


def register() -> None:
    if FIRST in hfupload_job.ARMS and hfupload_job.CARD_OF.get(FIRST) != CARD:
        raise RuntimeError(f"engineering 失敗: {FIRST} は別のカードの腕としてもう登録されている")
    hfupload_job.ARMS[FIRST] = (JAQUAD_SOURCE, JSQUAD_SOURCE)
    hfupload_job.CARD_OF[FIRST] = CARD
    hfupload_job.PURPOSE[FIRST] = PURPOSE


register()

if __name__ == "__main__":
    cv01_job.exit_now(hfupload_job.main)
