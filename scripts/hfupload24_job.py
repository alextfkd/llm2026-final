#!/usr/bin/env python3
"""Upload SFT24's merged model (sft_hop8) to Hugging Face: scripts/hfupload_job.py as it is, with this arm added to its tables.
Runs on Colab (CPU) from a bundle; the owner runs it.

Usage (from the generated notebook):
    python scripts/hfupload24_job.py --arm sft_hop8 --out {OUT}
    python scripts/hfupload24_job.py --arm sft_hop8 --smoke --out {OUT}/smoke

The card is prompts/2026-11-30_SFT24.md. The arm's datasets are sft_hop's (JEMHopQA's two-step and comparison rows, NIILC's one-step
rows) and questions made by rule from the distributed chunks (CV24's composed ones); it lives in Drive weights/sft24/. The arm is added here, not in hfupload_job.py, so that file stays as the earlier uploads ran it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hfupload_job  # noqa: E402
import cv01_job  # noqa: E402
from sft24_common import ARM, WEIGHTS  # noqa: E402

LIKE = hfupload_job.SFT06_ARM  # sft_hop: the arm whose datasets and purpose these are.
COMPOSED = "cv24_hop"
COMPOSED_LINE = ("Two-article questions made by mechanical rules from the chunk set distributed for the course (below), with no language model: the birth date or "
                 "birthplace of a work's author or singer, and a fact about the organization or municipality that a thing's opening sentence names (its founding year, "
                 "founder, head office, predecessor, former name, the origin of its name or its slogan), in fixed question frames; the target names and queries "
                 "were written from the same rules.")


def register() -> None:
    if ARM in hfupload_job.ARMS and hfupload_job.CARD_OF.get(ARM) != "SFT24":
        raise RuntimeError(f"engineering 失敗: {ARM} は別のカードの腕としてもう登録されている")
    hfupload_job.SOURCES[COMPOSED] = COMPOSED_LINE
    hfupload_job.ARMS[ARM] = (*hfupload_job.ARMS[LIKE], COMPOSED)
    hfupload_job.CARD_OF[ARM] = "SFT24"
    hfupload_job.WEIGHTS_OF[ARM] = WEIGHTS
    hfupload_job.PURPOSE[ARM] = hfupload_job.PURPOSE[LIKE].replace("five retrieved chunks", "eight retrieved chunks")


register()

if __name__ == "__main__":
    cv01_job.exit_now(hfupload_job.main)
