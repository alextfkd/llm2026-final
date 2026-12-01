"""What SFT24's data job, training job and upload share. The card is prompts/2026-11-30_SFT24.md.

SFT24 trains the query generation model again as SFT06 trained sft_hop (the same cell's prompt, the same target, the same training
settings, from the plain base model), with four things changed in the rows: the model reads eight documents and not five
(LLM_READ_CONTEXTS = 8, which the submission then sets too), CV's own questions and the questions that share an article with them are no
longer left out (more two-step rows that name a bridge), CV24's composed questions (a work's author or singer, then that person's date or
place of birth: made by rule from the chunks, in a frame the coding agent wrote; the owner's decision of 2026-11-30) are rows that name a
bridge too, and there is one row that teaches the empty answer for every three that name a bridge (SFT06 had one for one). The arm is sft_hop8, in Drive weights/sft24/sft_hop8/.
"""
from __future__ import annotations

import sft06_common as six

CARD = "prompts/2026-11-30_SFT24.md"
ARM = "sft_hop8"  # The arm is its folder's name: weights/sft24/<arm>/.
DATA = "sft24"  # Drive data/sft24/<commit>/: the rows.
WEIGHTS = "sft24"  # Drive weights/sft24/.
READ_CONTEXTS = 8  # The documents the model reads; the cell's own default, and sft_hop's, is 5.
EMPTY_DIVISOR = 3  # One row that teaches the empty answer for every three compositional rows: a quarter of the rows (SFT06: a half).
CV24_SOURCE = "cv24"  # A row's source: CV24's composed questions.
CV24_ASKED = {"birth_date": "生年月日", "birthplace": "出身地"}  # CV24's two attributes, as the second step's relation: the query is 「{B}の{関係}」, SFT06's form.
CV24_HOW = ("作者", "歌手")  # CV24's two relations of the first step.
REPRO_SHARE = 0.8  # Of the CV questions checked, the share whose first five must be the five CV34 showed (as a set). SFT06 asked for all in
# order on a T4; this job runs on an A100, where float16 may swap two documents that score almost the same.


def n_empty(n_compositional: int) -> int:
    return n_compositional // EMPTY_DIVISOR


def hop_cell_values() -> dict:
    """SFT06's cell (RUN023's first stage, no second stage: the submission's first stage is the same), reading eight."""
    return {**six.hop_cell_values(), "LLM_READ_CONTEXTS": READ_CONTEXTS}


def hop_cell() -> str:
    from check_run_notebook import cell_name, cell_text
    from cv06_job import CELL_PATH, PIPELINE_CELL
    from make_run_notebook import build
    notebook = build({"run_id": "sft24_first_stage", "set": {PIPELINE_CELL: hop_cell_values()}, "replace_cells": {PIPELINE_CELL: CELL_PATH}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "sft24"})
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)
