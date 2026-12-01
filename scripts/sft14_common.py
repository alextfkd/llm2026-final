"""SFT14: SFT13's second pass, on another answer model. The card is prompts/2026-11-26_SFT14.md.

As SFT13 (scripts/sft13_common.py): the base model's merged weights, trained once more on that model's own rows at half the learning rate.
A base is one finished training: its folder, its experiment, its rows and its loss on the dev rows after training, which the second pass
must start from.
"""
from __future__ import annotations

from pathlib import Path

import sft11_common
import sft12_common
import sft13_common
from sft13_common import DEV_LOSS_TOLERANCE, LR, ROW_KEYS, RUN_LIMIT_MIN, TRAIN  # noqa: F401  The second pass is SFT13's: one learning rate, one tolerance.

KEY_FILE = "sft14_key.json"  # In the arm's folder: the experiment its checkpoint and merged model belong to.
SFT12_DATA_COMMIT = "0be67df6d3bc"  # Drive data/sft12/<commit>/: sft12data_20261126T021112Z's rows (sft12_fold 9,310).
SFT11_DATA_COMMIT = sft12_common.SFT11_DATA_COMMIT  # Drive data/sft11/<commit>/: sft11data_20261125T134251Z's rows (14,876).
# The base model, and the arm that is its second pass. experiment and dev_loss are the base training's own record
# (sft12_fold: audits/sft12train_20261126T023942Z/; sft11_more: audits/sft11train_20261125T233541Z/). Each base has its own dev rows: sft11_more's
# 200 are not sft12_fold's, so one base's loss says nothing about the other's.
BASES = {
    "sft12_fold": {"arm": "sft14_fold2", "folder": "sft12_fold", "key_file": sft12_common.KEY_FILE, "data": ("sft12", SFT12_DATA_COMMIT),
                   "experiment": "691af05db6a7bb25b830de78317fc6ccdcff25116a3772b59eecfaadeb21d928", "dev_loss": 0.11767, "limit_min": 1_200},
    "sft11_more": {"arm": "sft14_more2", "folder": sft11_common.FOLDER, "key_file": sft11_common.KEY_FILE, "data": ("sft11", SFT11_DATA_COMMIT),
                   "experiment": "7b5a3e761095b8beaa445b53ef2dcecc83aa4cf9aa17781123b266bb5c5645a5", "dev_loss": 0.113, "limit_min": 1_200},
}
ARMS = {spec["arm"]: base for base, spec in BASES.items()}


def rows_for(base: str, folder: Path) -> list:
    """The base model's rows, as its own training read them."""
    if base == "sft12_fold":
        return sft12_common.rows_for(folder, base)
    if base == "sft11_more":
        return sft11_common.rows_for(folder)
    raise RuntimeError(f"知らない元のモデル: {base}")


def pack_folder(drive: Path, base: str) -> Path:
    """The base model's pack, finished, or nothing."""
    name, commit = BASES[base]["data"]
    return sft12_common.pinned_pack(drive, name, commit)


def keys_of(rows: list, base: str) -> dict:
    """Hashes only: the base model's rows, and this training's own experiment on that model's weights."""
    return sft13_common.keys_of(rows, BASES[base]["experiment"])
