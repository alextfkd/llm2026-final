"""SFT18: sft11_more's merged weights, trained on SFT17's near rows (JaQuAD's made-up tens, the other articles' paragraphs the target's
nearest) and as many of sft11_more's own rows. The card is prompts/2026-11-27_SFT18.md.

One arm, sft18_jq. The settings are SFT13's second pass (half of SFT01's learning rate, the rest SFT01's). The rows of sft11_more that come
back are whole groups (rows over the same materials), taken in the order of a hash until they are as many as SFT17's rows.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import sft01_common
import sft13_common
import sft14_common
import sft17_common
from sft07_common import digest, keys_of as row_keys_of
from sft08_common import split_prompt

ARM = "sft18_jq"
FOLDER = ARM  # weights/sft01/<FOLDER>/: the checkpoint, the merged model and the key file.
KEY_FILE = "sft18_key.json"
BASE = "sft11_more"  # The weights it starts from, and the rows that come back.
BASE_SPEC = sft14_common.BASES[BASE]  # Its folder, key file, experiment and pack (Drive data/sft11/e8fd98db3d52/).
NEW = ("sft17near", "74f8f61c531d")  # Drive data/sft17near/<commit>/: SFT17's revision 1, written by the bundle of that commit.
NEW_SOURCE = sft17_common.NEAR_SOURCE
MIN_NEW_ROWS, MAX_NEW_ROWS = 3_000, sft17_common.N_NEW + sft17_common.MAX_QUESTIONS  # The card: the pack's rows (some 4,000). The manifest gives the number.
REPLAY_SALT = "sft18-replay"
ROW_KEYS = ("rows", "order", "prompts")
LR, TRAIN = sft13_common.LR, sft13_common.TRAIN  # SFT13's second pass: 5e-5.
MIX = "sft17+replay"  # What the rows are, in the experiment's key.
ARM_LIMIT_MIN = 1_200  # About 8 hours on an A100 for some 7,600 training rows; a T4 would take about 17.
RUN_LIMIT_MIN = sft13_common.RUN_LIMIT_MIN


def group_key(row: dict) -> str:
    """Rows over the same materials (the instructions and the chunk blocks) are one group: the questions asked of one ten."""
    try:
        head, blocks, _ = split_prompt(row["prompt"])
    except ValueError:
        return hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()
    return hashlib.sha256((head + "\n\n".join(blocks)).encode("utf-8")).hexdigest()


def replay_rows(rows: list, n: int, salt: str = REPLAY_SALT) -> tuple:
    """Whole groups in the order of a hash of their keys, until they hold n rows or more. Returns the rows in the pack's order, and counts."""
    groups: dict = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row["id"])
    taken, n_groups = set(), 0
    for key in sorted(groups, key=lambda key: hashlib.sha256(f"{salt}\n{key}".encode("utf-8")).hexdigest()):
        if len(taken) >= n:
            break
        taken.update(groups[key])
        n_groups += 1
    found = [row for row in rows if row["id"] in taken]
    return found, {"n_replay": len(found), "n_replay_groups": n_groups, "n_groups": len(groups), "replay_by_source": dict(sorted(Counter(row["source"] for row in found).items())),
                   "replay_by_split": dict(sorted(Counter(row["split"] for row in found).items())), "replay_with_hint_line": sum("\n\n手がかり: " in row["prompt"] for row in found)}


def mixed(old: list, new: list, n_new: int, bounds: tuple | None = None) -> tuple:
    """The arm's rows (sft11_more's that come back, then SFT17's) and the counts of the mix. n_new is the manifest's number of rows; as
    many of sft11_more's rows come back. The card's engineering failures stop here."""
    bounds = (MIN_NEW_ROWS, MAX_NEW_ROWS) if bounds is None else bounds
    if len(new) != n_new or not bounds[0] <= n_new <= bounds[1] or any(row["source"] != NEW_SOURCE for row in new):
        raise RuntimeError(f"engineering 失敗: SFT17 の行が {len(new)} 行（manifest は {n_new}、{bounds[0]}〜{bounds[1]} のはず）か、別の出どころの行が混ざっている")
    replay, counts = replay_rows(old, n_new)
    if len(replay) < n_new:
        raise RuntimeError(f"engineering 失敗: 元の行から取れたのが {len(replay)} 行で足りない")
    rows = [*replay, *new]
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("engineering 失敗: 混ぜた行に同じ ID がある")
    counts.update(n_new=len(new), n_rows=len(rows), by_split=dict(sorted(Counter(row["split"] for row in rows).items())), new_by_split=dict(sorted(Counter(row["split"] for row in new).items())))
    return rows, counts


def keys_of(rows: list) -> dict:
    """Hashes only: the mixed rows, their order and prompts, and this training's own experiment on sft11_more's weights at SFT13's rate."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": BASE_SPEC["experiment"], "mix": MIX})
    return found
