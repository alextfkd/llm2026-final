"""SFT19: the last training. The best answer model's merged weights, trained on SFT17's whole pack of near rows (JaQuAD's made-up tens) and
some of sft11_more's own rows. The card is prompts/2026-11-27_SFT19.md.

Two bases (sft16_last_form with every prompt in SFT16's order and with its note, or sft11_more as it is) and three sizes: six arms, of which
one is trained. The settings are SFT13's second pass (half of SFT01's learning rate, the rest SFT01's).
"""
from __future__ import annotations

from collections import Counter

import sft01_common
import sft11_common
import sft13_common
import sft14_common
import sft16_common
import sft17_common
import sft18_common
from sft07_common import digest, keys_of as row_keys_of
from sft18_common import group_key, replay_rows

KEY_FILE = "sft19_key.json"  # In the arm's folder: the experiment its checkpoint and merged model belong to.
OLD = sft14_common.BASES["sft11_more"]["data"]  # Drive data/sft11/e8fd98db3d52/: sft11_more's rows, the ones that come back.
OLD_EXPERIMENT = sft14_common.BASES["sft11_more"]["experiment"]
NEW = ("sft17near", "d8ec8f66792e")  # Drive data/sft17near/<commit>/: SFT17's revision 2 (every row), written by the bundle of that commit.
NEW_SOURCE = sft17_common.NEAR_SOURCE
MIN_NEW_ROWS = 15_000  # The card: fewer is another pack.
JSQUAD = ("sft17jsquad", "16069324e12e")  # Drive data/sft17jsquad/<commit>/: SFT17's revision 3 (JSQuAD's rows, 12,000 at most), read only by a mix that names it.
JSQUAD_SOURCE = sft17_common.JSQUAD_SOURCE
# The weights to start from and the layout of every prompt. experiment is that training's own record
# (sft16_last_form: audits/sft16trainform_20261127T062133Z/keys_sft16_last_form.json; sft11_more: audits/sft11train_20261125T233541Z/).
BASES = {
    "sft16_last_form": {"prefix": "sft19_last", "folder": sft16_common.FORM_ARM, "key_file": sft16_common.KEY_FILE,
                        "experiment": "475459db95be60bd7f24c52049162b64be022172484ccc4b0656aef587bde804", "turn": True, "note": True},
    "sft11_more": {"prefix": "sft19_plain", "folder": sft11_common.FOLDER, "key_file": sft11_common.KEY_FILE, "experiment": OLD_EXPERIMENT, "turn": False, "note": False},
}
# The rows of each kind: None is all of them.
MIXES = {"big": {"jaquad": None, "replay": 8_000}, "max": {"jaquad": None, "replay": None}, "mid": {"jaquad": 16_000, "replay": 4_000},
         "duo": {"jaquad": 11_000, "jsquad": 11_000, "replay": 8_000},  # duo (the card's revision 1): half of big's JaQuAD rows give way to JSQuAD's.
         "full": {"jaquad": None, "jsquad": None, "replay": None}}  # full (revision 2, once the fast kernel made the time): every row of the three packs.
ARMS = {f"{spec['prefix']}_{mix}": (base, mix) for base, spec in BASES.items() for mix in MIXES}  # The arm is its folder's name: weights/sft01/<arm>/.
ROW_KEYS = ("rows", "order", "prompts")
LR, TRAIN = sft13_common.LR, sft13_common.TRAIN  # SFT13's second pass: 5e-5.
ARM_LIMIT_MIN = 46 * 60  # The card: max is about 38 hours on an A100. A slower GPU is refused before the first step.
RUN_LIMIT_MIN = sft13_common.RUN_LIMIT_MIN


def arm_of(base: str, mix: str) -> str:
    if base not in BASES or mix not in MIXES:
        raise RuntimeError(f"知らない元のモデルか行の量: {base} {mix}")
    return f"{BASES[base]['prefix']}_{mix}"


def first_groups(rows: list, n: int | None) -> list:
    """The pack's rows from its start, whole groups (the questions over one ten), until they hold n rows or more. None: all of them."""
    if n is None:
        return list(rows)
    found, seen, last = [], set(), None
    for row in rows:
        key = group_key(row)
        if key not in seen and len(found) >= n:
            break
        if key != last and key in seen:
            raise RuntimeError("engineering 失敗: 同じ 10 件の行が、行の並びの中で離れている")
        seen.add(key)
        last = key
        found.append(row)
    return found


def mixed(old: list, new: list, n_new: int, base: str, mix: str, line: str | None = None, min_new: int | None = None, jsquad: list | None = None, n_jsquad: int | None = None) -> tuple:
    """The arm's rows (sft11_more's that come back, then JaQuAD's, then JSQuAD's when the mix names them), in the base's layout, and the
    counts. n_new and n_jsquad are the manifests' numbers of rows; line is SFT16's note (given for a base that was trained with it). The
    card's engineering failures stop here."""
    spec, sizes = BASES[base], MIXES[mix]
    least = MIN_NEW_ROWS if min_new is None else min_new
    if len(new) != n_new or n_new < least or any(row["source"] != NEW_SOURCE for row in new):
        raise RuntimeError(f"engineering 失敗: JaQuAD の行が {len(new)} 行（manifest は {n_new}、{least} 行以上のはず）か、別の出どころの行が混ざっている")
    jaquad = first_groups(new, sizes["jaquad"])
    if sizes["jaquad"] is not None and len(jaquad) < sizes["jaquad"]:
        raise RuntimeError(f"engineering 失敗: JaQuAD の行が {len(jaquad)} 行で、{mix} の {sizes['jaquad']} 行に届かない")
    replay, counts = replay_rows(old, len(old) if sizes["replay"] is None else sizes["replay"], sft18_common.REPLAY_SALT)
    if len(replay) < (len(old) if sizes["replay"] is None else sizes["replay"]):
        raise RuntimeError(f"engineering 失敗: 元の行から取れたのが {len(replay)} 行で足りない")
    wanted = sizes.get("jsquad")
    second = []
    if "jsquad" in sizes:
        if jsquad is None or len(jsquad) != n_jsquad or any(row["source"] != JSQUAD_SOURCE for row in jsquad):
            raise RuntimeError(f"engineering 失敗: JSQuAD の行がない、manifest の数（{n_jsquad}）と違う、または別の出どころの行が混ざっている")
        second = first_groups(jsquad, wanted)
        if wanted is not None and len(second) < wanted:
            raise RuntimeError(f"engineering 失敗: JSQuAD の行が {len(second)} 行で、{mix} の {wanted} 行に届かない")
    rows = [*replay, *jaquad, *second]
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("engineering 失敗: 混ぜた行に同じ ID がある")
    counts.update(n_jsquad=len(second), n_jsquad_groups=len({group_key(row) for row in second}))
    counts.update(n_jaquad=len(jaquad), n_jaquad_groups=len({group_key(row) for row in jaquad}), n_rows=len(rows), by_split=dict(sorted(Counter(row["split"] for row in rows).items())),
                  jaquad_by_split=dict(sorted(Counter(row["split"] for row in jaquad).items())), base=base, mix=mix, turned=spec["turn"], note=bool(spec["note"]))
    if spec["turn"]:
        if spec["note"] and not line:
            raise RuntimeError("engineering 失敗: 形式の注意の行がない")
        rows, turn = sft16_common.turn_rows(rows, line if spec["note"] else None)
        sft16_common.check_counts(turn)
        counts["turn"] = turn
    return rows, counts


def keys_of(rows: list, base: str, mix: str) -> dict:
    """Hashes only: the mixed rows as they are trained (their order and prompts), and this training's own experiment on the base's weights."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": BASES[base]["experiment"], "mix": mix,
                                  "sizes": MIXES[mix], "layout": {"turn": BASES[base]["turn"], "note": BASES[base]["note"]}})
    return found
