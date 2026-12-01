"""SFT21: one-hop rows first, then the rows of the task. The card is prompts/2026-11-27_SFT21.md.

Two stages in one job, both with SFT01's settings: sft21_squad (the base model on SFT17's JaQuAD and JSQuAD rows) and sft21_two (that
model's merged weights on sft11_more's own rows). The same data as SFT19's sft19_plain_full, in the opposite order of stages. Only
sft21_two is uploaded.
"""
from __future__ import annotations

import sft01_common
import sft14_common
import sft19_common
from sft07_common import digest, keys_of as row_keys_of

FIRST, SECOND = "sft21_squad", "sft21_two"  # The arms are their folders' names: weights/sft01/<arm>/.
KEY_FILE = "sft21_key.json"
OLD = sft19_common.OLD  # Drive data/sft11/e8fd98db3d52/: sft11_more's rows (stage 2).
OLD_EXPERIMENT = sft14_common.BASES["sft11_more"]["experiment"]
JAQUAD, JSQUAD = sft19_common.NEW, sft19_common.JSQUAD  # Drive data/sft17near/d8ec8f66792e/ and data/sft17jsquad/16069324e12e/ (stage 1).
JAQUAD_SOURCE, JSQUAD_SOURCE = sft19_common.NEW_SOURCE, sft19_common.JSQUAD_SOURCE
MIN_JAQUAD, MIN_JSQUAD = sft19_common.MIN_NEW_ROWS, 5_000  # The card: fewer is another pack.
ROW_KEYS = ("rows", "order", "prompts")
ARM_LIMIT_MIN = sft19_common.ARM_LIMIT_MIN  # A slower GPU is refused before the first step.
RUN_LIMIT_MIN = sft19_common.RUN_LIMIT_MIN


def first_rows(jaquad: list, n_jaquad: int, jsquad: list, n_jsquad: int, least: tuple | None = None) -> list:
    """Stage 1's rows: every row of the two packs. n_* are the manifests' numbers of rows."""
    least = (MIN_JAQUAD, MIN_JSQUAD) if least is None else least
    for name, rows, n, minimum, source in (("JaQuAD", jaquad, n_jaquad, least[0], JAQUAD_SOURCE), ("JSQuAD", jsquad, n_jsquad, least[1], JSQUAD_SOURCE)):
        if len(rows) != n or n < minimum or any(row["source"] != source for row in rows):
            raise RuntimeError(f"engineering 失敗: {name} の行が {len(rows)} 行（manifest は {n}、{minimum} 行以上のはず）か、別の出どころの行が混ざっている")
    rows = [*jaquad, *jsquad]
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("engineering 失敗: 段 1 の行に同じ ID がある")
    return rows


def first_keys(rows: list) -> dict:
    """Hashes only: stage 1's rows, and its experiment on the base model."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": sft01_common.TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": sft01_common.BASE_REVISION, "stage": "squad"})
    return found


def second_keys(rows: list, first_experiment: str) -> dict:
    """Hashes only: stage 2's rows (sft11_more's), and its experiment on stage 1's weights."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": sft01_common.TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": first_experiment, "stage": "task"})
    return found
