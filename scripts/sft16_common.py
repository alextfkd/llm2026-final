"""SFT16: sft11_more's rows with the materials in the opposite order. The card is prompts/2026-11-27_SFT16.md.

Two arms, each the base model (Qwen3.5-0.8B, as SFT11) trained on sft11_more's own rows with every prompt's chunk blocks reversed, so the
search's first chunk is the last one, next to the hint lines and the question:
  sft16_last       only that;
  sft16_last_form  and [step7.1]'s FORMAT_LINE (the owner's note on the form of the answer) after the hint lines, before the question
                   (revision 1).
Ids, splits, targets, hint lines, questions and the training settings are sft11_more's; no row is added and none is left out. The inference
side is [step7.1]'s BEST_LAST and READ_FORMAT, and the note's text is read from that cell, so the two cannot differ.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import sft01_common
import sft11_common
import sft12_common
from sft07_common import digest, keys_of as row_keys_of
from sft08_common import QUESTION, block_id, split_prompt

ARM = "sft16_last"
FOLDER = ARM  # weights/sft01/<FOLDER>/: the checkpoint, the merged model and the key file.
FORM_ARM = "sft16_last_form"  # Revision 1: the same turn, and the note on the answer's form in every prompt.
ARMS = {ARM: {"form": False}, FORM_ARM: {"form": True}}  # The arm is its folder's name: weights/sft01/<arm>/.
CELL = Path(__file__).resolve().parents[1] / "src" / "cells" / "step7_1_prompt_hop_hint.py"  # The submission notebook's [step7.1]; the bundle carries it.
KEY_FILE = "sft16_key.json"  # In the arm's folder: the experiment its checkpoint and merged model belong to.
ROWS_OF = sft11_common.ARM  # The rows it turns: sft11_more's, under that name in the pack's manifest.
DATA = ("sft11", sft12_common.SFT11_DATA_COMMIT)  # Drive data/sft11/<commit>/: sft11data_20261125T134251Z's rows (14,876).
# sft11_more's experiment: RUN048's answer model (audits/sft11train_20261125T233541Z/keys_sft11_more.json). The pack's manifest must name it.
ROWS_EXPERIMENT = "7b5a3e761095b8beaa445b53ef2dcecc83aa4cf9aa17781123b266bb5c5645a5"
ROW_KEYS = ("rows", "order", "prompts")
ORDER = "best_last"  # What was done to the prompts, in the experiment's key.
MAX_KEPT = 0.01  # Rows whose blocks cannot be told apart keep their order; more than this share is an engineering failure.
MIN_TURNED = 0.90  # Rows with two blocks or more, turned. Fewer means the prompts are not in the form the job reads.
ARM_LIMIT_MIN = sft11_common.ARM_LIMIT_MIN  # sft11_more took 53,884 s on an A100 for the same rows.
RUN_LIMIT_MIN = sft11_common.RUN_LIMIT_MIN


def cell_scope() -> dict:
    """[step7.1] as the submission notebook runs it (the cell only sets names and defines functions)."""
    scope = {"__name__": "sft16_cell", "print": lambda *args, **kwargs: None}
    exec(compile(CELL.read_text(encoding="utf-8"), CELL.name, "exec"), scope)
    return scope


def form_line() -> str:
    """The note on the answer's form, from the cell that shows it at inference."""
    line = cell_scope()["FORMAT_LINE"]
    if not line.startswith("注意: ") or "\n" in line or QUESTION in line:
        raise RuntimeError("engineering 失敗: [step7.1] の FORMAT_LINE が 1 行の注意でない")
    return line


def with_note(prompt: str, line: str | None) -> str:
    """The prompt with the note as its own paragraph just before the question (after the hint lines), as [step7.1]'s READ_FORMAT writes it."""
    if not line:
        return prompt
    end = prompt.rindex(QUESTION)
    return prompt[:end] + "\n\n" + line + prompt[end:]


def without_note(prompt: str, line: str | None) -> str:
    """with_note undone, or the prompt as it is when the note is not where with_note puts it."""
    if not line:
        return prompt
    end = prompt.rfind(QUESTION)
    note = "\n\n" + line
    return prompt[:end - len(note)] + prompt[end:] if end >= len(note) and prompt[end - len(note):end] == note else prompt


def turned(row: dict, line: str | None = None) -> tuple:
    """The row with its chunk blocks in the opposite order (and the note, when a line is given), and what the turn did (numbers only). A
    row whose blocks cannot be told apart keeps its prompt and the reason says why. A row with one block has nothing to turn."""
    target = json.loads(row["target"]).get("chunk_id")
    try:
        head, blocks, tail = split_prompt(row["prompt"])
    except ValueError:
        return row, {"reason": "no_materials"}
    ids = [block_id(block) for block in blocks]
    if None in ids or len(set(ids)) != len(ids):
        return row, {"reason": "blocks"}
    if head + "\n\n".join(blocks) + tail != row["prompt"]:
        return row, {"reason": "round_trip"}
    before = ids.index(target) + 1 if target in ids else None
    note = {"reason": None, "n_blocks": len(blocks), "before": before, "after": len(blocks) + 1 - before if before else None}
    if len(blocks) < 2 and not line:
        return row, note
    return {**row, "prompt": with_note(head + "\n\n".join(blocks[::-1]) + tail, line)}, note


def same_but_the_order(old: dict, new: dict, line: str | None = None) -> bool:
    """Every field but the prompt is the same, and the prompt, with the note taken out when a line is given, has the same blocks in the
    opposite order between the same head and tail. A row kept as it was has the old prompt, without the note."""
    if {name: value for name, value in old.items() if name != "prompt"} != {name: value for name, value in new.items() if name != "prompt"}:
        return False
    if new["prompt"] == old["prompt"]:
        return True
    plain = without_note(new["prompt"], line)
    if len(plain) != len(old["prompt"]) or (line and plain == new["prompt"]):
        return False
    try:
        a, b = split_prompt(old["prompt"]), split_prompt(plain)
    except ValueError:
        return False
    return (a[0], a[2], a[1]) == (b[0], b[2], b[1][::-1])


def turn_rows(rows: list, line: str | None = None) -> tuple:
    """Every row turned, and the counts: how many were turned, how many got the note, why the others were kept, and where the target chunk
    stands before and after (1 is the top of the materials; a row's last place is the block next to the hint lines and the question)."""
    found, notes = [], []
    for row in rows:
        new, note = turned(row, line)
        if not same_but_the_order(row, new, line):
            raise RuntimeError("engineering 失敗: 並べ替えた行が、資料の順のほかで元の行と違う")
        found.append(new)
        notes.append(note)
    read = [note for note in notes if note["reason"] is None]
    placed = [note for note in read if note["before"]]
    counts = {
        "n_rows": len(rows),
        "n_turned": sum(without_note(new["prompt"], line) != old["prompt"] for old, new in zip(rows, found, strict=True)),
        "n_with_note": sum(without_note(new["prompt"], line) != new["prompt"] for new in found),
        "n_one_block": sum(note["n_blocks"] < 2 for note in read),
        "kept": dict(sorted(Counter(note["reason"] for note in notes if note["reason"]).items())),
        "n_blocks": {str(n): count for n, count in sorted(Counter(note["n_blocks"] for note in read).items())},
        "n_target_in_blocks": len(placed),
        "target_before": {str(rank): count for rank, count in sorted(Counter(note["before"] for note in placed).items())},
        "target_after": {str(rank): count for rank, count in sorted(Counter(note["after"] for note in placed).items())},
        "target_first_before": sum(note["before"] == 1 for note in placed),
        "target_last_after": sum(note["after"] == note["n_blocks"] for note in placed),
    }
    counts["share_kept"] = round(sum(counts["kept"].values()) / max(len(rows), 1), 4)
    counts["share_turned"] = round(counts["n_turned"] / max(len(rows), 1), 4)
    return found, counts


def check_counts(counts: dict) -> None:
    """The card's engineering failures on the turn."""
    if counts["share_kept"] > MAX_KEPT:
        raise RuntimeError(f"engineering 失敗: 並べ替えられなかった行が {counts['share_kept']:.1%}（上限 {MAX_KEPT:.0%}）: {counts['kept']}")
    if counts["share_turned"] < MIN_TURNED:
        raise RuntimeError(f"engineering 失敗: 並べ替えた行が {counts['share_turned']:.1%} しかない（下限 {MIN_TURNED:.0%}）")
    if counts["target_first_before"] != counts["target_last_after"]:
        raise RuntimeError("engineering 失敗: 正解が先頭だった行の数と、正解が最後になった行の数が合わない")
    read = counts["n_rows"] - sum(counts["kept"].values())
    if counts["n_with_note"] not in (0, read):
        raise RuntimeError(f"engineering 失敗: 注意の行が付いた行が {counts['n_with_note']} で、読めた行 {read} と合わない")


def keys_of(rows: list, line: str | None = None) -> dict:
    """Hashes only. rows and order are sft11_more's (ids, splits and targets do not move); prompts is the turned prompts'; the experiment is
    this training's own: those rows and prompts under SFT01's settings on the base model, marked with what was turned and whose rows they
    were, and, for the arm with the note, the note's own hash (sft16_last's key is as it was before revision 1)."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    marks = {"order": ORDER, "rows_of": ROWS_EXPERIMENT, **({"form": hashlib.sha256(line.encode("utf-8")).hexdigest()} if line else {})}
    found["experiment"] = digest({**found, "train": sft01_common.TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS,
                                  "base": sft01_common.BASE_REVISION, **marks})
    return found


def pack_folder(drive) -> object:
    """sft11_more's pack, finished, or nothing."""
    name, commit = DATA
    return sft12_common.pinned_pack(drive, name, commit)
