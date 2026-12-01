"""SFT20: sft11_more's rows with the chunk id in the evidence line. The card is prompts/2026-11-27_SFT20.md.

One arm, sft20_cid: the base model (Qwen3.5-0.8B, as SFT11) trained on sft11_more's own rows, each evidence line naming the chunk that
holds its sentence, as [step7.1]'s READ_EVIDENCE_CHUNK writes it at inference (RUN053). Ids, splits, targets, materials, questions and the
training settings are sft11_more's; no row is added and none is left out. A row without an evidence line, or whose sentence is in none of
its materials, keeps its prompt.
"""
from __future__ import annotations

import json
from collections import Counter

import sft01_common
import sft11_common
import sft12_common
from sft07_common import digest, keys_of as row_keys_of
from sft08_common import block_id, split_prompt
from sft09_common import EVIDENCE_LINE

ARM = "sft20_cid"
FOLDER = ARM  # weights/sft01/<FOLDER>/.
KEY_FILE = "sft20_key.json"
ROWS_OF = sft11_common.ARM  # The rows it rewrites: sft11_more's, under that name in the pack's manifest.
DATA = ("sft11", sft12_common.SFT11_DATA_COMMIT)  # Drive data/sft11/<commit>/.
ROWS_EXPERIMENT = "7b5a3e761095b8beaa445b53ef2dcecc83aa4cf9aa17781123b266bb5c5645a5"  # sft11_more's (RUN048's answer model).
ROW_KEYS = ("rows", "order", "prompts")
LINE = "chunk_id_in_evidence_line"  # What was done to the prompts, in the experiment's key.
NAMED_LINE = "\n\n手がかり: [chunk_id=%d] の次の文に答えが書かれているかもしれません。「"  # [step7.1]'s evidence_hint with READ_EVIDENCE_CHUNK.
MIN_NAMED = 0.90  # Of the rows with an evidence line, those whose sentence is found in a material. Fewer means the rows are not in the form the job reads.
MIN_WITH_LINE = 5_000  # sft11_more's rows with an evidence line are most of its 14,876; fewer is another pack.
ARM_LIMIT_MIN = sft11_common.ARM_LIMIT_MIN
RUN_LIMIT_MIN = sft11_common.RUN_LIMIT_MIN


def named(row: dict) -> tuple:
    """The row with the chunk id in its evidence line, and what happened (numbers only). The chunk is the first of the materials, in the
    order they are shown (the search's), whose text holds the sentence: [step7.1]'s own choice."""
    target = json.loads(row["target"]).get("chunk_id")
    try:
        head, blocks, tail = split_prompt(row["prompt"])
    except ValueError:
        return row, {"reason": "no_materials"}
    if EVIDENCE_LINE not in tail:
        return row, {"reason": "no_line"}
    if tail.count(EVIDENCE_LINE) != 1:
        return row, {"reason": "lines"}
    start = tail.index(EVIDENCE_LINE)
    rest = tail[start + len(EVIDENCE_LINE):]
    end = rest.find("」\n\n")  # The sentence holds no line break ([step5.1] splits on them), so this is its own closing bracket.
    if end < 0:
        return row, {"reason": "line_end"}
    sentence = rest[:end]
    texts = [(block_id(block), block.split("\n", 1)[1] if "\n" in block else "") for block in blocks]
    chunk = next((cid for cid, text in texts if cid is not None and sentence in text), None)
    if chunk is None:
        return row, {"reason": "sentence_not_in_materials"}
    line = NAMED_LINE % chunk
    return {**row, "prompt": head + "\n\n".join(blocks) + tail[:start] + line + rest}, {"reason": None, "chunk_is_target": chunk == target}


def name_rows(rows: list) -> tuple:
    """Every row rewritten, and the counts: rows with an evidence line, rows named, why the others were kept, and how often the named chunk
    is the target's."""
    found, notes = [], []
    for row in rows:
        new, note = named(row)
        if {name: value for name, value in row.items() if name != "prompt"} != {name: value for name, value in new.items() if name != "prompt"}:
            raise RuntimeError("engineering 失敗: 書き換えた行が、プロンプトのほかで元の行と違う")
        found.append(new)
        notes.append(note)
    reasons = Counter(note["reason"] for note in notes if note["reason"])
    n_named = sum(note["reason"] is None for note in notes)
    with_line = len(rows) - reasons.get("no_line", 0) - reasons.get("no_materials", 0)
    counts = {"n_rows": len(rows), "n_with_line": with_line, "n_named": n_named, "kept": dict(sorted(reasons.items())),
              "n_chunk_is_target": sum(bool(note.get("chunk_is_target")) for note in notes),
              "share_named": round(n_named / max(with_line, 1), 4), "share_chunk_is_target": round(sum(bool(note.get("chunk_is_target")) for note in notes) / max(n_named, 1), 4)}
    return found, counts


def check_counts(counts: dict) -> None:
    """The card's engineering failures on the rewriting."""
    if counts["n_with_line"] < MIN_WITH_LINE:
        raise RuntimeError(f"engineering 失敗: 手がかりの行のある行が {counts['n_with_line']} 行しかない（下限 {MIN_WITH_LINE}）")
    if counts["share_named"] < MIN_NAMED:
        raise RuntimeError(f"engineering 失敗: chunk_id を書けた行が {counts['share_named']:.1%} しかない（下限 {MIN_NAMED:.0%}）: {counts['kept']}")


def keys_of(rows: list) -> dict:
    """Hashes only. rows and order are sft11_more's; prompts is the rewritten prompts'; the experiment is this training's own."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": sft01_common.TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": sft01_common.BASE_REVISION,
                                  "line": LINE, "rows_of": ROWS_EXPERIMENT})
    return found


def pack_folder(drive):
    name, commit = DATA
    return sft12_common.pinned_pack(drive, name, commit)
