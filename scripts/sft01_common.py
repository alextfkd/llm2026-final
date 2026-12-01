#!/usr/bin/env python3
"""SFT01's shared names: the arms, the rows, the training settings and where each job leaves its work. No data, no model.

The card is prompts/2026-11-06_SFT01.md. scripts/sft01_data.py writes the rows to Drive data/sft01/<commit>/,
scripts/sft01_train.py trains and merges one arm at a time into Drive weights/sft01/<arm>/, and scripts/sft01_eval.py
generates CV's questions with each merged model. A row is one JSON line:
    {"id": str, "source": "niilc" | "awqa" | "jemhopqa", "split": "train" | "dev", "prompt": str, "target": str}
prompt is the official answer_prompt(question, contexts) and target the JSON the official prompt asks for.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ARMS = {"sft_wiki": ("niilc", "awqa"), "sft_jem": ("niilc", "awqa", "jemhopqa")}
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"  # The official [step7.1]'s.
BASE_FILES = ("config.json", "chat_template.jinja", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json", "preprocessor_config.json",
              "video_preprocessor_config.json", "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors")

AWQA_REVISION = "672dd0d496352282b4064e944a16e00315b796a8"
AWQA_SHARD = "data/train-00000-of-00004.parquet"  # One of four: the list warns the whole set strains Colab's time.
AWQA_URL = f"https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa/resolve/{AWQA_REVISION}/{AWQA_SHARD}"
AWQA_SEARCH = 5000
PSEUDO_ID_START = 2_000_000  # Contexts written from JEMHopQA's derivations; the corpus has 1,003,139 chunks.
DEV_SHARE = 0.05

MAX_TOKENS = 6144
END = "<|im_end|>"
LORA = {"r": 16, "alpha": 32, "dropout": 0.05}
TRAIN = {"lr": 1e-4, "warmup_share": 0.03, "epochs": 1, "accumulate": 16, "seed": 0, "clip": 1.0, "checkpoint_every": 100}
# Every linear layer of the language model, by the names Qwen3.5 gives them. The vision tower and mtp are left alone.
LORA_LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj")
LORA_PREFIX = "model.language_model.layers."
RUN_LIMIT_MIN = 170  # One notebook run, within Colab's 180 minutes.
ARM_LIMIT_MIN = 340  # The card's revision 1: an arm may take two runs, never more.

# The rules a set of rows was made under. A set from older rules is never trained on. 2: the dataset list's caution
# (card revision 3), auto-wiki-qa answers found in more than 1,000 chunks out, JEMHopQA answers only from its derivations.
DATA_RULES = 2
ROWS = "rows.jsonl"
DONE = "done.json"
MERGED = "merged"
MERGED_DONE = "merged.json"


def target_of(answer: str, chunk_id: int) -> str:
    """The official prompt's form, with no spaces: {"answer":"...","chunk_id":N}."""
    return json.dumps({"answer": answer, "chunk_id": chunk_id}, ensure_ascii=False, separators=(",", ":"))


def split_of(row_id: str) -> str:
    """The dev share by the row id's SHA-256, so it never moves between runs."""
    head = int(hashlib.sha256(row_id.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if head < DEV_SHARE * 16 ** 8 else "train"


def is_lora_layer(name: str) -> bool:
    return name.startswith(LORA_PREFIX) and name.rsplit(".", 1)[-1] in LORA_LAYERS


def finished_under_rules(folder: Path) -> bool:
    done = Path(folder) / DONE
    return done.exists() and json.loads(done.read_text(encoding="utf-8")).get("rules") == DATA_RULES


# The rows the training reads when its bundle made none: sft01data_20261106T075021Z, DATA_RULES 2, 2,017 rows.
ROWS_COMMIT = "310c7d104388"


def data_folder(data_root: Path, commit: str, pinned: str = ROWS_COMMIT) -> Path:
    """This bundle's rows, else the pinned data run's, else the one finished set an earlier bundle left under the same rules."""
    for name in (commit, pinned):
        folder = Path(data_root) / name
        if finished_under_rules(folder):
            return folder
    finished = sorted(folder for folder in Path(data_root).glob("*") if finished_under_rules(folder))
    if len(finished) != 1:
        raise RuntimeError(f"SFT01 の学習データがちょうど 1 つない: {[folder.name for folder in finished]}")
    return finished[0]


def read_rows(folder: Path, arm: str) -> list:
    sources = set(ARMS[arm])
    rows = [json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row["source"] in sources]


def merged_folder(weights_root: Path, arm: str) -> Path:
    return Path(weights_root) / arm / MERGED
