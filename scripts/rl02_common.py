"""What RL02's training job, evaluation and report share. The card is prompts/2026-11-17_RL02.md.

RL02 continues RL01 (rl1) for three rounds. Each round, the round's starting model answers RL01's 2,000 questions (one greedy, eight sampled),
and is trained once over the questions whose eight rewards disagree, with RL01's loss against the round's own start, a learning rate five
times RL01's and a KL weight a quarter of it. The round's merged model starts the next round. No question, prompt or answer leaves Drive
data/rl02/<commit>/; runs/ holds counts, numbers and hashes.
"""
from __future__ import annotations

import json
from pathlib import Path

from rl01_common import LORA_RL, RL, digest, groups_digest
from sft01_common import MERGED_DONE, merged_folder

ROUNDS = 3
RL01_COMMIT = "f692abb59d93"  # RL01's data job: Drive data/rl01/<commit>/ holds the 2,000 questions (rows.jsonl), checked against its manifest.
START = ("rl01", "rl1")  # Round 1 starts from RL01's merged model: Drive weights/rl01/rl1/merged/.
START_EXPERIMENT = "931e5c73396e61b96ecb2b26c714fcad4e5ce3fbc373e8804c2cf4eb865be268"  # RL01's training (runs/rl01train_20261116T102515Z).
FOLDER = "rl02"  # Drive weights/rl02/rl2_<round>/ and data/rl02/<commit>/r<round>/.
KEY_FILE = "rl02_key.json"
TRAINED = "rl2"  # The evaluation's name for the last round's merged model.
MAX_GROUPS = 2_000  # Every training question with a signal.
RL2 = {**RL, "lr": 1e-4, "kl_beta": 0.01}  # The card: RL01's lr five times, its KL weight a quarter; the rest as RL01.
LORA = dict(LORA_RL)
AMP = "auto"  # bf16 where the GPU has it (an A100), else RL01's fp16 with the loss scale.
ARM_LIMIT_MIN = 600  # A round's training estimate above it is an engineering failure.
RUN_LIMIT_MIN = 23 * 60
KERNEL = "fla"  # Notebook 233 installs fla-core; the smoke stops if the linear attention still runs transformers' torch loop.
# Round 1's samples were drawn by the second run of notebook 233 (bundle e8af66c, run rl02train_20261117T022825Z), which was stopped during
# round 1's training to make the training faster. The sampler has not changed since, so round 1 keeps those samples: its groups and
# experiment stay the same, and its checkpoint in weights/rl02/rl2_1/ continues. The later rounds' samples are the running bundle's.
KEPT_SAMPLES = {1: "e8af66c35db2"}


def pack_folder(pack_root: Path, round_: int) -> Path:
    """A round's samples: pack_root (Drive data/rl02/<commit>/) / r<round>, or the kept commit's folder beside it for a round in KEPT_SAMPLES."""
    root = Path(pack_root)
    if round_ in KEPT_SAMPLES:
        root = root.parent / KEPT_SAMPLES[round_]
    return root / f"r{round_}"


def arm_of(round_: int) -> str:
    return f"rl2_{round_}"


def start_of(round_: int) -> tuple:
    """The (folder under Drive weights/, arm) a round starts from: RL01's rl1, then the previous round's merged model."""
    if not 1 <= round_ <= ROUNDS:
        raise ValueError(f"巡は 1〜{ROUNDS}: {round_}")
    return START if round_ == 1 else (FOLDER, arm_of(round_ - 1))


def start_folder(weights: Path, round_: int) -> Path:
    folder, arm = start_of(round_)
    return merged_folder(Path(weights) / folder, arm)


def round_folder(weights: Path, round_: int) -> Path:
    return merged_folder(Path(weights) / FOLDER, arm_of(round_))


def merged_sha(folder: Path) -> dict | None:
    path = Path(folder) / MERGED_DONE
    return json.loads(path.read_text(encoding="utf-8"))["sha256"] if path.exists() else None


def last_round(weights: Path) -> int:
    """The last round whose merged model is finished, 0 if none."""
    done = [round_ for round_ in range(1, ROUNDS + 1) if (round_folder(weights, round_) / MERGED_DONE).exists()]
    return max(done, default=0)


def final_folder(weights: Path) -> Path:
    """rl2: the last finished round's merged model. With none, round 1's folder, which the evaluation then finds missing."""
    return round_folder(weights, max(1, last_round(weights)))


def experiment_of(groups: list, base_sha: dict, round_: int) -> str:
    """A round's identity: its groups, the settings, the round and the very weights it starts from."""
    return digest({"groups": groups_digest(groups), "rl": RL2, "lora": LORA, "round": round_, "base": base_sha})
