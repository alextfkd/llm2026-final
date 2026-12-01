"""What RL01's data job, training, evaluation and report share. The card is prompts/2026-11-16_RL01.md.

RL01 samples sft_jem's own answers to auto-wiki-qa questions that SFT05 searched, rewards each as the official score reads (the exact
answer, half; the gold chunk, half), and trains sft_jem once over the questions whose eight answers disagree (GRPO with the PPO clip and
a KL to sft_jem). No question, prompt or answer leaves Drive data/rl01/<commit>/; runs/ holds counts, numbers and hashes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cvset
from sft01_common import DEV_SHARE

ARM = "rl1"
READER = "sft_jem"  # The starting point: the answer model of RUN028 and RUN031.
KEY_FILE = "rl01_key.json"  # weights/rl01/rl1/rl01_key.json: the experiment the arm's checkpoint and merged model belong to.
MANIFEST = "manifest.json"
ROWS = "rows.jsonl"  # The chosen questions with their gold answer, gold chunks and the saved ten. Drive only.
ROWS_DONE = "rows_done.json"
SAMPLES = "samples.jsonl"  # Each question's prompt, its prompt tokens' hash, the greedy reward and K sampled answers. Drive only.
PARTS = "samples"  # samples/part_NNN.jsonl while sampling, so a cut runtime keeps what it finished.
DONE = "done.json"
SIGNAL = "signal.json"

SOURCES = ("awqa_mx", "awqa_nemo")  # SFT05's packs, as SFT07 reads them.
N_PER_SOURCE = 1_000
MIN_PROMPTS = 1_200  # The card: fewer is an engineering failure.
SELECT_SALT, SPLIT_SALT = "rl01", "rl01-split"
PART_SIZE = 100

K = 8
SAMPLING = {"n": K, "temperature": 1.0, "top_p": 1.0}  # top_k, min_p and the penalties stay at vLLM's defaults (off).
MIN_SIGNAL_SHARE, MIN_SIGNAL = 0.10, 150  # The card's gate, on the training split.
MAX_GROUPS = 1_200

LORA_RL = {"r": 16, "alpha": 32, "dropout": 0.0}  # SFT01's layers and rank; no dropout, so the ratio to sft_jem is exact.
RL = {"lr": 2e-5, "warmup_share": 0.03, "groups_per_step": 8, "clip_eps": 0.2, "kl_beta": 0.04, "epochs": 1, "seed": 0, "clip": 1.0}
ARM_LIMIT_MIN = 600  # The card: an estimate above it is an engineering failure.
RUN_LIMIT_MIN = 23 * 60  # One runtime, as SFT07's; the training continues from its checkpoint in the next.


def keyed(salt: str, row_id: str) -> str:
    return hashlib.sha256(f"{salt}\n{row_id}".encode("utf-8")).hexdigest()


def split_of(row_id: str) -> str:
    return "dev" if int(keyed(SPLIT_SALT, row_id)[:8], 16) < DEV_SHARE * 16 ** 8 else "train"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps([int(token) for token in ids]).encode("utf-8")).hexdigest()


def reward(answer, chunk, row: dict) -> float:
    """The official score's reading (RUN017, RUN018): the exact answer, half, as CV compares it; the gold chunk, half."""
    exact = isinstance(answer, str) and cvset.normalize(answer) == cvset.normalize(row["answer"])
    on_gold = chunk is not None and chunk in set(row["gold_ids"])
    return 0.5 * exact + 0.5 * on_gold


# A later card's reward is a weighted sum of these parts (RL03: prompts/2026-11-17_RL03.md). RL01 and RL02 keep reward() above.
OFFICIAL = {"exact": 0.5, "gold": 0.5}  # reward() as parts: the official score's form.
ABSTAIN = cvset.normalize(cvset.ABSTAIN_ANSWER)


def answer_kind(answer) -> str:
    """empty (no answer, or nothing left after normalizing), abstain (the official prompt's words for declining), yes_no, or span."""
    predicted = cvset.normalize(answer) if isinstance(answer, str) else ""
    if not predicted:
        return "empty"
    if predicted == ABSTAIN:
        return "abstain"
    return "yes_no" if predicted in cvset.YES_NO else "span"


def consistent(answer, chunk, ten: list, text_of) -> int:
    """1 when the answer is a span (not empty, not the abstain words, not yes or no), the cited chunk is one of the ten, and the cited chunk's
    normalized text (its body, not its title) holds the normalized answer. No gold is read: it says whether the citation is where the model's
    own answer came from. text_of(chunk_id) is the chunk's raw text."""
    if answer_kind(answer) != "span" or chunk is None or chunk not in ten:
        return 0
    return int(cvset.normalize(answer) in cvset.normalize(text_of(chunk)))


def chunk_text(chunks):
    """text_of for consistent(): the official get_chunks' text field, through eda01_job.Chunks or anything called the same way."""
    return lambda chunk_id: chunks(chunk_id)["text"]


def reward_parts(answer, chunk, row: dict, text_of) -> dict:
    """reward()'s two parts and the citation's consistency, each 0 or 1."""
    return {"exact": int(isinstance(answer, str) and cvset.normalize(answer) == cvset.normalize(row["answer"])),
            "gold": int(chunk is not None and chunk in set(row["gold_ids"])), "consistent": consistent(answer, chunk, row["ten"], text_of)}


def reward_of(parts: dict, weights: dict) -> float:
    """The weighted sum, rounded so that equal rewards compare equal (the gate counts distinct rewards)."""
    return round(sum(weight * parts[name] for name, weight in weights.items()), 6)


def has_signal(record: dict) -> bool:
    return len({sample["reward"] for sample in record["samples"]}) > 1


def signal_of(records: list) -> dict:
    """The card's gate on the training split: questions whose K rewards are not all the same."""
    train = [record for record in records if record["split"] == "train"]
    n_signal = sum(has_signal(record) for record in train)
    share = round(n_signal / len(train), 4) if train else None
    return {"n_train": len(train), "n_signal": n_signal, "share": share, "min_share": MIN_SIGNAL_SHARE, "min_signal": MIN_SIGNAL,
            "passes": bool(train) and n_signal / len(train) >= MIN_SIGNAL_SHARE and n_signal >= MIN_SIGNAL}


def training_groups(records: list, max_groups: int = MAX_GROUPS) -> list:
    """The training split's questions with a signal, in the order of SELECT_SALT, at most max_groups. Answers with the same tokens become one
    with their count; the advantage is the reward less the mean of the question's K rewards. An answer at the mean adds nothing but the KL
    term, which is zero until the model moves, so it is left out."""
    groups = []
    for record in sorted((r for r in records if r["split"] == "train" and has_signal(r)), key=lambda r: keyed(SELECT_SALT, r["id"])):
        rewards = [sample["reward"] for sample in record["samples"]]
        mean = sum(rewards) / len(rewards)
        distinct: dict = {}
        for sample in record["samples"]:
            found = distinct.setdefault(tuple(sample["ids"]), {"ids": list(sample["ids"]), "count": 0, "reward": sample["reward"], "finish": sample.get("finish")})
            found["count"] += 1
        completions = [{**found, "adv": round(found["reward"] - mean, 6)} for found in distinct.values()]
        groups.append({"id": record["id"], "prompt": record["prompt"], "prompt_sha": record["prompt_sha"], "k": len(rewards), "n_distinct": len(completions),
                       "completions": [found for found in completions if found["adv"] != 0]})
        if len(groups) >= max_groups:
            break
    return groups


def groups_digest(groups: list) -> str:
    return digest([(group["id"], group["prompt_sha"], group["k"], [(ids_sha(found["ids"]), found["count"], found["adv"]) for found in group["completions"]]) for group in groups])


def experiment_of(groups: list, base_sha: dict) -> str:
    """The training's identity: its groups, the settings and the very weights it starts from."""
    return digest({"groups": groups_digest(groups), "rl": RL, "lora": LORA_RL, "base": base_sha})


def token_terms(logp: float, old: float, ref: float, adv: float, eps: float = RL["clip_eps"], beta: float = RL["kl_beta"]) -> dict:
    """One answer token's loss, in plain floats: the reference the training's tensors are checked against in the smoke test."""
    ratio = math.exp(logp - old)
    clipped = min(max(ratio, 1 - eps), 1 + eps)
    policy = -min(ratio * adv, clipped * adv)
    kl = math.exp(ref - logp) - (ref - logp) - 1
    return {"loss": policy + beta * kl, "kl": kl, "clipped": ratio * adv > clipped * adv}


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list) -> None:
    temp = Path(str(path) + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temp.replace(path)
