"""SFT13: what its training and its evaluation share. The card is prompts/2026-11-26_SFT13.md.

One arm, sft13_twice: sft10_pair's merged weights, trained once more on sft10_pair's own rows at half the learning rate.
"""
from __future__ import annotations

import sft01_common
import sft10_common
from sft07_common import digest, keys_of as row_keys_of

ARM = "sft13_twice"
FOLDER = ARM  # weights/sft01/<FOLDER>/: the checkpoint, the merged model and the key file.
KEY_FILE = "sft13_key.json"  # In the arm's folder: the experiment its checkpoint and merged model belong to.
BASE_ARM, BASE_FOLDER = sft10_common.ARM, sft10_common.FOLDER  # The weights it starts from: weights/sft01/sft10_pair_r1/merged/.
# sft10_pair's experiment: RUN043's answer model (audits/sft10eval_20261125T011446Z/models.json; runs/sft10train_20261124T083757Z).
BASE_EXPERIMENT = "c33203266ba661fde37a3d4362142e9519f79f125dadab99be9032874d59e272"
BASE_DEV_LOSS = 0.11702  # sft10_pair's loss on the 200 dev rows after its own training: what this training must start from.
DEV_LOSS_TOLERANCE = 0.005
LR = 5e-5  # Half of SFT01's.
TRAIN = {**sft01_common.TRAIN, "lr": LR}
ROW_KEYS = ("rows", "order", "prompts")
ARM_LIMIT_MIN = 1_200  # About 9 hours on an A100; a T4 would take about 20, in runs that continue from the checkpoint.
RUN_LIMIT_MIN = 23 * 60


def keys_of(rows: list, base_experiment: str = BASE_EXPERIMENT) -> dict:
    """Hashes only. The rows, the order and the prompts are the base model's (sft10_pair's); the experiment is this training's own: the
    same rows with this learning rate, on that model's weights."""
    found = {name: value for name, value in row_keys_of(rows).items() if name in ROW_KEYS}
    found["experiment"] = digest({**found, "train": TRAIN, "lora": sft01_common.LORA, "max_tokens": sft01_common.MAX_TOKENS, "base": base_experiment})
    return found
