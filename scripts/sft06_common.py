"""What SFT06's data job and training job share: the arm, the rows, the marker that says the rows are whole, and the safe failure record.

The card is prompts/2026-11-12_SFT06.md. scripts/sft06_data.py writes the rows to Drive data/sft06/<commit>/ and
scripts/sft06_train.py trains sft_hop on them into Drive weights/sft06/sft_hop/. A row is one JSON line:
    {"id": str, "source": "jemhopqa" | "niilc", "kind": "compositional" | "comparison" | "niilc", "split": "train" | "dev",
     "contexts": "real" | "pseudo" | "search", "prompt": str, "target": str}
prompt is the titles_hop cell's own LLM_PROMPTS["hop"] with the first stage's five contexts, and target the compact
JSON {"bridge":"B","query":"Bの関係"} (empty strings for the rows that teach no bridge). No data, no model here.
"""
from __future__ import annotations

import hashlib
import json
import sys
import traceback
from pathlib import Path

from cv01_job import STAGE, log, write_json
from sft01_common import ROWS, TRAIN as SFT01_TRAIN

CARD = "prompts/2026-11-12_SFT06.md"
ARM = "sft_hop"
EPOCHS = 3  # The card: three epochs, each its own shuffle; nothing else differs from SFT01's settings.
TRAIN = {**SFT01_TRAIN, "epochs": EPOCHS}
KINDS = ("compositional", "comparison", "niilc")
EMPTY_KINDS = ("comparison", "niilc")  # The rows that teach the empty answer, in the card's order: half each.
CONTEXT_KINDS = ("real", "pseudo", "search")  # B seen in the five, the first article written in, the five as searched.
MIN_COMPOSITIONAL = 150  # The card: fewer compositional rows stop before training (総合「未検証」).
MAX_LOSS_RATIO = 0.8  # The card's engagement: the compositional dev loss falls by 20% or more.
CV34_COMMIT = "c833f19197c4"  # CV34's pack: its hop_r2 shows which five documents the cell read for each CV question.
CV34_HOP = Path("hop") / "hop_r2.json"
DATA_RULES = 1  # SFT06's own; a set made under other rules is never trained on.
DONE = "done.json"
FAILURE = "failure.json"
PROGRESS: dict = {}  # Counts only, for failure.json: the jobs keep it up to date as they go.


class EngineeringFailure(RuntimeError):
    """One of the card's engineering failures. Its message is built from names and counts only, so it may be printed."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hop_target(bridge: str, query: str) -> str:
    """The cell's HOP_SCHEMA form with no spaces."""
    return json.dumps({"bridge": bridge, "query": query}, ensure_ascii=False, separators=(",", ":"))


EMPTY_TARGET = hop_target("", "")


def marker_of(rows_path: Path, rows: list, passes_floor: bool, n_compositional: int) -> dict:
    """What the training checks before it trusts the rows: the count and the SHA-256 of the very file it reads."""
    by = {name: {} for name in ("split", "kind", "contexts")}
    for row in rows:
        for name, found in by.items():
            found[row[name]] = found.get(row[name], 0) + 1
    return {"rules": DATA_RULES, "n_rows": len(rows), "sha256": sha256_file(rows_path), "n_compositional": n_compositional, "passes_floor": passes_floor,
            "min_compositional": MIN_COMPOSITIONAL, **{f"by_{name}": dict(sorted(found.items())) for name, found in by.items()}}


def finished(folder: Path) -> dict | None:
    """The marker, when it is there, under these rules, and the rows beside it are the ones it counted."""
    folder = Path(folder)
    if not (folder / DONE).exists() or not (folder / ROWS).exists():
        return None
    marker = json.loads((folder / DONE).read_text(encoding="utf-8"))
    if marker.get("rules") != DATA_RULES or marker.get("sha256") != sha256_file(folder / ROWS):
        return None
    lines = [line for line in (folder / ROWS).read_text(encoding="utf-8").splitlines() if line]
    return marker if len(lines) == marker.get("n_rows") else None


def rows_folder(data_root: Path, commit: str) -> Path:
    """This bundle's own rows (the data and training bundles are built from one commit): no other set is ever taken."""
    folder = Path(data_root) / commit
    marker = finished(folder)
    if marker is None:
        raise EngineeringFailure(f"SFT06 の学習データが data/sft06/{commit}/ にない、または行の数か SHA-256 が記録と違う")
    if not marker["passes_floor"]:
        raise EngineeringFailure(f"compositional の行が {marker['n_compositional']} 行で {MIN_COMPOSITIONAL} 行に届かない。学習しない（総合「未検証」）")
    return folder


def read_rows(folder: Path) -> list:
    return [json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line]


def hop_cell_values() -> dict:
    """RUN023's step5.1 with no second stage: the first stage the titles_hop arms read their five from, and no search LLM."""
    from cv28_job import RUN023
    from cv06_job import PIPELINE_CELL
    return {**RUN023[PIPELINE_CELL], "SECOND_STAGE": "none"}


def hop_cell() -> str:
    from check_run_notebook import cell_name, cell_text
    from cv06_job import CELL_PATH, PIPELINE_CELL
    from make_run_notebook import build
    notebook = build({"run_id": "sft06_first_stage", "set": {PIPELINE_CELL: hop_cell_values()}, "replace_cells": {PIPELINE_CELL: CELL_PATH}},
                     {"drive_project_colab": "/nonexistent"}, {"generator": "sft06"})
    return next(cell_text(c) for c in notebook["cells"] if cell_name(c) == PIPELINE_CELL)


def cell_namespace(folder: Path) -> dict:
    """The cell loaded with no questions and no chunk files, so its prompt and functions can be read alone."""
    import contextlib
    import io

    from cv18_job import smoke_namespace
    namespace = smoke_namespace(Path(folder))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(hop_cell(), "<step5.1 pipeline>", "exec"), namespace)
    return namespace


def hop_template(folder: Path) -> str:
    """The prompt the titles_hop arms send, read from the cell rather than written again here."""
    return cell_namespace(folder)["LLM_PROMPTS"]["hop"]


def frames_of(error: BaseException) -> list:
    """Where it failed: file, line and function only. Never the message, never a value."""
    return [f"{Path(frame.filename).name}:{frame.lineno} {frame.name}" for frame in traceback.extract_tb(error.__traceback__)]


def failure_record(error: BaseException) -> dict:
    """The card's record of an exception: the stage, the type and counts. A message only when the job wrote it from names and counts."""
    record = {"stage": STAGE["name"], "type": type(error).__name__, "counts": dict(PROGRESS), "frames": frames_of(error)}
    if isinstance(error, EngineeringFailure):
        record["message"] = str(error)
    return record


def report_failure(out: Path, error: BaseException) -> dict:
    record = failure_record(error)
    write_json(Path(out) / FAILURE, record)
    log("止まった / 段階:", record["stage"], "/ 例外:", record["type"], "/ 件数:", record["counts"])
    if "message" in record:
        log("engineering 失敗:", record["message"])
    log("場所:", " → ".join(record["frames"][-6:]))
    return record


def guarded(out: Path, work) -> int:
    """Run work(); on any exception write failure.json and print names and counts only, with no traceback body (the card's 出力)."""
    try:
        work()
    except Exception as error:  # noqa: BLE001  Every exception: a KeyError keyed by a question carries the question.
        Path(out).mkdir(parents=True, exist_ok=True)
        report_failure(out, error)
        sys.stdout.flush()
        return 1
    return 0


COMMIT_STAMP = "commit.json"  # Written into {OUT} first, so a run cut before the notebook's ops_run.json still names its bundle commit.


def stamp_commit(out: Path, name: str, commit: str | None) -> None:
    """The bundle commit (12) and the notebook name, for CV35 to find this run by. Names and a commit only."""
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / COMMIT_STAMP).write_text(json.dumps({"name": name, "commit": (commit or "")[:12] or None}, ensure_ascii=False) + "\n", encoding="utf-8")
