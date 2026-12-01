#!/usr/bin/env python3
"""Generate a submission-lane Colab notebook: the official baseline plus one run config.

Usage:
    python3 scripts/make_run_notebook.py configs/runs/<run_id>.json [--to-drive] [--allow-dirty]

Why not the bundle lane: rule 6.5 requires the official RAG code, with only retrieval and the
inference options changed, so the submission notebook stays the official cell list.

A run config holds:
    {"run_id": "run002", "note": "...",
     "set": {"step1.1 config": {"RETRIEVERS": ["bm25", "ruri"]},
             "step7.1 generation-config": {"GENERATOR.temperature": 0.7}},
     "replace_cells": {"step5.1 pipeline": "src/cells/step5_1_pipeline.py"}}
`set` replaces the value of a top-level assignment (dotted keys reach into dict literals) and fails
on an unknown name. `replace_cells` swaps a whole cell for a file under src/cells/ whose first line
is the same `# [name]`. Neither can touch the frozen cells.

The generator always (a) stops [step6.2] from displaying generation_inputs, which holds the
questions, (b) records the start time in [step1.1] and checks the GPU there, warning unless it is a
T4 (submissions run on a T4: another GPU mixes into the difference between two runs; nvidia-smi, so
CUDA starts where the official cells start it), (c) appends [ops.9 finish]: a format check, the same
GPU warning, and a copy of the question-free records to Drive runs/<run_id>/. Then check_run_notebook
must pass.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_run_notebook import (BASELINE_META_PATH, BASELINE_PATH, FROZEN_CELLS, cell_name, cell_text,  # noqa: E402
                                check_notebook)
from ops_mirror import mirror_file  # noqa: E402

VALIDATE_CELL = "step6.2 validate"
VALIDATE_LINE = "validate_generation_inputs(generation_inputs)"
CONFIG_CELL = "step1.1 config"
T0_LINES = ("import time\n"
            "_OPS_T0 = time.time()   # 実行時間の記録（T4 180分枠の確認用。[ops.9 finish] で使う）\n"
            "import subprocess\n"
            "try:   # 提出の RUN は T4 で回す（GPU が違うと、点の差に GPU の違いが混ざる）。CUDA はここでは起こさない\n"
            "    _OPS_GPU = subprocess.run([\"nvidia-smi\", \"--query-gpu=name\", \"--format=csv,noheader\"], capture_output=True, text=True, timeout=60).stdout.strip() or None\n"
            "except (OSError, subprocess.SubprocessError):\n"
            "    _OPS_GPU = None\n"
            "if not (_OPS_GPU and \"T4\" in _OPS_GPU):\n"
            "    print(\"[警告] GPU が T4 ではありません（%s）。提出の RUN は T4 で回してください。比べる RUN と GPU が違うと、点の差に GPU の違いが混ざります。\" % _OPS_GPU)\n")
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
CONFIG_KEYS = {"run_id", "note", "set", "replace_cells"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_source(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def find_value(tree: ast.Module, dotted: str) -> ast.expr:
    head, *path = dotted.split(".")
    node = None
    for statement in tree.body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == head):
            node = statement.value
    if node is None:
        raise KeyError(f"no top-level assignment to {head!r}")
    for key in path:
        if not isinstance(node, ast.Dict):
            raise KeyError(f"{dotted!r}: {key!r} is not inside a dict literal")
        match = [v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == key]
        if not match:
            raise KeyError(f"{dotted!r}: no key {key!r}")
        node = match[0]
    return node


def set_value(source: str, dotted: str, value: object) -> str:
    """Replace one literal, keeping the rest of the cell (comments included) byte for byte."""
    node = find_value(ast.parse(source), dotted)
    data = source.encode("utf-8")  # ast offsets count UTF-8 bytes
    lines = data.split(b"\n")
    start = sum(len(line) + 1 for line in lines[:node.lineno - 1]) + node.col_offset
    end = sum(len(line) + 1 for line in lines[:node.end_lineno - 1]) + node.end_col_offset
    return (data[:start] + repr(value).encode("utf-8") + data[end:]).decode("utf-8")


def ops_finish_source(ops: dict) -> str:
    return f'''# [ops.9 finish] 記録だけのセル（提出ファイルは変更しない。質問・回答は表示も保存もしない）
import hashlib, json, os, shutil, time

OPS = {ops!r}


def ops_submission_problems(rows, expected_q_ids):
    # 問題の種類だけを返す。中身は返さない
    if not isinstance(rows, list):
        return ["配列ではない"]
    problems = []
    if len(rows) != len(expected_q_ids):
        problems.append("件数が実行対象の質問数と違う")
    if any(not isinstance(row, dict) or set(row) != {{"q_id", "answer", "chunk"}} for row in rows):
        problems.append("項目が q_id・answer・chunk の3つではない行がある")
        return problems
    if [row["q_id"] for row in rows] != expected_q_ids:
        problems.append("q_id が質問の並びと違う")
    if any(row["answer"] is not None and not isinstance(row["answer"], str) for row in rows):
        problems.append("answer が文字列でも null でもない行がある")
    if any(row["chunk"] is not None and (type(row["chunk"]) is not int or row["chunk"] < 0) for row in rows):
        problems.append("chunk が非負整数でも null でもない行がある")
    return problems


def ops_copy(src, dst):
    # 一時名に書いて照合してから置き換える
    tmp = dst + ".partial"
    shutil.copyfile(src, tmp)
    with open(src, "rb") as a, open(tmp, "rb") as b:
        if hashlib.sha256(a.read()).digest() != hashlib.sha256(b.read()).digest():
            raise RuntimeError("Drive への複製の照合に失敗: " + dst)
    os.replace(tmp, dst)


with open(SUBMISSION_PATH, "rb") as _ops_file:
    _ops_raw = _ops_file.read()
_ops_problems = ops_submission_problems(json.loads(_ops_raw), [_q["q_id"] for _q in TARGET_QUESTIONS])
_ops_elapsed = time.time() - _OPS_T0
_ops_t4 = bool(ENV["gpu"] and "T4" in ENV["gpu"])
_ops_dest = os.path.join(OPS["drive_project_colab"], "runs", RUN_ID)
os.makedirs(_ops_dest, exist_ok=True)
for _ops_name in ("retrieval_config.json", "generation_config.json"):
    ops_copy(os.path.join(RUN_DIR, _ops_name), os.path.join(_ops_dest, _ops_name))
_ops_meta_tmp = "/tmp/ops_run_meta_" + RUN_ID + ".json"
with open(_ops_meta_tmp, "w", encoding="utf-8") as _ops_file:
    json.dump(dict(OPS, run_id=RUN_ID, format_ok=not _ops_problems, format_problems=_ops_problems,
                   full_run=QUESTION_LIMIT is None, submission_sha256=hashlib.sha256(_ops_raw).hexdigest(),
                   elapsed_sec=round(_ops_elapsed), gpu=ENV["gpu"], gpu_is_t4=_ops_t4,
                   finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              _ops_file, ensure_ascii=False, indent=2)
ops_copy(_ops_meta_tmp, os.path.join(_ops_dest, "run_meta.json"))

print("形式の確認:", "OK" if not _ops_problems else "NG")
print("submission_sha256:", hashlib.sha256(_ops_raw).hexdigest())
print("実行時間: %.0f 分（上限 180 分）" % (_ops_elapsed / 60))
print("記録の保存先:", _ops_dest)
if QUESTION_LIMIT is not None:
    print("[注意] QUESTION_LIMIT で一部だけ実行した結果なので提出しないこと")
if not _ops_t4:
    print("[警告] T4 以外の GPU で実行した（%s）。比べる RUN と GPU が違うと、点の差に GPU の違いが混ざる" % ENV["gpu"])
if _ops_problems:
    raise RuntimeError("提出ファイルの形式が不正: %s" % _ops_problems)
'''


def header_markdown(config: dict) -> str:
    return (
        f"# llm2final — {config['run_id']}\n\n"
        f"{config.get('note', '')}\n\n"
        "`scripts/make_run_notebook.py` の生成物です。手で編集しないでください"
        f"（設定は repo の `configs/runs/{config['run_id']}.json`）。\n\n"
        "**実行はご本人が行ってください**（ルール 6.1: Colab の実行はコーディングエージェントに委任できません）。\n\n"
        "1. ランタイムのタイプを **T4 GPU**（L4 や A100 にしない。T4 でなければ警告が出る）、バージョンを **2026.07** にする\n"
        "2. `[step0.1 setup-install]` を実行し、**セッションを再起動**する\n"
        "3. `[step1.1 config]` から最後の `[ops.9 finish]` まで順に実行する（「すべてのセルを実行」は使わない）\n"
        "4. 最後のセルの「形式の確認: OK」を見てから提出する\n\n"
        "**配布版との違い**: `[step6.2]` の戻り値を `_` で受ける（質問を画面に出さないため）、"
        "`[step1.1]` に開始時刻の記録と GPU の確認（T4 でなければ警告）を追加、末尾に `[ops.9 finish]` を追加。\n\n"
        f"**この実行の変更点**: `set` = `{json.dumps(config.get('set', {}), ensure_ascii=False)}` / "
        f"`replace_cells` = `{json.dumps(sorted(config.get('replace_cells', {})), ensure_ascii=False)}`\n"
    )


def build(config: dict, ops_config: dict, provenance: dict, root: Path = ROOT) -> dict:
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    run_id = config["run_id"]
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"run_id may only use letters, digits, _ and -: {run_id!r}")
    notebook = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    cells = {cell_name(cell): cell for cell in notebook["cells"] if cell_name(cell)}
    replacements = config.get("replace_cells", {})
    settings = {CONFIG_CELL: {"RUN_ID": run_id}}
    for name, values in config.get("set", {}).items():
        settings[name] = {**settings.get(name, {}), **values}

    for name in [*replacements, *settings]:
        if name in FROZEN_CELLS:
            raise ValueError(f"{name} is frozen by rule 6.5")
        if name not in cells:
            raise ValueError(f"no official cell named {name!r}; have {sorted(cells)}")
    for name, relative in replacements.items():
        path = (root / relative).resolve()
        if (root / "src" / "cells").resolve() not in path.parents:
            raise ValueError(f"a replacement cell must live under src/cells/: {relative}")
        text = path.read_text(encoding="utf-8")
        if cell_name({"cell_type": "code", "source": text}) != name:
            raise ValueError(f"{relative} must start with '# [{name}]'")
        cells[name]["source"] = to_source(text)
    for name, values in settings.items():
        text = cell_text(cells[name])
        for dotted, value in values.items():
            text = set_value(text, dotted, value)
        cells[name]["source"] = to_source(text)

    if VALIDATE_CELL not in replacements:
        text = cell_text(cells[VALIDATE_CELL])
        if not text.rstrip().endswith("\n" + VALIDATE_LINE):
            raise ValueError(f"[{VALIDATE_CELL}] no longer ends the way the display patch expects")
        patched = text.rstrip()[:-len(VALIDATE_LINE)] + "_ = " + VALIDATE_LINE + "   # 戻り値（質問を含む）を画面に出さない\n"
        cells[VALIDATE_CELL]["source"] = to_source(patched)
    first, _, rest = cell_text(cells[CONFIG_CELL]).partition("\n")
    cells[CONFIG_CELL]["source"] = to_source(first + "\n" + T0_LINES + rest)

    ops = {**provenance, "drive_project_colab": ops_config["drive_project_colab"]}
    notebook["cells"].insert(0, {"cell_type": "markdown", "id": "ops-header", "metadata": {},
                                 "source": to_source(header_markdown(config))})
    notebook["cells"].append({"cell_type": "code", "id": "ops-finish", "execution_count": None, "metadata": {},
                              "outputs": [], "source": to_source(ops_finish_source(ops))})
    notebook["metadata"]["llm2final"] = provenance
    return notebook


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def make_provenance(config_path: Path, config: dict, allow_dirty: bool) -> dict:
    dirty = git("status", "--porcelain", "--untracked-files=no")
    relative = config_path.resolve().relative_to(ROOT)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(relative)], cwd=ROOT,
                             capture_output=True).returncode == 0
    if not allow_dirty and (dirty or not tracked):
        raise SystemExit("commit the config and your changes first (the notebook records one commit):\n"
                         + (dirty or f"untracked: {relative}"))
    return {
        "generator": "scripts/make_run_notebook.py",
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(dirty) or not tracked,
        "run_config": str(relative),
        "run_config_sha256": sha256_text(json.dumps(config, ensure_ascii=False, sort_keys=True)),
        "baseline_clean_sha256": json.loads(BASELINE_META_PATH.read_text())["clean_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--to-drive", action="store_true", help="copy to Drive notebooks/ for opening in Colab")
    parser.add_argument("--allow-dirty", action="store_true", help="for a local look only; never for a real run")
    args = parser.parse_args()
    if args.to_drive and args.allow_dirty:
        raise SystemExit("--to-drive needs a committed state")

    ops_config = json.loads((ROOT / "ops_config.json").read_text())
    config = json.loads(args.config.read_text(encoding="utf-8"))
    actual = hashlib.sha256(BASELINE_PATH.read_bytes()).hexdigest()
    expected = json.loads(BASELINE_META_PATH.read_text())["clean_sha256"]
    if actual != expected:
        raise SystemExit(f"baseline changed: {actual} != {expected}; re-create it with scripts/strip_notebook.py")

    notebook = build(config, ops_config, make_provenance(args.config, config, args.allow_dirty))
    problems = check_notebook(notebook)
    if problems:
        print(json.dumps({"status": "FAIL", "problems": problems}, ensure_ascii=False, indent=2))
        return 1
    path = ROOT / "notebooks" / f"{config['run_id']}.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    result = {"status": "PASS", "notebook": str(path), "commit": notebook["metadata"]["llm2final"]["commit"][:12]}
    if args.to_drive:
        dest = Path(ops_config["drive_project"]) / "notebooks" / path.name
        if dest.exists():
            raise SystemExit(f"already on Drive, and Colab may have saved over it; use a new run_id: {dest}")
        mirror_file(path, dest)
        result["drive"] = str(dest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
