#!/usr/bin/env python3
"""Check a submission-lane notebook against the competition rules before it goes to Colab.

Usage:
    python3 scripts/check_run_notebook.py notebooks/<run_id>.ipynb

Catches what a rule or a lost run would punish:
  OUTPUTS_PRESENT       a cell carries outputs (they could hold questions)
  CELL_ORDER            an official cell is gone, duplicated or out of order
  FROZEN_CHANGED        [step7.2] / [step8.1] differ from the official baseline (rule 6.5)
  DISPLAYS_VALUE        a cell ends in a bare expression, which Colab would show on screen
  PRINTS_QUESTION_DATA  print/display of a question-derived variable (rule 6.2)
  MODEL_NOT_ALLOWED     a model/revision pair outside the allowed list (rule 6.1)
  GENERATOR_NOT_ALLOWED the LLM is not Qwen/Qwen3.5-0.8B or a declared derivative of it
  EXTERNAL_API          an external LLM API client appears (rules 6.1, 6.6)
  ALLOWED_DATA_LOADED   a training or CV dataset appears in a submission run (rule 6.2)
  UNDEFINED_NAME        a cell uses a name no earlier cell defines (a NameError after hours)
Prints a JSON verdict; exit code 0 only on PASS.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "baseline" / "rag_baseline.clean.ipynb"
BASELINE_META_PATH = ROOT / "baseline" / "BASELINE.json"
DERIVED_MODELS_PATH = ROOT / "configs" / "derived_models.json"

# The official notebook marks these two "編集不要"; rule 6.5 forbids changing LLM inference.
FROZEN_CELLS = ("step7.2 generator", "step8.1 generation")
GENERATION_CONFIG_CELL = "step7.1 generation-config"
LLM_MODEL = "Qwen/Qwen3.5-0.8B"
# 配布物・使用可能モデル一覧.pdf (2026-11-02)
ALLOWED_MODELS = {
    "cl-nagoya/ruri-v3-310m": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "cl-nagoya/ruri-v3-reranker-310m": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "Qwen/Qwen3-Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    LLM_MODEL: "2fc06364715b967f1860aea9cf38778875588b17",
}
QUESTION_DATA_NAMES = {
    "questions", "question", "TARGET_QUESTIONS", "_query_texts", "query", "queries",
    "generation_inputs", "contexts", "prompts", "outputs", "raw", "answer", "submission",
}
EXTERNAL_API_MARKERS = ("openai", "anthropic", "generativeai", "google.genai", "mistralai", "cohere", "litellm")
ALLOWED_DATA_MARKERS = ("jemhop", "niilc", "auto-wiki-qa", "tydiqa", "jaquad", "jsquad", "jglue", "cv_items", "cv01",
                        "ruri-dataset", "ruri-v3-dataset")
CELL_NAME = re.compile(r"# \[((?:step|ops)[\w.]* [\w-]+)\]")
MAGIC_LINE = re.compile(r"\s*(!|%[A-Za-z%])")


def cell_text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def cell_name(cell: dict) -> str | None:
    if cell.get("cell_type") != "code":
        return None
    match = CELL_NAME.match(cell_text(cell))
    return match.group(1) if match else None


def cell_sources(notebook: dict) -> list[str]:
    return [cell_text(cell) for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]


def python_part(source: str) -> str:
    # A line starting with "% (" is a continued %-format expression, not a magic.
    return "\n".join(l for l in source.splitlines() if not MAGIC_LINE.match(l))


def undefined_names(sources: list[str]) -> list[tuple[int, list[str]]]:
    """Top-level names read before any earlier cell or this cell binds them."""
    known = set(dir(builtins)) | {"__file__", "__name__", "get_ipython", "display", "_exit_code"}
    problems = []
    for index, source in enumerate(sources):
        try:
            tree = ast.parse(python_part(source))
        except SyntaxError as error:
            problems.append((index, [f"SyntaxError: {error}"]))
            continue
        bound: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    bound.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound.add(node.name)
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        missing = sorted(used - bound - known)
        if missing:
            problems.append((index, missing))
        known |= bound
    return problems


def displays_value(tree: ast.Module) -> bool:
    """Colab shows the value of a cell's last bare expression; print() returns None and is fine."""
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return False
    value = tree.body[-1].value
    return not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "print")


def names_outside_len(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        return set()
    names = {node.id} if isinstance(node, ast.Name) else set()
    for child in ast.iter_child_nodes(node):
        names |= names_outside_len(child)
    return names


def printed_question_data(tree: ast.Module) -> list[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"print", "display"}:
            for arg in node.args:
                found |= names_outside_len(arg) & QUESTION_DATA_NAMES
    return sorted(found)


def model_pairs(tree: ast.Module) -> list[tuple[object, object]]:
    """(model, revision) of every dict literal with a "model" key; None marks a non-literal value."""
    pairs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        items = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
        if "model" in items:
            literal = [items[key].value if isinstance(items.get(key), ast.Constant) else None
                       for key in ("model", "revision")]
            pairs.append((literal[0], literal[1]))
    return pairs


def load_derived_models() -> dict:
    return json.loads(DERIVED_MODELS_PATH.read_text()) if DERIVED_MODELS_PATH.exists() else {}


def check_notebook(notebook: dict, baseline: dict | None = None, derived: dict | None = None) -> list[dict]:
    baseline = baseline or json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    derived = load_derived_models() if derived is None else derived
    problems: list[dict] = []

    def report(code: str, detail: object) -> None:
        problems.append({"code": code, "detail": detail})

    cells = notebook.get("cells", [])
    outputs = [cell_name(c) or i for i, c in enumerate(cells) if c.get("outputs") or c.get("attachments")]
    if outputs:
        report("OUTPUTS_PRESENT", outputs)

    named = {cell_name(c): c for c in cells if cell_name(c)}
    official = [cell_name(c) for c in baseline["cells"] if cell_name(c)]
    present = [cell_name(c) for c in cells if cell_name(c) and not cell_name(c).startswith("ops")]
    if present != official:
        report("CELL_ORDER", {"expected": official, "actual": present})
    official_text = {cell_name(c): cell_text(c) for c in baseline["cells"] if cell_name(c)}
    for name in FROZEN_CELLS:
        if name in named and cell_text(named[name]) != official_text[name]:
            report("FROZEN_CHANGED", name)

    allowed = {**ALLOWED_MODELS, **{model: item.get("revision") for model, item in derived.items()}}
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        name = cell_name(cell) or "(unnamed)"
        text = cell_text(cell)
        lowered = text.lower()
        hits = [marker for marker in EXTERNAL_API_MARKERS if marker in lowered]
        if hits:
            report("EXTERNAL_API", {"cell": name, "markers": hits})
        data_hits = [marker for marker in ALLOWED_DATA_MARKERS if marker in lowered]
        if data_hits:
            report("ALLOWED_DATA_LOADED", {"cell": name, "markers": data_hits})
        try:
            tree = ast.parse(python_part(text))
        except SyntaxError:
            continue  # reported by undefined_names below
        if displays_value(tree):
            report("DISPLAYS_VALUE", name)
        printed = printed_question_data(tree)
        if printed:
            report("PRINTS_QUESTION_DATA", {"cell": name, "names": printed})
        pairs = model_pairs(tree)
        for model, revision in pairs:
            if model not in allowed or revision != allowed[model]:
                report("MODEL_NOT_ALLOWED", {"cell": name, "model": model, "revision": revision})
        if name == GENERATION_CONFIG_CELL:
            bases = [m == LLM_MODEL or derived.get(m, {}).get("base") == LLM_MODEL for m, _ in pairs]
            if not bases or not all(bases):
                report("GENERATOR_NOT_ALLOWED", [m for m, _ in pairs])

    sources = cell_sources(notebook)
    for index, missing in undefined_names(sources):
        report("UNDEFINED_NAME", {"cell": CELL_NAME.match(sources[index]).group(1) if CELL_NAME.match(sources[index])
                                  else index, "names": missing})
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    problems = check_notebook(json.loads(args.notebook.read_text(encoding="utf-8")))
    print(json.dumps({"notebook": str(args.notebook), "status": "PASS" if not problems else "FAIL",
                      "problems": problems}, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
