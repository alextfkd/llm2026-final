#!/usr/bin/env python3
"""Make the clean baseline from the official notebook WITHOUT ever showing its outputs.

Usage (a person runs this when the organizers update the notebook; agents are denied that path):
    python3 scripts/strip_notebook.py <path to the official rag_baseline.ipynb>

The official file carries executed outputs, and [step6.2] displays generation_inputs, so those
outputs can hold the questions, which participants and coding agents must not read (rules 6.2, 6.6).
Prints only hashes and sizes; writes baseline/rag_baseline.clean.ipynb and baseline/BASELINE.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_run_notebook import BASELINE_META_PATH, BASELINE_PATH, FROZEN_CELLS, cell_name, cell_text  # noqa: E402


def strip(notebook: dict) -> dict:
    for cell in notebook["cells"]:
        cell["metadata"] = {}
        cell.pop("attachments", None)
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    notebook["metadata"].pop("widgets", None)
    return notebook


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("official", type=Path)
    args = parser.parse_args()

    raw = args.official.read_bytes()
    notebook = strip(json.loads(raw))
    text = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    frozen = {cell_name(c): hashlib.sha256(cell_text(c).encode("utf-8")).hexdigest()
              for c in notebook["cells"] if cell_name(c) in FROZEN_CELLS}
    if sorted(frozen) != sorted(FROZEN_CELLS):
        raise SystemExit(f"the official notebook no longer has the frozen cells: {sorted(frozen)}")
    meta = {
        "official_sha256": hashlib.sha256(raw).hexdigest(),
        "official_bytes": len(raw),
        "clean_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "clean_bytes": len(text.encode("utf-8")),
        "frozen_cells_sha256": frozen,
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(text, encoding="utf-8")
    BASELINE_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
