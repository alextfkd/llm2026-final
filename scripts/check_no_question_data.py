#!/usr/bin/env python3
"""Refuse question-derived material in this repo (rules 6.2, 6.6).

Usage:
    python3 scripts/check_no_question_data.py            # every tracked file
    python3 scripts/check_no_question_data.py --staged   # what the pre-commit hook runs

Flags files named like the questions, a submission or retrieval inputs, and any notebook that
still carries outputs. Reports paths only, never contents. Exit code 0 only when clean.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_NAME = re.compile(r"(^|/)(questions[^/]*\.json|submission[^/]*\.json|generation_inputs[^/]*)$")


def notebook_has_outputs(data: bytes) -> bool:
    try:
        notebook = json.loads(data)
    except ValueError:
        return True  # unreadable: refuse rather than guess
    return any(cell.get("outputs") or cell.get("attachments") for cell in notebook.get("cells", []))


def problems_in(files: dict) -> list[dict]:
    """files: path -> callable returning the file's bytes."""
    problems = []
    for path, read in sorted(files.items()):
        if FORBIDDEN_NAME.search(path):
            problems.append({"code": "FORBIDDEN_NAME", "path": path})
        elif path.endswith(".ipynb") and notebook_has_outputs(read()):
            problems.append({"code": "NOTEBOOK_OUTPUTS", "path": path})
    return problems


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def staged_files() -> dict:
    names = git("-c", "core.quotepath=off", "diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
    return {name: (lambda n=name: subprocess.run(["git", "show", f":{n}"], cwd=ROOT, capture_output=True,
                                                 check=True).stdout) for name in names}


def tracked_files() -> dict:
    names = git("-c", "core.quotepath=off", "ls-files").splitlines()
    return {name: (lambda n=name: (ROOT / n).read_bytes()) for name in names if (ROOT / name).exists()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    problems = problems_in(staged_files() if args.staged else tracked_files())
    print(json.dumps({"status": "PASS" if not problems else "FAIL", "problems": problems},
                     ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
