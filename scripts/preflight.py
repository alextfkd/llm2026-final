#!/usr/bin/env python3
"""Refuse to run when the source of truth or an output location is cloud-synced.

Usage:
    python3 scripts/preflight.py [--output-root PATH ...]

Checks (all must pass):
  SOURCE_SYNCED   the repo itself lives under a cloud-synced path (Drive/Dropbox/iCloud)
  GIT_ON_DRIVE    a .git directory exists inside the Drive project folder
  OUTPUT_SYNCED   an explicit --output-root resolves into a cloud-synced path
  DIRTY_TREE      uncommitted changes to tracked files (bundles must come from a commit)
  QUESTION_DATA   a tracked file looks question-derived, or a tracked notebook has outputs
Prints a JSON verdict; exit code 0 only on PASS.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_no_question_data import problems_in, tracked_files  # noqa: E402

SYNCED_MARKERS = (
    "/Library/CloudStorage/",
    "/Google Drive/",
    "/content/drive/",
    "/Library/Mobile Documents/",
    "/Dropbox/",
)


def is_synced(path: Path) -> bool:
    text = str(path.expanduser().resolve()) + "/"
    return any(marker in text for marker in SYNCED_MARKERS)


def load_config() -> dict:
    return json.loads((ROOT / "ops_config.json").read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", action="append", default=[], type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="skip DIRTY_TREE (never for a bundle build)")
    args = parser.parse_args()

    config = load_config()
    failures: list[dict] = []

    if is_synced(ROOT):
        failures.append({"code": "SOURCE_SYNCED", "detail": str(ROOT)})

    drive_project = Path(config["drive_project"]).expanduser()
    if drive_project.exists():
        for git_dir in drive_project.glob("**/.git"):
            failures.append({"code": "GIT_ON_DRIVE", "detail": str(git_dir)})
            break

    for output in args.output_root:
        if is_synced(output):
            failures.append({"code": "OUTPUT_SYNCED", "detail": str(output)})

    for problem in problems_in(tracked_files()):
        failures.append({"code": "QUESTION_DATA", "detail": problem})

    if not args.allow_dirty:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        if status:
            failures.append({"code": "DIRTY_TREE", "detail": status.splitlines()[:10]})

    verdict = {"status": "PASS" if not failures else "FAIL", "repo": str(ROOT), "failures": failures}
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
