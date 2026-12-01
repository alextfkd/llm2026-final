#!/usr/bin/env python3
"""Build a Colab code bundle from a COMMITTED state of this repo.

Usage:
    python3 scripts/build_bundle.py --name <experiment> [--extra PATH ...]

- Source = `git archive HEAD` (uncommitted edits are refused by preflight, so the bundle is
  always reproducible from a commit).
- `--extra` adds non-git files (e.g. a capture tar from ~/.cache, offline wheels). Each extra
  file is recorded with its sha256 in MANIFEST.json inside the zip.
- Output: dist/<name>_<commit12>.zip and dist/<name>_<commit12>.zip.sha256 (never written to
  a cloud-synced path). A human/orchestrator copies the zip to Drive `bundles/` and removes the
  previous bundle of the same experiment so that exactly one remains.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from preflight import is_synced  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--extra", action="append", default=[], type=Path,
                        help="non-git file to include under extras/<basename>")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()

    if is_synced(args.output_dir):
        raise SystemExit(f"refusing to write a bundle into a cloud-synced path: {args.output_dir}")
    # Extras land flat under extras/<basename> (labels: train_soft_v1/v2b/..., splits); two
    # files with one basename would silently shadow each other in the zip.
    names = [extra.name for extra in args.extra]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SystemExit(f"--extra basenames must be unique under extras/: {duplicates}")
    missing = [str(extra) for extra in args.extra if not extra.expanduser().is_file()]
    if missing:
        raise SystemExit(f"--extra file not found: {missing}")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit("commit your changes first; the bundle is built from HEAD only:\n" + dirty)

    commit = git("rev-parse", "HEAD")
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT,
                             capture_output=True, check=True).stdout
    manifest: dict = {
        "name": args.name,
        "commit": commit,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.name}_{commit[:12]}"
    zip_path = args.output_dir / f"{stem}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                data = tar.extractfile(member).read()
                arcname = f"source/{member.name}"
                bundle.writestr(arcname, data)
                manifest["files"][arcname] = {"bytes": len(data), "sha256": sha256_bytes(data)}
        for extra in args.extra:
            data = extra.expanduser().read_bytes()
            arcname = f"extras/{extra.name}"
            bundle.writestr(arcname, data)
            manifest["files"][arcname] = {"bytes": len(data), "sha256": sha256_bytes(data)}
        bundle.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True))

    # Re-open and verify every member against the manifest before declaring success.
    with zipfile.ZipFile(zip_path) as bundle:
        recorded = json.loads(bundle.read("MANIFEST.json"))
        for arcname, item in recorded["files"].items():
            data = bundle.read(arcname)
            if len(data) != item["bytes"] or sha256_bytes(data) != item["sha256"]:
                raise SystemExit(f"bundle verification failed at {arcname}")
    digest = sha256_bytes(zip_path.read_bytes())
    (args.output_dir / f"{stem}.zip.sha256").write_text(f"{digest}  {zip_path.name}\n")
    print(json.dumps({"bundle": str(zip_path), "sha256": digest, "commit": commit,
                      "files": len(manifest["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
