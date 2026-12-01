#!/usr/bin/env python3
"""Copy files to Drive safely (Colab side) — used by generated notebooks and long jobs.

Why: writes to a Drive FUSE mount can fail silently (a large overwrite that looks fine but is
truncated), and a Colab disconnect loses everything not yet mirrored. So:
  - write to <dst>.partial, compare sha256 with the source, then os.replace -> <dst>
  - never overwrite a different existing file silently (keep it, write <dst>.conflict-<sha8>)
  - call mirror_tree() periodically from long jobs (per video / per fold), not only at the end

Usage from a job:
    from ops_mirror import mirror_tree
    mirror_tree(Path('/content/run/out'), Path('/content/drive/MyDrive/PROJ/runs/<run_id>'))
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mirror_file(src: Path, dst: Path) -> str:
    """Copy one file; return 'same', 'copied' or 'conflict'. Raises on a verification failure."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and sha256_file(dst) == src_sha:
            return "same"
        dst = dst.with_name(f"{dst.name}.conflict-{src_sha[:8]}")
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        partial.unlink()
    shutil.copyfile(src, partial)
    with partial.open("rb") as stream:
        os.fsync(stream.fileno())
    if sha256_file(partial) != src_sha:
        partial.unlink()
        raise RuntimeError(f"mirror verification failed: {src} -> {dst}")
    os.replace(partial, dst)
    return "conflict" if ".conflict-" in dst.name else "copied"


def mirror_tree(src_root: Path, dst_root: Path, pattern: str = "**/*", skip: tuple = ()) -> dict:
    """`skip` names files still being written: one that grows during the copy fails the verification."""
    counts = {"same": 0, "copied": 0, "conflict": 0}
    for src in sorted(src_root.glob(pattern)):
        if src.is_file() and not src.name.endswith(".partial") and src.name not in skip:
            counts[mirror_file(src, dst_root / src.relative_to(src_root))] += 1
    print(f"OPS_MIRROR {src_root} -> {dst_root} {counts}", flush=True)
    return counts
