#!/usr/bin/env python3
"""Train one of SFT19's arms: the best answer model's merged weights on SFT17's whole pack of near rows (JaQuAD's made-up tens) and some of
sft11_more's own rows, at half of SFT01's learning rate. Runs on Colab (an A100) from a bundle.

Usage (from the generated notebook):
    python scripts/sft19_train.py --base sft16_last_form --mix big --out {OUT}
    python scripts/sft19_train.py --base sft11_more --mix big --out {OUT}
    python scripts/sft19_train.py --base sft16_last_form --mix duo --out {OUT}   (JaQuAD's and JSQuAD's rows, half each)
    python scripts/sft19_train.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-27_SFT19.md. --base is the weights to start from (and the layout of every prompt: sft16_last_form's rows are in
SFT16's order with its note, sft11_more's are as they are); --mix is how many rows of each kind (big, max, mid, duo). The packs must hash to
their manifests (Drive data/sft11/e8fd98db3d52/ under sft11_more; Drive data/sft17near/d8ec8f66792e/ under jaquad17_near; for duo, Drive
data/sft17jsquad/16069324e12e/ under jsquad17_near). The base's folder
(Drive weights/sft01/<base>/) must hold that model's experiment and a finished merge; the weights are copied to the local disk and checked
file by file (SFT13's copy). The arm's folder (Drive weights/sft01/<arm>/) holds sft19_key.json; a later run continues from its checkpoint.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft01_train  # noqa: E402  First: its import caps cuDNN's plan cache before anything loads torch.
import cv01_job  # noqa: E402
import cv02_job  # noqa: E402
import sft12_common  # noqa: E402
import sft13_train  # noqa: E402
import sft16_common  # noqa: E402
import sft18_train  # noqa: E402
import sft_fast  # noqa: E402
from cv01_job import log, write_json  # noqa: E402
from sft01_common import MERGED_DONE, ROWS, merged_folder  # noqa: E402
from sft07_common import keys_of as row_keys_of  # noqa: E402
from sft10_common import MANIFEST  # noqa: E402
from sft10_train import guard  # noqa: E402
from sft19_common import (ARM_LIMIT_MIN, ARMS, BASES, JSQUAD, JSQUAD_SOURCE, KEY_FILE, LR, MIXES, NEW, OLD, RUN_LIMIT_MIN, TRAIN, arm_of, first_groups, keys_of,  # noqa: E402
                          mixed)


def jsquad_rows(folder: Path) -> tuple:
    """JSQuAD's rows against their manifest. Returns (the rows, what was read and wanted: hashes only, whether they agree)."""
    rows = [row for row in (json.loads(line) for line in (Path(folder) / ROWS).read_text(encoding="utf-8").splitlines() if line) if row["source"] == JSQUAD_SOURCE]
    manifest = json.loads((Path(folder) / MANIFEST).read_text(encoding="utf-8"))
    read, wanted = row_keys_of(rows), manifest["keys"].get(JSQUAD_SOURCE) or {}
    return rows, {"read": read, "manifest": wanted, "n": manifest.get("n_rows")}, read == wanted and isinstance(manifest.get("n_rows"), int)


def run_arm(base: str, mix: str, out: Path, work: Path, old_folder: Path, new_folder: Path, weights_root: Path, commit: str, mirror_dest: Path | None = None, copy=sft13_train.copy_base,
            jsquad_folder: Path | None = None, slow: bool | None = None, **kwargs) -> dict:
    """The two packs against their manifests, the mix in the base's layout and its counts, the weights to start from, the folder's experiment,
    then SFT01's training at SFT13's rate."""
    arm, spec = arm_of(base, mix), BASES[base]
    out.mkdir(parents=True, exist_ok=True)
    old, new, hashes, ok = sft18_train.checked_rows(old_folder, new_folder)
    second, second_hashes, second_ok = (None, None, True)
    if "jsquad" in MIXES[mix]:
        if jsquad_folder is None:
            raise RuntimeError(f"engineering 失敗: {mix} は JSQuAD の行が要る")
        second, second_hashes, second_ok = jsquad_rows(jsquad_folder)
    record = {**hashes, "jsquad": second_hashes, "base": base, "base_experiment": spec["experiment"], "mix": mix, "sizes": MIXES[mix], "lr": LR}
    write_json(out / f"keys_{arm}.json", {**record, "folder": None})  # Hashes only; written before anything can stop the run.
    if not ok or not second_ok:
        raise RuntimeError("engineering 失敗: 行が manifest と合わない（sft11_more の行、JaQuAD の行、JSQuAD の行のどれか）")
    rows, counts = mixed(old, new, hashes["manifest"]["n_new"], base, mix, sft16_common.form_line() if spec["note"] else None, jsquad=second, n_jsquad=second_hashes["n"] if second_hashes else None)
    write_json(out / f"mix_{arm}.json", counts)  # Counts only.
    log("行:", counts["n_rows"], "/ JaQuAD", counts["n_jaquad"], f"（{counts['n_jaquad_groups']} 組）", "/ JSQuAD", counts["n_jsquad"], f"（{counts['n_jsquad_groups']} 組）", "/ 元の行", counts["n_replay"],
        f"（{counts['n_replay_groups']} 組）", "/ 分け方", counts["by_split"], "/ 逆の順と注意の行" if spec["turn"] else "/ 通常の並び")
    keys = keys_of(rows, base, mix)
    source = sft13_train.base_folder(weights_root, spec["folder"], spec["key_file"], spec["experiment"], base)
    write_json(out / f"keys_{arm}.json", {**keys, **record, "folder": guard(weights_root, keys["experiment"], arm, KEY_FILE)})
    mirror = cv02_job.make_mirror(out, work, mirror_dest, None)
    finished = (merged_folder(weights_root, arm) / MERGED_DONE).exists()
    limits = {"arm_limit_min": ARM_LIMIT_MIN, "run_limit_min": RUN_LIMIT_MIN}
    train_one = functools.partial(sft01_train.train_arm, **limits) if slow is None else sft_fast.chosen(slow, **limits)  # None: as it is. False: fla's kernel after its checks.
    with sft18_train.half_rate():
        return sft01_train.run_stages(out, new_folder, weights_root, commit, mirror, base_dir=None if finished else copy(source), arms=(arm,), rows_of=lambda found, name: rows,
                                      train_one=train_one, **kwargs)


def run(base: str, mix: str, out: Path, work: Path, drive: Path, mirror_dest: Path | None = None, **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(str(sft13_train.LOCAL_BASE), busy=cv02_job.gpu_busy)
    try:
        second = sft12_common.pinned_pack(drive, *JSQUAD) if "jsquad" in MIXES[mix] else None  # Only a mix that names JSQuAD needs its pack.
        return run_arm(base, mix, out, work, sft12_common.pinned_pack(drive, *OLD), sft12_common.pinned_pack(drive, *NEW), drive / "weights" / "sft01", cv02_job.bundle_commit(), mirror_dest,
                       jsquad_folder=second, **kwargs)
    finally:
        stop.set()


def check_rules() -> None:
    """The settings and the mixes on made-up rows, without a GPU: the sizes, the layouts and the experiments of the six arms."""
    plain = sft01_train.TRAIN
    if TRAIN != {**plain, "lr": 5e-5} or set(ARMS) != {f"sft19_{layout}_{mix}" for layout in ("last", "plain") for mix in ("big", "max", "mid", "duo", "full")} or NEW != ("sft17near", "d8ec8f66792e"):
        raise RuntimeError("合成データでの確認に失敗: 設定")
    if MIXES != {"big": {"jaquad": None, "replay": 8_000}, "max": {"jaquad": None, "replay": None}, "mid": {"jaquad": 16_000, "replay": 4_000},
                 "duo": {"jaquad": 11_000, "jsquad": 11_000, "replay": 8_000}, "full": {"jaquad": None, "jsquad": None, "replay": None}} or any(len(BASES[b]["experiment"]) != 64 for b in BASES) \
            or JSQUAD != ("sft17jsquad", "16069324e12e"):
        raise RuntimeError("合成データでの確認に失敗: 行の量か、元のモデルの記録")
    with sft18_train.half_rate():
        if (sft01_train.TRAIN["lr"], sft01_train.lr_at(3, 100)) != (LR, LR):
            raise RuntimeError("合成データでの確認に失敗: 学習率")
    cell = sft16_common.cell_scope()
    cell.update(HOP_HINT="none", READ_EVIDENCE=True)

    def row(row_id: str, source: str, ten: int, question: str, hint: bool) -> dict:
        contexts = [{"chunk_id": ten * 10 + i, "title": f"作り物の題名{ten}", "text": f"作り物の本文{ten}{i}。"} for i in range(3)]
        cell.update(EVIDENCE={question: f"作り物の本文{ten}1。"} if hint else {}, BEST_LAST=False, READ_FORMAT=False)
        return {"id": row_id, "source": source, "split": "train", "prompt": cell["answer_prompt"](question, contexts), "target": json.dumps({"answer": "作り物", "chunk_id": ten * 10})}

    old = [row(f"old{n}{q}", "awqa11_hint", n, f"作り物の問い{n}{q}", bool(q)) for n in range(6) for q in range(2)]
    new = [row(f"jaquad17_near_{n}{q}", "jaquad17_near", 50 + n, f"作り物の新しい問い{n}{q}", False) for n in range(5) for q in range(2)]
    if [r["id"] for r in first_groups(new, 3)] != [r["id"] for r in new[:4]] or first_groups(new, None) != new or len(first_groups(new, 99)) != 10:
        raise RuntimeError("合成データでの確認に失敗: 行の先頭から 10 件の組ごとに取る")
    line = sft16_common.form_line()
    seen = {}
    for base in BASES:
        for mix, sizes in (("small", {"jaquad": 3, "replay": 3}), ("whole", {"jaquad": None, "replay": None})):
            MIXES[mix] = sizes
            try:
                rows, counts = mixed(old, new, len(new), base, mix, line, min_new=1)
                seen[(base, mix)] = (rows, counts, keys_of(rows, base, mix)["experiment"])
            finally:
                del MIXES[mix]
    rows, counts, _ = seen[("sft11_more", "small")]
    if (counts["n_jaquad"], counts["n_replay"], counts["n_rows"], counts["turned"]) != (4, 4, 8, False) or any(r not in (*old, *new) for r in rows):
        raise RuntimeError(f"合成データでの確認に失敗: 通常の並びの腕 {counts}")
    turned, counts, _ = seen[("sft16_last_form", "small")]
    cell.update(BEST_LAST=True, READ_FORMAT=True)
    if (counts["turn"]["n_turned"], counts["turn"]["n_with_note"], counts["turned"], counts["note"]) != (8, 8, True, True) or [r["id"] for r in turned] != [r["id"] for r in rows]:
        raise RuntimeError(f"合成データでの確認に失敗: 逆の順の腕 {counts}")
    if any(line not in r["prompt"] or sft16_common.without_note(r["prompt"], line) == p["prompt"] for r, p in zip(turned, rows, strict=True)):
        raise RuntimeError("合成データでの確認に失敗: 逆の順と注意の行が当たっていない")
    if len({found[2] for found in seen.values()}) != 4 or seen[("sft11_more", "whole")][1]["n_rows"] != 22:
        raise RuntimeError("合成データでの確認に失敗: 腕ごとの実験の ID か、全部の行")
    for bad in ((old, new[:9], 10, "sft11_more", "big"), (old, new, 10, "sft11_more", "mid")):
        try:
            mixed(*bad, line, min_new=1)
        except RuntimeError:
            continue
        raise RuntimeError("合成データでの確認に失敗: 混ぜる前の確かめが止めない")
    # duo: JSQuAD's rows join, in the same layout; without them, or with too few, the mix stops.
    other = [row(f"jsquad17_near_{n}{q}", JSQUAD_SOURCE, 80 + n, f"作り物の別の問い{n}{q}", False) for n in range(4) for q in range(2)]
    MIXES["pair"] = {"jaquad": 3, "jsquad": 3, "replay": 3}
    try:
        rows, counts = mixed(old, new, len(new), "sft16_last_form", "pair", line, min_new=1, jsquad=other, n_jsquad=len(other))
        if (counts["n_jaquad"], counts["n_jsquad"], counts["n_replay"], counts["n_rows"], counts["turn"]["n_with_note"]) != (4, 4, 4, 12, 12) or [r["id"] for r in rows[-4:]] != [r["id"] for r in other[:4]]:
            raise RuntimeError(f"合成データでの確認に失敗: JSQuAD を混ぜる腕 {counts}")
        for kwargs in ({}, {"jsquad": other, "n_jsquad": 7}, {"jsquad": other[:2], "n_jsquad": 2}, {"jsquad": [{**r, "source": NEW[0]} for r in other], "n_jsquad": len(other)}):
            try:
                mixed(old, new, len(new), "sft11_more", "pair", line, min_new=1, **kwargs)
            except RuntimeError:
                continue
            raise RuntimeError("合成データでの確認に失敗: JSQuAD の行の確かめが止めない")
    finally:
        del MIXES["pair"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", choices=sorted(BASES))
    parser.add_argument("--mix", choices=sorted(MIXES))
    parser.add_argument(sft_fast.SLOW_FLAG, dest="slow", action="store_true", help="SFT01's training as it was, without fla's kernel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cv01_job.LOG_PREFIX["text"] = f"[sft19:{arm_of(args.base, args.mix)}]" if args.base and args.mix else "[sft19]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        check_rules()
        stop = cv01_job.start_heartbeat(str(sft01_train.BASE_DIR), busy=cv02_job.gpu_busy)
        sft01_train.smoke(args.out)
        stop.set()
        return 0
    if not args.base or not args.mix:
        parser.error("--base と --mix が要る")
    sft_fast.refuse_twins("sft19_train.py")  # A cell that was interrupted can leave its job running: two jobs must not write one checkpoint.
    args.slow = sft_fast.wants_slow(args.slow)
    log("速い計算: fla-core", sft_fast.prepare(args.slow), "/ これまでの計算で動かす" if args.slow else "")  # Before anything imports transformers: it takes fla's kernel only if fla is there.
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    work = args.out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    run(args.base, args.mix, args.out, work, destination.parents[1], mirror_dest=destination, slow=args.slow)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
