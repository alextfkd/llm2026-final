#!/usr/bin/env python3
"""CV21's generation: three arms on the questions and contexts scripts/cv21_data.py left. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv21_gen.py --out {OUT}
    python scripts/cv21_gen.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-06_CV21.md (revision 1). base (the official prompt on RUN015's contexts), no_abstain_cite
(RUN019's prompt on the same contexts) and base_r006 (the official prompt on RUN006's contexts) generate the same
questions in the same order in one run, at RUN015's temperature and presence penalty of 0.0. Each answer is scored
against the chunk the question was made from: the answer chunk, and for part C also the bridge chunk. {OUT} is mirrored
to Drive runs/<run_id>/ with numbers only; the answers stay in the pack, Drive data/cv21gen/<commit>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv12_job  # noqa: E402
import cv19_job  # noqa: E402
import cv21_data  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, write_json  # noqa: E402
from sft01_eval import generate  # noqa: E402

# In the order they run; base first, as start_generator starts vLLM with its cell.
ARMS = {
    "base": {"cell": "base", "contexts": "expand10", "config": "configs/runs/run002.json"},
    "no_abstain_cite": {"cell": "no_abstain_cite", "contexts": "expand10", "config": None},
    "base_r006": {"cell": "base", "contexts": "base_r006", "config": "configs/runs/run002.json"},
}
ARM_LIMIT_SEC = 45 * 60


def pack_folder(data_root: Path, commit: str) -> Path:
    """This bundle's pack, else the one finished pack an earlier bundle left under the same rules."""
    def finished(folder: Path) -> bool:
        done = folder / cv21_data.DONE
        return done.exists() and json.loads(done.read_text(encoding="utf-8")).get("rules") == cv21_data.RULES

    if finished(Path(data_root) / commit):
        return Path(data_root) / commit
    found = sorted(folder for folder in Path(data_root).glob("*") if finished(folder))
    if len(found) != 1:
        raise RuntimeError(f"CV21 の問題と資料がちょうど 1 つない: {[folder.name for folder in found]}")
    return found[0]


def load_pack(folder: Path) -> tuple:
    items = json.loads((folder / cv21_data.ITEMS).read_text(encoding="utf-8"))["items"]
    contexts = json.loads((folder / cv21_data.CONTEXTS).read_text(encoding="utf-8"))
    if contexts.pop("questions_sha") != cv02_job.questions_sha(items):
        raise RuntimeError("保存した資料が問題と合わない")
    if any(not item["q_id"].startswith("cv_21") for item in items):
        raise RuntimeError("実行対象が CV21 の問題だけになっていない")
    return items, contexts


def scored(item: dict, row: dict, ids: list, chunks) -> dict:
    """One answer against the chunk its question was made from. half_gold is the official reading (candidate 1)."""
    answer, chunk = row["answer"], row["chunk"]
    predicted = cvset.normalize(answer) if isinstance(answer, str) else ""
    golds, gold, bridge = item["gold_norm"], set(item["gold_answer"]), set(item.get("gold_bridge") or [])
    exact = cvset.alias_scores(answer, item)["answer_exact_alias"]
    on_gold, on_any = int(chunk in gold), int(chunk in gold | bridge)
    shown = set(ids)
    found = {"answer_exact_alias": exact, "answer_contains": int(any(g in predicted for g in golds)),
             "chunk_gold_answer": on_gold, "chunk_gold_any": on_any,
             "chunk_has_answer": int(chunk is not None and any(g in cvset.normalized_chunk(chunks(chunk)) for g in golds)),
             "half_gold": 0.5 * exact + 0.5 * on_gold, "half_gold_any": 0.5 * exact + 0.5 * on_any,
             "gold@10": int(bool(gold & shown)), "gold@10_any": int(bool((gold | bridge) & shown)),
             "abstain": int(chunk is None or predicted == cvset.normalize(cvset.ABSTAIN_ANSWER)), "answer_none": int(answer is None)}
    if bridge:
        found["gold@10_both"] = int(bool(gold & shown) and bool(bridge & shown))
    return found


def groups_of(items: list) -> dict:
    groups = {part: [item["q_id"] for item in items if item["part"] == part] for part in cv21_data.PARTS}
    groups.update({source: [item["q_id"] for item in items if item["source"] == source] for source in cv21_data.SOURCES})
    return groups


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, data_pack: Path, retriever: str = "ruri", mirror_dest: Path | None = None, pack_dest: Path | None = None,
               arm_limit_sec: float = ARM_LIMIT_SEC, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    folder = Path(data_pack)
    items, contexts = load_pack(folder)
    arm_cells = {arm: cv19_job.prompt_cell(spec["cell"]) for arm, spec in ARMS.items()}
    write_json(out / "pack.json", {"pack": folder.name, "n_items": len(items), "groups": {name: len(ids) for name, ids in groups_of(items).items()}})
    log("保存物を読んだ:", folder.name, "/", len(items), "問")

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv21gen", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        cv01_job.run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    cv02_job.resume_cells(namespace, cells, items)
    namespace["reranker"] = None

    limit = {"deadline": float("inf")}
    fixed = cv02_job.start_generator(namespace, cells, arm_cells, clock, limit)
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    for arm, spec in ARMS.items():
        STAGE["name"] = f"腕 {arm}"
        arm_spec = {**cv12_job.RUN, "prompt": spec["cell"], "contexts": spec["contexts"], "config": spec["config"]}
        config = cv02_job.use_arm(namespace, arm, arm_cells, fixed, arm_spec)
        ids_of = contexts[spec["contexts"]]
        rows, seconds = generate(namespace, cells, items, ids_of, chunks, work / "arms" / arm, clock, limit, arm_limit_sec)
        write_json(pack / "answers" / f"{arm}.json", {"questions_sha": cv02_job.questions_sha(items), "answers": rows})
        per_question = {item["q_id"]: scored(item, row, ids_of[item["q_id"]], chunks) for item, row in zip(items, rows)}
        write_json(out / "arms" / f"{arm}.json", {"arm": arm, "spec": arm_spec, "generation": config, "seconds": seconds, "pack": folder.name,
                                                  "q_ids": [item["q_id"] for item in items], "groups": groups_of(items), "per_question": per_question})
        log(f"腕 {arm}: {seconds} s, half_gold", round(sum(r["half_gold"] for r in per_question.values()) / len(per_question), 4))
        mirror()
    summary = {"complete": True, "arms": list(ARMS), "n_items": len(items), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    return summary


def smoke(out: Path) -> None:
    """CV02's checks with a real vLLM start, plus the cells and the scores on made-up rows."""
    if "chunk_id は answer に書いた語が書かれている資料の chunk_id" not in cv19_job.prompt_cell("no_abstain_cite"):
        raise RuntimeError("プロンプトが想定と違う")
    item = {"q_id": "cv_21c_x", "gold_norm": ["大阪"], "gold_answer": [2], "gold_bridge": [1]}
    found = scored(item, {"answer": "大阪", "chunk": 1}, [1, 3], lambda chunk_id: {"title": "甲", "text": "乙"})
    if (found["half_gold"], found["half_gold_any"], found["gold@10"], found["gold@10_both"]) != (0.5, 1.0, 0, 0):
        raise RuntimeError("合成データでの確認に失敗")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv21gen]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", data_pack=pack_folder(data / "cv21", cv02_job.bundle_commit()), mirror_dest=destination, pack_dest=data / "cv21gen" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
