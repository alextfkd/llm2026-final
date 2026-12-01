#!/usr/bin/env python3
"""CV01: build the CV set and measure retrieval on it. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv01_job.py --out {OUT}
    python scripts/cv01_job.py --smoke --out {OUT}/smoke

It executes the official notebook's retrieval cells unchanged, so the numbers measure the code a
submission runs. The official code reads WORK_DIR/questions.json when the file exists, so this job
writes the CV questions there, and refuses every path that could reach the real questions:
hf_hub_download is replaced after [step1.3], and the q_ids are checked after [step2.1].

{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts, metrics and q_id-keyed numbers.
Files with question or answer text stay in the pack, which goes to Drive data/cv01/.
Drive refuses to overwrite a changed file (ops_mirror), so each stage writes its own file name.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import itertools
import json
import os
import resource
import sys
import threading
import time
import urllib.request
from pathlib import Path

# hf_xet sat in xet_get during [step1.3] for hours, at 0% CPU and with no error. The plain HTTP path has a
# read timeout and resumes. huggingface_hub reads this once at import, so it is set before anything loads it.
os.environ["HF_HUB_DISABLE_XET"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cvset  # noqa: E402
from check_run_notebook import cell_name, cell_text  # noqa: E402
from make_run_notebook import build  # noqa: E402
from ops_mirror import mirror_tree  # noqa: E402

JEMHOPQA_COMMIT = "fed5024f4f39f02727e699cb7ccb67935a779a5a"
NIILC_COMMIT = "b6d47968b2e301a5e953fb1922a08ed56099646b"
JEMHOPQA_URL = "https://raw.githubusercontent.com/aiishii/JEMHopQA/" + JEMHOPQA_COMMIT + "/corpus_ver1.2/{split}_ver1.2.json"
NIILC_URL = "https://raw.githubusercontent.com/mynlp/niilc-qa/" + NIILC_COMMIT + "/data/NIILC-ECQA2015_dev.xml"
RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]
RERANKERS = ["ruri", "bge", "qwen"]
RERANK_MAX_ITEMS = 300
RERANK_BUDGET_SEC = 60 * 60
STALL_EXIT_CODE = 3


STAGE = {"name": "開始"}
LOG_PREFIX = {"text": "[cv01]"}


def log(*args) -> None:
    print(LOG_PREFIX["text"], *args, flush=True)


def folder_gb(path: str) -> float:
    total = 0
    for folder, _, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                pass  # A download may rename its temporary file while we walk.
    return total / 1e9


def kill_children() -> None:
    """vLLM's engine process outlives os._exit and holds the log pipe, so the notebook would never see the end."""
    try:
        import psutil
    except ImportError:
        for pid in proc_children(os.getpid()):
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        return
    for child in psutil.Process().children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass


def proc_children(pid: int) -> list:
    """Every descendant of pid from Linux's /proc, for when psutil is missing. Empty elsewhere."""
    found, todo = [], [pid]
    while todo:
        parent = todo.pop()
        for path in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                kids = [int(x) for x in path.read_text().split()]
            except (OSError, ValueError):
                continue
            found += kids
            todo += kids
    return found



def exit_now(main) -> None:
    """Run main and end the process with its code at once, its children first.

    A vLLM engine left alive can hold the interpreter's exit for good, and with it the log pipe: SFT01's evaluation sat
    for 50 minutes after its smoke test passed, the engine still holding 7.7 GB of the GPU. The stall watchdog already
    ends a hung run this way; a run that finishes now does too.
    """
    import traceback
    try:
        code = main()
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    kill_children()
    os._exit(code or 0)

def memory_text() -> str:
    """The process's memory now and its peak. The peak alone hides whether it still grows."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB on Linux
    try:
        with open("/proc/self/statm") as stream:
            now = int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError, IndexError):
        return "%.1f GB（最大）" % peak
    return "%.1f GB（最大 %.1f GB）" % (now, peak)


def start_heartbeat(data_dir: str, interval: float = 60.0, idle_beats_before_dump: int = 5,
                    idle_beats_before_abort: int = 15, busy=None) -> threading.Event:
    """Print a line every minute, so a long silent stage can be told from a stuck one.

    A beat is idle when the process barely uses the CPU and the data folder does not grow. Every few idle
    beats it prints every thread's stack (file, function and line, no values), because a run that hangs on
    Colab cannot be inspected once its VM is gone. After more of them it ends the process: a hang then costs
    minutes of GPU time, not hours, and the notebook's `finally` puts the log on Drive.
    `busy` says work is going on elsewhere: a process this one waits for does not show in its CPU time.
    """
    stop = threading.Event()
    started = time.time()

    def beat() -> None:
        last_cpu, last_wall, last_gb = time.process_time(), time.time(), folder_gb(data_dir)
        idle = 0
        while not stop.wait(interval):
            cpu, wall, gb = time.process_time(), time.time(), folder_gb(data_dir)
            quiet = cpu - last_cpu < 0.01 * (wall - last_wall) and gb == last_gb
            idle = idle + 1 if quiet and not (busy and busy()) else 0
            if idle and idle % idle_beats_before_dump == 0:
                log("CPU をほぼ使っていない状態が続いているので、スタックを記録する")
                faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)
            if idle >= idle_beats_before_abort:
                log("動きがないまま %.0f 分たったので打ち切る / 段階: %s" % (idle * interval / 60, STAGE["name"]))
                kill_children()
                os._exit(STALL_EXIT_CODE)
            log("稼働中 %.0f 分 / 段階: %s / CPU %.0f%% / メモリ %s / 配布データ %.1f GB" % (
                (wall - started) / 60, STAGE["name"], 100 * (cpu - last_cpu) / max(wall - last_wall, 1e-9), memory_text(), gb))
            last_cpu, last_wall, last_gb = cpu, wall, gb

    threading.Thread(target=beat, daemon=True).start()
    return stop


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def load_datasets(fetch_bytes=fetch) -> tuple[list, dict]:
    """JEMHopQA is required. NIILC is the secondary check, so its failure is recorded, not fatal."""
    items, status = [], {}
    for split in ("train", "dev"):
        rows = json.loads(fetch_bytes(JEMHOPQA_URL.format(split=split)))
        parsed = cvset.parse_jemhopqa(rows, split)
        items += parsed
        status[f"jemhopqa_{split}"] = len(parsed)
    try:
        parsed = cvset.parse_niilc(fetch_bytes(NIILC_URL), "dev")
        items += parsed
        status["niilc_dev"] = len(parsed)
    except Exception as error:  # noqa: BLE001
        status["niilc_error"] = type(error).__name__
        log("NIILC を読めなかったので JEMHopQA だけで続ける:", type(error).__name__)
    if len({item["q_id"] for item in items}) != len(items):
        raise ValueError("q_id が重複している")
    return items, status


def iter_chunks(chunks_dir: str):
    for name in sorted(os.listdir(chunks_dir)):
        if name.startswith("chunks-") and name.endswith(".jsonl"):
            with open(os.path.join(chunks_dir, name), encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)


def refuse_download(*args, **kwargs):
    raise RuntimeError("CV 実行中に Hugging Face から追加で取得しようとした。本番の質問に触れないよう停止する")


def official_namespace(run_id: str, retrievers: list, work: Path, local_data: str) -> tuple[dict, dict]:
    notebook = build({"run_id": run_id, "set": {"step1.1 config": {
        "RETRIEVERS": retrievers, "DRIVE_ROOT": str(work), "WORK_DIR": str(work / "official_work"),
        "LOCAL_DATA": local_data, "USE_RERANKER": False, "QUESTION_LIMIT": None}}},
        {"drive_project_colab": "/nonexistent"}, {"generator": "cv01_job"})
    return {cell_name(c): cell_text(c) for c in notebook["cells"] if cell_name(c)}, {"__name__": "__cv01__"}


def run_cell(namespace: dict, cells: dict, name: str) -> None:
    STAGE["name"] = name
    exec(compile(cells[name], f"<{name}>", "exec"), namespace)


def rank_all(namespace: dict, retrievers: list, items: list) -> dict:
    ranks: dict = {}
    for name in retrievers:
        started = time.time()
        searcher = namespace["SEARCHERS"][name]
        ranks[name] = {item["q_id"]: [[int(c), float(s)] for c, s in searcher(item["question"])] for item in items}
        log("順位を取得:", name, len(items), "問 / %.0f s" % (time.time() - started))
    return ranks


def evaluate_combinations(namespace: dict, retrievers: list, items: list, ranks: dict, scan: dict) -> dict:
    """Every non-empty combination through the official fuse()."""
    results = {}
    for size in range(1, len(retrievers) + 1):
        for combo in itertools.combinations(retrievers, size):
            per_question = {}
            for item in items:
                ranked = namespace["fuse"]({name: ranks[name][item["q_id"]] for name in combo})
                per_question[item["q_id"]] = cvset.score_ranking(ranked, item, scan)
            results["+".join(combo)] = per_question
    return results


def rerank_stage(namespace: dict, items: list, ranks: dict, scan: dict, bases: list, reranker_names: list,
                 out: Path, mirror, factory=None, budget_sec: float = RERANK_BUDGET_SEC) -> dict:
    """Run the official retrieve() with each reranker, on cached rankings. Each result is its own file."""
    tiers = {"strict"} if sum(i["tier"] == "strict" for i in items) >= 100 else {"strict", "loose"}
    chosen = sorted((i for i in items if i["tier"] in tiers), key=lambda i: hashlib.sha256(i["q_id"].encode()).hexdigest())
    chosen = chosen[:RERANK_MAX_ITEMS]
    by_question = {name: {item["question"]: ranks[name][item["q_id"]] for item in items} for name in ranks}
    namespace["SEARCHERS"] = {name: by_question[name].__getitem__ for name in ranks}
    namespace["bm25"] = None
    namespace["CONTEXT_TOP_K"] = 50
    make = factory or namespace["Reranker"]
    deadline = time.time() + budget_sec
    done = {}
    for reranker_name in reranker_names:
        for base in bases:
            if time.time() > deadline:
                log("リランカーの時間枠を使い切ったので打ち切る")
                return {"tiers": sorted(tiers), "n": len(chosen), "done": done, "complete": False}
            started = time.time()
            namespace["reranker"] = make(namespace["RERANKER_CONFIGS"][reranker_name])
            namespace["RETRIEVERS"] = base.split("+")
            per_question = {}
            for item in chosen:
                contexts = namespace["retrieve"](item["question"])
                per_question[item["q_id"]] = cvset.score_ranking([c["chunk_id"] for c in contexts], item, scan,
                                                                 ks=(5, 10, 20, 50))
            namespace["reranker"] = None
            namespace["free_gpu"]()
            label = f"{base}__{reranker_name}"
            write_json(out / "rerank" / f"{label}.json", {
                "summary": cvset.summarize(chosen, per_question), "per_question": per_question})
            done[label] = round(time.time() - started)
            log("リランカー:", label, len(chosen), "問 / %.0f s" % done[label])
            mirror()
    return {"tiers": sorted(tiers), "n": len(chosen), "done": done, "complete": True}


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = start_heartbeat(local_data)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, fetch_bytes=fetch, retrievers=None,
               reranker_names=None, reranker_factory=None, mirror_dest=None, pack_dest=None) -> dict:
    retrievers = list(RETRIEVERS if retrievers is None else retrievers)
    reranker_names = list(RERANKERS if reranker_names is None else reranker_names)
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)

    def mirror() -> None:
        if mirror_dest:
            mirror_tree(out, mirror_dest)
        if pack_dest:
            mirror_tree(pack, pack_dest)

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = official_namespace("cv01", retrievers, work, local_data)
    run_cell(namespace, cells, "step1.1 config")
    STAGE["name"] = "CV データの取得"
    raw_items, sources = load_datasets(fetch_bytes)
    log("データを読んだ:", sources)
    run_cell(namespace, cells, "step1.2 env-check")
    started = time.time()
    run_cell(namespace, cells, "step1.3 storage")
    namespace["hf_hub_download"] = refuse_download
    namespace["snapshot_download"] = refuse_download
    # The first record on Drive, with the log so far, so a later failure shows how far the run got.
    write_json(out / "stage_download.json", {"seconds": round(time.time() - started),
                                             "gb": round(folder_gb(local_data), 1)})
    mirror()

    started = time.time()
    STAGE["name"] = "全チャンクの走査"
    scan = cvset.scan_chunks(iter_chunks(namespace["CHUNKS_DIR"]), raw_items,
                             progress=lambda count: log("走査中:", count, "チャンク / %.0f s" % (time.time() - started)))
    items, counts = cvset.annotate(raw_items, scan)
    verdict = cvset.gate(counts)
    log("全チャンクを走査 / %.0f s" % (time.time() - started), "/ strict", counts.get("tier:strict", 0), "/ 判定", verdict)
    write_json(out / "stage0_counts.json", {"sources": sources, "counts": counts, "gate": verdict,
                                            "n_chunks": len(scan["title_of"]), "n_titles": len(scan["titles"])})
    write_json(pack / "cv_items.json", items)
    usable = {a for item in items for a in item["answers_norm"]}
    write_json(pack / "postings.json", {a: scan["postings"][a] for a in usable})
    mirror()
    if not items:
        raise RuntimeError("CV の問題が 0 件")
    if counts.get("tier:strict", 0) == 0:
        log("[警告] strict が 0 問。題名の照合の失敗を疑う")

    namespace["write_json"](namespace["QUESTIONS_PATH"], [{"q_id": i["q_id"], "question": i["question"]} for i in items])
    run_cell(namespace, cells, "step2.1 data")
    outsiders = [q for q in namespace["questions"] if not q["q_id"].startswith("cv_")]
    if outsiders or len(namespace["questions"]) != len(items):
        raise RuntimeError("実行対象が CV の問題だけになっていない")
    for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
        run_cell(namespace, cells, name)

    STAGE["name"] = "順位の取得"
    ranks = rank_all(namespace, retrievers, items)
    write_json(pack / "ranks.json", ranks)
    results = evaluate_combinations(namespace, retrievers, items, ranks, scan)
    selection = cvset.select_config(items, results, baseline="ruri" if "ruri" in retrievers else retrievers[0])
    niilc_check = None
    if selection.get("best"):
        niilc_check = cvset.compare_on_tier(items, results, "niilc", "answer_hit@10",
                                            selection["best"], selection["baseline"])
    write_json(out / "stage1_retrieval.json", {
        "configs": {config: cvset.summarize(items, per_question) for config, per_question in results.items()},
        "selection": selection, "niilc_check": niilc_check})
    write_json(out / "stage1_per_question.json", results)
    log("検索の組み合わせを評価:", len(results), "通り / 選択", selection.get("best"))
    mirror()

    bases = list(dict.fromkeys(b for b in (selection.get("baseline"), selection.get("best")) if b))
    STAGE["name"] = "リランカーの評価"
    rerank = rerank_stage(namespace, items, ranks, scan, bases, reranker_names, out, mirror, reranker_factory)
    finished = {"gate": verdict, "selection": selection, "rerank": rerank, "n_items": len(items)}
    write_json(out / "summary.json", finished)
    mirror()
    return finished


def smoke(out: Path) -> None:
    """Dependencies and the mechanical steps on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    from huggingface_hub import constants
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if not constants.HF_HUB_DISABLE_XET:
        raise RuntimeError("Xet を止められていない")
    rows = [{"qid": "a", "type": "compositional", "question": "問", "answer": "答えA",
             "derivations": [["記事1", "r", ["x"]], ["記事2", "r", ["答えA"]]], "page_ids": ["1", "2"],
             "time_dependent": False}]
    items = cvset.parse_jemhopqa(rows, "train")
    chunks = [{"chunk_id": 0, "title": "記事1", "text": "x"}, {"chunk_id": 1, "title": "記事2", "text": "答えA"}]
    scan = cvset.scan_chunks(chunks, items)
    kept, _ = cvset.annotate(items, scan)
    scores = cvset.score_ranking([0, 1], kept[0], scan)
    if kept[0]["tier"] != "strict" or scores["both_articles@5"] != 1 or scores["answer_hit@5"] != 1:
        raise RuntimeError("合成データでの確認に失敗")
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke(args.out)
        return 0
    destination = os.environ.get("OPS_MIRROR_DEST")
    run(args.out, args.out.parent / "work",
        mirror_dest=Path(destination) if destination else None,
        pack_dest=Path(destination).parents[1] / "data" / "cv01" if destination else None)
    log("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
