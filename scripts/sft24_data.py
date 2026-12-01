#!/usr/bin/env python3
"""SFT24's training rows for the query generation model: SFT06's rows made again with eight documents, CV's questions let in, and fewer
rows that teach the empty answer. Runs on Colab (an A100) from a bundle, before scripts/sft24_train.py in the same notebook.

Usage (from the generated notebook):
    python scripts/sft24_data.py --out {OUT}
    python scripts/sft24_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-30_SFT24.md. Every rule is SFT06's (scripts/sft06_data.py) but for five: no question and no article is left
out for being CV's or CV24's (the card: the final ranking is the official questions', and SFT12 already trains the answer model on CV's
questions); CV24's composed questions are compositional rows, their bridge the article their answer is in, their first article the one
their bridge chunk is in (the owner's decision of 2026-11-30, docs/RULES.md); two-step questions whose bridge is an organization or a
municipality are made by rule from the chunks (scripts/sft24_compose.py; the owner's request of the same day) and are compositional rows
too; the rows that teach the empty answer are a third of the compositional rows, half comparison and half NIILC; the documents
are the first eight of the first stage (LLM_READ_CONTEXTS = 8), so the bridge is looked for in eight, and the first article is written in
only where none of the eight shows it. The first five of the eight are checked against what CV34 showed for CV's questions. This job
writes {OUT}/data/ (counts only; mirrored to Drive runs/<run_id>/data/) and the rows to Drive data/sft24/<commit>/, which the agent
never reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv28_job  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
import sft06_common as six_common  # noqa: E402
import sft06_data as six  # noqa: E402
import sft24_compose as compose  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from sft04_data import saved_searches, titles_of  # noqa: E402
from sft06_common import MIN_COMPOSITIONAL, EngineeringFailure, sha256_text as sha  # noqa: E402
from sft24_common import CV24_ASKED, CV24_HOW, CV24_SOURCE, DATA, EMPTY_DIVISOR, READ_CONTEXTS, REPRO_SHARE, hop_cell, hop_cell_values, n_empty  # noqa: E402

SUB = "data"  # This job's part of {OUT}, beside the training's.
CV_ID = {"jemhopqa": lambda row_id: "cv_jem_" + row_id.removeprefix("jem_"), "niilc": lambda row_id: "cv_nii_" + row_id.removeprefix("niilc_")}


def candidates_of(jem_rows: list, items: list, cv_ids: set, counts: Counter) -> list:
    """Every JEMHopQA question whose answer does not move with time and every NIILC question CV02 kept, CV's own among them (counted)."""
    found = [*six.jem_rows_of(jem_rows, set(), counts), *six.niilc_rows_of(items, set())]
    for candidate in found:
        counts[f"{candidate['kind']}:from_cv"] += CV_ID[candidate["source"]](candidate["id"]) in cv_ids
    return found


def cv24_candidates(composed: list, title_of: dict, counts: Counter) -> list:
    """CV24's composed questions as compositional candidates: the bridge B is the article the answer is in, the first article A the one the
    bridge chunk is in, and the derivation is written as JEMHopQA writes one (A's 作者 or 歌手 is B; B's 生年月日 or 出身地), so SFT06's target
    (「{B}の{関係}」) and its written-in context (「{A}の{関係}は{B}。」) apply as they are."""
    found = []
    for item in composed:
        how, _, asked = item["kind"].partition("×")
        if how not in CV24_HOW or asked not in CV24_ASKED:
            counts["cv24:dropped_other_kind"] += 1
            continue
        first, bridge = title_of[item["gold_bridge"][0]], title_of[item["gold_answer"][0]]
        found.append({"id": "cv24_" + item["q_id"].removeprefix("cv_24c_"), "source": CV24_SOURCE, "kind": "compositional", "question": item["question"],
                      "derivations": [[first, how, [bridge]], [bridge, CV24_ASKED[asked], []]]})
    counts["compositional:from_cv24"] = len(found)
    return found


def reproduce(namespace: dict, generation: list, saved: dict, n: int = six.REPRO_N) -> tuple:
    """The first five of the eight of the first CV questions in SHA-256 order of q_id, against the five CV34's hop_r2 showed."""
    chosen = sorted(generation, key=lambda item: sha(item["q_id"]))[:n]
    shown = {item["q_id"]: [c["chunk_id"] for c in six.first_five(namespace, item["question"])] for item in chosen}
    found = {"n": len(chosen), "read": READ_CONTEXTS, "same": 0, "same_set": 0, "missing": 0}
    for q_id, ids in shown.items():
        if q_id not in saved:
            found["missing"] += 1
            continue
        head = ids[:len(saved[q_id])]
        found["same"] += head == list(saved[q_id])
        found["same_set"] += set(head) == set(saved[q_id])
    found["ok"] = found["n"] > 0 and found["same_set"] >= REPRO_SHARE * found["n"]
    return found, shown


def data_check(rows: list, candidates: list, template: str) -> dict:
    """Counted again on the rows written."""
    by_id = {candidate["id"]: candidate for candidate in candidates}
    compositional = [row for row in rows if row["kind"] == "compositional"]
    head = template.split("%s", 1)[0]
    found = {"n_rows": len(rows), "repeated_ids": len(rows) - len({row["id"] for row in rows}),
             "prompts_not_from_the_cell": sum(not row["prompt"].startswith(head) for row in rows),
             "compositional_bridge_not_shown": sum(not six.bridge_visible(json.loads(row["target"])["bridge"], [{"title": "", "text": six.shown_part(template, row["prompt"], by_id[row["id"]]["question"])}])
                                                   for row in compositional),
             "empty_rows_over_the_share": max(0, len(rows) - len(compositional) - n_empty(len(compositional))),
             "empty_rows_with_a_bridge": sum(row["target"] != six_common.EMPTY_TARGET for row in rows if row["kind"] != "compositional")}
    found["ok"] = not any(value for name, value in found.items() if name != "n_rows")
    return found


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv34_pack: Path, fetch_bytes=cv01_job.fetch, retrievers: list | None = None, reranker_factory=None,
               search_stub=None, expected_items: int | None = None, expected_composed: int = N_COMPOSED, mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    """SFT06's stages in its order (scripts/sft06_data.py run_stages), with this card's five changes."""
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    six_common.stamp_commit(out, "sft24data", pack_dest.name if pack_dest else None)
    mirror()
    if pack_dest and six_common.finished(pack_dest):
        marker = six_common.finished(pack_dest)
        log("学習データはもうある:", pack_dest, "/", marker["n_rows"], "行")
        summary = {"complete": True, "finished_before": True, "n_rows": marker["n_rows"], "n_compositional": marker["n_compositional"], "passes_floor": marker["passes_floor"], "seconds": 0}
        write_json(out / "summary.json", summary)
        mirror(final=True)
        return summary

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物とデータを読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise EngineeringFailure("CV02 の保存物がない")
    items = prepared[0]
    generation = cvset.select_cv03_items(items)
    if any(not item["q_id"].startswith("cv_") for item in generation):
        raise EngineeringFailure("実行対象が CV の問題だけになっていない")
    cv_ids = {item["q_id"] for item in generation}
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    hop_path = Path(cv34_pack) / six_common.CV34_HOP
    if not hop_path.exists():
        raise EngineeringFailure("CV34 の hop_r2 の保存物がない（再現の確かめができない）")
    saved_shown = {q_id: record["shown"] for q_id, record in json.loads(hop_path.read_text(encoding="utf-8")).items()}
    template = six_common.hop_template(work)
    cell = hop_cell()
    if f"LLM_READ_CONTEXTS = {READ_CONTEXTS}" not in cell:
        raise EngineeringFailure(f"検索のセルが {READ_CONTEXTS} 件を読む設定になっていない")
    jem_rows = [row for split in ("train", "dev") for row in json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))]
    counts: Counter = Counter({"jemhopqa:read": len(jem_rows), "niilc:read": sum(item["tier"] == "niilc" for item in items)})
    candidates = candidates_of(jem_rows, items, cv_ids, counts)
    six_common.PROGRESS.update(counts)

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft24data", retrievers or cv28_job.RUN023_RETRIEVERS, work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)

    STAGE["name"] = "CV24 の問題を足す"
    wanted = {item[key][0] for item in composed for key in ("gold_bridge", "gold_answer")}
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), wanted)
    if wanted - set(title_of):
        raise EngineeringFailure(f"CV24 の記事のチャンクがコーパスにない（{len(wanted - set(title_of))} 個）")
    STAGE["name"] = "規則で作る問題を足す"
    try:
        made, review = compose.compose(lambda: cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), counts)
    except Exception as error:  # noqa: BLE001  These rules have never met the real corpus: without them the rows are the card's first four changes, and the count says so.
        made, review = [], []
        counts["rule24:failed"] = 1
        log("規則で作る問題は作れなかった（この行なしで続ける）/ 例外:", type(error).__name__, "/ 場所:", " → ".join(six_common.frames_of(error)[-3:]))
    asked = {cvset.normalize(candidate["question"]) for candidate in candidates} | {cvset.normalize(item["question"]) for item in composed}
    made = [candidate for candidate in made if cvset.normalize(candidate["question"]) not in asked]
    kept = {candidate["id"] for candidate in made}
    write_json(pack / compose.REVIEW, [row for row in review if row["id"] in kept])  # For the owner to read: in the pack (Drive data/sft24/<commit>/), never in runs/.
    counts["compositional:from_rule24"] = len(made)
    log("規則で作った問題:", len(made))
    candidates = six.with_answers([*candidates, *cv24_candidates(composed, title_of, counts), *made], counts)
    if len({candidate["id"] for candidate in candidates}) != len(candidates):
        raise EngineeringFailure("候補の ID が重なっている")
    compositional = six.in_hash_order([c for c in candidates if c["kind"] == "compositional"])
    empty = six.empty_choice(candidates, n_empty(len(compositional)))
    chosen = [*compositional, *empty]
    counts.update({f"{kind}:after_filters": n for kind, n in Counter(six.kind_of(c) for c in candidates).items()})
    counts.update({f"{kind}:to_search": n for kind, n in Counter(six.kind_of(c) for c in chosen).items()})
    six_common.PROGRESS.update(counts)
    log("候補:", dict(Counter(six.kind_of(c) for c in candidates)), "/ 検索にかける行:", dict(Counter(six.kind_of(c) for c in chosen)))
    if len(compositional) < MIN_COMPOSITIONAL:
        raise EngineeringFailure(f"compositional の行が {len(compositional)} 行で {MIN_COMPOSITIONAL} 行に届かない")

    STAGE["name"] = "検索"
    found = saved_searches([pack_dest, pack])
    repro = six.saved_repro([pack_dest, pack])
    if any(candidate["id"] not in found for candidate in chosen) or repro is None:
        for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
            run_cell(namespace, cells, name)
        namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
        if namespace.get("bm25") is not None:
            namespace["bm25"] = cv28_job.CachedBm25(namespace["bm25"])
        namespace["reranker"] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
        run_cell(namespace, {PIPELINE_CELL: cell}, PIPELINE_CELL)
        if namespace["LLM_READ_CONTEXTS"] != READ_CONTEXTS or namespace["SECOND_STAGE"] != "none":
            raise EngineeringFailure("検索のセルの設定がカードと違う")
        STAGE["name"] = "再現の確かめ"
        repro, shown = reproduce(namespace, generation, saved_shown)
        write_json(pack / six.REPRO_SHOWN, shown)
        write_json(pack / six.REPRO, repro)
        write_json(out / six.REPRO, repro)
        mirror()
        log("再現の確かめ: 8 件の先頭の 5 件が CV34 の hop_r2 と同じ問題（順まで / 組として）", repro["same"], "/", repro["same_set"], "/", repro["n"])
        if not repro["ok"]:
            raise EngineeringFailure(f"データの job の先頭の 5 件が CV34 の shown と合わない（組として同じ {repro['same_set']} / {repro['n']} 問、ないもの {repro['missing']}）")
        STAGE["name"] = "検索"
    else:
        write_json(out / six.REPRO, repro)
        log("すべての行の検索と再現の確かめが保存されている。検索のセルは動かさない")
    searched = six.search(namespace, chosen, found, pack, mirror, clock, counts)

    STAGE["name"] = "行を作る"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, shape = six.build_rows(chosen, searched, chunks, template, counts)
    counts["rows_with_fewer_documents"] = sum(len(searched[candidate["id"]]) < READ_CONTEXTS for candidate in chosen)
    six_common.PROGRESS.update(counts)
    check = data_check(rows, chosen, template)
    by = {name: dict(sorted(Counter(f"{row['kind']}:{row[name]}" for row in rows).items())) for name in ("split", "contexts")}
    n_compositional = sum(row["kind"] == "compositional" for row in rows)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "by_kind_split": by["split"], "by_kind_contexts": by["contexts"],
                                          "by_kind": dict(sorted(Counter(row["kind"] for row in rows).items())), "by_source_contexts": dict(sorted(Counter(f"{row['source']}:{row['contexts']}" for row in rows).items())),
                                          "n_compositional": n_compositional, "min_compositional": MIN_COMPOSITIONAL,
                                          "empty_share": round((len(rows) - n_compositional) / len(rows), 4) if rows else None,
                                          "pseudo_share": round(by["contexts"].get("compositional:pseudo", 0) / n_compositional, 4) if n_compositional else None,
                                          "read_contexts": READ_CONTEXTS, "empty_divisor": EMPTY_DIVISOR, "cell": {key: value for key, value in hop_cell_values().items() if isinstance(value, (int, str, bool))},
                                          **shape})
    write_json(out / "data_check.json", check)
    if not check["ok"]:
        mirror()
        raise EngineeringFailure(f"学習データの確かめに失敗: {', '.join(name for name, value in check.items() if name not in ('n_rows', 'ok') and value)}")
    marker = six.publish(pack, pack_dest, rows, n_compositional, mirror)
    summary = {"complete": True, "finished_before": False, "n_rows": len(rows), "n_compositional": n_compositional, "passes_floor": marker["passes_floor"],
               "by_source": dict(sorted(Counter(row["source"] for row in rows).items())), "rule24_failed": bool(counts["rule24:failed"]), "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", len(rows), "行", marker["by_split"], "/ compositional", n_compositional, "行", by["contexts"])
    return summary


def check_rules(folder: Path) -> None:
    """SFT06's rules on made-up rows, then this card's five changes. No GPU, no real data."""
    six.check_rules(folder)
    compose.check_rules()
    counts: Counter = Counter()
    made = cv24_candidates([{"q_id": "cv_24c_x1", "kind": "歌手×birth_date", "question": "『架空の歌』を発表した歌手の生年月日はいつか。", "gold_answer": [7], "gold_bridge": [5]},
                            {"q_id": "cv_24c_x2", "kind": "監督×birth_date", "question": "作り物", "gold_answer": [7], "gold_bridge": [5]}], {5: "架空の歌", 7: "乙山花子"}, counts)
    kept = six.with_answers(made, counts)
    if [(c["id"], c["source"], c["kind"], c["answer"]) for c in kept] != [("cv24_x1", "cv24", "compositional", {"bridge": "乙山花子", "query": "乙山花子の生年月日"})] or counts["cv24:dropped_other_kind"] != 1:
        raise RuntimeError("合成データでの確認に失敗: CV24 の問題の正解")
    if six.pseudo_first(kept[0], [])[0]["text"] != "架空の歌の歌手は乙山花子。":
        raise RuntimeError("合成データでの確認に失敗: CV24 の問題の作った資料")
    cell = hop_cell()
    for line in (f"LLM_READ_CONTEXTS = {READ_CONTEXTS}", "SECOND_STAGE = 'none'", "limit_per_article(ranked_contexts(q, first_candidates(q)))[:LLM_READ_CONTEXTS]"):
        if line not in cell:
            raise RuntimeError(f"合成データでの確認に失敗: 検索のセルに {line} がない")
    if {key: value for key, value in hop_cell_values().items() if key != "LLM_READ_CONTEXTS"} != six_common.hop_cell_values() or (READ_CONTEXTS, EMPTY_DIVISOR) != (8, 3):
        raise RuntimeError("合成データでの確認に失敗: セルの設定が SFT06 のものに 8 件を足した形でない")
    row = lambda name, kind: {"id": name, "kind": kind, "source": "niilc" if kind == "niilc" else "jemhopqa"}  # noqa: E731
    pool = [*(row(f"p{i}", "compositional") for i in range(10)), *(row(f"c{i}", "comparison") for i in range(5)), *(row(f"n{i}", "niilc") for i in range(5))]
    chosen = six.empty_choice(pool, n_empty(10))
    if Counter(c["kind"] for c in chosen) != {"comparison": 2, "niilc": 1} or n_empty(2) != 0 or n_empty(300) != 100:
        raise RuntimeError("合成データでの確認に失敗: 空を教える行の数")
    namespace = {"LLM_READ_CONTEXTS": 8, "limit_per_article": lambda found: found, "first_candidates": lambda question: list(range(1, 12)),
                 "ranked_contexts": lambda question, ids: [{"chunk_id": chunk_id} for chunk_id in ids]}
    generation = [{"q_id": f"cv_{i}", "question": f"問い{i}"} for i in range(5)]
    same = {item["q_id"]: [1, 2, 3, 4, 5] for item in generation}
    found, shown = reproduce(namespace, generation, {**same, "cv_0": [2, 1, 3, 4, 5]})
    if (found["n"], found["same"], found["same_set"], found["ok"]) != (5, 4, 5, True) or any(len(ids) != 8 for ids in shown.values()):
        raise RuntimeError("合成データでの確認に失敗: 再現の確かめ（順の入れ替わり）")
    found, _ = reproduce(namespace, generation, {**same, "cv_0": [1, 2, 3, 4, 9], "cv_1": [1, 2, 3, 4, 9]})
    if (found["same_set"], found["ok"]) != (3, False) or reproduce(namespace, generation, {})[0]["ok"]:
        raise RuntimeError("合成データでの確認に失敗: 再現の確かめ（違う 5 件）")


def smoke(out: Path) -> None:
    """Dependencies, a GPU and the rules on made-up rows. No network, no real data."""
    import ahocorasick  # noqa: F401
    import sudachipy  # noqa: F401
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が使えない")
    if cv02_job.gpu_utilization() is None:
        raise RuntimeError("nvidia-smi を読めない。停滞の判定が処理を止めてしまう")
    check_rules(out)
    write_json(out / "smoke_data_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("データの煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft24data]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        return six_common.guarded(args.out, lambda: smoke(args.out))
    out = args.out / SUB
    out.mkdir(parents=True, exist_ok=True)

    def work() -> None:
        destination = Path(os.environ["OPS_MIRROR_DEST"])
        data = destination.parents[1] / "data"
        run(out, args.out.parent / "work_data", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv24_pack=data / "cv24" / CV24_COMMIT, cv34_pack=data / "cv34" / six_common.CV34_COMMIT, mirror_dest=destination / SUB,
            pack_dest=data / DATA / cv02_job.bundle_commit())
        log("完了")

    return six_common.guarded(out, work)


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search's models must not hold the exit or the log pipe.
