#!/usr/bin/env python3
"""SFT06's training rows: JEMHopQA's and NIILC's questions outside CV, the five documents the titles_hop writer reads, and the bridge it should name. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/sft06_data.py --out {OUT}
    python scripts/sft06_data.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-12_SFT06.md (学習データ), and the rules below carry its numbers. Every rule is mechanical and
nobody reads a row. JEMHopQA's compositional questions with exactly two derivation steps teach {"bridge":"B","query":"Bの関係"},
B being the second step's article; its comparison questions and NIILC's teach the empty answer, at most as many as the
compositional rows, half from each. Questions, articles of CV's multi questions and of CV24's composed questions are
kept out. The five documents are the first stage of RUN023's search, read with step5.1's own functions under
SECOND_STAGE = "none", so no search LLM ever starts; where B is in none of them, a context written from the first
derivation step (SFT01's pseudo_contexts wording) takes one of the five. The prompt is the cell's LLM_PROMPTS["hop"].
{OUT} is mirrored to Drive runs/<run_id>/ and holds only counts; an exception leaves failure.json with the stage, the
type and counts. The rows stay in Drive data/sft06/<commit>/, and done.json reaches Drive only after rows.jsonl is there
and its SHA-256 checked. A later run of the same bundle continues from the search that folder holds.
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
import sft06_common as common  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv05_job import PairCachedReranker, cached_search  # noqa: E402
from cv06_job import PIPELINE_CELL  # noqa: E402
from cv25_job import CV24_COMMIT, load_items  # noqa: E402
from cv26_job import N_COMPOSED, composed_items  # noqa: E402
from sft01_common import PSEUDO_ID_START, ROWS, split_of  # noqa: E402
from sft01_data import jem_candidates, niilc_candidates  # noqa: E402
from sft04_data import SEARCHED, saved_searches, titles_of  # noqa: E402
from sft06_common import DONE, EMPTY_TARGET, MIN_COMPOSITIONAL, EngineeringFailure, hop_target, sha256_file, sha256_text as sha  # noqa: E402

SAVE_EVERY = 200  # Questions searched between two saves: a cut session loses a few minutes.
REPRO_N = 10  # CV questions whose five are checked against CV34's hop_r2 before any training question is searched.
REPRO, REPRO_SHOWN = "repro.json", "repro_shown.json"
JEM_KINDS = ("compositional", "comparison")


def kind_of(candidate: dict) -> str:
    return candidate["kind"]


def jem_rows_of(rows: list, cv_ids: set, counts: Counter) -> list:
    """SFT01's jem_candidates (outside CV, answers that do not move with time), each with its kind."""
    type_of = {f"jem_{row['qid']}": row.get("type") for row in rows}
    found = []
    for candidate in jem_candidates(rows, cv_ids, counts):
        kind = type_of[candidate["id"]]
        if kind not in JEM_KINDS:
            counts["jemhopqa:dropped_other_type"] += 1
            continue
        found.append({**candidate, "kind": kind})
    return found


def niilc_rows_of(items: list, cv_ids: set) -> list:
    """sft01_data.niilc_candidates only (CV02's rule): whether the answer sits in the contexts is not asked."""
    return [{**candidate, "kind": "niilc"} for candidate in niilc_candidates(items, cv_ids)]


def without_cv_questions(candidates: list, cv_questions: set, counts: Counter) -> list:
    """SFT01's rule, counted by kind: a question that normalizes to one of CV's 500 is dropped."""
    kept = []
    for candidate in candidates:
        if cvset.normalize(candidate["question"]) in cv_questions:
            counts[f"{kind_of(candidate)}:dropped_cv_question"] += 1
        else:
            kept.append(candidate)
    return kept


def derivation_titles(derivations) -> set:
    return {cvset.normalize(step[0]) for step in derivations if isinstance(step, list) and step and isinstance(step[0], str)}


def cv_multi_titles(jem_rows: list, multi_ids: set) -> set:
    """Every derivation article of CV's multi questions, normalized."""
    by_id = {f"cv_jem_{row['qid']}": row for row in jem_rows}
    missing = [q_id for q_id in multi_ids if q_id not in by_id]
    if missing:
        raise EngineeringFailure(f"JEMHopQA と対応しない CV の multi の問題が {len(missing)} 問ある")
    return {title for q_id in multi_ids for title in derivation_titles(by_id[q_id]["derivations"])}


def cv24_titles(composed: list, title_of: dict) -> set:
    """CV24's bridge and answer articles: title_of[gold_bridge[0]] and title_of[gold_answer[0]], normalized."""
    return {cvset.normalize(title_of[item[key][0]]) for item in composed for key in ("gold_bridge", "gold_answer")}


def without_articles(candidates: list, banned: set, reason: str, counts: Counter) -> list:
    """A JEMHopQA row any of whose derivation articles is banned is dropped; NIILC's rows have no derivations."""
    kept = []
    for candidate in candidates:
        if candidate["source"] == "jemhopqa" and derivation_titles(candidate["derivations"]) & banned:
            counts[f"{kind_of(candidate)}:{reason}"] += 1
        else:
            kept.append(candidate)
    return kept


def hop_answer(derivations) -> tuple:
    """The card's target: exactly two steps, the second step's article B one of the first step's values (normalized).

    Returns ({"bridge": B, "query": "{B}の{relation}"}, None), or (None, the reason it is dropped).
    """
    if not isinstance(derivations, list) or len(derivations) != 2:
        return None, "not_two_steps"
    if not all(isinstance(step, list) and len(step) >= 3 and isinstance(step[0], str) and isinstance(step[1], str) and isinstance(step[2], list)
               and all(isinstance(value, str) for value in step[2]) for step in derivations):
        return None, "derivation_shape"
    bridge, relation = derivations[1][0], derivations[1][1]
    wanted = cvset.normalize(bridge)
    if not wanted or wanted not in {cvset.normalize(value) for value in derivations[0][2]}:
        return None, "bridge_not_in_first_values"
    return {"bridge": bridge, "query": f"{bridge}の{relation}"}, None


def with_answers(candidates: list, counts: Counter) -> list:
    """The compositional rows that pass the two-step check, with their answer; every other kind as it is."""
    kept = []
    for candidate in candidates:
        if candidate["kind"] != "compositional":
            kept.append(candidate)
            continue
        answer, reason = hop_answer(candidate["derivations"])
        if answer is None:
            counts[f"compositional:dropped_{reason}"] += 1
            continue
        kept.append({**candidate, "answer": answer})
    return kept


def in_hash_order(rows: list) -> list:
    return sorted(rows, key=lambda row: sha(row["id"]))


def empty_choice(candidates: list, n_compositional: int) -> list:
    """At most as many empty rows as compositional ones: half from comparison (the odd one too), half from NIILC, each
    from the head of the SHA-256 order of the row id; a side that runs short is made up from the other."""
    pools = {kind: in_hash_order([c for c in candidates if c["kind"] == kind]) for kind in common.EMPTY_KINDS}
    want = {"comparison": (n_compositional + 1) // 2, "niilc": n_compositional // 2}
    take = {kind: min(want[kind], len(pools[kind])) for kind in pools}
    for kind, other in (("comparison", "niilc"), ("niilc", "comparison")):
        short = n_compositional - sum(take.values())
        take[other] += max(0, min(short, len(pools[other]) - take[other]))
    return [row for kind in common.EMPTY_KINDS for row in pools[kind][:take[kind]]]


def first_five(namespace: dict, question: str) -> list:
    """What the titles_hop writer reads: the cell's own functions and LLM_READ_CONTEXTS, never prepare_second_stage."""
    return namespace["limit_per_article"](namespace["ranked_contexts"](question, namespace["first_candidates"](question)))[:namespace["LLM_READ_CONTEXTS"]]


def prompt_of(template: str, question: str, contexts: list) -> str:
    """The cell's hop_queries joins the five as it does here; a test checks it against the cell."""
    return template % ("\n\n".join(c["title"] + "\n" + c["text"] for c in contexts), question)


def shown_part(template: str, prompt: str, question: str) -> str:
    """The documents a prompt shows, without the instructions and the question around them."""
    head, middle, _ = template.split("%s")
    return prompt[len(head):len(prompt) - len(middle) - len(question)]


def add_dense(namespace: dict, questions: list) -> int:
    """The first stage's dense results for questions outside the questions file, by the cell's search_dense_index, as
    SFT01's prepare_questions adds them; no second stage is planned. Returns how many were added."""
    added = 0
    for name in namespace["DENSE_NAMES"]:
        missing = [question for question in dict.fromkeys(questions) if question not in namespace["DENSE_RESULTS"][name]]
        if missing:
            namespace["DENSE_RESULTS"][name].update(namespace["search_dense_index"](name, missing))
            added += len(missing)
    return added


def reproduce(namespace: dict, generation: list, saved: dict, n: int = REPRO_N) -> tuple:
    """The five of the first CV questions in SHA-256 order of q_id, against what CV34's hop_r2 showed. Counts, and the lists for the pack."""
    chosen = sorted(generation, key=lambda item: sha(item["q_id"]))[:n]
    shown = {item["q_id"]: [c["chunk_id"] for c in first_five(namespace, item["question"])] for item in chosen}
    found = {"n": len(chosen), "same": 0, "same_set": 0, "missing": 0}
    for q_id, ids in shown.items():
        if q_id not in saved:
            found["missing"] += 1
            continue
        found["same"] += ids == list(saved[q_id])
        found["same_set"] += set(ids) == set(saved[q_id])
    found["ok"] = found["n"] > 0 and found["same"] == found["n"]
    return found, shown


def saved_repro(folders: list) -> dict | None:
    """A passed reproduction an earlier run of this bundle saved. Drive keeps a rewritten file as conflict copies, so all are read."""
    for folder in folders:
        for path in sorted(Path(folder).glob(f"{REPRO}*")) if folder else ():
            if path.name == REPRO or (path.name.startswith(f"{REPRO}.conflict-") and not path.name.endswith(".partial")):
                found = json.loads(path.read_text(encoding="utf-8"))
                if found.get("ok"):
                    return found
    return None


def search(namespace: dict, candidates: list, searched: dict, pack: Path, mirror, clock, counts: Counter) -> dict:
    """The five for each question, a batch at a time, saved as it goes."""
    started, todo = clock(), [candidate for candidate in candidates if candidate["id"] not in searched]
    log("検索する問題:", len(todo), "/ 保存済み:", len(searched))
    for start in range(0, len(todo), SAVE_EVERY):
        batch = todo[start:start + SAVE_EVERY]
        counts["dense_added"] += add_dense(namespace, [candidate["question"] for candidate in batch])
        for candidate in batch:
            searched[candidate["id"]] = [c["chunk_id"] for c in first_five(namespace, candidate["question"])]
        reranker = namespace.get("reranker")
        if reranker is not None and hasattr(reranker, "scores"):
            reranker.scores.clear()  # Its cache holds every passage it read; a batch never needs another's pairs.
        write_json(pack / SEARCHED, searched)
        mirror()
        common.PROGRESS["searched"] = start + len(batch)
        log("検索:", start + len(batch), "/", len(todo), "問 / %.0f s" % (clock() - started))
    return searched


def bridge_visible(bridge: str, contexts: list) -> bool:
    """The cell's hop_gate reading: B, normalized, in a document's title or text."""
    wanted = cvset.normalize(bridge)
    return bool(wanted) and any(wanted in cvset.normalize(c["title"]) or wanted in cvset.normalize(c["text"]) for c in contexts)


def pseudo_first(candidate: dict, contexts: list) -> list:
    """The first step's article A written as SFT01's pseudo_contexts writes it, in place of the one of the five the row id picks."""
    title = candidate["derivations"][0][0]
    text = "".join(f"{title}の{step[1]}は{'、'.join(step[2])}。" for step in candidate["derivations"] if step[0] == title)
    head = sha(candidate["id"])
    made = {"chunk_id": PSEUDO_ID_START + int(head[:8], 16) % 10 ** 6 * 10, "title": title, "text": text}
    placed = list(contexts)
    if not placed:
        return [made]
    placed[int(head[8:16], 16) % len(placed)] = made
    return placed


def row_of(candidate: dict, prompt: str, target: str, contexts: str) -> dict:
    return {"id": candidate["id"], "source": candidate["source"], "kind": candidate["kind"], "split": split_of(candidate["id"]), "contexts": contexts,
            "prompt": prompt, "target": target}


def build_rows(candidates: list, searched: dict, chunks, template: str, counts: Counter) -> tuple:
    """The rows, and only numbers about them."""
    rows = []
    for candidate in candidates:
        contexts = [{key: chunks(chunk_id)[key] for key in ("chunk_id", "title", "text")} for chunk_id in searched[candidate["id"]]]
        if candidate["kind"] == "compositional":
            answer = candidate["answer"]
            kind = "real" if bridge_visible(answer["bridge"], contexts) else "pseudo"
            if kind == "pseudo":
                contexts = pseudo_first(candidate, contexts)
            target = hop_target(answer["bridge"], answer["query"])
        else:
            kind, target = "search", EMPTY_TARGET
        rows.append(row_of(candidate, prompt_of(template, candidate["question"], contexts), target, kind))
        counts[f"{candidate['kind']}:{kind}"] += 1
    lengths = [len(row["prompt"]) for row in rows]
    return rows, {"prompt_chars": {"mean": round(sum(lengths) / len(lengths)) if lengths else None, "max": max(lengths, default=None)}}


def data_check(rows: list, candidates: list, cv_ids: set, cv_questions: set, banned: dict, template: str) -> dict:
    """Counted again on the rows written, apart from the filters that should have made the first four zero."""
    by_id = {candidate["id"]: candidate for candidate in candidates}
    cv_id = {"jemhopqa": lambda row_id: "cv_jem_" + row_id.removeprefix("jem_"), "niilc": lambda row_id: "cv_nii_" + row_id.removeprefix("niilc_")}
    used = [by_id[row["id"]] for row in rows]
    titles = [derivation_titles(c["derivations"]) if c["source"] == "jemhopqa" else set() for c in used]
    compositional = [row for row in rows if row["kind"] == "compositional"]
    head = template.split("%s", 1)[0]
    found = {"n_rows": len(rows), "cv_ids_in_rows": sum(cv_id[row["source"]](row["id"]) in cv_ids for row in rows),
             "cv_questions_in_rows": sum(cvset.normalize(c["question"]) in cv_questions for c in used),
             "cv_multi_articles_in_rows": sum(bool(found & banned["cv_multi"]) for found in titles), "cv24_articles_in_rows": sum(bool(found & banned["cv24"]) for found in titles),
             "prompts_not_from_the_cell": sum(not row["prompt"].startswith(head) for row in rows),
             "compositional_bridge_not_shown": sum(not bridge_visible(json.loads(row["target"])["bridge"], [{"title": "", "text": shown_part(template, row["prompt"], by_id[row["id"]]["question"])}])
                                                   for row in compositional),
             "empty_rows_over_compositional": max(0, len(rows) - 2 * len(compositional))}
    found["ok"] = not any(value for name, value in found.items() if name != "n_rows")
    return found


def publish(pack: Path, pack_dest: Path | None, rows: list, n_compositional: int, mirror) -> dict:
    """rows.jsonl to Drive first and checked there; done.json, which names its SHA-256, only after, in a mirror of its own."""
    path = pack / ROWS
    (pack / DONE).unlink(missing_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    mirror(final=True)
    marker = common.marker_of(path, rows, n_compositional >= MIN_COMPOSITIONAL, n_compositional)
    if pack_dest is not None:
        copied = Path(pack_dest) / ROWS
        if not copied.exists() or sha256_file(copied) != marker["sha256"]:
            raise EngineeringFailure("Drive の rows.jsonl が手元の行と違う（別の行の写しが先にあるか、複製が切れた）")
    write_json(pack / DONE, marker)
    mirror(final=True)
    return marker


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, cv24_pack: Path, cv34_pack: Path, fetch_bytes=cv01_job.fetch, retrievers: list | None = None,
               reranker_factory=None, search_stub=None, expected_items: int | None = None, expected_composed: int = N_COMPOSED, mirror_dest: Path | None = None,
               pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)
    common.stamp_commit(out, "sft06data", pack_dest.name if pack_dest else None)
    mirror()
    if pack_dest and common.finished(pack_dest):
        marker = common.finished(pack_dest)
        log("学習データはもうある:", pack_dest, "/", marker["n_rows"], "行")
        verdict = None if marker["passes_floor"] else "未検証"
        summary = {"complete": True, "finished_before": True, "n_rows": marker["n_rows"], "n_compositional": marker["n_compositional"], "passes_floor": marker["passes_floor"],
                   "verdict": verdict, "seconds": 0}
        write_json(out / "summary.json", summary)
        mirror(final=True)
        if verdict:
            log(f"compositional の行が {marker['n_compositional']} 行で {MIN_COMPOSITIONAL} 行に届かない。学習も評価も回さない（総合「未検証」）")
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
    cv_ids, cv_questions = {item["q_id"] for item in generation}, {cvset.normalize(item["question"]) for item in generation}
    multi_ids = {item["q_id"] for item in generation if item["tier"] == "multi"}
    composed = composed_items(load_items(cv24_pack) if expected_items is None else load_items(cv24_pack, expected_items), expected_composed)
    hop_path = Path(cv34_pack) / common.CV34_HOP
    if not hop_path.exists():
        raise EngineeringFailure("CV34 の hop_r2 の保存物がない（再現の確かめができない）")
    saved_shown = {q_id: record["shown"] for q_id, record in json.loads(hop_path.read_text(encoding="utf-8")).items()}
    template = common.hop_template(work)
    jem_rows = [row for split in ("train", "dev") for row in json.loads(fetch_bytes(cv01_job.JEMHOPQA_URL.format(split=split)))]
    counts: Counter = Counter({"jemhopqa:read": len(jem_rows), "niilc:read": sum(item["tier"] == "niilc" for item in items)})
    banned = {"cv_multi": cv_multi_titles(jem_rows, multi_ids)}
    candidates = without_cv_questions([*jem_rows_of(jem_rows, cv_ids, counts), *niilc_rows_of(items, cv_ids)], cv_questions, counts)
    candidates = without_articles(candidates, banned["cv_multi"], "dropped_cv_multi_article", counts)
    counts["cv_multi_articles"] = len(banned["cv_multi"])
    common.PROGRESS.update(counts)
    log("候補:", dict(Counter(kind_of(c) for c in candidates)))

    # The official code must take the non-Colab path: a subprocess cannot read Colab secrets.
    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("sft06data", retrievers or cv28_job.RUN023_RETRIEVERS, work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    cv02_job.write_cv_questions(namespace, generation)
    run_cell(namespace, cells, "step2.1 data")
    cv02_job.check_only_cv_questions(namespace, generation)

    STAGE["name"] = "CV24 の記事で捨てる"
    wanted = {item[key][0] for item in composed for key in ("gold_bridge", "gold_answer")}
    title_of = titles_of(cv01_job.iter_chunks(namespace["CHUNKS_DIR"]), wanted)
    if wanted - set(title_of):
        raise EngineeringFailure(f"CV24 の記事のチャンクがコーパスにない（{len(wanted - set(title_of))} 個）")
    banned["cv24"] = cv24_titles(composed, title_of)
    counts["cv24_articles"] = len(banned["cv24"])
    candidates = with_answers(without_articles(candidates, banned["cv24"], "dropped_cv24_article", counts), counts)
    compositional = in_hash_order([c for c in candidates if c["kind"] == "compositional"])
    empty = empty_choice(candidates, len(compositional))
    chosen = [*compositional, *empty]
    counts.update({f"{kind}:after_filters": n for kind, n in Counter(kind_of(c) for c in candidates).items()})
    counts.update({f"{kind}:to_search": n for kind, n in Counter(kind_of(c) for c in chosen).items()})
    common.PROGRESS.update(counts)
    log("検索にかける行:", dict(Counter(kind_of(c) for c in chosen)))

    STAGE["name"] = "検索"
    found = saved_searches([pack_dest, pack])
    repro = saved_repro([pack_dest, pack])
    if any(candidate["id"] not in found for candidate in chosen) or repro is None:
        for name in ("step3.1 bm25", "step3.2 embedding", "step4.1 dense-search", "step4.2 reranker", "step5.1 pipeline"):
            run_cell(namespace, cells, name)
        namespace["search_dense_index"] = search_stub if search_stub is not None else cached_search(namespace["search_dense_index"])[0]
        if namespace.get("bm25") is not None:
            namespace["bm25"] = cv28_job.CachedBm25(namespace["bm25"])
        namespace["reranker"] = PairCachedReranker((reranker_factory or namespace["Reranker"])(namespace["RERANKER_CONFIGS"]["ruri"]))
        run_cell(namespace, {PIPELINE_CELL: common.hop_cell()}, PIPELINE_CELL)
        STAGE["name"] = "再現の確かめ"
        repro, shown = reproduce(namespace, generation, saved_shown)
        write_json(pack / REPRO_SHOWN, shown)
        write_json(pack / REPRO, repro)
        write_json(out / REPRO, repro)
        mirror()
        log("再現の確かめ: CV34 の hop_r2 と 5 件が同じ問題", repro["same"], "/", repro["n"])
        if not repro["ok"]:
            raise EngineeringFailure(f"データの job の 5 件が CV34 の shown と合わない（{repro['same']} / {repro['n']} 問が同じ、ないもの {repro['missing']}）")
        STAGE["name"] = "検索"
    else:
        write_json(out / REPRO, repro)
        log("すべての行の検索と再現の確かめが保存されている。検索のセルは動かさない")
    searched = search(namespace, chosen, found, pack, mirror, clock, counts)

    STAGE["name"] = "行を作る"
    chunks = eda01_job.Chunks(namespace["get_chunks"])
    rows, shape = build_rows(chosen, searched, chunks, template, counts)
    common.PROGRESS.update(counts)
    check = data_check(rows, chosen, cv_ids, cv_questions, banned, template)
    by = {name: dict(sorted(Counter(f"{row['kind']}:{row[name]}" for row in rows).items())) for name in ("split", "contexts")}
    n_compositional = sum(row["kind"] == "compositional" for row in rows)
    write_json(out / "data_counts.json", {"counts": dict(sorted(counts.items())), "by_kind_split": by["split"], "by_kind_contexts": by["contexts"],
                                          "by_kind": dict(sorted(Counter(row["kind"] for row in rows).items())), "n_compositional": n_compositional,
                                          "min_compositional": MIN_COMPOSITIONAL, "pseudo_share": round(by["contexts"].get("compositional:pseudo", 0) / n_compositional, 4) if n_compositional else None,
                                          **shape})
    write_json(out / "data_check.json", check)
    if not check["ok"]:
        mirror()
        raise EngineeringFailure(f"学習データの確かめに失敗: {', '.join(name for name, value in check.items() if name not in ('n_rows', 'ok') and value)}")
    marker = publish(pack, pack_dest, rows, n_compositional, mirror)
    verdict = None if marker["passes_floor"] else "未検証"
    summary = {"complete": True, "finished_before": False, "n_rows": len(rows), "n_compositional": n_compositional, "passes_floor": marker["passes_floor"], "verdict": verdict,
               "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("学習データ:", len(rows), "行", marker["by_split"], "/ compositional", n_compositional, "行", by["contexts"])
    if verdict:
        log(f"compositional の行が {n_compositional} 行で {MIN_COMPOSITIONAL} 行に届かない。学習も評価も回さない（総合「未検証」）")
    return summary


DRY_CHUNKS = {0: {"chunk_id": 0, "title": "架空の本", "text": "架空の本は乙山太郎が書いた。"}, 1: {"chunk_id": 1, "title": "乙山太郎", "text": "乙山太郎は架空の作家である。"},
              2: {"chunk_id": 2, "title": "無関係", "text": "無関係の本文。"}}
DRY_QUESTION = "架空の本の作者の生年は"


def dry_namespace(folder: Path) -> dict:
    """The cell, with a made-up first stage over three chunks and the search LLM replaced by a recorder."""
    namespace = common.cell_namespace(folder)
    namespace["first_candidates"] = lambda question: [2, 0, 1]
    namespace["get_chunks"] = lambda ids: [DRY_CHUNKS[i] for i in ids]
    return namespace


def cell_prompt(namespace: dict, question: str) -> str:
    """The prompt the cell's own hop_queries sends for one question, caught before any LLM."""
    sent: list = []

    def recorder(prompts, schema=None):
        sent.extend(prompts)
        return [EMPTY_TARGET] * len(prompts), 0.0, len(prompts)

    namespace["query_llm"] = recorder
    namespace["hop_queries"]([question], {})
    return sent[0]


def check_rules(folder: Path) -> None:
    """The cell's values and prompt, and the row rules on made-up rows. No network, no real data."""
    namespace = common.cell_namespace(folder)
    for name, value in common.hop_cell_values().items():
        if namespace[name] != value:
            raise RuntimeError(f"合成データでの確認に失敗: step5.1 の {name}")
    if namespace["SECOND_STAGE"] != "none" or namespace["RESERVED_SLOTS"] != 0 or namespace["LLM_READ_CONTEXTS"] != 5 or namespace["SECOND_PLANS"] != {}:
        raise RuntimeError("合成データでの確認に失敗: 2 段目が止まっていない")
    template = namespace["LLM_PROMPTS"]["hop"]
    if not template.endswith("\n\n資料:\n%s\n\n質問: %s") or '"bridge"' not in template:
        raise RuntimeError("合成データでの確認に失敗: hop のプロンプトの形")
    dry = dry_namespace(folder)
    if cell_prompt(dry, DRY_QUESTION) != prompt_of(template, DRY_QUESTION, first_five(dry, DRY_QUESTION)):
        raise RuntimeError("合成データでの確認に失敗: プロンプトがセルの hop_queries と違う")
    steps = [["架空の本", "作者", ["乙山太郎"]], ["乙山太郎", "生年", ["1900年"]]]
    if hop_answer(steps) != ({"bridge": "乙山太郎", "query": "乙山太郎の生年"}, None) or hop_answer(steps[:1])[1] != "not_two_steps" \
            or hop_answer([steps[0], ["丙", "生年", ["1900年"]]])[1] != "bridge_not_in_first_values":
        raise RuntimeError("合成データでの確認に失敗: 導出の形")
    candidate = {"id": "jem_dry", "source": "jemhopqa", "kind": "compositional", "question": DRY_QUESTION, "derivations": steps, "answer": hop_answer(steps)[0]}
    shown = [DRY_CHUNKS[2]] * 5
    placed = pseudo_first(candidate, shown)
    if len(placed) != 5 or sum(c["chunk_id"] >= PSEUDO_ID_START for c in placed) != 1 or not bridge_visible("乙山太郎", placed) or bridge_visible("乙山太郎", shown):
        raise RuntimeError("合成データでの確認に失敗: 作った資料")
    rows, _ = build_rows([candidate], {"jem_dry": [2, 0, 1]}, DRY_CHUNKS.__getitem__, template, Counter())
    if rows[0]["target"] != '{"bridge":"乙山太郎","query":"乙山太郎の生年"}' or rows[0]["contexts"] != "real":
        raise RuntimeError("合成データでの確認に失敗: 行")
    pool = [{"id": f"c{i}", "kind": "comparison"} for i in range(1)] + [{"id": f"n{i}", "kind": "niilc"} for i in range(5)]
    if Counter(c["kind"] for c in empty_choice(pool, 4)) != {"comparison": 1, "niilc": 3}:
        raise RuntimeError("合成データでの確認に失敗: 空の行の数")
    record = common.failure_record(KeyError(DRY_QUESTION))
    if DRY_QUESTION in json.dumps(record, ensure_ascii=False):
        raise RuntimeError("合成データでの確認に失敗: 例外の記録に問題文が出る")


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
    write_json(out / "smoke_ok.json", {"gpu": torch.cuda.get_device_name(0)})
    log("煙試験に合格")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[sft06data]"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return common.guarded(args.out, lambda: smoke(args.out))

    def work() -> None:
        destination = Path(os.environ["OPS_MIRROR_DEST"])
        data = destination.parents[1] / "data"
        run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, cv24_pack=data / "cv24" / CV24_COMMIT,
            cv34_pack=data / "cv34" / common.CV34_COMMIT, mirror_dest=destination, pack_dest=data / "sft06" / cv02_job.bundle_commit())
        log("完了")

    return common.guarded(args.out, work)


if __name__ == "__main__":
    cv01_job.exit_now(main)  # The search's models must not hold the exit or the log pipe.
