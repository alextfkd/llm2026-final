#!/usr/bin/env python3
"""CV23: two-hop questions from typed relations taken by rule and written from templates, a small trial. Runs on Colab from a bundle.

Usage (from the generated notebook):
    python scripts/cv23_job.py --out {OUT}
    python scripts/cv23_job.py --smoke --out {OUT}/smoke

The card is prompts/2026-11-07_CV23.md. A chunk of article A names article B right after a fixed role phrase (作詞,
作曲, 監督, 原作) or right before 所属; B's lead chunk gives an attribute by a fixed pattern (birth date, birthplace,
founding). The question comes from a template, so the reader writes nothing; it only answers on four sets of contexts
as a diagnosis. {OUT} is mirrored to Drive runs/<run_id>/ with counts only; the questions and the evidence snippets for
the owner's check stay in the pack, Drive data/cv23/<commit>/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv01_job  # noqa: E402  Its import turns Xet off before anything can load huggingface_hub.
import cv02_job  # noqa: E402
import cv21_data  # noqa: E402
import cvset  # noqa: E402
import eda01_job  # noqa: E402
from cv01_job import STAGE, log, run_cell, write_json  # noqa: E402
from cv21_data import ROWS, sha  # noqa: E402
from cv21_gen import pack_folder  # noqa: E402
from cv22_job import DIAG_ARMS, DIAG_SCHEMA, answer_of, base_name  # noqa: E402
from sft01_common import data_folder  # noqa: E402

ROLES = {"作詞": "作詞者", "作曲": "作曲者", "監督": "監督", "原作": "原作者"}  # B is a person.
COMBOS = (("作詞", "birth_date"), ("作曲", "birth_date"), ("監督", "birth_date"), ("原作", "birth_date"), ("作詞", "birthplace"), ("所属", "founded"))
PER_COMBO = 50
MAX_GOLD = 3
AVAILABLE_LINE = 150
ROLE_AFTER = re.compile(r"(作詞|作曲|監督|原作)者?(?:は|を務めたのは|を担当したのは)?[ 　]*[：:]?[ 　]*")
MEMBER_BEFORE = re.compile(r"に所属|所属の|所属する")
CO_AUTHOR = set("・と&＆/／")
BOUNDARY = set("、。・,，/／ 　)）」』\n") | set("にがでとのはをもや")  # A name is followed by punctuation or a particle.
PREFECTURES = ("北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県", "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
               "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県", "三重県", "滋賀県", "京都府", "大阪府", "兵庫県",
               "奈良県", "和歌山県", "鳥取県", "島根県", "岡山県", "広島県", "山口県", "徳島県", "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県",
               "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県")
BIRTH_DATE = re.compile(r"^[^（(]{0,40}[（(][^）)]*?([0-9]{3,4}年[0-9]{1,2}月[0-9]{1,2}日)[ 　]*[-－–―〜~]")
BIRTHPLACE = re.compile(r"((?:" + "|".join(PREFECTURES) + r")(?:[^\s、。（）()「」『』・]{1,10}?(?:市|区|町|村|郡))*)出身")
FOUNDED = re.compile(r"([0-9]{3,4}年(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?)に(設立|創立|創業|結成)")
QUESTION = {"birth_date": "生年月日はいつか。", "birthplace": "出身地はどこか。"}
PACK_ITEMS, PACK_REVIEW, CACHE, DONE = "items.json", "review.json", "synth_cache.json", "done.json"


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def title_at(text: str, start: int, titles: set, lengths: list) -> str | None:
    """The longest corpus title that starts at start and ends at a boundary."""
    for n in lengths:
        piece = text[start:start + n]
        if len(piece) == n and piece in titles and (start + n == len(text) or text[start + n] in BOUNDARY):
            return piece
    return None


def title_before(text: str, end: int, titles: set, lengths: list) -> str | None:
    """The longest corpus title that ends at end and starts at a boundary."""
    for n in lengths:
        if n > end:
            continue
        piece = text[end - n:end]
        if piece in titles and (end - n == 0 or text[end - n - 1] in BOUNDARY | set("「『（(")):
            return piece
    return None


def relations(text: str, own: str, titles: set, lengths: list) -> dict:
    """Each relation's B in a chunk of A, with where it was found. A relation with two Bs or more is dropped."""
    plain, found = nfkc(text), {}
    for match in ROLE_AFTER.finditer(plain):
        b = title_at(plain, match.end(), titles, lengths)
        if b and b != own:
            found.setdefault(match.group(1), {}).setdefault(b, match.start())
            if plain[match.end() + len(b):match.end() + len(b) + 1] in CO_AUTHOR:
                found[match.group(1)][None] = match.start()  # 「乙・丙」 or 「乙と丙」: more than one person, so the relation is dropped.
    for match in MEMBER_BEFORE.finditer(plain):
        b = title_before(plain, match.start(), titles, lengths)
        if b and b != own:
            found.setdefault("所属", {}).setdefault(b, match.start())
    return {role: next(iter(bs.items())) for role, bs in found.items() if len(bs) == 1}


def attributes(lead: str, title: str) -> dict:
    """B's attributes from its lead chunk, only when the chunk opens with B's name: (value, where, verb)."""
    plain = nfkc(lead)
    if not cvset.normalize(plain).startswith(cvset.normalize(base_name(nfkc(title)))):
        return {}
    found = {}
    if (m := BIRTH_DATE.search(plain)):
        found["birth_date"] = (m.group(1), m.start(1), None)
    if (m := BIRTHPLACE.search(plain)):
        found["birthplace"] = (m.group(1), m.start(1), None)
    if (m := FOUNDED.search(plain)):
        found["founded"] = (m.group(1), m.start(1), m.group(2))
    return found


def question_of(combo: tuple, title_a: str, verb: str | None) -> str:
    role, attribute = combo
    if role == "所属":
        return f"{title_a}の所属先が{verb}されたのはいつか。"
    return f"「{title_a}」の{ROLES[role]}の{QUESTION[attribute]}"


def snippet(text: str, at: int, width: int = 40) -> str:
    plain = nfkc(text)
    return plain[max(0, at - width):at + width]


def run(out: Path, work: Path, local_data: str = "/content/rag_data", **kwargs) -> dict:
    stop = cv01_job.start_heartbeat(local_data, busy=cv02_job.gpu_busy)
    try:
        return run_stages(out, work, local_data, **kwargs)
    finally:
        stop.set()


def run_stages(out: Path, work: Path, local_data: str, cv02_pack: Path, sft01_rows: Path, cv21_pack: Path, llm_command: list | None = None, retriever: str = "ruri",
               mirror_dest: Path | None = None, pack_dest: Path | None = None, clock=time.time) -> dict:
    started = clock()
    out.mkdir(parents=True, exist_ok=True)
    pack = work / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    mirror = cv02_job.make_mirror(out, pack, mirror_dest, pack_dest)

    # Everything that can fail in seconds comes before the download.
    STAGE["name"] = "保存物を読む"
    prepared = cv02_job.load_prepared(cv02_pack)
    if prepared is None:
        raise RuntimeError("CV02 の保存物がない")
    taboo = {cvset.normalize(item["question"]) for item in cvset.select_cv03_items(prepared[0])}
    cv21_items = json.loads((Path(cv21_pack) / cv21_data.ITEMS).read_text(encoding="utf-8"))["items"]
    taboo |= {cvset.normalize(item["question"]) for item in cv21_items}
    cv21_chunks = {chunk_id for item in cv21_items for chunk_id in [*item["gold_answer"], *item.get("gold_bridge", [])]}
    sft_prompts = [json.loads(line)["prompt"] for line in (Path(sft01_rows) / ROWS).read_text(encoding="utf-8").splitlines() if line]

    sys.modules["google.colab"] = None
    cells, namespace = cv01_job.official_namespace("cv23", [retriever], work, local_data)
    cv02_job.check_frozen(cells)
    for name in ("step1.1 config", "step1.2 env-check", "step1.3 storage"):
        run_cell(namespace, cells, name)
    namespace["hf_hub_download"] = cv01_job.refuse_download
    namespace["snapshot_download"] = cv01_job.refuse_download
    mirror()
    chunks_dir = namespace["CHUNKS_DIR"]
    counts: Counter = Counter()

    STAGE["name"] = "全チャンクの索引"
    index = cv21_data.index_corpus(cv01_job.iter_chunks(chunks_dir))
    titles = {nfkc(title) for title in cv21_data.hop_titles(index["lead"])}
    lengths = sorted({len(title) for title in titles}, reverse=True)
    off_limits = {index["title_of"][chunk_id] for chunk_id in cv21_chunks if chunk_id in index["title_of"]}

    STAGE["name"] = "関係の取り出し"
    raw_of = {nfkc(title): title for title in index["lead"]}
    found = []
    for chunk in cv01_job.iter_chunks(chunks_dir):
        own = chunk.get("title") or ""
        if own in off_limits or "一覧" in own:
            continue
        for role, (b, at) in relations(chunk.get("text") or "", nfkc(own), titles, lengths).items():
            if raw_of.get(b, b) not in off_limits:
                found.append({"a": chunk["chunk_id"], "title_a": own, "role": role, "title_b": b, "at_a": at})
    counts.update({f"relations:{role}": n for role, n in Counter(row["role"] for row in found).items()})

    STAGE["name"] = "B の記事を読む"
    wanted = {raw_of.get(row["title_b"], row["title_b"]) for row in found}
    a_ids = {row["a"] for row in found}
    texts, chunks_of = {}, {}
    for chunk in cv01_job.iter_chunks(chunks_dir):
        if chunk["chunk_id"] in a_ids or chunk.get("title") in wanted:
            texts[chunk["chunk_id"]] = chunk.get("text") or ""
            if chunk.get("title") in wanted:
                chunks_of.setdefault(nfkc(chunk["title"]), []).append(chunk["chunk_id"])
    attrs = {b: attributes(texts[index["lead"][raw_of.get(b, b)]], b) for b in {row["title_b"] for row in found} if raw_of.get(b, b) in index["lead"] and index["lead"][raw_of.get(b, b)] in texts}

    paths = []
    for row in found:
        for combo in COMBOS:
            if combo[0] != row["role"] or combo[1] not in attrs.get(row["title_b"], {}):
                continue
            value, at_b, verb = attrs[row["title_b"]][combo[1]]
            paths.append({**row, "combo": combo, "b": index["lead"][raw_of.get(row["title_b"], row["title_b"])], "value": value, "at_b": at_b, "verb": verb})
    counts.update({f"with_attribute:{'×'.join(c)}": sum(p["combo"] == c for p in paths) for c in COMBOS})

    STAGE["name"] = "答えの語の数え上げ"
    df = cv21_data.answer_df(cv01_job.iter_chunks(chunks_dir), {cvset.normalize(p["value"]) for p in paths})
    usable = []
    for path in paths:
        label, value = "×".join(path["combo"]), cvset.normalize(path["value"])
        question = question_of(path["combo"], path["title_a"], path["verb"])
        gold = [c for c in chunks_of.get(path["title_b"], []) if value in cvset.normalize(nfkc(texts[c]))]
        reason = ("answer_in_a" if value in cvset.normalize(nfkc(texts[path["a"]])) else "answer_too_common" if df[value] > cvset.MAX_ANSWER_DF
                  else "gold_count" if not 1 <= len(gold) <= MAX_GOLD else "seen_question" if cvset.normalize(question) in taboo else None)
        counts[f"{label}:{reason or 'usable'}"] += 1
        if reason is None:
            usable.append({**path, "question": question, "gold_answer": sorted(gold)})
    seen, sampled = set(), []
    for combo in COMBOS:
        mine = sorted((p for p in usable if p["combo"] == combo and cvset.normalize(p["question"]) not in seen), key=lambda p: sha(f"{p['a']}:{p['title_b']}:{p['value']}"))
        kept = []
        for path in mine:
            key = cvset.normalize(path["question"])
            if key not in seen:
                seen.add(key)
                kept.append(path)
        counts[f"available:{'×'.join(combo)}"] = len(kept)
        sampled += kept[:PER_COMBO]
    sampled = [p for p in sampled if not cv21_data.sft_questions_in(sft_prompts, {cvset.normalize(p["question"])})]
    available = sum(counts[f"available:{'×'.join(c)}"] for c in COMBOS)
    write_json(out / "counts.json", dict(sorted(counts.items())))
    empty = [("×".join(c)) for c in COMBOS if counts[f"available:{'×'.join(c)}"] == 0]
    if empty:
        mirror()
        raise RuntimeError(f"engineering 失敗: 条件を満たす経路が 0 の組がある: {empty}")

    items = sorted(({"q_id": f"cv_23c_{sha(json.dumps([p['a'], p['title_b'], p['value'], p['combo']], ensure_ascii=False))[:12]}", "part": "C", "source": "typed",
                     "kind": "×".join(p["combo"]), "question": p["question"], "answers": [p["value"]], "gold_norm": [cvset.normalize(p["value"])],
                     "gold_answer": p["gold_answer"], "gold_bridge": [p["a"]], "path": p} for p in sampled), key=lambda item: item["q_id"])
    review = [{"q_id": item["q_id"], "question": item["question"], "answer": item["answers"][0], "A": item["path"]["title_a"], "relation": item["path"]["role"],
               "B": item["path"]["title_b"], "evidence_a": snippet(texts[item["path"]["a"]], item["path"]["at_a"]),
               "evidence_b": snippet(texts[item["path"]["b"]], item["path"]["at_b"])} for item in items]
    for item in items:
        item.pop("path")

    STAGE["name"] = "診断"
    run_cell(namespace, {cv02_job.GENERATION_CELL: cv02_job.arm_cell("base")}, cv02_job.GENERATION_CELL)

    def shown(chunk_id: int) -> dict:
        return {"chunk_id": chunk_id, "title": index["title_of"][chunk_id], "text": texts[chunk_id]}

    sets = {"both": lambda i: [i["gold_bridge"][0], i["gold_answer"][0]], "a_only": lambda i: [i["gold_bridge"][0]], "b_only": lambda i: [i["gold_answer"][0]], "none": lambda i: []}
    prompts = [namespace["answer_prompt"](item["question"], [shown(c) for c in sets[arm](item)]) for arm in DIAG_ARMS for item in items]
    cache = cv21_data.saved(pack, pack_dest, CACHE) or {}
    outputs = cv21_data.cached_run(prompts, cache, llm_command, DIAG_SCHEMA, lambda: write_json(pack / CACHE, cache))
    diag = {}
    for k, arm in enumerate(DIAG_ARMS):
        right = [cvset.alias_scores(answer_of(raw), item)["answer_exact_alias"] for item, raw in zip(items, outputs[k * len(items):(k + 1) * len(items)])]
        diag[arm] = {"all": round(sum(right) / len(right), 4) if right else None,
                     **{"×".join(c): round(sum(r for r, i in zip(right, items) if i["kind"] == "×".join(c)) / n, 4) for c in COMBOS if (n := sum(i["kind"] == "×".join(c) for i in items))}}

    write_json(pack / PACK_ITEMS, {"items": items})
    write_json(pack / PACK_REVIEW, review)
    write_json(pack / DONE, {"n_items": len(items)})
    write_json(out / "counts.json", dict(sorted(counts.items())))
    write_json(out / "lines.json", {"available": available, "available_line": AVAILABLE_LINE, "n_items": len(items)})
    write_json(out / "diag.json", diag)
    summary = {"complete": True, "n_items": len(items), "available": available, "seconds": round(clock() - started)}
    write_json(out / "summary.json", summary)
    mirror(final=True)
    log("使える経路", available, "/ 試行", len(items), "/ 診断", diag.get("both", {}).get("all"))
    return summary


def smoke(out: Path) -> None:
    """The rules on made-up text, and CV02's checks with a real vLLM start."""
    titles = {"記事乙", "記事丙", "団体丁"}
    lengths = sorted({len(t) for t in titles}, reverse=True)
    found = relations("記事甲は作詞：記事乙、作曲は記事丙による。歌手は団体丁に所属。", "記事甲", titles, lengths)
    if {role: b for role, (b, _) in found.items()} != {"作詞": "記事乙", "作曲": "記事丙", "所属": "団体丁"}:
        raise RuntimeError(f"合成データでの確認に失敗: {found}")
    attrs = attributes("記事乙（きじおつ、1950年1月1日 - ）は、神奈川県横浜市出身の作詞家。", "記事乙")
    if (attrs["birth_date"][0], attrs["birthplace"][0]) != ("1950年1月1日", "神奈川県横浜市"):
        raise RuntimeError(f"合成データでの確認に失敗: {attrs}")
    cv02_job.smoke(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # The official cells print without flushing, into a pipe.
    cv01_job.LOG_PREFIX["text"] = "[cv23]"
    if args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        stop = cv01_job.start_heartbeat(str(args.out), busy=cv02_job.gpu_busy)
        smoke(args.out)
        stop.set()
        return 0
    destination = Path(os.environ["OPS_MIRROR_DEST"])
    data = destination.parents[1] / "data"
    run(args.out, args.out.parent / "work", cv02_pack=data / "cv02" / eda01_job.CV02_COMMIT, sft01_rows=data_folder(data / "sft01", cv02_job.bundle_commit()),
        cv21_pack=pack_folder(data / "cv21", cv02_job.bundle_commit()), mirror_dest=destination, pack_dest=data / "cv23" / cv02_job.bundle_commit())
    log("完了")
    return 0


if __name__ == "__main__":
    cv01_job.exit_now(main)  # vLLM's engine must not hold the exit or the log pipe.
