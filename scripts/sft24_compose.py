"""SFT24's rule-made two-step questions whose bridge is not a person: a thing's maker, seller, operator, publisher or parent company, or the
municipality it is in, and then that bridge's founding year, founder, head office, predecessor, former name, name's origin or slogan.
The card is prompts/2026-11-30_SFT24.md (改訂 2). No language model and nobody's reading: fixed patterns on the distributed chunks, as
CV24 made its questions (scripts/cv24_job.py), in frames the coding agent wrote (the owner's request of 2026-11-30, docs/RULES.md).

A question is 「『A』の{開発元}の{設立年はいつか。}」 or 「『A』がある{市}の{名前の由来は何か。}」. The first step is read from the first sentence
of A's lead chunk, where a corpus title B stands right before a fixed phrase (「B が開発した」「B の子会社」「B にある」). B must be an article
whose own first sentence calls it an organization (or, for a place, whose title ends in 市区町村), must not be a person, and some chunk of
B must hold a phrase of the attribute asked (「1946年に設立」「創業者」「本社を…置く」「前身」「旧称」「社名の由来」「キャッチコピー」), so the
question has something to find. The rows teach the query generation model only the bridge and the query (「{B}の設立年」): no answer is taken,
and none is checked. What the job returns are candidates in sft06_data's form, with a derivation written as JEMHopQA writes one.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import cv21_data
import cvset
from cv21_data import sha
from cv23_job import BIRTH_DATE, BOUNDARY, nfkc, snippet, title_before
from cv24_job import JOINED, first_sentence

SOURCE = "rule24"  # A row's source.
ORG, PLACE = "org", "place"
# The first step. kind: (the phrase right after B in A's first sentence, the relation as a noun, what B must be).
RELATIONS = {
    "開発元": (re.compile(r"が(?:開発|設計)(?:した|している|していた|し、|する)"), ORG),
    "製造元": (re.compile(r"が(?:製造|生産)(?:した|している|していた|し、|する|・販売)"), ORG),
    "発売元": (re.compile(r"が発売(?:した|している|していた|し、|する)|(?:より|から)発売され"), ORG),
    "販売元": (re.compile(r"が販売(?:した|している|していた|し、|する)"), ORG),
    "運営元": (re.compile(r"が運営(?:した|している|していた|し、|する)"), ORG),
    "発行元": (re.compile(r"が(?:発行|刊行)(?:した|している|していた|し、|する)|(?:より|から)(?:発行|刊行)され"), ORG),
    "提供元": (re.compile(r"が提供(?:した|している|していた|し、|する)"), ORG),
    "親会社": (re.compile(r"の(?:完全|連結)?子会社"), ORG),
    "所在地": (re.compile(r"に(?:ある|所在する|位置する|本社を置く|本部を置く)"), PLACE),
}
# The second step. name: (the relation as the query's noun, the question's end, a phrase some chunk of B must hold, what B may be).
ASKED = {
    "founded": ("設立年", "設立年はいつか。", re.compile(r"[0-9]{4}年(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?に?(?:設立|創業|創立|発足)"), (ORG,)),
    "founder": ("創業者", "創業者は誰か。", re.compile(r"創業者|創立者|創設者|設立者|(?:が|により|によって)(?:創業|創立|創設)"), (ORG,)),
    "head_office": ("本社所在地", "本社所在地はどこか。", re.compile(r"本社(?:を|は)[^。]{0,30}(?:置|所在|ある)|本社所在地"), (ORG,)),
    "predecessor": ("前身", "前身は何か。", re.compile(r"前身"), (ORG,)),
    "former_name": ("旧称", "旧称は何か。", re.compile(r"旧称|旧社名|旧商号|旧名称|旧名"), (ORG, PLACE)),
    "origin": ("名前の由来", "名前の由来は何か。", re.compile(r"(?:社名|商号|名称|名前|地名|市名|町名|村名|区名|ブランド名)(?:の由来|は[^。]{0,40}(?:に由来|にちな|に因)|の語源)|語源"), (ORG, PLACE)),
    "slogan": ("キャッチコピー", "キャッチコピーは何か。", re.compile(r"キャッチコピー|キャッチフレーズ|スローガン"), (ORG,)),
}
ORG_WORDS = re.compile(r"企業|会社|メーカー|法人|団体|機関|協会|連盟|組織|出版社|放送局|レーベル|大学|研究所|銀行|鉄道事業者")  # B's own first sentence says what it is.
PLACE_ENDS = ("市", "区", "町", "村")
PLACE_BEFORE = set("都道府県郡")  # 「兵庫県姫路市にある」: a municipality's name may follow its prefecture's or county's with nothing between.
PER_ASKED = 40  # Rows of one attribute at most: seven attributes, 280 rows at most.
PER_BRIDGE = 2  # Rows of one bridge at most: a company with hundreds of products is not hundreds of rows.
REVIEW_N = 30  # The first rows in hash order, with their evidence, for the owner to read (Drive data/sft24/<commit>/; never runs/).
REVIEW = "review_rule24.json"


def place_before(text: str, end: int, titles: set, lengths: list) -> str | None:
    """cv23_job.title_before for a municipality: the longest corpus title that ends at end, ends as a municipality does, and starts at a
    boundary or right after a prefecture's or county's name."""
    for n in lengths:
        if n > end:
            continue
        piece = text[end - n:end]
        if piece in titles and piece.endswith(PLACE_ENDS) and (end - n == 0 or text[end - n - 1] in BOUNDARY | PLACE_BEFORE | set("「『（(")):
            return piece
    return None


def lead_relation(text: str, title: str, titles: set, lengths: list) -> dict | None:
    """The one corpus title A's first sentence names with one of the relations, or None. A person's article is no A."""
    sentence = first_sentence(text, title)
    if sentence is None or BIRTH_DATE.search(nfkc(text)):
        return None
    found = set()
    for kind, (pattern, wanted) in RELATIONS.items():
        for match in pattern.finditer(sentence):
            name = (place_before if wanted == PLACE else title_before)(sentence, match.start(), titles, lengths)
            if not name or name == nfkc(title):
                continue
            start = match.start() - len(name)
            if start > 0 and sentence[start - 1] in JOINED:
                return None
            found.add((kind, name))
    if len(found) != 1:
        return None
    kind, name = next(iter(found))
    return {"kind": kind, "b": name, "sentence": sentence}


def class_of(text: str, title: str) -> str | None:
    """What a lead chunk says its own article is: an organization, a municipality, or neither (a person is neither)."""
    sentence = first_sentence(text, title)
    if sentence is None or BIRTH_DATE.search(nfkc(text)):
        return None
    if nfkc(title).endswith(PLACE_ENDS) and len(nfkc(title)) >= 2:
        return PLACE
    return ORG if ORG_WORDS.search(sentence) else None


def question_of(title_a: str, kind: str, bridge: str, asked: str) -> str:
    if RELATIONS[kind][1] == PLACE:
        return f"『{title_a}』がある{nfkc(bridge)[-1]}の{ASKED[asked][1]}"
    return f"『{title_a}』の{kind}の{ASKED[asked][1]}"


def candidate_of(path: dict) -> dict:
    """sft06_data's candidate: the derivation says A's relation is B, and B's attribute is asked (no value: none is taken)."""
    key = json.dumps([path["title_a"], path["b"], path["kind"], path["asked"]], ensure_ascii=False)
    return {"id": f"{SOURCE}_{sha(key)[:12]}", "source": SOURCE, "kind": "compositional", "question": question_of(path["title_a"], path["kind"], path["b"], path["asked"]),
            "derivations": [[path["title_a"], path["kind"], [path["b"]]], [path["b"], ASKED[path["asked"]][0], []]]}


def choose(paths: list, counts: Counter, per_asked: int = PER_ASKED, per_bridge: int = PER_BRIDGE) -> list:
    """In hash order: one row an article A, a few a bridge, a fixed number an attribute."""
    by_asked, by_bridge, used, chosen = Counter(), Counter(), set(), []
    for path in sorted(paths, key=lambda path: sha(json.dumps([path["title_a"], path["b"], path["asked"]], ensure_ascii=False))):
        if path["title_a"] in used or by_bridge[path["b"]] >= per_bridge or by_asked[path["asked"]] >= per_asked:
            continue
        used.add(path["title_a"])
        by_bridge[path["b"]] += 1
        by_asked[path["asked"]] += 1
        chosen.append(path)
    counts.update({f"{SOURCE}:chosen:{asked}": n for asked, n in by_asked.items()})
    counts.update({f"{SOURCE}:chosen_kind:{kind}": n for kind, n in Counter(path["kind"] for path in chosen).items()})
    return chosen


def compose(chunks, counts: Counter, per_asked: int = PER_ASKED, per_bridge: int = PER_BRIDGE) -> tuple:
    """chunks: a function that gives the corpus's chunks again each time it is called (three passes). Returns the candidates and the
    review of the first of them (what the owner may read; it goes to the pack, never to runs/)."""
    index = cv21_data.index_corpus(chunks())
    titles = {nfkc(title) for title in cv21_data.hop_titles(index["lead"])}
    lengths = sorted({len(title) for title in titles}, reverse=True)

    classes, relations = {}, []
    for chunk in chunks():
        title = chunk.get("title") or ""
        if index["lead"].get(title) != chunk["chunk_id"] or "一覧" in title:
            continue
        text = chunk.get("text") or ""
        found = class_of(text, title)
        if found:
            classes[nfkc(title)] = found
        relation = lead_relation(text, title, titles, lengths)
        if relation:
            relations.append({**relation, "title_a": title})
    relations = [r for r in relations if classes.get(r["b"]) == RELATIONS[r["kind"]][1] and cvset.normalize(r["b"]) not in cvset.normalize(nfkc(r["title_a"]))]
    counts.update({f"{SOURCE}:relations:{kind}": n for kind, n in Counter(r["kind"] for r in relations).items()})

    wanted = {r["b"] for r in relations}
    evidence: dict = {}
    for chunk in chunks():
        name = nfkc(chunk.get("title") or "")
        if name not in wanted:
            continue
        plain = nfkc(chunk.get("text") or "")
        for asked, (_, _, pattern, classes_ok) in ASKED.items():
            if (name, asked) not in evidence and classes[name] in classes_ok:
                match = pattern.search(plain)
                if match:
                    evidence[(name, asked)] = snippet(plain, match.start())
    paths = [{**r, "asked": asked, "evidence": evidence[(r["b"], asked)]} for r in relations for asked in ASKED if (r["b"], asked) in evidence]
    counts.update({f"{SOURCE}:paths:{asked}": n for asked, n in Counter(path["asked"] for path in paths).items()})
    chosen = choose(paths, counts, per_asked, per_bridge)
    counts[f"{SOURCE}:rows"] = len(chosen)
    candidates = [candidate_of(path) for path in chosen]
    review = [{"id": candidate["id"], "question": candidate["question"], "bridge": path["b"], "query": f"{path['b']}の{ASKED[path['asked']][0]}", "first_sentence_of_a": path["sentence"],
               "evidence_in_b": path["evidence"]} for candidate, path in zip(candidates, chosen)]
    return candidates, sorted(review, key=lambda row: sha(row["id"]))[:REVIEW_N]


def check_rules() -> None:
    """The rules on a made-up corpus. No real data."""
    made = [{"chunk_id": 1, "title": "架空ゲーム機", "text": "架空ゲーム機は、乙山電機が開発した家庭用ゲーム機である。1990年に発売された。"},
            {"chunk_id": 2, "title": "乙山電機", "text": "乙山電機株式会社は、日本の電機メーカーである。1946年に設立された。本社を東京都港区に置く。"},
            {"chunk_id": 3, "title": "乙山電機", "text": "社名の由来は創業者の乙山太郎の姓である。"},
            {"chunk_id": 4, "title": "乙山太郎", "text": "乙山太郎（おつやま たろう、1900年1月1日 - 1980年2月2日）は、日本の実業家である。乙山太郎が開発した装置がある。"},
            {"chunk_id": 5, "title": "架空の装置", "text": "架空の装置は、乙山太郎が開発した装置である。"},
            {"chunk_id": 6, "title": "架空城", "text": "架空城は、戊県丙川市にある城である。"},
            {"chunk_id": 7, "title": "丙川市", "text": "丙川市は、日本の市である。市名の由来は丙川である。本社を置く企業が多い。"},
            {"chunk_id": 8, "title": "架空の雑誌", "text": "架空の雑誌は、乙山電機と丁野出版が発行する雑誌である。"},
            {"chunk_id": 9, "title": "丁野出版", "text": "丁野出版は、日本の出版社である。前身は丁野書店。"},
            {"chunk_id": 10, "title": "架空ソフト", "text": "架空ソフトは、乙山電機が販売するソフトウェアである。"},
            {"chunk_id": 11, "title": "乙山電機サービス", "text": "乙山電機サービスは、乙山電機の子会社である。"},
            {"chunk_id": 12, "title": "架空の機械", "text": "架空の機械は、乙山電機が製造した機械である。"}]
    counts: Counter = Counter()
    candidates, review = compose(lambda: iter(made), counts, per_asked=2, per_bridge=9)
    questions = {candidate["question"] for candidate in candidates}
    by_bridge = Counter(candidate["derivations"][0][2][0] for candidate in candidates)
    # A person is no bridge (架空の装置), a joined name is no bridge (架空の雑誌), a title that holds its bridge's name is no A (乙山電機サービス), one row an A.
    if not questions <= {f"『{a}』の{kind}の{ASKED[asked][1]}" for a, kind in (("架空ゲーム機", "開発元"), ("架空ソフト", "販売元"), ("架空の機械", "製造元")) for asked in ("founded", "head_office", "origin", "founder")} \
            | {"『架空城』がある市の名前の由来は何か。"}:
        raise RuntimeError("合成データでの確認に失敗: 規則で作る問題")
    if "『架空城』がある市の名前の由来は何か。" not in questions or by_bridge != {"乙山電機": 3, "丙川市": 1} or len({c["derivations"][0][0] for c in candidates}) != 4:
        raise RuntimeError("合成データでの確認に失敗: 規則で作る問題の数")
    if max(Counter(candidate["derivations"][1][1] for candidate in candidates).values()) > 2 or counts[f"{SOURCE}:rows"] != 4 or len(review) != 4:
        raise RuntimeError("合成データでの確認に失敗: 属性ごとの上限")
    place = next(candidate for candidate in candidates if candidate["derivations"][0][2] == ["丙川市"])
    if place["derivations"] != [["架空城", "所在地", ["丙川市"]], ["丙川市", "名前の由来", []]] or not place["id"].startswith("rule24_") or (place["source"], place["kind"]) != (SOURCE, "compositional"):
        raise RuntimeError("合成データでの確認に失敗: 規則で作る問題の導出")
    capped, _ = compose(lambda: iter(made), Counter(), per_asked=9, per_bridge=1)
    if Counter(candidate["derivations"][0][2][0] for candidate in capped) != {"乙山電機": 1, "丙川市": 1}:
        raise RuntimeError("合成データでの確認に失敗: 名前ごとの上限")
