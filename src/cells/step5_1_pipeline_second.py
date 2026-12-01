# [step5.1 pipeline]
# 配布版との違いは、記事の上限と 2 段目の検索（SECOND_STAGE 以下の設定と関数、retrieve）。
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata

MAX_CHUNKS_PER_ARTICLE = 2        # 1 つの記事から生成モデルに渡す最大チャンク数
SECOND_STAGE = "none"             # 2 段目の語句の作り方: "none" | "titles" | "decompose" | "bridge" | "titles_bridge"（題名と bridge の両方）| "titles_hop"（題名と、1 ホップ目の名前を入れた問い）
RESERVED_SLOTS = 0                # 2 段目の語句ごとの順位に予約する枠の数。0 なら元の質問の順位だけで選ぶ
RESERVED_FIRST = False            # True: 予約枠を元の質問の順位より先に埋める。同じ記事の上限で語句の資料が押し出されない
RESERVED_WRITTEN_ONLY = False     # True: 予約枠は LLM が書いた語句だけに使い、「題名 質問」の語句には使わない
SECOND_RETRIEVER = "ruri"         # 2 段目の検索に使う埋め込み検索
SECOND_TOP_K = 20                 # 語句ごとに候補に足す件数
HOP_BM25_TOP_K = 0                # "titles_hop": 確かめを通った問いを BM25 でも検索し、上位のこの件数をその問いの候補に足す。0 なら足さない（RETRIEVERS に "bm25" が要る）
HOP_TITLE_CHUNKS = 0              # "titles_hop": 1 ホップ目の名前と完全に同じ題名の記事があれば、その記事の先頭からこの件数のチャンクを、問いの候補に足す。0 なら足さない
HOP_DENSE_EXTRA = None            # "titles_hop": 確かめを通った問いを、SECOND_RETRIEVER のほかにこの埋め込み検索でも検索する（DENSE_INDEXES にある名前。"qwen" など）。None なら使わない
HOP_DENSE_TOP_K = 0               # HOP_DENSE_EXTRA の上位から、問いの候補に足す件数
HOP_TITLES = 5                    # 1 問あたり、たどる題名の数（"titles" のとき）
HOP_MIN_TITLE_LEN = 3             # これより短い題名はたどらない
HOP_MAX_TITLE_LEN = 30            # これより長い題名は照合しない（1 問あたりの計算量を抑える）
HOP_MATCH_BASE_NAMES = False      # True: 「名前 (分類)」の題名は「名前」でも照合する
HOP_TITLE_ORDER = "count"         # たどる題名の選び方: "count"（出現回数）| "rank"（上位の資料に出た順）| "rare"（出現回数 × 珍しさ）
HOP_TITLE_DF = globals().get("HOP_TITLE_DF", {})   # "rare" で使う。題名 -> その題名を含むチャンク数
RERANK_WITH_HEADING = False       # True: リランカーに題名、見出し、本文を読ませる。見出しがなければ題名と本文
UNION_BM25_TOP_K = 0              # 1 段目の候補に足す、別の検索の上位の件数。0 なら足さない
UNION_RETRIEVER = "bm25"          # 足す検索の名前。SEARCHERS にあること。BM25 なら RETRIEVERS に "bm25" が要る
ARTICLE_EXPAND_TOP = 0            # 並べ替えの上位から、チャンクをすべて候補に足す記事の数。0 なら足さない
ARTICLE_EXPAND_MAX_CHUNKS = 100   # 1 記事から足すチャンクの上限（記事の先頭から）
RERANK_PREV_CHARS = 0             # リランカーに読ませる、前のチャンクの末尾の文字数。0 なら読ませない
RERANK_NEXT_CHARS = 0             # リランカーに読ませる、後のチャンクの先頭の文字数。0 なら読ませない
FUSE_RERANKER = None              # 最終の順位の上位を、もう 1 つのリランカー（RERANKER_CONFIGS の名前。"qwen" など）で採点し直す。None なら使わない
FUSE_INSTRUCTION = None           # "qwen" の指示文を替えるとき。None なら RERANKER_CONFIGS のまま
FUSE_TOP = 30                     # 採点し直す、最終の順位の上位の数
FUSE_MODE = "rrf"                 # "rrf"（2 つの順位の逆数の和）| "only"（もう 1 つのリランカーの順位だけ）
FUSE_RRF_K = 60
FUSE_MODEL = globals().get("FUSE_MODEL")   # CV が採点を使い回すときだけ外から渡す。提出では None（初めて使うときに読み込む）
EVIDENCE_SENTENCE = False         # True: 最終の 10 件の上位の文をリランカーで採点し、最高点の文を EVIDENCE に残す（[step7.1] の手がかりの 1 行に使う）
EVIDENCE_CHUNKS = 3               # 文を採点するチャンクの数（最終の 10 件の上から）
EVIDENCE_MIN_CHARS = 8            # これより短い文は採点しない
EVIDENCE_MAX_CHARS = 200          # これより長い文は採点しない
EVIDENCE_PREV_SENTENCES = 0       # CV64: 文を採点するとき、同じチャンクの直前の文をこの数だけ前に添える（主語のない文に、誰の話かを足す）。EVIDENCE に残すのは対象の文だけ。0 なら添えない
EVIDENCE_SCOPE = "all"            # 根拠の文を残す問題: "all"（すべて）| "passed"（クエリ生成モデルの問いが確かめを通った問題だけ。CV43 の事後の観察）
EVIDENCE_RERANKER_SPEC = None     # RR05: 根拠の文だけを採点するリランカー（配布の Ruri リランカーを追加学習したモデル）の {"model": ..., "revision": ...}。None なら reranker（配布）で採点する。kind、max_length、batch_size は RERANKER_CONFIGS["ruri"] と同じ
EVIDENCE_MODEL = globals().get("EVIDENCE_MODEL")   # CV が採点のモデルを渡すときだけ外から入る。提出では None（初めて使うときに読み込む）
EVIDENCE_BRIDGE_SENTENCE = False  # True: 確かめを通った問題で、1 ホップ目の根拠の文（B の記事でない資料の、B を含む文を元の質問で採点した最高点の文）を EVIDENCE_BRIDGE に残す（CV44）
PAIR_ROLES = False                # PAIR01: True なら、確かめを通った問題で、名前 B を説明する資料（題名が B でなく本文に B がある）と B の記事の資料（題名が B）を 10 件にそろえる
PAIR_FIXED = 3                    # PAIR01: そろえるときに動かさない、最終の 10 件の上からの数
PAIR_BRIDGE_POOL = 30             # PAIR01: B を説明する資料を探す、元の質問の順位の上からの数
NEIGHBOR_EXPAND_TOP = 0           # 選んだ資料の上位から、前後のチャンクを候補に足す数。0 なら足さない
NEIGHBOR_MAX_OVERLAP = 300        # 隣のチャンクとの重なりを探す文字数
NEIGHBOR_READER = globals().get("NEIGHBOR_READER")   # CV は候補の数え上げから外すために別の読み手を渡す。提出では get_chunks
NEIGHBOR_ROWS = {}
CHAIN_QUERY = "none"              # 2 段目の候補を、親の資料を踏まえて採点する語句: "none" | "title"（題名 + 質問）| "snippet"（質問 + 親の本文の題名の前後）
CHAIN_SNIPPET_CHARS = 60          # "snippet" で読む、親の本文の題名の前後の文字数
CHAIN_ARTICLE_CHILDREN = 40       # 候補のうち、記事の題名がたどった題名であるチャンクを、元の質問の順に子にする数
LLM_MAX_QUERIES = 3               # 1 問あたり、LLM に書かせる語句の数（"decompose"、"bridge" のとき）
LLM_MAX_QUERY_LEN = 100           # これより長い語句は使わない
LLM_READ_CONTEXTS = 5             # "bridge"、"titles_hop" で LLM に読ませる資料の数
LLM_MAX_NEW_TOKENS = 128
LLM_TIMEOUT_SEC = 60 * 60
HOP_SAMPLES = 1                   # "titles_hop": 1 問あたりクエリ生成モデルに書かせる出力の数。1 つ目は温度 0（1 ならこれまでどおり）、2 つ目からは下の温度で書かせる
HOP_TEMPERATURE = 0.7             # 2 つ目からの出力の温度
HOP_TOP_P = 0.8                   # 2 つ目からの出力の top_p
HOP_SELECT = "first"              # 確かめを通った出力の選び方: "first"（1 つ目）| "vote"（名前の多数決）| "rerank"（問いで検索した上位をリランカーで採点し、最高点の問い）| "all"（通った問いをすべて語句にする）
HOP_SELECT_TOP_K = 5              # "rerank": 問いごとに採点する、2 段目の検索の上位の数
HOP_CHOOSER = globals().get("HOP_CHOOSER")   # CV が選び方の上限を測るときだけ外から渡す。提出では None
LLM_SPEC = {                      # モデルと revision は配布版の生成モデルと同じ
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",
    "enforce_eager": True,
    "seed": 42,
}
LLM_PROMPTS = {
    "decompose": ("次の質問に答えるために Wikipedia で調べる検索語句を、%d 個以内で書いてください。"
                  "質問の言い換えではなく、調べる事柄を 1 つずつ短い語句にしてください。\n"
                  'JSON だけを返してください。形式: {"queries":["検索語句"]}\n\n質問: %s'),
    "bridge": ("次の資料は、質問を検索して見つかったものです。質問に答えるために、まだ調べる必要がある事柄の検索語句を、%d 個以内で書いてください。"
               "資料に出てくる固有名詞を使い、短い語句にしてください。\n"
               'JSON だけを返してください。形式: {"queries":["検索語句"]}\n\n資料:\n%s\n\n質問: %s'),
    "hop": ("次の資料は、質問を検索して見つかったものです。質問に答えるには、先に資料から人物、作品、組織などの名前を 1 つ突き止め、その名前について調べる必要がある場合があります。\n"
            "そういう名前があれば、その名前を bridge に書き、質問の中でその名前を指している部分をその名前に置き換えた、その名前についての問いを query に書いてください。"
            "そういう名前が要らない質問なら、bridge と query を空の文字列にしてください。名前は資料に書かれているとおりに書いてください。\n"
            'JSON だけを返してください。形式: {"bridge":"名前","query":"問い"}\n\n資料:\n%s\n\n質問: %s'),
}
# "titles_hop" の出力の形。名前（bridge）は問い（query）を採るかの確かめにだけ使い、検索には問いだけを使う
HOP_SCHEMA = {"type": "object", "properties": {"bridge": {"type": "string"}, "query": {"type": "string"}}, "required": ["bridge", "query"], "additionalProperties": False}
HOP_REASONS = ("unreadable", "no_bridge", "bridge_not_in_contexts", "query_lacks_bridge", "query_is_question")   # 問いを語句にしない理由
# 検索用の LLM は別のプロセスで動かす。終了すれば GPU のメモリが確実に空き、[step7.2 generator] の起動に影響しない。
LLM_WORKER = r'''
import json, os, sys

def main(spec_path, input_path, output_path):
    import torch
    torch.cuda.get_device_name(0)   # CUDA を先に初期化すると、vLLM が spawn で子プロセスを作る
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    with open(input_path, encoding="utf-8") as f:
        prompts = json.load(f)
    llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"], max_model_len=spec["max_model_len"],
              gpu_memory_utilization=spec["gpu_memory_utilization"], enforce_eager=spec["enforce_eager"], seed=spec["seed"],
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(max_tokens=spec["max_new_tokens"], seed=spec["seed"], temperature=0.0, top_p=1.0, top_k=20, min_p=0.0,
                            presence_penalty=0.0, repetition_penalty=1.0, structured_outputs=StructuredOutputsParams(json=spec["schema"]))
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts], [params] * len(prompts), use_tqdm=False,
                       chat_template_kwargs={"enable_thinking": False})
    if spec.get("record_finish"):   # "titles_hop" だけ。出力が上限のトークンで切れたかを数える
        with open(output_path + ".finish", "w", encoding="utf-8") as f:
            json.dump([o.outputs[0].finish_reason for o in outputs], f)
    texts = [o.outputs[0].text for o in outputs]
    if spec.get("samples", 1) > 1:   # "titles_hop" で HOP_SAMPLES が 2 以上: 温度 0 の出力に、温度をつけた出力を足す
        sampled = SamplingParams(n=spec["samples"] - 1, max_tokens=spec["max_new_tokens"], seed=spec["seed"], temperature=spec["temperature"], top_p=spec["top_p"], top_k=20,
                                 min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0, structured_outputs=StructuredOutputsParams(json=spec["schema"]))
        more = llm.chat([[{"role": "user", "content": p}] for p in prompts], [sampled] * len(prompts), use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": False})
        texts = [[text, *(c.text for c in m.outputs)] for text, m in zip(texts, more)]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    os._exit(0)   # 結果を書いたら vLLM の子プロセスを待たない。呼び出し側がプロセスのグループごと終わらせる

if __name__ == "__main__":
    main(*sys.argv[1:4])
'''

SEARCHERS = {}
if "bm25" in RETRIEVERS:
    SEARCHERS["bm25"] = lambda query: bm25.search(query)
for name in DENSE_NAMES:
    SEARCHERS[name] = DENSE_RESULTS[name].__getitem__


def rrf(results, k=RRF_K):
    # results: {検索名: [(chunk_id, スコア), ...]}。順位だけを使う
    scores = {}
    for ranked in results.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


# 統合方法の一覧。FUSION で名前を指定する。戻り値は chunk_id のリスト（関連が高い順）
FUSIONS = {
    "rrf": rrf,
}


def fuse(results):
    if len(results) == 1:   # 検索が1つなら統合しない
        ranked = [cid for cid, _ in next(iter(results.values()))]
    else:
        ranked = FUSIONS[FUSION](results)
    return ranked[:FUSED_TOP_K]


def limit_per_article(contexts):
    # 順位の高い順に、記事ごとの上限を守って CONTEXT_TOP_K 件まで選ぶ
    counts, kept = {}, []
    for c in contexts:
        if counts.get(c["title"], 0) < MAX_CHUNKS_PER_ARTICLE:
            counts[c["title"]] = counts.get(c["title"], 0) + 1
            kept.append(c)
        if len(kept) == CONTEXT_TOP_K:
            break
    return kept


def with_reserved_slots(ranked, sub_rankings):
    # 上位は元の質問の順位で選び、予約枠を語句ごとの順位から順番に埋める。足りなければ元の順位で埋める
    counts, kept, shown = {}, [], set()

    def add(c):
        if c["chunk_id"] in shown or counts.get(c["title"], 0) >= MAX_CHUNKS_PER_ARTICLE:
            return False
        counts[c["title"]] = counts.get(c["title"], 0) + 1
        shown.add(c["chunk_id"])
        kept.append(c)
        return True

    def fill_slots(until):
        pending = [iter(ranking) for ranking in sub_rankings]
        while pending and len(kept) < until:
            for ranking in list(pending):
                if len(kept) == until:
                    break
                if not any(add(c) for c in ranking):
                    pending.remove(ranking)

    if RESERVED_FIRST:
        fill_slots(RESERVED_SLOTS)
    else:
        for c in ranked:
            if len(kept) >= CONTEXT_TOP_K - RESERVED_SLOTS:
                break
            add(c)
        fill_slots(CONTEXT_TOP_K)
    for c in ranked:
        if len(kept) == CONTEXT_TOP_K:
            break
        add(c)
    return kept


def first_candidates(query):
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS if not (UNION_BM25_TOP_K and name == UNION_RETRIEVER)})
    first = fused[:RERANK_CANDIDATES] if reranker is not None else fused
    if UNION_BM25_TOP_K:
        first = list(dict.fromkeys([*first, *(cid for cid, _ in SEARCHERS[UNION_RETRIEVER](query)[:UNION_BM25_TOP_K])]))
    return first


def neighbor_of(chunk_id, title):
    # 同じ記事の隣のチャンク。なければ None
    if not 0 <= chunk_id < N_CHUNKS:
        return None
    if chunk_id not in NEIGHBOR_ROWS:
        NEIGHBOR_ROWS[chunk_id] = (NEIGHBOR_READER or get_chunks)([chunk_id])[0]
    row = NEIGHBOR_ROWS[chunk_id]
    return row if row["title"] == title else None


def overlap_chars(first, second):
    # first の末尾と second の先頭が重なる文字数
    return next((n for n in range(min(len(first), len(second), NEIGHBOR_MAX_OVERLAP), 0, -1) if first.endswith(second[:n])), 0)


def text_with_neighbors(c):
    text = c["text"]
    if RERANK_PREV_CHARS:
        before = neighbor_of(c["chunk_id"] - 1, c["title"])
        if before:
            kept = before["text"][:len(before["text"]) - overlap_chars(before["text"], text)]
            text = kept[-RERANK_PREV_CHARS:] + text
    if RERANK_NEXT_CHARS:
        after = neighbor_of(c["chunk_id"] + 1, c["title"])
        if after:
            text += after["text"][overlap_chars(c["text"], after["text"]):][:RERANK_NEXT_CHARS]
    return text


def rerank_text(c):
    if RERANK_WITH_HEADING and c.get("section_heading"):
        return c["title"] + "\n" + c["section_heading"] + "\n" + text_with_neighbors(c)
    return c["title"] + "\n" + text_with_neighbors(c)


def scored_contexts(query, candidate_ids):
    # 関連の高い順の (資料, スコア) のリスト。リランカーがなければ候補の順で、スコアは 0
    contexts = get_chunks(candidate_ids)
    if reranker is None or not contexts:
        return [(c, 0.0) for c in contexts]
    scores = reranker.score(query, [rerank_text(c) for c in contexts])
    order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
    return [(contexts[i], scores[i]) for i in order]


def ranked_contexts(query, candidate_ids):
    return [c for c, _ in scored_contexts(query, candidate_ids)]


def probability(score):
    # Ruri のリランカーはロジットをそのまま返す
    return 1.0 / (1.0 + math.exp(-score))


def chain_query(query, sub, title, parent):
    if CHAIN_QUERY == "title":
        return sub
    at = parent["text"].index(title)
    return "%s %s" % (query, parent["text"][max(0, at - CHAIN_SNIPPET_CHARS):at + len(title) + CHAIN_SNIPPET_CHARS])


def chain_scores(query, scored, plan):
    # たどった題名を本文に含む仮の資料を親とし、題名の先の候補に「親のスコア × 親を踏まえたスコア」を与える。戻り値は {chunk_id: スコア}
    first = set(first_candidates(query))
    provisional = limit_per_article([c for c, _ in scored if c["chunk_id"] in first])
    score_of = {c["chunk_id"]: score for c, score in scored}
    chained = {}
    for sub, cids in plan.items():
        title = sub[:-(len(query) + 1)]
        parent = next((c for c in provisional if title in c["text"]), None)
        if parent is None:
            continue
        in_article = [c["chunk_id"] for c, _ in scored if c["title"] == title][:CHAIN_ARTICLE_CHILDREN]
        for c, score in scored_contexts(chain_query(query, sub, title, parent), list(dict.fromkeys([*cids, *in_article]))):
            value = probability(score_of[parent["chunk_id"]]) * probability(score)
            chained[c["chunk_id"]] = max(chained.get(c["chunk_id"], 0.0), value)
    return chained


def load_article_chunks():
    chunks = {}
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                chunks.setdefault(row["title"], []).append(row["chunk_id"])
    return chunks


def article_chunk_ids(ranked):
    # 順位の高い記事から ARTICLE_EXPAND_TOP 本のチャンクを返す
    titles = list(dict.fromkeys(c["title"] for c in ranked))[:ARTICLE_EXPAND_TOP]
    return [cid for title in titles for cid in ARTICLE_CHUNKS.get(title, [])[:ARTICLE_EXPAND_MAX_CHUNKS]]


def neighbor_chunk_ids(contexts):
    # 選んだ資料の上位 NEIGHBOR_EXPAND_TOP 件の、同じ記事の前後のチャンク
    ids = []
    for c in contexts[:NEIGHBOR_EXPAND_TOP]:
        ids += [cid for cid in (c["chunk_id"] - 1, c["chunk_id"] + 1) if neighbor_of(cid, c["title"])]
    return ids


def load_titles():
    titles = set()
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                titles.add(json.loads(line)["title"])
    if HOP_MATCH_BASE_NAMES:
        titles |= {base_name(t) for t in titles}
    return {t for t in titles if HOP_MIN_TITLE_LEN <= len(t) <= HOP_MAX_TITLE_LEN}


def base_name(title):
    return re.sub(r"\s*[(（][^()（）]*[)）]\s*$", "", title)


def linked_titles(contexts, titles, lengths):
    # 資料の本文に出てくる他の記事の題名を、HOP_TITLE_ORDER の順に返す。同順なら先に出たものを優先する
    shown = {c["title"] for c in contexts}
    if HOP_MATCH_BASE_NAMES:
        shown |= {base_name(t) for t in shown}
    counts, first_seen = {}, {}
    for rank, c in enumerate(contexts):
        text = c["text"]
        for start in range(len(text)):
            for n in lengths:
                piece = text[start:start + n]
                if len(piece) < n:
                    break
                if piece in titles and piece not in shown:
                    counts[piece] = counts.get(piece, 0) + 1
                    first_seen.setdefault(piece, rank)
    if HOP_TITLE_ORDER == "rank":
        return sorted(counts, key=lambda t: (first_seen[t], -counts[t]))[:HOP_TITLES]
    if HOP_TITLE_ORDER == "rare":
        if not HOP_TITLE_DF:
            raise ValueError('HOP_TITLE_ORDER が "rare" なのに HOP_TITLE_DF がない')
        return sorted(counts, key=lambda t: -counts[t] * math.log(N_CHUNKS / (1 + HOP_TITLE_DF.get(t, 0))))[:HOP_TITLES]
    return sorted(counts, key=lambda t: -counts[t])[:HOP_TITLES]


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)


def run_llm_worker(prompts, schema=None, finish=None, samples=1):
    # 質問を含む一時ファイルは Colab の VM の中だけに置き、終わったら消す。ログは画面に出さない
    # finish に dict を渡すと、プロンプトごとの終わり方（"length" なら上限で切れた）をそこに書く
    # samples が 2 以上なら、プロンプトごとに出力のリスト（1 つ目は温度 0）を返す
    if schema is None:
        schema = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}, "maxItems": LLM_MAX_QUERIES}},
                  "required": ["queries"], "additionalProperties": False}
    with tempfile.TemporaryDirectory() as folder:
        paths = {name: os.path.join(folder, name) for name in ("worker.py", "spec.json", "input.json", "output.json", "worker.log")}
        with open(paths["worker.py"], "w", encoding="utf-8") as f:
            f.write(LLM_WORKER)
        spec = dict(LLM_SPEC, max_new_tokens=LLM_MAX_NEW_TOKENS, schema=schema)
        if finish is not None:
            spec["record_finish"] = True
        if samples > 1:
            spec.update(samples=samples, temperature=HOP_TEMPERATURE, top_p=HOP_TOP_P)
        save_json(paths["spec.json"], spec)
        save_json(paths["input.json"], prompts)
        command = globals().get("LLM_WORKER_COMMAND") or [sys.executable, paths["worker.py"]]
        with open(paths["worker.log"], "w", encoding="utf-8") as log:
            process = subprocess.Popen([*command, paths["spec.json"], paths["input.json"], paths["output.json"]], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=LLM_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                code = "時間切れ"
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)   # vLLM の子プロセスも残さない
                except ProcessLookupError:
                    pass
                process.wait()
        if code != 0 or not os.path.exists(paths["output.json"]):
            with open(paths["worker.log"], encoding="utf-8", errors="replace") as f:
                kinds = sorted(set(re.findall(r"^(\w*(?:Error|Exception))\b", f.read(), re.MULTILINE)))
            raise RuntimeError("検索用の LLM が止まった（終了コード %s）: %s" % (code, kinds))
        with open(paths["output.json"], encoding="utf-8") as f:
            texts = json.load(f)
        if finish is not None:
            reasons = [None] * len(prompts)
            if os.path.exists(paths["output.json"] + ".finish"):
                with open(paths["output.json"] + ".finish", encoding="utf-8") as f:
                    reasons = json.load(f)
            finish.update(zip(prompts, reasons))
        return texts


def finish_path_of(cache_path):
    # 出力の終わり方の記録は、キャッシュの隣に置く
    return os.path.splitext(cache_path)[0] + "_finish.json"


def query_llm(prompts, schema=None, samples=1):
    # LLM_CACHE_PATH は CV の再開用で、提出の notebook にはない。schema を渡すと出力の形を替え、終わり方を LLM_FINISH に残す
    cache_path = globals().get("LLM_CACHE_PATH")
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    finish = None
    if schema is not None:
        finish = LLM_FINISH
        if cache_path and os.path.exists(finish_path_of(cache_path)):
            with open(finish_path_of(cache_path), encoding="utf-8") as f:
                finish.update(json.load(f))
    key = (lambda p: p) if samples == 1 else (lambda p: "%d\n%s" % (samples, p))   # 出力の数が違うキャッシュは混ぜない
    missing = [p for p in dict.fromkeys(prompts) if key(p) not in cache]
    t0 = time.time()
    if missing:
        written = run_llm_worker(missing, schema, finish, samples) if schema is not None else run_llm_worker(missing)
        cache.update(zip(map(key, missing), written))
        if cache_path:
            if finish is not None:
                save_json(finish_path_of(cache_path), finish)
            save_json(cache_path, cache)
    return [cache[key(p)] for p in prompts], time.time() - t0, len(missing)


def clean_queries(raw, question):
    try:
        found = json.loads(raw).get("queries", [])
    except (json.JSONDecodeError, AttributeError):
        found = re.findall(r'"((?:[^"\\]|\\.)*)"', raw)   # 途中で切れた JSON からも読めるだけ読む
    queries = []
    for query in found if isinstance(found, list) else []:
        if isinstance(query, str):
            query = query.strip()
            if query and query != "queries" and query != question and len(query) <= LLM_MAX_QUERY_LEN and query not in queries:
                queries.append(query)
    return queries[:LLM_MAX_QUERIES]


def title_queries(queries):
    # 仮の上位の資料の本文に出てくる題名ごとに「題名 質問」
    titles = load_titles()
    lengths = sorted({len(t) for t in titles})
    return {q: ["%s %s" % (t, q) for t in linked_titles(limit_per_article(ranked_contexts(q, first_candidates(q))), titles, lengths)]
            for q in queries}


def llm_queries(queries, kind, stats):
    # LLM が書く語句。"decompose" は質問だけを、"bridge" は質問と仮の上位の資料を読む
    if kind == "decompose":
        prompts = [LLM_PROMPTS["decompose"] % (LLM_MAX_QUERIES, q) for q in queries]
    else:
        prompts = []
        for q in queries:
            shown = limit_per_article(ranked_contexts(q, first_candidates(q)))[:LLM_READ_CONTEXTS]
            prompts.append(LLM_PROMPTS["bridge"] % (LLM_MAX_QUERIES, "\n\n".join(c["title"] + "\n" + c["text"] for c in shown), q))
    outputs, stats["llm_seconds"], stats["llm_prompts_run"] = query_llm(prompts)
    return {q: clean_queries(raw, q) for q, raw in zip(queries, outputs)}


def normalized(text):
    # 照合用: NFKC、空白を除く、大文字と小文字を区別しない
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def read_hop(raw):
    # "titles_hop" の出力から (名前, 問い)。読めない JSON は None
    try:
        found = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(found, dict) or not isinstance(found.get("bridge"), str) or not isinstance(found.get("query"), str):
        return None
    return found["bridge"].strip(), found["query"].strip()


def hop_gate(bridge, query, question, shown):
    # 問いを語句にしない理由。名前が空でなく、読ませた資料の本文か題名に出てきて、問いが名前を含み、問いが元の質問と違うときだけ None
    name = normalized(bridge)
    if not name:
        return "no_bridge"
    if not any(name in normalized(c["title"]) or name in normalized(c["text"]) for c in shown):
        return "bridge_not_in_contexts"
    if name not in normalized(query):
        return "query_lacks_bridge"
    if normalized(query) == normalized(question):
        return "query_is_question"
    return None


def hop_query_scores(queries):
    # "rerank": 問いごとに、2 段目の検索の上位 HOP_SELECT_TOP_K 件をリランカーで採点した最高点
    unique = list(dict.fromkeys(queries))
    results = search_dense_index(SECOND_RETRIEVER, unique) if unique else {}
    return {sub: max((score for _, score in scored_contexts(sub, [cid for cid, _ in results[sub][:HOP_SELECT_TOP_K]])), default=float("-inf")) for sub in unique}


def choose_hops(question, candidates, scores):
    # 確かめを通った出力から、語句にするものの番号を選ぶ。HOP_SAMPLES が 1 なら、1 つ目が通れば [0]
    passed = [i for i, c in enumerate(candidates) if c["reason"] is None]
    if not passed:
        return []
    if HOP_CHOOSER is not None:
        picked = [i for i in HOP_CHOOSER(question, candidates) if i in passed]
        if picked:
            return picked[:1]
    if HOP_SELECT == "vote":
        counts = {}
        for i in passed:
            counts[normalized(candidates[i]["bridge"])] = counts.get(normalized(candidates[i]["bridge"]), 0) + 1
        return [max(passed, key=lambda i: (counts[normalized(candidates[i]["bridge"])], -i))]
    if HOP_SELECT == "rerank":
        return [max(passed, key=lambda i: (scores.get(candidates[i]["query"], float("-inf")), -i))]
    if HOP_SELECT == "all":
        seen, picked = set(), []
        for i in passed:
            if normalized(candidates[i]["query"]) not in seen:
                seen.add(normalized(candidates[i]["query"]))
                picked.append(i)
        return picked
    return [0] if 0 in passed else []


def hop_queries(queries, stats):
    # LLM が仮の上位の資料を読み、1 ホップ目の名前とそれを入れた問いを書く。確かめを通った問いだけを語句にする（1 問に 1 つまで）
    prompts, shown_of = [], {}
    for q in queries:
        shown_of[q] = limit_per_article(ranked_contexts(q, first_candidates(q)))[:LLM_READ_CONTEXTS]
        prompts.append(LLM_PROMPTS["hop"] % ("\n\n".join(c["title"] + "\n" + c["text"] for c in shown_of[q]), q))
    # HOP_SAMPLES が 1 なら、これまでと同じ呼び方
    outputs, stats["llm_seconds"], stats["llm_prompts_run"] = query_llm(prompts, HOP_SCHEMA) if HOP_SAMPLES == 1 else query_llm(prompts, HOP_SCHEMA, HOP_SAMPLES)
    candidates_of = {}
    for q, raw in zip(queries, outputs):
        candidates_of[q] = []
        for text in (raw if HOP_SAMPLES > 1 else [raw]):
            found = read_hop(text)
            bridge, query = found if found is not None else ("", "")
            candidates_of[q].append({"bridge": bridge, "query": query, "reason": "unreadable" if found is None else hop_gate(bridge, query, q, shown_of[q])})
    scores = hop_query_scores([c["query"] for q in queries for c in candidates_of[q] if c["reason"] is None]) if HOP_SELECT == "rerank" and HOP_SAMPLES > 1 else {}
    written = {}
    for q, prompt in zip(queries, prompts):
        chosen = choose_hops(q, candidates_of[q], scores)
        first = candidates_of[q][chosen[0] if chosen else 0]
        # 名前と問いは検索にだけ使う。生成のプロンプトにも generation_inputs にも入れない
        SECOND_HOP[q] = {"bridge": first["bridge"], "query": first["query"], "reason": first["reason"], "finish": LLM_FINISH.get(prompt), "shown": [c["chunk_id"] for c in shown_of[q]]}
        if HOP_SAMPLES > 1:   # CV の数え上げ用。どの出力を選んだかと、すべての出力
            SECOND_HOP[q].update(chosen=chosen, candidates=candidates_of[q])
        written[q] = list(dict.fromkeys(candidates_of[q][i]["query"] for i in chosen))
    reasons = [SECOND_HOP[q]["reason"] for q in queries]
    finishes = [SECOND_HOP[q]["finish"] for q in queries]
    stats.update(n_with_llm_queries=reasons.count(None), n_hop_unreadable=reasons.count("unreadable"),
                 n_hop_truncated=None if None in finishes else finishes.count("length"), hop_reasons={name: reasons.count(name) for name in HOP_REASONS})
    return written


def second_stage_queries(queries):
    # 問題ごとの 2 段目の語句を返す
    stats = {"llm_seconds": 0.0, "llm_prompts_run": 0}
    if SECOND_STAGE == "titles":
        return title_queries(queries), stats
    if SECOND_STAGE == "titles_hop":
        # 題名の語句に、確かめを通った問いを足す。同じ語句は 1 回だけ
        titled, written = title_queries(queries), hop_queries(queries, stats)
        return {q: list(dict.fromkeys([*titled[q], *written[q]])) for q in queries}, stats
    if SECOND_STAGE == "titles_bridge":
        # 題名の語句に、LLM が仮の上位の資料を読んで書いた語句を足す。同じ語句は 1 回だけ
        titled, written = title_queries(queries), llm_queries(queries, "bridge", stats)
        stats["n_with_llm_queries"] = sum(bool(written[q]) for q in queries)
        return {q: list(dict.fromkeys([*titled[q], *written[q]])) for q in queries}, stats
    return llm_queries(queries, SECOND_STAGE, stats), stats


def add_to_written(plans, stats):
    # 確かめを通った問い（「題名 質問」でない語句）の候補の後ろに、その問いの BM25 の上位、もう 1 つの埋め込み検索の上位、名前と同じ題名の記事のチャンクを足す。同じものは 1 回だけ
    counts = {"n_hop_bm25_added": 0, "n_hop_dense_added": 0, "n_hop_title_matched": 0, "n_hop_title_added": 0}
    written = list(dict.fromkeys(sub for q, plan in plans.items() for sub in plan if not sub.endswith(" " + q)))
    extra = search_dense_index(HOP_DENSE_EXTRA, written) if HOP_DENSE_EXTRA and HOP_DENSE_TOP_K and written else {}
    for q, plan in plans.items():
        record = SECOND_HOP.get(q) or {}
        for sub, cids in plan.items():
            if sub.endswith(" " + q):
                continue
            found = [cid for cid, _ in SEARCHERS["bm25"](sub)[:HOP_BM25_TOP_K] if cid not in cids] if HOP_BM25_TOP_K else []
            dense = [cid for cid, _ in extra[sub][:HOP_DENSE_TOP_K] if cid not in cids and cid not in found] if sub in extra else []
            title = record.get("bridge") if record.get("query") == sub else None
            article = []
            if HOP_TITLE_CHUNKS and title in ARTICLE_CHUNKS:   # 完全に同じ題名だけ。なければ、これまでの候補のまま
                counts["n_hop_title_matched"] += 1
                article = [cid for cid in ARTICLE_CHUNKS[title][:HOP_TITLE_CHUNKS] if cid not in cids and cid not in found and cid not in dense]
            counts["n_hop_bm25_added"] += len(found)
            counts["n_hop_dense_added"] += len(dense)
            counts["n_hop_title_added"] += len(article)
            plan[sub] = [*cids, *found, *dense, *article]
    stats.update(counts)


def prepare_second_stage(queries):
    # 2 段目の語句を作り、まとめて検索する。戻り値は {質問: {語句: 足す chunk_id のリスト}}
    queries = list(dict.fromkeys(queries))
    if SECOND_STAGE == "none":
        return {}, {"n_questions": len(queries), "n_with_queries": 0, "n_queries": 0, "n_unique_queries": 0, "llm_seconds": 0.0, "llm_prompts_run": 0}
    plans, stats = second_stage_queries(queries)
    unique = list(dict.fromkeys(sub for plan in plans.values() for sub in plan))
    results = search_dense_index(SECOND_RETRIEVER, unique) if unique else {}
    stats.update(n_questions=len(plans), n_with_queries=sum(bool(plan) for plan in plans.values()),
                 n_queries=sum(map(len, plans.values())), n_unique_queries=len(unique))
    print("[second] 質問 %d / 語句のある質問 %d / 語句 %d" % (stats["n_questions"], stats["n_with_queries"], stats["n_queries"]))
    plans = {q: {sub: [cid for cid, _ in results[sub][:SECOND_TOP_K]] for sub in plan} for q, plan in plans.items()}
    if SECOND_STAGE == "titles_hop" and (HOP_BM25_TOP_K or HOP_TITLE_CHUNKS or (HOP_DENSE_EXTRA and HOP_DENSE_TOP_K)):
        add_to_written(plans, stats)
    return plans, stats


ARTICLE_CHUNKS = (globals().get("ARTICLE_CHUNKS") or load_article_chunks()) if ARTICLE_EXPAND_TOP or HOP_TITLE_CHUNKS else {}
SECOND_HOP = {}    # "titles_hop": 質問 -> 名前、問い、語句にしない理由、終わり方、読ませた 5 件の chunk_id。CV の数え上げ用で、検索の外には出さない
LLM_FINISH = {}    # "titles_hop": プロンプト -> 出力の終わり方
SECOND_PLANS, SECOND_STATS = prepare_second_stage([q["question"] for q in TARGET_QUESTIONS])


def final_ranking(query):
    # 全候補の順位と、予約枠を埋める順位のリストを返す
    plan = SECOND_PLANS.get(query, {})
    candidate_ids = list(dict.fromkeys([*first_candidates(query), *(cid for cids in plan.values() for cid in cids)]))
    scored = scored_contexts(query, candidate_ids)
    if ARTICLE_EXPAND_TOP:
        scored = scored_contexts(query, list(dict.fromkeys([*candidate_ids, *article_chunk_ids([c for c, _ in scored])])))
    if NEIGHBOR_EXPAND_TOP:
        scored = scored_contexts(query, list(dict.fromkeys([*candidate_ids, *neighbor_chunk_ids(limit_per_article([c for c, _ in scored]))])))
    ranked = [c for c, _ in scored]
    if CHAIN_QUERY == "none":
        return ranked, [ranked_contexts(sub, cids) for sub, cids in plan.items() if not (RESERVED_WRITTEN_ONLY and sub.endswith(" " + query))] if RESERVED_SLOTS else []
    chained = chain_scores(query, scored, plan)
    if RESERVED_SLOTS:
        by_id = {c["chunk_id"]: c for c in ranked}
        return ranked, [[by_id[cid] for cid in sorted(chained, key=lambda cid: (-chained[cid], cid))]]
    return [c for c, _ in sorted(scored, key=lambda pair: (-max(probability(pair[1]), chained.get(pair[0]["chunk_id"], 0.0)), pair[0]["chunk_id"]))], []


def fuse_model():
    global FUSE_MODEL
    if FUSE_MODEL is None:
        spec = dict(RERANKER_CONFIGS[FUSE_RERANKER])
        if FUSE_INSTRUCTION:
            spec["instruction"] = FUSE_INSTRUCTION
        FUSE_MODEL = Reranker(spec)
    return FUSE_MODEL


def fused_ranking(query, ranked):
    # 最終の順位の上位 FUSE_TOP 件を、もう 1 つのリランカーで採点し直して並べ替える。残りの順はそのまま。FUSE_RERANKER が None なら何もしない
    top = ranked[:FUSE_TOP]
    if not FUSE_RERANKER or len(top) < 2:
        return ranked
    scores = fuse_model().score(query, [rerank_text(c) for c in top])
    second = {i: rank for rank, i in enumerate(sorted(range(len(top)), key=lambda i: (-scores[i], top[i]["chunk_id"])))}
    if FUSE_MODE == "only":
        order = sorted(range(len(top)), key=lambda i: second[i])
    else:
        order = sorted(range(len(top)), key=lambda i: (-(1.0 / (FUSE_RRF_K + 1 + i) + 1.0 / (FUSE_RRF_K + 1 + second[i])), i))
    return [top[i] for i in order] + ranked[FUSE_TOP:]


def split_sentences(text):
    # 「。」「！」「？」の後ろと改行で文に分ける
    return [part.strip() for part in re.split(r"(?<=[。！？!?])|\n", text) if part.strip()]


def evidence_scorer():
    # 根拠の文を採点するリランカー。EVIDENCE_RERANKER_SPEC があればそのモデル（初めて使うときに読み込む）、なければ reranker
    global EVIDENCE_MODEL
    if not EVIDENCE_RERANKER_SPEC:
        return reranker
    if EVIDENCE_MODEL is None:
        EVIDENCE_MODEL = Reranker({**RERANKER_CONFIGS["ruri"], **EVIDENCE_RERANKER_SPEC})
    return EVIDENCE_MODEL


def evidence_sentence(query, contexts, scorer=None):
    # 資料の上位 EVIDENCE_CHUNKS 件の文を query でリランカーに採点させ、最高点の文（同点なら先の文）。scorer を渡さなければ reranker で採点する。リランカーがないか、文がなければ None
    # EVIDENCE_PREV_SENTENCES が 1 以上なら、採点する文字列だけ、題名のあとに直前の文（EVIDENCE_MAX_CHARS 字まで）を添える。返すのは対象の文だけ
    scorer = reranker if scorer is None else scorer
    if scorer is None:
        return None
    before = globals().get("EVIDENCE_PREV_SENTENCES", 0)   # CV64: 設定がない呼び出し元（CV や学習の行を作る job）では 0 で、これまでと同じ動きのまま
    pairs = []   # (資料, 対象の文, 採点のときだけ前に添える文)
    for c in contexts[:EVIDENCE_CHUNKS]:
        sentences = split_sentences(c["text"])
        for i, sentence in enumerate(sentences):
            if EVIDENCE_MIN_CHARS <= len(sentence) <= EVIDENCE_MAX_CHARS:
                pairs.append((c, sentence, "".join(sentences[max(0, i - before):i])[-EVIDENCE_MAX_CHARS:] if before else ""))
    if not pairs:
        return None
    scores = scorer.score(query, [c["title"] + "\n" + lead + sentence for c, sentence, lead in pairs])
    return pairs[max(range(len(pairs)), key=lambda i: (scores[i], -i))][1]


def passed_hop(query):
    # クエリ生成モデルの問いが確かめを通ったか
    record = SECOND_HOP.get(query)
    return bool(record) and record.get("reason") is None and bool(record.get("query"))


def evidence_query(query):
    # 確かめを通ったクエリ生成モデルの問いがあればそれで、なければ元の質問で文を採点する（4 つ目のリランカーと同じ考え方）
    return SECOND_HOP[query]["query"] if passed_hop(query) else query


def bridge_sentence(question, contexts, bridge):
    # 1 ホップ目の根拠: 題名が B でない資料の文のうち、B を含む 8〜200 字の文を元の質問でリランカーに採点させ、最高点の文（同点なら先の文）。なければ None
    name = normalized(bridge)
    if reranker is None or not name:
        return None
    pairs = [(c, sentence) for c in contexts if normalized(c["title"]) != name for sentence in split_sentences(c["text"])
             if EVIDENCE_MIN_CHARS <= len(sentence) <= EVIDENCE_MAX_CHARS and name in normalized(sentence)]
    if not pairs:
        return None
    scores = reranker.score(question, [c["title"] + "\n" + sentence for c, sentence in pairs])
    return pairs[max(range(len(pairs)), key=lambda i: (scores[i], -i))][1]


EVIDENCE = {}    # EVIDENCE_SENTENCE: 質問 -> 根拠の文（資料の本文の一部）。[step7.1] の手がかりの 1 行が読む
EVIDENCE_BRIDGE = {}    # EVIDENCE_BRIDGE_SENTENCE: 質問 -> 1 ホップ目の根拠の文（資料の本文の一部）
PAIR_RECORDS = {}    # PAIR_ROLES: 質問 -> そろえたかの記録。CV の数え上げ用で、検索の外には出さない


def paired_roles(query, contexts, ranked):
    # PAIR01: 確かめを通った問題で、B を説明する資料か B の記事の資料が 10 件にないとき、両方そろう場合だけ、上の PAIR_FIXED 件を残して 10 件の下の側から入れ替える。
    # B を説明する資料は元の質問の順位の上位 PAIR_BRIDGE_POOL 件から、B の記事の資料は問いの順位から、それぞれ上から選ぶ。記事ごとの上限、重複なし、件数は保つ。戻り値は (資料, 記録)
    if not passed_hop(query):
        return contexts, {"status": "not_passed"}
    name = normalized(SECOND_HOP[query]["bridge"])
    roles = {"bridge": lambda c: normalized(c["title"]) != name and name in normalized(c["text"]), "target": lambda c: normalized(c["title"]) == name}
    missing = [role for role, holds in roles.items() if not any(holds(c) for c in contexts)]
    if not missing:
        return contexts, {"status": "both_present"}
    holders = [[i for i, c in enumerate(contexts) if roles[role](c)] for role in roles if role not in missing]
    protected = {found[0] for found in holders if len(found) == 1}   # すでにある役割の最後の 1 件は残す
    freed = [i for i in range(len(contexts) - 1, PAIR_FIXED - 1, -1) if i not in protected][:len(missing)]
    if len(freed) < len(missing):
        return contexts, {"status": "no_room", "missing": missing}
    kept = [c for i, c in enumerate(contexts) if i not in freed]
    sub = SECOND_HOP[query]["query"]
    pools = {"bridge": ranked[:PAIR_BRIDGE_POOL], "target": ranked_contexts(sub, SECOND_PLANS.get(query, {}).get(sub, []))}
    picked = []
    for role in missing:   # B を説明する資料、B の記事の資料の順
        counts = {}
        for c in [*kept, *picked]:
            counts[c["title"]] = counts.get(c["title"], 0) + 1
        shown = {c["chunk_id"] for c in [*contexts, *picked]}
        found = next((c for c in pools[role] if roles[role](c) and c["chunk_id"] not in shown and counts.get(c["title"], 0) < MAX_CHUNKS_PER_ARTICLE), None)
        if found is None:
            return contexts, {"status": "no_candidate", "missing": missing}
        picked.append(found)
    swapped, new = list(contexts), iter(picked)
    for i in sorted(freed):   # 空いた枠の若い順に、B を説明する資料、B の記事の資料
        swapped[i] = next(new)
    return swapped, {"status": "swapped", "missing": missing, "positions": sorted(freed)}


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    ranked, sub_rankings = final_ranking(query)
    ranked = fused_ranking(query, ranked)
    contexts = with_reserved_slots(ranked, sub_rankings) if RESERVED_SLOTS else limit_per_article(ranked)
    if PAIR_ROLES:
        contexts, PAIR_RECORDS[query] = paired_roles(query, contexts, ranked)
    found =[{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]
    if EVIDENCE_SENTENCE and (EVIDENCE_SCOPE == "all" or passed_hop(query)):
        chooser = globals().get("EVIDENCE_RERANKER_SPEC")   # RR05: 設定があるときだけ、根拠の文を別のリランカーで採点する。なければ、これまでと同じ呼び方のまま
        EVIDENCE[query] = evidence_sentence(evidence_query(query), found, evidence_scorer()) if chooser else evidence_sentence(evidence_query(query), found)
    if EVIDENCE_BRIDGE_SENTENCE and passed_hop(query):
        EVIDENCE_BRIDGE[query] = bridge_sentence(query, found, SECOND_HOP[query]["bridge"])
    return found
