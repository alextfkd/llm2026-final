# [step5.1 pipeline]
# 配布版との違いは、記事の上限と 2 段階の検索（HOP_*、limit_per_article、linked_titles、prepare_second_hop と retrieve）。
MAX_CHUNKS_PER_ARTICLE = 2        # 1 つの記事から生成モデルに渡す最大チャンク数
HOP_TITLES = 10                   # 1 問あたり、たどる題名の数
HOP_TOP_K = 20                    # 題名ごとに候補に足す件数
HOP_RETRIEVER = "ruri"            # 2 段目の検索に使う埋め込み検索
HOP_MIN_TITLE_LEN = 3             # これより短い題名はたどらない
HOP_MAX_TITLE_LEN = 30            # これより長い題名は照合しない（1 問あたりの計算量を抑える）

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


def first_candidates(query):
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    return fused[:RERANK_CANDIDATES] if reranker is not None else fused


def ranked_contexts(query, candidate_ids):
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts])
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        contexts = [contexts[i] for i in order]
    return contexts


def load_titles():
    titles = set()
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                titles.add(json.loads(line)["title"])
    return {t for t in titles if HOP_MIN_TITLE_LEN <= len(t) <= HOP_MAX_TITLE_LEN}


def linked_titles(contexts, titles, lengths):
    # 資料の本文に出てくる他の記事の題名を、出現回数の多い順に返す。同数なら先に出たものを優先する
    shown = {c["title"] for c in contexts}
    counts = {}
    for c in contexts:
        text = c["text"]
        for start in range(len(text)):
            for n in lengths:
                piece = text[start:start + n]
                if len(piece) < n:
                    break
                if piece in titles and piece not in shown:
                    counts[piece] = counts.get(piece, 0) + 1
    return sorted(counts, key=lambda t: -counts[t])[:HOP_TITLES]


def prepare_second_hop(queries):
    # 1 段目の結果から「題名 + 質問」を作り、まとめて検索する。戻り値は {質問: 足す chunk_id のリスト}
    titles = load_titles()
    lengths = sorted({len(t) for t in titles})
    plans = {}
    for query in dict.fromkeys(queries):
        contexts = limit_per_article(ranked_contexts(query, first_candidates(query)))
        plans[query] = ["%s %s" % (t, query) for t in linked_titles(contexts, titles, lengths)]
    hop_queries = list(dict.fromkeys(q for plan in plans.values() for q in plan))
    results = search_dense_index(HOP_RETRIEVER, hop_queries) if hop_queries else {}
    print("[hop] 質問 %d / 2 段目の検索 %d" % (len(plans), len(hop_queries)))
    return {query: [cid for q in plan for cid, _ in results[q][:HOP_TOP_K]] for query, plan in plans.items()}


HOP_EXTRA = prepare_second_hop([q["question"] for q in TARGET_QUESTIONS])


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    candidate_ids = list(dict.fromkeys([*first_candidates(query), *HOP_EXTRA.get(query, [])]))
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
            for c in limit_per_article(ranked_contexts(query, candidate_ids))]
