# [step5.1 pipeline]
# 配布版との違いは MAX_CHUNKS_PER_ARTICLE、limit_per_article と、retrieve の最後の絞り込みだけ。
MAX_CHUNKS_PER_ARTICLE = 2        # 1 つの記事から生成モデルに渡す最大チャンク数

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


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    # 上限で抜けた分は下の順位から補うので、リランカーなしでは統合結果をすべて候補にする
    candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts])
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        contexts = [contexts[i] for i in order]
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in limit_per_article(contexts)]
