# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ
# 回答生成モデルはコンペのルールで Qwen/Qwen3.5-0.8B に固定（model と revision は変更不可）
GENERATOR = {
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "max_new_tokens": 1024,
    # サンプリング: モデルカードの推奨値（non-thinking モード・テキスト）
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 2.0,
    "repetition_penalty": 1.0,
    "max_model_len": 8192,        # 入力+出力の最大トークン数
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",           # T4 は bfloat16 非対応
    "enforce_eager": True,        # True: CUDA グラフを使わない（Qwen3.5 は T4 で False にすると初期化に失敗する）
    "enable_thinking": False,     # True: thinkingを有効にする
    "use_structured_outputs": True, # False: 出力JSONスキーマの制約を使わない
    "text_only": True,            # True: 画像・動画の入力を無効にする（画像も扱えるモデルの起動が速くなる）
}

SEED = 42
GEN_BATCH_SIZE = 10               # 何問ずつまとめて生成するか（1バッチごとに提出ファイルへ途中結果を保存）


HOP_HINT = "full"                 # CV37: "full" 名前と問いを渡す | "bridge" 名前だけ渡す | "none" 配布のプロンプトのまま
READ_SHORT = False                # CV43: True なら、answer を最も短い語句にするよう 1 文足す
READ_EVIDENCE = False             # CV43: True なら、[step5.1] がリランカーで選んだ根拠の文（EVIDENCE）を手がかりの 1 行にする
READ_EVIDENCE_CHUNK = False       # RUN052: True なら、手がかりの行に、根拠の文がある資料の chunk_id を書く（READ_EVIDENCE が True のときだけ効く）
READ_BRIDGE_EVIDENCE = False      # CV44: True なら、[step5.1] が選んだ 1 ホップ目の根拠の文（EVIDENCE_BRIDGE）を手がかりの 1 行にする（2 ホップ目の根拠の前に置く）
SHORT_LINE = "answer には、質問に直接答える最も短い語句だけを書き、文や説明にしないでください。\n"
SENTENCE_IDS = False              # CV51: True なら、資料の本文を文ごとに「S1: …」の行にして見せる（本文の文字は変えない）
CHOOSE_LINE = False               # CV51: True なら、資料の選び方の 1 文を足す
QUESTION_FIRST = False            # CV51: True なら、質問を資料の前にも置く（最後の行の質問はそのまま）
BEST_LAST = False                 # SFT16: True なら、資料を逆の順に見せる（検索の 1 位を最後、質問のすぐ前に置く。chunk_id と本文は変えない）
READ_FORMAT = False               # SFT16: True なら、答えの形式についての注意の 1 行（FORMAT_LINE）を、手がかりの行のあと、質問のすぐ前に置く
FORMAT_LINE = (
    "注意: answer は質問が求める形式・表記に厳密に合わせてください"
    "（年月日は「YYYY年M月D日」、何年何月は「YYYY年M月」のように省略せず、"
    "原題・外国語表記は元のアルファベット表記、和名・漢字は日本語の表記で回答）。"
)
CHOOSE_TEXT = "chunk_id には、質問が尋ねる対象について、尋ねる属性の値を直接書いた文がある資料を選んでください。answer はその文から短く書き写してください。\n"


def numbered(text):
    # 本文を「。」「！」「？」と改行で文に分け、文ごとに S1, S2, … の行にする（区切りの文字は文の側に残す）
    sentences, current = [], ""
    for character in text:
        if character == "\n":
            if current.strip():
                sentences.append(current)
            current = ""
            continue
        current += character
        if character in "。！？!?":
            sentences.append(current)
            current = ""
    if current.strip():
        sentences.append(current)
    return "\n".join("S%d: %s" % (index, sentence) for index, sentence in enumerate(sentences, 1))


def hop_hint(question):
    # [step5.1] の書き手（"titles_hop"）が書き、確かめを通った 1 ホップ目の名前と問い。なければ None（配布のプロンプトのまま）
    record = globals().get("SECOND_HOP", {}).get(question)
    if HOP_HINT == "none" or not record or record.get("reason") is not None or not record.get("bridge"):
        return None
    if HOP_HINT == "bridge":
        return "手がかり: この質問に答えるには、まず「%s」について調べる必要があるかもしれません。" % record["bridge"]
    return "手がかり: この質問に答えるには、まず「%s」を突き止め、「%s」を調べる必要があるかもしれません。" % (record["bridge"], record["query"])


def evidence_hint(question, contexts=()):
    # [step5.1] が最終の 10 件の上位の文から選んだ根拠の文。なければ None。
    # READ_EVIDENCE_CHUNK なら、その文が本文にある資料のうち、いちばん上のものの chunk_id を添える（どの資料の本文にもなければ、添えない行のまま）
    sentence = globals().get("EVIDENCE", {}).get(question) if READ_EVIDENCE else None
    if not sentence:
        return None
    cid = next((c["chunk_id"] for c in contexts if sentence in c["text"]), None) if READ_EVIDENCE_CHUNK else None
    if cid is None:
        return "手がかり: 次の文に答えが書かれているかもしれません。「%s」" % sentence
    return "手がかり: [chunk_id=%d] の次の文に答えが書かれているかもしれません。「%s」" % (cid, sentence)


def bridge_evidence_hint(question):
    # [step5.1] が選んだ 1 ホップ目の根拠の文。なければ None
    sentence = globals().get("EVIDENCE_BRIDGE", {}).get(question) if READ_BRIDGE_EVIDENCE else None
    return "手がかり: 次の文が、質問と答えをつなぐ手がかりになるかもしれません。「%s」" % sentence if sentence else None


def answer_prompt(question, contexts):
    shown = list(contexts)[::-1] if BEST_LAST else contexts   # 手がかりの行は、どちらの並びでも検索の順（contexts）で作る
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], numbered(c["text"]) if SENTENCE_IDS else c["text"]) for c in shown)
    hints = "".join("\n\n" + hint for hint in (hop_hint(question), bridge_evidence_hint(question), evidence_hint(question, contexts)) if hint)
    format_tail = ("\n\n" + FORMAT_LINE) if READ_FORMAT else ""
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        + (SHORT_LINE if READ_SHORT else "") + (CHOOSE_TEXT if CHOOSE_LINE else "") +
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        + ("質問: " + question + "\n\n" if QUESTION_FIRST else "") +
        "資料:\n" + context_text + hints + format_tail + "\n\n質問: " + question
    )

EVIDENCE_MODEL = None   # RR05: 根拠の文を採点したリランカーを手放す。配布の [step7.2] が reranker を手放してメモリを空けるのと同じ扱いにする

print("GENERATOR:", GENERATOR["model"], "/ batch:", GEN_BATCH_SIZE)
