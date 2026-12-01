# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ
# 回答生成モデルはコンペのルールで Qwen/Qwen3.5-0.8B に固定（model と revision は変更不可）
GENERATOR = {
    "model": 'tkatsuma/llm2026-final-sft22-cid',
    "revision": '04d3578d8c37ac9eb38cf58bd2a07bddd20f40bf',
    "max_new_tokens": 128,        # JSON短文出力のため1024→128に短縮
    # サンプリング: モデルカードの推奨値（non-thinking モード・テキスト）
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_model_len": 8192,        # 入力+出力の最大トークン数
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",           # T4 は bfloat16 非対応
    "enforce_eager": True,        # True: CUDA グラフを使わない（Qwen3.5 は T4 で False にすると初期化に失敗する）
    "enable_thinking": False,     # True: thinkingを有効にする
    "use_structured_outputs": True, # False: 出力JSONスキーマの制約を使わない
    "text_only": True,            # True: 画像・動画の入力を無効にする
}

SEED = 42
GEN_BATCH_SIZE = 10

# --- 実験切り替えフラグ ---
# 実験1（デフォルトON）: 型ズレ防止（FORMAT_LINE） + EVIDENCE盲信防止（SOFT_EVIDENCE）
SOFT_EVIDENCE = True              # True: EVIDENCEに答えがない場合は他資料を見るよう1句添える
# 実験2: ノイズ削減テスト時は None -> 7 に変更
CONTEXT_TOP_K = None
# 実験3: 前後サンドイッチテスト時は False -> True に変更
QUESTION_FIRST = False
# --------------------------

BEST_LAST = False                 # SFT が降順学習のため False 固定
HOP_HINT = 'none'                 # "full" | "bridge" | "none"
READ_SHORT = False
READ_EVIDENCE = True
READ_EVIDENCE_CHUNK = True        # sft22-cid 準拠
READ_BRIDGE_EVIDENCE = False
SENTENCE_IDS = False
CHOOSE_LINE = False
AVOID_ABSTAIN = True              # 安易な「特定できません」への逃げを抑制
READ_FORMAT = True                # 後ろ置き FORMAT_LINE を有効化

SHORT_LINE = "answer には、質問に直接答える最も短い語句だけを書き、文や説明にしないでください。\n"
CHOOSE_TEXT = "chunk_id には、質問が尋ねる対象について、尋ねる属性の値を直接書いた文がある資料を選んでください。answer はその文から短く書き写してください。\n"
FORMAT_LINE = (
    "注意: answer は質問が求める対象の種類（人名・地名・組織名・作品名・年月日など）と"
    "形式・表記に厳密に合わせ、余計な括弧「」『』は付けないでください"
    "（年月日は「YYYY年M月D日」、何年何月は「YYYY年M月」のように省略せず、"
    "原題・外国語表記は元のアルファベット表記、和名・国字・漢字は日本語の表記で回答）。"
)


def numbered(text):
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
    record = globals().get("SECOND_HOP", {}).get(question)
    if HOP_HINT == "none" or not record or record.get("reason") is not None or not record.get("bridge"):
        return None
    if HOP_HINT == "bridge":
        return "手がかり: この質問に答えるには、まず「%s」について調べる必要があるかもしれません。" % record["bridge"]
    return "手がかり: この質問に答えるには、まず「%s」を突き止め、「%s」を調べる必要があるかもしれません。" % (record["bridge"], record["query"])


def evidence_hint(question, contexts=()):
    sentence = globals().get("EVIDENCE", {}).get(question) if READ_EVIDENCE else None
    if not sentence:
        return None
    cid = next((c["chunk_id"] for c in contexts if sentence in c["text"]), None) if READ_EVIDENCE_CHUNK else None
    suffix = "（この文に答えが直接ない場合は他の資料から探してください）" if SOFT_EVIDENCE else ""
    if cid is None:
        return "手がかり: 次の文に答えが書かれているかもしれません。「%s」%s" % (sentence, suffix)
    return "手がかり: [chunk_id=%d] の次の文に答えが書かれているかもしれません。「%s」%s" % (cid, sentence, suffix)


def bridge_evidence_hint(question):
    sentence = globals().get("EVIDENCE_BRIDGE", {}).get(question) if READ_BRIDGE_EVIDENCE else None
    return "手がかり: 次の文が、質問と答えをつなぐ手がかりになるかもしれません。「%s」" % sentence if sentence else None


def answer_prompt(question, contexts):
    used = contexts[:CONTEXT_TOP_K] if CONTEXT_TOP_K else contexts
    shown = list(used)[::-1] if BEST_LAST else used
    context_text = "\n\n".join(
        "[chunk_id=%d] %s\n%s" % (
            c["chunk_id"],
            c["title"],
            numbered(c["text"]) if SENTENCE_IDS else c["text"],
        )
        for c in shown
    )
    hints = "".join(
        "\n\n" + hint
        for hint in (
            hop_hint(question),
            bridge_evidence_hint(question),
            evidence_hint(question, used),
        )
        if hint
    )
    format_tail = ("\n\n" + FORMAT_LINE) if READ_FORMAT else ""
    lead_line = (
        "次の資料だけを根拠に質問に答えてください。資料から最も確からしい答えを必ず1つ選び、"
        "該当する記述が一切ない場合のみ answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        if AVOID_ABSTAIN else
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
    )
    return (
        lead_line
        + "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        + "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        + (SHORT_LINE if READ_SHORT else "")
        + (CHOOSE_TEXT if CHOOSE_LINE else "")
        + '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        + ("質問: " + question + "\n\n" if QUESTION_FIRST else "")
        + "資料:\n" + context_text + hints + format_tail + "\n\n質問: " + question
    )


EVIDENCE_MODEL = None

print("GENERATOR:", GENERATOR["model"], "/ batch:", GEN_BATCH_SIZE,
      "/ top_k:", CONTEXT_TOP_K, "/ soft_ev:", SOFT_EVIDENCE, "/ q_first:", QUESTION_FIRST)
