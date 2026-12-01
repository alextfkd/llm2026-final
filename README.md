# LLM講座2 2026 最終課題 提出コード（tkatsuma）

日本語 Wikipedia の記事を短く区切った資料（チャンク）を2段階で検索し、選んだ10件から短い回答と、その根拠となる資料の ID（`chunk_id`）を返すシステムです。最終提出のスコアは 0.71096（214.0 / 301 点）、順位は24位でした。[最終提出に使用した検索・推論ノートブック](final/run066Custom_final_sub.clean.ipynb)

| 提出時に使用した学習済みモデル | 学習用コード | 公開した重み |
|---|---|---|
| クエリ生成モデル（追加検索に使うクエリを生成） | [クエリ生成の学習](scripts/sft24_train.py) | [Hugging Face · sft-hop8](https://huggingface.co/tkatsuma/llm2026-final-sft-hop8) |
| 回答生成モデル（回答と根拠の `chunk_id` を生成） | [読解学習](scripts/sft21_train.py) → [検索結果を使った回答学習](scripts/sft22_train.py)（`--arm sft22_cid`） | [Hugging Face · sft22-cid](https://huggingface.co/tkatsuma/llm2026-final-sft22-cid) |

再学習に使う中間モデルと学習データも公開しています。[読解学習を終えた回答生成モデルの重み](https://huggingface.co/tkatsuma/llm2026-final-sft21-squad) ・ [学習データ](https://huggingface.co/datasets/tkatsuma/llm2026-final-training-rows)

- どちらのモデルも、配布の `Qwen/Qwen3.5-0.8B` を LoRA で追加学習し、学習した差分をベースモデルの重みに統合しました。
- 検索には配布の埋め込みモデル（`cl-nagoya/ruri-v3-310m`）、リランカー（`cl-nagoya/ruri-v3-reranker-310m`）、BM25 の索引を使いました。開発中の検索手法は、2つの記事を使って答える368問で比較しました。[自作検証セット CV24](#自作検証セット-cv24)
- 学習・評価・提出用ノートブックの実行は参加者本人が Colab 上で行い、コードは Claude Code と作成しました。

## 1. 最終提出の実行

[提出ノートブック](final/run066Custom_final_sub.clean.ipynb) は、実行出力を消した提出時のコードです。Google Colab の T4（ランタイム 2026.07）で、配布データを読める `HF_READ_TOKEN` をシークレットに登録し、Google Drive をマウントして上から順に実行します。提出時の所要時間は約122分でした。

検索・推論の設定値はノートブックの `[step1.1 config]`、`[step5.1 pipeline]`、`[step7.1 generation-config]` にあります。`[step8.1 generation]` では保存先のファイル名を `submission_y3.json` に変更しています。最後のセルは実行記録を Drive の `LLM2FINAL/runs/run066/` に保存します。

### 使用したモデル

| 役割 | モデル | リビジョン（Hugging Face） |
|---|---|---|
| クエリ生成モデル（追加学習） | [`tkatsuma/llm2026-final-sft-hop8`](https://huggingface.co/tkatsuma/llm2026-final-sft-hop8) | `f91a9d145d3ef4d672e0ffef42ec3237aace7781` |
| 回答生成モデル（追加学習） | [`tkatsuma/llm2026-final-sft22-cid`](https://huggingface.co/tkatsuma/llm2026-final-sft22-cid) | `04d3578d8c37ac9eb38cf58bd2a07bddd20f40bf` |
| 埋め込み（配布のまま） | `cl-nagoya/ruri-v3-310m` | `18b60fb8c2b9df296fb4212bb7d23ef94e579cd3` |
| リランカー（配布のまま） | `cl-nagoya/ruri-v3-reranker-310m` | `2c23c61a90583f0348880a2ffb2d7fd29e2d14f1` |

クエリ生成モデルは別プロセスで動かします。検索クエリを生成したらそのプロセスを終了し、回答生成モデルを読み込みます。

## 2. 検索・推論のコード

以下はノートブックに組み込んだ検索処理と回答プロンプトの実装です。

| セル | ファイル | 処理内容 |
|---|---|---|
| `[step5.1 pipeline]` | [`src/cells/step5_1_pipeline_second.py`](src/cells/step5_1_pipeline_second.py) | 元の質問での検索、追加検索用のクエリ生成、回答に使う資料と手がかり文の選択 |
| `[step7.1 generation-config]` | [`src/cells/step7_1_prompt_soft.py`](src/cells/step7_1_prompt_soft.py) | 回答のプロンプトと生成の設定 |

### 元の質問で資料を検索する

まず、元の質問で BM25 のキーワード検索と Ruri の埋め込み検索を行います。2つの検索順位を Reciprocal Rank Fusion（RRF）で統合し、Ruri のリランカー（バッチサイズ16）で候補を並べ直します。

### 追加検索で資料を補い、回答を生成する

1. **追加で調べる対象を決める。** クエリ生成モデルが最初の検索結果の上位8件を読み、次に調べる名前と、その名前を含むクエリを5組生成します。1記事で答えられる場合は、名前とクエリをどちらも空文字列にするよう学習しています。
2. **クエリを選ぶ。** 名前が資料に登場し、クエリがその名前を含み、元の質問と異なる候補を残します。その中で最も多く挙がった名前のクエリを採用します。同数なら先に生成した候補を選びます。
3. **検索候補を広げる。** 記事の題名を元の質問に加えたクエリで Ruri の検索を行います。手順2でクエリを選べたときは、そのクエリでも Ruri で資料を検索し、BM25 の上位10件を加えます。選んだ名前と題名が一致する記事があれば、その先頭3チャンクも候補に加えます。
4. **回答に使う10件を選ぶ。** モデルが生成したクエリで資料が見つかれば、その検索順位から先に1件を選びます（`RESERVED_SLOTS = 1`、`RESERVED_FIRST = True`）。残りは元の質問に対する順位で選び、同じ記事から採用するのは最大2チャンクとします（`MAX_CHUNKS_PER_ARTICLE = 2`）。
5. **回答の手がかりとなる文を選ぶ。** 手順2でクエリを選べた場合は、最終10件のうち上位3件から候補文を取り出し、リランカーで採点します。最高点の1文と、その文を含む資料の `chunk_id` を回答プロンプトに添えます。

回答生成モデルは質問と10件の資料を読み、質問ごとに1回、短い回答と根拠となる資料の `chunk_id` を生成します。

### 自作検証セット CV24

2つの記事をつないで答えるとき、追加検索で必要な資料がそろうかを確かめるために作った検証セットです。配布された日本語 Wikipedia のチャンクから、Colab 上で固定のテンプレートと抽出規則を使い、次の368問を作成しました。[CV24 の作成コード](scripts/cv24_job.py)

| 問題の種類 | 件数 | 作り方 |
|---|---:|---|
| 作品から人物をたどる | 168 | 作品記事の冒頭文で作者か歌手を1人に特定でき、その人物の記事に生年月日か出身地がある組を選ぶ。問題文には人物名を入れず、作品側の先頭チャンクに答えがある組も除く。 |
| 2人の生年を比べる | 100 | 生年の異なる2人を組にし、どちらが先に生まれたかを問う。 |
| 2人の出身地を比べる | 100 | 2人の出身地が同じ都道府県かを問う。同じ組と異なる組を50問ずつ用意する。 |

評価では、回答生成モデルに渡す上位10件に、あらかじめ記録した根拠のチャンクが入ったかを調べました。たとえば作品から人物をたどる問題では、作者・歌手を特定する資料が入った割合（`bridge@10`）、生年月日・出身地が書かれた資料が入った割合（`gold@10`）、両方がそろった割合（`both@10`）を検索手法ごとに比較しました。[検索と評価のコード](scripts/cv25_job.py)

開発中はこの368問で検索を比較し、その後、作品から人物をたどる168問を最終クエリ生成モデル `sft_hop8` の学習例にも使いました。[学習例への変換コード](scripts/sft24_data.py)

## 3. モデルの学習方法とコード

両モデルは同じ LoRA 学習コードを使っています。[共通の学習コード](scripts/sft01_train.py)

- 言語モデルのすべての線形層に LoRA を適用しました。設定はランク16、alpha 32、dropout 0.05、学習率 1e-4、ウォームアップ 3%、勾配クリッピング 1.0、乱数シード 0 です。学習例16件分の勾配を累積してパラメータを更新します。
- 重みは fp32 で保持し、順伝播には fp16 の autocast を使います。損失は、各学習例のうちモデルが生成すべき応答の部分に対して計算します。
- 学習後は LoRA で学習した差分を元の safetensors 形式の重みに統合し、検証例で統合前後の予測を照合します。
- A100 用の高速化コードでは、標準実装と損失・勾配を照合してから flash-linear-attention のカーネルに切り替えます。[高速化の実装](scripts/sft_fast.py)

### 3.1 クエリ生成モデル `sft_hop8`

クエリ生成モデルには、次に調べる名前とクエリを返す場合と、追加検索が不要な場合の両方を学習させました。データ作成と学習は Colab の A100 上で1つのノートブックを使って続けて実行しました。

| 工程 | コード | 処理内容 |
|---|---|---|
| データ | [`scripts/sft24_data.py`](scripts/sft24_data.py)、[`scripts/sft24_common.py`](scripts/sft24_common.py)（共通処理は [`scripts/sft06_data.py`](scripts/sft06_data.py)） | JEMHopQA のうち2つの情報をつないで解く問題と、同じ形式で規則から作った問題には、次に調べる名前とクエリを用意。JEMHopQA の比較問題と NIILC QA は、追加クエリを空にする学習例に使用。各例の入力資料8件は提出時と同じ検索コードで取得 |
| 規則で作る問題 | [`scripts/sft24_compose.py`](scripts/sft24_compose.py)、[`scripts/cv24_job.py`](scripts/cv24_job.py) | 配布チャンクの冒頭文を手がかりに対象を特定し、作者・歌手の生年月日や出身地、組織の設立年、市区町村の旧称などを調べる問題を作成 |
| 学習 | [`scripts/sft24_train.py`](scripts/sft24_train.py)（共通処理は [`scripts/sft06_train.py`](scripts/sft06_train.py)） | 配布モデルを3エポック追加学習 |
| アップロード | [`scripts/hfupload24_job.py`](scripts/hfupload24_job.py)、[`scripts/hfupload_job.py`](scripts/hfupload_job.py) | 配布モデルのファイルと照合し、アップロード後に再読み込みして確認 |

- 学習用データは832件です。追加クエリを出す例が624件（JEMHopQA 324件、作者・歌手に関する問題168件、組織・市区町村に関する問題132件）、出さない例が208件（JEMHopQA の比較問題104件、NIILC QA 104件）です。
- 学習は3エポック、合計142ステップです。
- 学習時の正解出力は JSON です。`bridge` に次に調べる名前、`query` にその名前を含む検索クエリを入れます。追加クエリを出さない例では、両方の値が空文字列です。

規則で作った300件は、2つの記事をつないで答える問題です。たとえば、作品の記事で作者を特定し、その人物の記事で生年月日を調べます。問題文のテンプレートと抽出規則は Claude Code と作成し、Colab 上で配布チャンクの冒頭文に適用しました。

### 3.2 回答生成モデル `sft22_cid`

**読解学習**では、1つの記事から質問の答えを読み取るように学習させました。続く**検索結果を使った回答学習**では、そのモデルに検索で取得した10件の資料を与え、回答と根拠の `chunk_id` を返すように追加学習しました。

| 工程 | コード | 処理内容 |
|---|---|---|
| 読解用データの作成 | [`scripts/sft17_data.py`](scripts/sft17_data.py)、[`scripts/sft17_common.py`](scripts/sft17_common.py) | JaQuAD と JSQuAD の段落に仮の `chunk_id` を付け、10件ずつ資料を組み合わせる。計33,925件（JaQuAD 21,924件、JSQuAD 12,001件） |
| 読解学習 | [`scripts/sft21_train.py`](scripts/sft21_train.py)、[`scripts/sft21_common.py`](scripts/sft21_common.py) | 配布のモデル → `sft21_squad` |
| 検索で得た資料を使う学習例の作成 | 下表の4スクリプト | 計14,876件 |
| 手がかり文への資料IDの付与 | [`scripts/sft20_common.py`](scripts/sft20_common.py) | 14,876件のうち12,860件で、手がかりとして添える文に出典の `chunk_id` を付ける。提出時のプロンプト（`READ_EVIDENCE_CHUNK`）と同じ形式 |
| 検索結果を使った回答学習 | [`scripts/sft22_train.py`](scripts/sft22_train.py) `--arm sft22_cid`、[`scripts/sft22_common.py`](scripts/sft22_common.py) | 読解学習済みの `sft21_squad` を883ステップ追加学習し、提出モデル `sft22_cid` を作成 |
| アップロード | [`scripts/hfupload_job.py`](scripts/hfupload_job.py) `--arm sft22_cid` | 配布モデルのファイルと照合し、アップロード後に再読み込みして確認 |

検索結果を使った回答学習には、次の4種類の学習例を使いました。いずれも Colab 上で規則に従って作成し、学習前にデータのハッシュを照合しました。

| 学習例の種類 | 件数 | 作成コード | 内容 |
|---|---|---|---|
| 質問と資料の組 | 2,017 | [`scripts/sft01_data.py`](scripts/sft01_data.py) | NIILC、auto-wiki-qa、JEMHopQA の問題と資料 |
| 手がかり文付きの質問 | 約 1,500 | [`scripts/sft07_data.py`](scripts/sft07_data.py) | auto-wiki-qa の質問で取得した資料10件に、回答の手がかりとなる1文を添える |
| 同じ資料で異なる答えを問う問題 | 5,360 | [`scripts/sft10_data.py`](scripts/sft10_data.py) | 同じ資料10件を、答えが異なる2問以上の学習例に使う |
| 別の質問で作った同形式の問題 | 6,000 | [`scripts/sft11_data.py`](scripts/sft11_data.py) | 別の質問で資料を検索し、同じ資料から異なる答えを求める学習例を追加 |

学習用の質問と Wikipedia の資料を対応付ける処理も公開しています。

| コード | 処理内容 |
|---|---|
| [`scripts/awqa01_job.py`](scripts/awqa01_job.py)、[`scripts/awqa02_job.py`](scripts/awqa02_job.py) | auto-wiki-qa と auto-wiki-qa-nemotron の問題を、答えの文がある配布のチャンクに規則で結び付ける |
| [`scripts/sft05_data.py`](scripts/sft05_data.py)、[`scripts/sft04_data.py`](scripts/sft04_data.py) | 対応付けた質問ごとに検索し、取得した資料10件を保存 |

### 3.3 使用したデータセット

各データセットは学習用に整形しました。JaQuAD のライセンスは CC BY-SA 3.0、表中の他のデータセットと配布チャンクは CC BY-SA 4.0 です。[出典・ライセンス・加工内容の一覧](scripts/hfupload_job.py)

| データセット | 用途 |
|---|---|
| NIILC QA | 回答生成モデル、クエリ生成モデル（追加クエリを出さない学習例） |
| `cl-nagoya/auto-wiki-qa`、`cl-nagoya/auto-wiki-qa-nemotron` | 回答生成モデル |
| JEMHopQA | 回答生成モデル、クエリ生成モデル |
| JaQuAD、JSQuAD | 回答生成モデルの読解学習 |
| 配布のチャンク | 検索対象、学習例に添える資料、規則で作成する問題の元データ |

## 4. 公開したデータを使った再学習

| 公開ファイル | 配布先 | リビジョン（Hugging Face） |
|---|---|---|
| 4組の学習データと、読解学習済みの重みを照合するための記録 | データセット [`tkatsuma/llm2026-final-training-rows`](https://huggingface.co/datasets/tkatsuma/llm2026-final-training-rows) | `57c7b307c5c7cbaea3e7195c9e1024af6ef7112c` |
| 読解学習を終えた回答生成モデルの重み（`sft21_squad`） | モデル [`tkatsuma/llm2026-final-sft21-squad`](https://huggingface.co/tkatsuma/llm2026-final-sft21-squad) | `41f82d39197b0e52645855602da957122b748298` |

1. 学習データに含まれる `data/` と `weights/` を、ディレクトリ構成を保ったままマイドライブの `LLM2FINAL/` に配置します。
2. 検索結果を使った回答学習を始める場合は、読解学習済みのモデルファイルを `LLM2FINAL/weights/sft01/sft21_squad/merged/` に配置します。読解学習から実行する場合のコードは [sft21_train.py](scripts/sft21_train.py) です。
3. クエリ生成モデルを学習する場合は、学習データのフォルダ名に合わせてノートブックの `--entry` に `LLM2FINAL_PACK_COMMIT=b035bde86671 python scripts/sft24_train.py --out {OUT}` を指定します。

### 検索結果を使った回答学習の実行例

公開リポジトリをクローンした直後の状態で、次のコマンドを実行します。学習コードをまとめた ZIP ファイルと、そのコードを実行する Colab ノートブックを作成します。

```bash
python3 scripts/build_bundle.py --name sft22cid
python3 scripts/make_colab_notebook.py --name sft22cid --number 325 \
  --gpu-type A100 --runtime-version latest --secret HF_READ_TOKEN \
  --pip "transformers>=5.5.3,<6" \
  --preflight "python scripts/sft22_train.py --arm sft22_cid --smoke --out {OUT}/smoke" \
  --entry "python scripts/sft22_train.py --arm sft22_cid --out {OUT}"
```

`dist/` に作成された `.zip` と照合用の `.zip.sha256` をマイドライブの `LLM2FINAL/bundles/` に配置します。このフォルダで `sft22cid_*.zip` に該当するファイルは1つにします。`notebooks/325_colab_sft22cid.ipynb` を Colab の A100 で上から実行すると、学習後の重みが `LLM2FINAL/weights/sft01/sft22_cid/merged/` に保存されます。

公開ファイルの配置から学習完了までの一連の手順は未検証です。

## 5. リポジトリの構成

| ディレクトリ | 内容 |
|---|---|
| `final/` | 提出に使用したノートブック（実行出力を削除） |
| `baseline/` | 提出ノートブックの生成元となる配布ノートブック（実行出力を削除） |
| `src/cells/` | 差し替えるセル（検索、プロンプト） |
| `configs/` | 提出ごとの設定、追加学習したモデルの一覧 |
| `scripts/` | CV24 の作成・検索評価、両モデルのデータ作成・学習・アップロード、ノートブックと学習コードの ZIP 作成に使うスクリプト |
