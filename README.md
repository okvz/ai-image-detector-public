# 人物・物体画像を対象とした AI 生成画像と実写画像の判別モデル（階層型判定パイプライン）

**研究テーマ**：人物・物体画像を対象とした AI 生成画像と実写画像の判別モデルの構築と評価  
**所属**：有明工業高等専門学校 創造工学科 情報システムコース Gauthier Lovic 研究室

本リポジトリは、ローカル CPU 環境で動作する **2段階の階層型 AI 生成画像判別パイプライン（Stage 1 / Stage 2-A / Stage 2-B）** および **Grad-CAM による判定根拠可視化ツール** のソースコード、学習・比較実験スクリプト、最終学習済みモデル一式を公開するものです。

> **外部データセットの取り扱いについて**  
> 著作権および配布元の利用規約を遵守するため、外部データセットの画像本体は本リポジトリに含めていません。各データセットの公式入手先・利用条件は [docs/02_データセット詳細一覧.md](./docs/02_データセット詳細一覧.md) を参照してください。

---

## ディレクトリ構成

```text
ai-image-detector-public/
├── README.md                              # 本ファイル（概要・セットアップ・実行手順）
├── requirements.txt                       # 推論・評価用の推奨 Python ライブラリ
├── .gitignore                             # キャッシュ・仮想環境・データセット除外設定
├── Programs/                              # Windows/ローカル CPU 向け推論・評価プログラム（7本）
│   ├── FinalChecker.py                    # 単一画像の階層型判定＋Grad-CAM 3パネル可視化
│   ├── EvalChecker.py                     # 各ステージ固定テストセットの定量評価
│   ├── PipelineChecker.py                 # 3ステージ通し評価（4分類・混同行列）
│   ├── PipelineMetrics.py                 # 通し評価メトリクス集計モジュール
│   ├── ModelChecker.py                    # 単体モデルのデバッグ・Grad-CAM 確認
│   ├── ModelSelection.py                  # モデル・設定 JSON 自動読込ヘルパー
│   └── stage_test_crop.py                 # テスト画像前処理・クロップ補助
├── training_scripts/                      # 学習・データ構築・比較実験・グラフ生成スクリプト（13本）
│   ├── build_stage1_dataset.py            # Stage 1 学習データ（シミュラクラ対策合成含む）構築
│   ├── build_stage1_eval2000.py           # Stage 1 固定テストセット（2,000枚）構築
│   ├── convert_and_extract_commfor.py     # CommunityForensics PyTorch 重みの Keras 3 変換
│   ├── train_stage1_v2.py                 # Stage 1 最終モデル学習
│   ├── train_stage2a_v3.py                # Stage 2-A 最終モデル（4分割 CV・OOF 補正）学習
│   ├── train_stage2a_v5_dinov2.py         # Stage 2-A 比較モデル（CommFor-384 + DINOv2）
│   ├── train_stage2b_v11_facefocus.py     # Stage 2-B 比較モデル V11（顔マスク教師損失）
│   ├── train_stage2b_v12_spontaneous.py   # Stage 2-B 最終モデル V12（背景入れ替え＋注目マップ）
│   ├── train_all_scratch.py               # 事前学習なし（スクラッチ学習）比較実験
│   ├── retrain_stage2a_curves.py          # Stage 2-A 正則化パス計測
│   ├── retrain_stage2b_v12_curves.py      # Stage 2-B V12 学習曲線計測
│   ├── plot_all_learning_curves.py        # 学習曲線・混同行列グラフ生成
│   └── plot_scratch_curves.py             # スクラッチ比較グラフ生成
├── Models/                                # 最終採用モデル本体（.keras）・設定 JSON・ライセンス
│   ├── Stage1/
│   │   ├── Stage1_effv2s_v2.keras
│   │   └── Stage1_effv2s_v2.inference.json
│   ├── Stage2-A/
│   │   ├── ObjectDetect_v4_commfor384_balanced.keras
│   │   ├── ObjectDetect_v4_commfor384_balanced.json
│   │   ├── ObjectDetect_v4_commfor384_balanced.training.json
│   │   └── ObjectDetect_v4_commfor384_balanced.LICENSE.txt
│   └── Stage2-B/
│       ├── FaceDetect_v12_bgswap_spontaneous_lite.keras
│       ├── FaceDetect_v12_bgswap_spontaneous_lite.inference.json
│       └── FaceDetect_v12_bgswap_spontaneous_lite.LICENSE.txt
└── docs/                                  # 詳細ドキュメント
    ├── 01_プログラム一覧と役割.md
    ├── 02_データセット詳細一覧.md
    └── 03_最終モデル仕様と環境詳細.md
```

---

## 最終採用モデルと評価結果（論文確定値）

| ステージ | モデルファイル | サイズ | ベースモデル | 代表テスト評価結果 |
| :--- | :--- | ---: | :--- | :--- |
| **Stage 1**（人物 vs 物体） | `Models/Stage1/Stage1_effv2s_v2.keras` | 79.3 MiB | `EfficientNetV2-S` | `Stage1_Eval2000`: **99.40%**（ROC-AUC 0.998） |
| **Stage 2-A**（物体真贋） | `Models/Stage2-A/ObjectDetect_v4_commfor384_balanced.keras` | 83.7 MiB | `CommunityForensics-384` | 外部 2,000 枚（Pillow 統一）: **87.95%**（ROC-AUC 0.950） |
| **Stage 2-B**（人物真贋） | `Models/Stage2-B/FaceDetect_v12_bgswap_spontaneous_lite.keras` | 83.6 MiB | `CommunityForensics-224` + 注目マップ | `Main2000`: **92.30%** / `Unseen1000`: **95.90%** / `HardFake`: **89.45%** |
| **パイプライン通し評価** | 上記 3 モデル構成 | 計 246.6 MiB | 2段階階層型判定 | 2,000 枚 4 分類: **88.10%**（2値真贋 88.15%、Stage 1 振分 99.90%） |

---

## セットアップと実行手順（ローカル CPU 環境）

### 1. 動作確認済み環境
- **OS**：Windows 11 Home（CPU 推論のみ）
- **Python**：Python 3.12.9
- **主要ライブラリ**：`tensorflow 2.21.0`, `keras 3.15.1`, `numpy 2.5.4`, `pillow 13.0.0`, `opencv-python 5.0.0.93`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`, `scipy 1.18.1`

### 2. 仮想環境の作成と依存パッケージの導入

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. 推論・評価プログラムの実行

```powershell
# 単一画像の階層型判定＋Grad-CAM 可視化
python Programs/FinalChecker.py

# 各ステージ固定テストセットの定量評価（※テストデータを別途配置した場合）
python Programs/EvalChecker.py

# 3ステージ通し評価（※テストデータを別途配置した場合）
python Programs/PipelineChecker.py
```

> **学習スクリプト（`training_scripts/`）を実行する場合の注意**  
> `training_scripts/` 内のスクリプトは WSL2（Ubuntu 24.04.4 LTS / CUDA 環境）での学習時に作成した原本です。再実行する場合は、各スクリプト冒頭のデータセットパスおよび出力先パスをご自身の環境に合わせて書き換えてください。また、PyTorch 公開重みの変換（`convert_and_extract_commfor.py`）には別途 `torch` が必要です。

---

## ライセンス・帰属表示

- 本研究で作成したスクリプトおよび独自学習ヘッドの著作権は著者に帰属します。
- Stage 2-A / Stage 2-B のバックボーンには `CommunityForensics`（Park & Owens, CVPR 2025）の公開事前学習重みを使用しています。詳細は `Models/Stage2-A/*.LICENSE.txt` および `Models/Stage2-B/*.LICENSE.txt` を参照してください。
