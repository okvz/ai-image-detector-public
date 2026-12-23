# -*- coding: utf-8 -*-
"""全3ステージのスクラッチ学習曲線 (05〜07) と 事前学習ありvsスクラッチ精度比較グラフ (08) を
色分け 300 DPI PNG として デスクトップ/卒論画像 へ出力する。
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(r"C:\Users\okvz-\Desktop\卒論画像")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HIST_PATH = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\ScratchComparison_20261215\scratch_all_histories.json")

C_TRAIN = "#1565C0"
C_VAL = "#D32F2F"
C_AUC = "#7B1FA2"
C_TAUC = "#0288D1"
C_BEST = "#2E7D32"
C_SCRATCH = "#78909C"


def plot_one_scratch(d, out_name, title, test_note):
    ep = np.array(d["epochs"])
    best_ep = d["best_epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3), dpi=300)

    # Loss panel
    ax1.plot(ep, d["train_loss"], "-o", color=C_TRAIN, lw=2.1, ms=5, label="Train Loss (Label Smoothing BCE)")
    ax1.plot(ep, d["val_loss"], "-s", color=C_VAL, lw=2.1, ms=5, label="Val Loss (学習内検証分割)")
    ax1.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.6, label=f"最良 Val AUC (Ep {best_ep})")
    ax1.scatter([best_ep], [d["val_loss"][best_ep - 1]], color=C_BEST, s=100, zorder=5, marker="*")
    ax1.set_title("損失推移（ランダム初期化・weights=None）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("エポック", fontsize=10.5)
    ax1.set_ylabel("損失 (Binary Cross-Entropy)", fontsize=10.5)
    ax1.set_xticks(ep)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Acc & AUC panel
    ax2.plot(ep, d["train_acc"], "-o", color=C_TRAIN, lw=2.1, ms=5, label="Train Accuracy")
    ax2.plot(ep, d["val_acc"], "-s", color=C_VAL, lw=2.1, ms=5, label="Val Accuracy (学習内検証)")
    ax2.plot(ep, d["train_auc"], "--^", color=C_TAUC, lw=1.7, ms=4.5, label="Train ROC-AUC")
    ax2.plot(ep, d["val_auc"], "-D", color=C_AUC, lw=2.1, ms=5, label="Val ROC-AUC (学習内検証)")
    ax2.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.6, label=f"Best Epoch (Ep {best_ep})")
    ax2.scatter([best_ep], [d["val_auc"][best_ep - 1]], color=C_BEST, s=100, zorder=5, marker="*")
    ax2.set_title("精度 ＆ ROC-AUC 推移（低位置から立ち上がり）", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("エポック", fontsize=10.5)
    ax2.set_ylabel("精度 / ROC-AUC", fontsize=10.5)
    ax2.set_xticks(ep)
    ax2.set_ylim(0.50, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(f"{title}\n{test_note}", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / out_name
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


def plot_comparison():
    labels = [
        "Stage 1\n(Stage1_Eval2000\n2,000枚)",
        "Stage 2-A\n(External2000\n未知ADM/GLIDE)",
        "Stage 2-B\n(Main2000\n2,000枚)",
        "Stage 2-B\n(HardFake\n固定1,289枚)",
    ]
    scratch_acc = [86.35, 67.05, 64.20, 19.24]
    pretrained_acc = [99.40, 88.05, 92.30, 89.45]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    b1 = ax.bar(x - w / 2, scratch_acc, w, color=C_SCRATCH, edgecolor="#455A64", lw=1.0,
                label="ベースモデル無し（スクラッチ学習: EfficientNetV2B0, weights=None）")
    b2 = ax.bar(x + w / 2, pretrained_acc, w, color=C_TRAIN, edgecolor="#0D47A1", lw=1.0,
                label="ベースモデルあり（提案手法: 事前学習＋転移学習）")

    for bars, col in ((b1, "#37474F"), (b2, "#0D47A1")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=col)

    for i, (s, p) in enumerate(zip(scratch_acc, pretrained_acc)):
        diff = p - s
        ax.annotate(f"+{diff:.1f} pt", xy=(x[i] + w / 2, p + 8.8), ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=C_BEST,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#E8F5E9", ec=C_BEST, alpha=0.95))

    ax.set_ylabel("未知テストセット正答率 (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.axhline(50, color="#B0BEC5", linestyle=":", lw=1.2, label="ランダム水準 (50%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.2, framealpha=0.95)
    fig.suptitle("事前学習済みベースモデルの有無による未知テスト汎化精度の比較（全 3 ステージ）",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = OUT_DIR / "08_事前学習ありvsスクラッチ_全ステージ精度比較.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


def main():
    hist = json.loads(HIST_PATH.read_text(encoding="utf-8"))
    plot_one_scratch(
        hist["stage1"],
        "05_Stage1_スクラッチ学習曲線_ベースモデル無し.png",
        "Stage 1 スクラッチ学習曲線（EfficientNetV2B0, weights=None, batch=64, AdamW lr=1e-3）",
        "未知テスト Stage1_Eval2000: 86.35% (AUC 0.942)  vs  提案手法(事前学習あり): 99.40% (AUC 0.998)",
    )
    plot_one_scratch(
        hist["stage2a"],
        "06_Stage2A_スクラッチ学習曲線_ベースモデル無し.png",
        "Stage 2-A スクラッチ学習曲線（EfficientNetV2B0, weights=None, batch=64, AdamW lr=1e-3）",
        "未知テスト Stage2A_External2000: 67.05% (AUC 0.728)  vs  提案手法(CommFor-384): 88.05% (AUC 0.948)",
    )
    plot_one_scratch(
        hist["stage2b"],
        "07_Stage2B_スクラッチ学習曲線_ベースモデル無し.png",
        "Stage 2-B スクラッチ学習曲線（EfficientNetV2B0, weights=None, batch=64, AdamW lr=1e-3）",
        "学習内検証 92.25% だが未知テストで急落 → Main2000: 64.20% / HardFake: 19.24%（提案 V12: 92.30% / 89.45%）",
    )
    plot_comparison()


if __name__ == "__main__":
    main()
