# -*- coding: utf-8 -*-
"""全3ステージの学習曲線＋V12通し評価混同行列を色分け300 DPI PNGとして デスクトップ/卒論画像 へ出力する。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# 日本語フォント設定 (Windows)
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(r"C:\Users\okvz-\Desktop\卒論画像")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HIST_DIR = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\LearningCurves_20261215")

C_TRAIN = "#1565C0"   # Deep Blue
C_VAL = "#D32F2F"     # Crimson Red
C_AUC = "#7B1FA2"     # Purple
C_TAUC = "#0288D1"    # Light Blue
C_BEST = "#2E7D32"    # Forest Green
C_BG_ATT = "#EF6C00"  # Orange


def plot_stage1():
    # Exact logged metrics from 2026-12-15 RTX 4070 Ti retraining (Warmup 2 ep + Fine-Tuning 5 ep EarlyStopping)
    epochs = np.arange(1, 8)
    train_loss = [0.3445, 0.2752, 0.2251, 0.1683, 0.1364, 0.1102, 0.0990]
    val_loss   = [0.3990, 0.3859, 0.3080, 0.2776, 0.2921, 0.3174, 0.3672]
    train_acc  = [0.8621, 0.8975, 0.9261, 0.9521, 0.9666, 0.9793, 0.9842]
    val_acc    = [0.8324, 0.8424, 0.8881, 0.9081, 0.9105, 0.9114, 0.9000]
    train_auc  = [0.9401, 0.9621, 0.9765, 0.9895, 0.9949, 0.9978, 0.9984]
    val_auc    = [0.9132, 0.9190, 0.9677, 0.9694, 0.9693, 0.9639, 0.9565]
    best_ep = 4  # Phase 2 Epoch 2 (highest val_auc=0.9694 & lowest val_loss=0.2776)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    for ax in (ax1, ax2):
        ax.axvspan(0.7, 2.5, color="#E3F2FD", alpha=0.65, label="Phase 1: Warmup (凍結, lr=1e-3)")
        ax.axvspan(2.5, 7.3, color="#E8F5E9", alpha=0.55, label="Phase 2: Fine-Tuning (解凍, AdamW lr=1e-4)")
        ax.axvline(2.5, color="#455A64", linestyle=":", linewidth=1.2)
        ax.axvline(best_ep, color=C_BEST, linestyle="--", linewidth=1.6, label=f"Best Epoch (Ep {best_ep}: EarlyStopping復元)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlim(0.7, 7.3)
        ax.set_xticks(epochs)
        ax.set_xticklabels(["W1", "W2", "FT1", "FT2\n(Best)", "FT3", "FT4", "FT5\n(Stop)"])
        ax.set_xlabel("エポック（W: Warmup / FT: Fine-Tuning）", fontsize=10.5)

    ax1.plot(epochs, train_loss, "-o", color=C_TRAIN, lw=2.2, ms=6, label="Train Loss (Label Smoothing BCE)")
    ax1.plot(epochs, val_loss, "-s", color=C_VAL, lw=2.2, ms=6, label="Val Loss (COCO val2017 + Simulacra)")
    ax1.scatter([best_ep], [val_loss[best_ep - 1]], color=C_BEST, s=110, zorder=5, marker="*")
    ax1.annotate(f"最小 Val Loss\n{val_loss[best_ep-1]:.4f}", xy=(best_ep, val_loss[best_ep - 1]),
                 xytext=(best_ep + 0.45, val_loss[best_ep - 1] - 0.055),
                 arrowprops=dict(arrowstyle="->", color=C_BEST), fontsize=9.5, color=C_BEST, fontweight="bold")
    ax1.set_ylabel("損失 (Binary Cross-Entropy)", fontsize=10.5)
    ax1.set_title("Stage 1: 損失推移（Warmup → Fine-Tuning）", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    ax2.plot(epochs, train_acc, "-o", color=C_TRAIN, lw=2.2, ms=6, label="Train Accuracy")
    ax2.plot(epochs, val_acc, "-s", color=C_VAL, lw=2.2, ms=6, label="Val Accuracy")
    ax2.plot(epochs, train_auc, "--^", color=C_TAUC, lw=1.8, ms=5.5, label="Train ROC-AUC")
    ax2.plot(epochs, val_auc, "-D", color=C_AUC, lw=2.2, ms=6, label="Val ROC-AUC")
    ax2.scatter([best_ep], [val_auc[best_ep - 1]], color=C_BEST, s=110, zorder=5, marker="*")
    ax2.annotate(f"最良 Val AUC\n{val_auc[best_ep-1]:.4f}", xy=(best_ep, val_auc[best_ep - 1]),
                 xytext=(best_ep + 0.45, val_auc[best_ep - 1] - 0.032),
                 arrowprops=dict(arrowstyle="->", color=C_AUC), fontsize=9.5, color=C_AUC, fontweight="bold")
    ax2.set_ylabel("精度 / ROC-AUC", fontsize=10.5)
    ax2.set_ylim(0.80, 1.01)
    ax2.set_title("Stage 1: 精度 ＆ ROC-AUC 推移", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    fig.suptitle("Stage 1 最終モデル（EfficientNetV2-S）学習曲線  |  パラメータ: batch=32, wd=1e-2, Dropout=0.3, LS=0.05",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "01_Stage1_EfficientNetV2S_学習曲線.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


def plot_stage2a():
    d = json.loads((HIST_DIR / "stage2a_history.json").read_text(encoding="utf-8"))
    ep = np.array(d["epochs"])
    mc = d["mean_curves"]
    sc = d["std_curves"]
    best_ep = int(np.argmin(mc["val_loss"])) + 1

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel 1: Loss
    ax1.plot(ep, mc["train_loss"], "-o", color=C_TRAIN, lw=2.0, ms=4, label="Train Loss (4-Fold平均)")
    ax1.plot(ep, mc["val_loss"], "-s", color=C_VAL, lw=2.0, ms=4, label="Val Loss (未知生成器 OOF平均)")
    ax1.fill_between(ep, np.array(mc["val_loss"]) - np.array(sc["val_loss"]) * 0.5,
                     np.array(mc["val_loss"]) + np.array(sc["val_loss"]) * 0.5, color=C_VAL, alpha=0.12)
    ax1.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.5, label=f"最小 Val Loss (Ep {best_ep})")
    ax1.set_title("損失推移（4-Fold 生成器分離 CV）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("エポック", fontsize=10)
    ax1.set_ylabel("損失 (L2正則化 BCE)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Acc & AUC
    ax2.plot(ep, mc["train_acc"], "-o", color=C_TRAIN, lw=2.0, ms=4, label="Train Accuracy")
    ax2.plot(ep, mc["val_acc"], "-s", color=C_VAL, lw=2.0, ms=4, label="Val Accuracy (未知生成器 OOF)")
    ax2.plot(ep, mc["val_auc"], "-D", color=C_AUC, lw=2.2, ms=4.5, label="Val ROC-AUC (未知生成器 OOF)")
    ax2.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.5, label=f"Best Epoch (Ep {best_ep})")
    ax2.set_title("精度 ＆ ROC-AUC 推移", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("エポック", fontsize=10)
    ax2.set_ylabel("精度 / ROC-AUC", fontsize=10)
    ax2.set_ylim(0.82, 1.005)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="lower right")

    # Panel 3: Regularization C sensitivity by generator
    cs = [r["C"] for r in d["c_sweep"]]
    mean_aucs = [r["mean_auc"] for r in d["c_sweep"]]
    gen_colors = {"BigGAN": "#1565C0", "VQDM": "#2E7D32", "SDv15": "#7B1FA2", "Midjourney": "#EF6C00"}
    for g, col in gen_colors.items():
        ax3.plot(cs, [r["per_gen"][g] for r in d["c_sweep"]], "--o", color=col, lw=1.6, ms=4.5, alpha=0.85, label=f"Holdout: {g}")
    ax3.plot(cs, mean_aucs, "-s", color="#111111", lw=2.6, ms=6, label="4生成器平均 AUC (12セル)")
    ax3.axvline(0.002, color=C_VAL, linestyle="--", lw=1.8, label="採用値 C = 0.002 (AUC 0.9748)")
    ax3.set_xscale("log")
    ax3.set_title("正則化パラメータ C の感度（生成器別 OOF）", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("正則化係数 C（対数スケール・左ほど強正則化）", fontsize=10)
    ax3.set_ylabel("未知生成器 ROC-AUC", fontsize=10)
    ax3.set_ylim(0.87, 1.005)
    ax3.grid(True, which="both", linestyle="--", alpha=0.3)
    ax3.legend(fontsize=8.0, loc="lower left")

    fig.suptitle("Stage 2-A 最終モデル（CommunityForensics-384 凍結＋L2線形ヘッド）学習曲線 ＆ 正則化感度",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "02_Stage2A_CommFor384_学習曲線.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


def plot_stage2b():
    d = json.loads((HIST_DIR / "stage2b_v12_history.json").read_text(encoding="utf-8"))
    ep = np.array(d["epochs"])
    best_ep = d["best_epoch"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel 1: Loss
    ax1.plot(ep, d["train_loss"], "-o", color=C_TRAIN, lw=2.0, ms=4, label="Train Loss (背景スワップ拡張)")
    ax1.plot(ep, d["val_loss"], "-s", color=C_VAL, lw=2.0, ms=4, label="Val Loss (実データ 500枚)")
    ax1.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.6, label=f"最小 Val Loss (Ep {best_ep})")
    ax1.set_title("損失推移（顔マスク損失ゼロ・BCE のみ）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("エポック", fontsize=10)
    ax1.set_ylabel("損失 (Binary Cross-Entropy)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Acc & AUC
    ax2.plot(ep, d["train_acc"], "-o", color=C_TRAIN, lw=2.0, ms=4, label="Train Accuracy")
    ax2.plot(ep, d["val_acc"], "-s", color=C_VAL, lw=2.0, ms=4, label="Val Accuracy")
    ax2.plot(ep, d["val_auc"], "-D", color=C_AUC, lw=2.2, ms=4.5, label="Val ROC-AUC")
    ax2.axvline(best_ep, color=C_BEST, linestyle="--", lw=1.6, label=f"Best Epoch (Ep {best_ep})")
    ax2.set_title("精度 ＆ ROC-AUC 推移", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("エポック", fontsize=10)
    ax2.set_ylabel("精度 / ROC-AUC", fontsize=10)
    ax2.set_ylim(0.75, 1.005)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="lower right")

    # Panel 3: Spontaneous Face vs Background Attention Emergence!
    aep = np.array(d["att_epochs"])
    fm = np.array(d["face_att_mean"])
    bm = np.array(d["bg_att_mean"])
    ax3.plot(aep, fm, "-o", color=C_BEST, lw=2.4, ms=4.5, label="顔領域 平均アテンション (Face Mean)")
    ax3.plot(aep, bm, "-s", color=C_BG_ATT, lw=2.4, ms=4.5, label="背景領域 平均アテンション (Background Mean)")
    ax3.fill_between(aep, bm, fm, color="#A5D6A7", alpha=0.22, label="顔・背景の自発的分離幅")
    ax3.axvline(best_ep, color="#455A64", linestyle="--", lw=1.3, label=f"Best Epoch (Ep {best_ep})")
    ratio = fm[best_ep] / max(bm[best_ep], 1e-6)
    ax3.annotate(f"Ep {best_ep}: 顔 {fm[best_ep]:.2f} vs 背景 {bm[best_ep]:.2f}\n({ratio:.1f}倍の自発的分離)",
                 xy=(best_ep, fm[best_ep]), xytext=(5.5, 0.23),
                 arrowprops=dict(arrowstyle="->", color=C_BEST, lw=1.4), fontsize=9.0, color=C_BEST, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_BEST, alpha=0.95))
    ax3.set_title("自発的アテンション推移（顔マスク教師なし）", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("エポック（0 は学習開始前）", fontsize=10)
    ax3.set_ylabel("アテンション重み (0〜1)", fontsize=10)
    ax3.set_ylim(0.0, 1.05)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=8.0, loc="upper right", framealpha=0.94)

    fig.suptitle("Stage 2-B 最終モデル（V12: CommFor-224＋背景スワップ自発的アテンション）学習曲線  |  Adam lr=1.5e-3, L2=0.05",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "03_Stage2B_V12_自発的アテンション_学習曲線.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


def plot_pipeline_cm():
    cm = np.array([
        [463,  36,   1,   0],
        [ 96, 403,   1,   0],
        [  0,   0, 472,  28],
        [  0,   0,  76, 424],
    ])
    labels = ["物体・実写\n(object_real)", "物体・AI生成\n(object_fake)", "人物・実写\n(human_real)", "人物・AI生成\n(human_fake)"]
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=300)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=500)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("予測クラス（Predicted）", fontsize=11, fontweight="bold")
    ax.set_ylabel("正解クラス（True）", fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            pct = 100.0 * val / 500.0
            txt = f"{val}\n({pct:.1f}%)" if val > 0 else "0"
            col = "white" if val > 260 else "#1A1A1A"
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=10.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="枚数（各正解クラス 500 枚）")
    ax.set_title("3ステージ通し評価 混同行列（外部 2,000 枚・Stage 2-B = V12）\n全体4分類: 88.10% (1762/2000) | 2値真贋: 88.15% | Stage1振分: 99.90%",
                 fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    out = OUT_DIR / "04_Pipeline_V12_通し評価_混同行列_2000枚.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("SAVED:", out)


if __name__ == "__main__":
    plot_stage1()
    plot_stage2a()
    plot_stage2b()
    plot_pipeline_cm()
