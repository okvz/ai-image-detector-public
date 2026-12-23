# -*- coding: utf-8 -*-
"""Stage 2-A (CommFor-384 + L2-regularized head) 再学習 & 学習曲線履歴ログ生成。
既存モデルは一切上書きせず、runs/LearningCurves_20261215/stage2a_history.json に出力する。
"""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import keras
from keras import layers as L

DATA_ROOT = Path("/home/okvz/HierarchicalStructure/TrainingData/Stage2-A/ObjectDetect_v2_20261204")
RUN_DIR = Path("/home/okvz/HierarchicalStructure/runs/Stage2A_v2_20261204")
OUT_DIR = Path("/home/okvz/HierarchicalStructure/runs/LearningCurves_20261215")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    rows = list(csv.DictReader((DATA_ROOT / "metadata.csv").open(encoding="utf-8")))
    y_base = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    sources = np.array([r["source"] for r in rows])
    n = len(rows)

    d3 = np.load(RUN_DIR / "features_v3_native224_and_384.npz")
    c384_e, c384_l = d3["c384_e"], d3["c384_l"]

    fake_gens = ["BigGAN", "VQDM", "Midjourney", "SDv15"]
    fold_id = np.full(n, -1, dtype=np.int64)
    for fi, g in enumerate(fake_gens):
        fold_id[sources == g] = fi
    for rs in ("coco_real", "imagenet_train_real"):
        for k, idx in enumerate(np.where(sources == rs)[0]):
            fold_id[idx] = k % 4

    def make_weights(mask):
        w = np.zeros(np.sum(mask), dtype=np.float64)
        src_sub, y_sub = sources[mask], y_base[mask]
        for cls_val in (0, 1):
            cls_srcs = sorted(set(src_sub[y_sub == cls_val]))
            for s in cls_srcs:
                m_s = src_sub == s
                w[m_s] = 0.5 / (len(cls_srcs) * np.sum(m_s))
        w *= len(w) / np.sum(w)
        return w

    # 1. C-sweep across 4-Fold Generator-Holdout CV (12 cells)
    c_grid = [0.0001, 0.0003, 0.001, 0.002, 0.005, 0.01, 0.03, 0.1, 0.5]
    c_sweep = []
    for C in c_grid:
        per_gen = {}
        aucs = []
        for f, g in enumerate(fake_gens):
            tr, va = (fold_id != f), (fold_id == f)
            X_tr = np.concatenate([np.concatenate([c384_l[vi, tr], c384_e[vi, tr]], axis=1) for vi in range(3)], axis=0)
            y_tr = np.concatenate([y_base[tr] for _ in range(3)], axis=0)
            sw_tr = np.concatenate([make_weights(tr) for _ in range(3)], axis=0)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(sc.transform(X_tr), y_tr, sample_weight=sw_tr)
            g_aucs = []
            for vi in range(3):
                s = clf.decision_function(sc.transform(np.concatenate([c384_l[vi, va], c384_e[vi, va]], axis=1)))
                g_aucs.append(float(roc_auc_score(y_base[va], s)))
            per_gen[g] = float(np.mean(g_aucs))
            aucs.extend(g_aucs)
        c_sweep.append({"C": C, "mean_auc": float(np.mean(aucs)), "per_gen": per_gen})
        print(f"C={C:<7} | mean_AUC={np.mean(aucs):.4f} | { {k: round(v,4) for k,v in per_gen.items()} }", flush=True)

    # 2. Epoch-by-epoch training curve (4-fold average) for L2-regularized binary cross-entropy head (C=0.002 equivalent)
    # In sklearn: loss = 0.5*||w||^2 + C * sum(sw * bce) -> mean loss = bce + (1/(2*N*C))*||w||^2
    epochs = 25
    fold_curves = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}
    for f in range(4):
        tr, va = (fold_id != f), (fold_id == f)
        X_tr = np.concatenate([np.concatenate([c384_l[vi, tr], c384_e[vi, tr]], axis=1) for vi in range(3)], axis=0)
        y_tr = np.concatenate([y_base[tr] for _ in range(3)], axis=0).astype(np.float32)
        sw_tr = np.concatenate([make_weights(tr) for _ in range(3)], axis=0).astype(np.float32)
        X_va = np.concatenate([np.concatenate([c384_l[vi, va], c384_e[vi, va]], axis=1) for vi in range(3)], axis=0)
        y_va = np.concatenate([y_base[va] for _ in range(3)], axis=0).astype(np.float32)

        sc = StandardScaler().fit(X_tr)
        X_tr_s = sc.transform(X_tr).astype(np.float32)
        X_va_s = sc.transform(X_va).astype(np.float32)

        l2_coef = float(1.0 / (2.0 * len(X_tr_s) * 0.002))
        tf.keras.utils.set_random_seed(42 + f)
        inp = keras.Input((385,), dtype="float32")
        out = L.Dense(1, activation="sigmoid", kernel_regularizer=keras.regularizers.l2(l2_coef))(inp)
        m = keras.Model(inp, out)
        m.compile(
            optimizer=keras.optimizers.Adam(learning_rate=5e-3),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )
        hist = m.fit(
            X_tr_s, y_tr, sample_weight=sw_tr,
            validation_data=(X_va_s, y_va),
            epochs=epochs, batch_size=256, verbose=0,
        ).history
        fold_curves["train_loss"].append(hist["loss"])
        fold_curves["val_loss"].append(hist["val_loss"])
        fold_curves["train_acc"].append(hist["accuracy"])
        fold_curves["val_acc"].append(hist["val_accuracy"])
        fold_curves["val_auc"].append(hist["val_auc"])
        print(f"  Fold {f} done: final val_loss={hist['val_loss'][-1]:.4f}, val_auc={hist['val_auc'][-1]:.4f}", flush=True)

    mean_curves = {k: np.mean(v, axis=0).tolist() for k, v in fold_curves.items()}
    std_curves = {k: np.std(v, axis=0).tolist() for k, v in fold_curves.items()}

    out_json = OUT_DIR / "stage2a_history.json"
    out_json.write_text(json.dumps({
        "epochs": list(range(1, epochs + 1)),
        "mean_curves": mean_curves,
        "std_curves": std_curves,
        "c_sweep": c_sweep,
        "chosen_C": 0.002,
    }, indent=2), encoding="utf-8")
    print("SAVED:", out_json, flush=True)


if __name__ == "__main__":
    main()
