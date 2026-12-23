# -*- coding: utf-8 -*-
"""Stage 2-B V12 (CommFor-224 + Background-Swap Spontaneous Attention) 再学習 & 学習曲線履歴ログ生成。
既存モデルは上書きせず、runs/LearningCurves_20261215/stage2b_v12_history.json に出力する。
"""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras
from keras import layers as L

V10_PATH = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Models\Stage2-B\FaceDetect_v10_commfor_npr_lite.keras")
CACHE_DIR = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\Stage2B_v11_FaceFocus_20261208")
OUT_DIR = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\LearningCurves_20261215")
OUT_DIR.mkdir(parents=True, exist_ok=True)


class BgSwapSequence(keras.utils.Sequence):
    def __init__(self, pm_f16, masks, y, batch_size=64, repeats=6, seed=20261208):
        super().__init__()
        self.pm = pm_f16
        self.masks = masks
        self.y = y.astype(np.float32)
        self.bs = batch_size
        self.repeats = repeats
        self.N = len(y)
        self.real_idx = np.where(y == 0)[0]
        self.fake_idx = np.where(y == 1)[0]
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(self.N * self.repeats)
        self.on_epoch_end()

    def __len__(self):
        return (len(self.order) + self.bs - 1) // self.bs

    def on_epoch_end(self):
        self.rng.shuffle(self.order)

    def __getitem__(self, idx):
        sl = self.order[idx * self.bs:(idx + 1) * self.bs]
        base_i = sl % self.N
        aug_r = sl // self.N
        x = self.pm[base_i].astype(np.float32)
        y = self.y[base_i]
        m = self.masks[base_i]
        for k in range(len(sl)):
            r = int(aug_r[k])
            if r == 0:
                continue
            pool = (self.fake_idx if y[k] == 0 else self.real_idx) if self.rng.random() < 0.7 else np.arange(self.N)
            d = int(self.rng.choice(pool))
            bg = self.pm[d].astype(np.float32)
            if r % 2 == 1:
                bg += self.rng.standard_normal(size=bg.shape, dtype=np.float32) * np.float32(0.35)
            x[k] = m[k] * x[k] + (1.0 - m[k]) * bg
        return x, y


def main():
    d_tr = np.load(CACHE_DIR / "cache_train_1500.npz")
    d_va = np.load(CACHE_DIR / "cache_val_500.npz")
    tr_pm, tr_mask, tr_y = d_tr["patch_maps"], d_tr["face_masks"], d_tr["labels"]
    va_pm, va_mask, va_y = d_va["patch_maps"].astype(np.float32), d_va["face_masks"], d_va["labels"]

    train_seq = BgSwapSequence(tr_pm, tr_mask, tr_y, batch_size=64, repeats=6)
    v10 = tf.keras.models.load_model(V10_PATH, compile=False, safe_mode=False)
    w_nat, b_nat = v10.get_layer("community_forensics_vit_s16_224").get_layer("commfor_native_head").get_weights()

    tf.keras.utils.set_random_seed(42)
    inp_pm = keras.Input((14, 14, 384), dtype="float32")
    a = L.Conv2D(32, 3, padding="same", activation="gelu", kernel_regularizer=keras.regularizers.l2(1e-3), name="spont_att_h")(inp_pm)
    a = L.Dropout(0.25)(a)
    att_map = L.Conv2D(1, 1, padding="same", activation="sigmoid", name="spont_att_mask")(a)
    weighted = L.Multiply(name="spontaneous_att_map")([inp_pm, att_map])
    pooled = L.GlobalAveragePooling2D(name="spont_gap")(weighted)
    head_dense = L.Dense(1, kernel_regularizer=keras.regularizers.l2(0.05), name="spont_forensic_head")
    prob = L.Activation("sigmoid", name="fake_probability")(head_dense(pooled))
    head_dense.set_weights([w_nat * 2.0, b_nat])

    head_model = keras.Model(inp_pm, prob)
    att_extractor = keras.Model(inp_pm, att_map)

    face_means, bg_means = [], []

    class AttTracker(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            va_att = att_extractor.predict(va_pm, batch_size=64, verbose=0)
            face_means.append(float(np.mean(va_att[va_mask > 0.8])))
            bg_means.append(float(np.mean(va_att[va_mask < 0.1])))

        def on_epoch_end(self, epoch, logs=None):
            va_att = att_extractor.predict(va_pm, batch_size=64, verbose=0)
            face_means.append(float(np.mean(va_att[va_mask > 0.8])))
            bg_means.append(float(np.mean(va_att[va_mask < 0.1])))

    head_model.compile(
        optimizer=keras.optimizers.Adam(1.5e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    hist = head_model.fit(
        train_seq,
        validation_data=(va_pm, va_y.astype(np.float32)),
        epochs=25, verbose=0,
        callbacks=[AttTracker()],
    ).history

    best_ep = int(np.argmin(hist["val_loss"])) + 1
    out_json = OUT_DIR / "stage2b_v12_history.json"
    out_json.write_text(json.dumps({
        "epochs": list(range(1, len(hist["loss"]) + 1)),
        "train_loss": [float(v) for v in hist["loss"]],
        "val_loss": [float(v) for v in hist["val_loss"]],
        "train_acc": [float(v) for v in hist["accuracy"]],
        "val_acc": [float(v) for v in hist["val_accuracy"]],
        "val_auc": [float(v) for v in hist["val_auc"]],
        "att_epochs": list(range(0, len(face_means))),
        "face_att_mean": face_means,
        "bg_att_mean": bg_means,
        "best_epoch": best_ep,
    }, indent=2), encoding="utf-8")
    print(f"SAVED: {out_json} | best_ep={best_ep} | final face={face_means[-1]:.3f}, bg={bg_means[-1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
