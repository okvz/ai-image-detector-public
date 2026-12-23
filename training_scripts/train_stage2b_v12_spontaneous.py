# -*- coding: utf-8 -*-
"""Stage 2-B v12: Spontaneous Face-Attention via Background-Swap Augmentation ONLY.

ZERO face-mask supervision! The model is trained ONLY with Real/Fake binary cross-entropy.
During training, background patches are randomly swapped with patches from other images
(including opposite-class images), making background uninformative (zero correlation with label),
so the unsupervised attention layer must spontaneously discover and focus on the face!
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\okvz-\Desktop\HierarchicalStructure\Programs")
import FinalChecker as fc
from ModelSelection import prepare_raw

V10_PATH = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Models\Stage2-B\FaceDetect_v10_commfor_npr_lite.keras")
RUN_DIR = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\Stage2B_v11_FaceFocus_20261208")
OUT_MODEL = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Models\Stage2-B\FaceDetect_v12_bgswap_spontaneous_lite.keras")
OUT_PNG = Path(r"C:\Users\okvz-\.gemini\antigravity\brain\0a414a0a-e3d6-495a-823b-6b3c84a6f76e\scratch\gradcam_v12_spontaneous_qa.png")


def build_commfor_spatial_backbone(v10_model):
    cf = v10_model.get_layer("community_forensics_vit_s16_224")
    norm_out = cf.get_layer("commfor_norm").output
    cls_out = cf.get_layer("commfor_cls_features").output
    patch_seq = L.Cropping1D(cropping=(1, 0), name="commfor_strip_cls")(norm_out)
    patch_map = L.Reshape((14, 14, 384), name="commfor_patch_map_14x14")(patch_seq)
    # Returning [patch_map, cls_out] ensures FinalChecker.find_tap_layer taps `spontaneous_att_map`!
    backbone = keras.Model(cf.input, [patch_map, cls_out], name="commfor224_spatial_backbone")
    backbone.trainable = False
    return backbone


def make_bg_swapped_dataset(pm: np.ndarray, masks: np.ndarray, y: np.ndarray, n_aug_rounds=6, seed=20261208):
    """Create training data where background patches are swapped with opposite-class / random images."""
    rng = np.random.default_rng(seed)
    N = len(y)
    xs = [pm.astype(np.float32)]
    ys = [y.astype(np.float32)]
    real_idx = np.where(y == 0)[0]
    fake_idx = np.where(y == 1)[0]

    for r in range(n_aug_rounds):
        # 70% swap with opposite class background (strongest anti-shortcut signal!), 30% random background
        donor = np.empty(N, dtype=np.int64)
        for i in range(N):
            if rng.random() < 0.7:
                pool = fake_idx if y[i] == 0 else real_idx
            else:
                pool = np.arange(N)
            donor[i] = rng.choice(pool)
        # Soft blend using mask so face stays intact, background comes from donor (+ optional noise)
        m = masks  # (N, 14, 14, 1)
        bg = pm[donor].astype(np.float32)
        if r % 2 == 1:
            bg = bg + rng.normal(0.0, 0.35, size=bg.shape).astype(np.float32)
        swapped = m * pm.astype(np.float32) + (1.0 - m) * bg
        xs.append(swapped)
        ys.append(y.astype(np.float32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def main():
    d_tr = np.load(RUN_DIR / "cache_train_1500.npz")
    d_va = np.load(RUN_DIR / "cache_val_500.npz")
    tr_pm, tr_mask, tr_y = d_tr["patch_maps"], d_tr["face_masks"], d_tr["labels"]
    va_pm, va_mask, va_y = d_va["patch_maps"].astype(np.float32), d_va["face_masks"], d_va["labels"]

    X_tr, y_tr = make_bg_swapped_dataset(tr_pm, tr_mask, tr_y, n_aug_rounds=5)
    print(f"Background-swapped train set: {X_tr.shape} (ZERO mask loss!)", flush=True)

    v10 = tf.keras.models.load_model(V10_PATH, compile=False, safe_mode=False)
    w_nat, b_nat = v10.get_layer("community_forensics_vit_s16_224").get_layer("commfor_native_head").get_weights()

    # Purely unsupervised attention pooling head (trained ONLY with BCE on Real/Fake!)
    tf.keras.utils.set_random_seed(42)
    inp_pm = keras.Input((14, 14, 384), dtype="float32")
    a = L.Conv2D(32, 3, padding="same", activation="gelu", kernel_regularizer=keras.regularizers.l2(1e-3), name="spont_att_h")(inp_pm)
    a = L.Dropout(0.25)(a)
    att_map = L.Conv2D(1, 1, padding="same", activation="sigmoid", name="spont_att_mask")(a)
    weighted = L.Multiply(name="spontaneous_att_map")([inp_pm, att_map])
    pooled = L.GlobalAveragePooling2D(name="spont_gap")(weighted)
    head_dense = L.Dense(1, kernel_regularizer=keras.regularizers.l2(0.05), name="spont_forensic_head")
    logit = head_dense(pooled)
    prob = L.Activation("sigmoid", name="fake_probability")(logit)
    head_dense.set_weights([w_nat * 2.0, b_nat])

    head_model = keras.Model(inp_pm, prob, name="spontaneous_head")
    head_model.compile(
        optimizer=keras.optimizers.Adam(1.5e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    head_model.fit(
        X_tr, y_tr,
        validation_data=(va_pm, va_y.astype(np.float32)),
        epochs=25, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    )

    # Check whether attention SPONTANEOUSLY learned Face > Background on val!
    att_extractor = keras.Model(inp_pm, att_map)
    va_att = att_extractor.predict(va_pm, batch_size=64, verbose=0)
    fg_mean = float(np.mean(va_att[va_mask > 0.8]))
    bg_mean = float(np.mean(va_att[va_mask < 0.1]))
    va_probs = head_model.predict(va_pm, batch_size=64, verbose=0)[:, 0]
    va_preds = (va_probs >= 0.5).astype(int)
    va_acc = float(np.mean(va_preds == va_y))
    va_r = float(np.mean(va_preds[va_y == 0] == 0))
    va_f = float(np.mean(va_preds[va_y == 1] == 1))
    print(f"SPONTANEOUS ATT Val: Face_mean={fg_mean:.3f} vs Background_mean={bg_mean:.3f} (ratio={fg_mean/(bg_mean+1e-6):.2f}x)", flush=True)
    print(f"SPONTANEOUS Val Acc={va_acc*100:.2f}% (Real={va_r*100:.1f}% / Fake={va_f*100:.1f}%)", flush=True)

    # Assemble standalone Keras 3 model
    backbone = build_commfor_spatial_backbone(v10)
    inp = keras.Input((224, 224, 3), dtype="float32", name="raw_rgb")
    pm_t, _ = backbone(inp)
    ah_l = L.Conv2D(32, 3, padding="same", activation="gelu", name="spont_att_h")
    am_l = L.Conv2D(1, 1, padding="same", activation="sigmoid", name="spont_att_mask")
    ah = ah_l(pm_t)
    am = am_l(ah)
    ah_l.set_weights(head_model.get_layer("spont_att_h").get_weights())
    am_l.set_weights(head_model.get_layer("spont_att_mask").get_weights())

    wmap = L.Multiply(name="spontaneous_att_map")([pm_t, am])
    gap = L.GlobalAveragePooling2D(name="spont_gap")(wmap)
    hd_l = L.Dense(1, name="spont_forensic_head")
    out_p = L.Activation("sigmoid", name="fake_probability")(hd_l(gap))
    hd_l.set_weights(head_model.get_layer("spont_forensic_head").get_weights())

    full_model = keras.Model(inp, out_p, name="face_detector_v12_bgswap_spontaneous_lite")
    full_model.save(OUT_MODEL, include_optimizer=False)
    sha = hashlib.sha256(OUT_MODEL.read_bytes()).hexdigest()
    OUT_MODEL.with_suffix(".inference.json").write_text(json.dumps({
        "method": "center_256", "class_names": ["real", "fake"], "scale": 1.0, "threshold": 0.5
    }, indent=2), encoding="utf-8")
    print(f"EXPORTED: {OUT_MODEL.name} ({OUT_MODEL.stat().st_size/1048576:.2f} MiB, sha={sha})", flush=True)

    # Immediate 6-image Grad-CAM Visual QA!
    m = fc.load_keras_model(OUT_MODEL)
    gc = fc.GradCam(m, "Stage 2-B v12 (spontaneous)")
    img_dir = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Test_data\image")
    samples = [
        ("AIgenIMAGE.jpg", "Fake"), ("Nikaidou.jpg", "Real"), ("AIhuman.jpg", "Fake"),
        ("Abe.jpg", "Real"), ("AIwoman.jpg", "Fake"), ("Real_man.png", "Real"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0))
    for ax, (fname, true_lbl) in zip(axes.flat, samples):
        rgb = fc.load_rgb(img_dir / fname, apply_exif=True)
        x = prepare_raw(rgb, 224)
        disp = np.clip(np.rint(x[0]), 0, 255).astype(np.uint8)
        sf = float(m(x, training=False)[0, 0])
        is_fake = sf >= 0.5
        hm = gc(x, is_fake)
        overlay = fc.overlay_heatmap(disp, hm)
        pred_lbl = "FAKE" if is_fake else "REAL"
        print(f"  {fname:<16} (true={true_lbl}) -> {pred_lbl:<4} | Real={(1-sf)*100:5.1f}% / Fake={sf*100:5.1f}%", flush=True)
        ax.imshow(overlay)
        ax.set_title(f"{fname} (True: {true_lbl})\nPred: {pred_lbl} | Real {(1-sf)*100:.1f}% / Fake {sf*100:.1f}%", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{OUT_MODEL.name} — Spontaneous Attention (ZERO Mask Loss) Grad-CAM QA", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)
    print("SAVED_QA_PNG:", OUT_PNG, flush=True)


if __name__ == "__main__":
    main()
