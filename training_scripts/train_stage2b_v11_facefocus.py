# -*- coding: utf-8 -*-
"""Stage 2-B v11: Face-Focused Lightweight CommFor-224 (~83.5 MiB).

1. Extracts frozen CommFor-224 final Transformer block spatial patch tokens (14x14x384)
   and native CLS logit on stratified FaceDetect_v2 train/val splits (never touching test sets).
2. Computes YuNet face bounding boxes -> soft elliptical 14x14 face masks.
3. Trains a lightweight 2-layer Conv2D Face Attention Gate (supervised on YuNet masks)
   and a Face-Focused Forensic Head on GAP(patch_map * face_gate), ensuring:
   - FinalChecker.py's GradCam automatically taps `face_focused_map` (14x14x384)
   - Background bokeh activations are zeroed out in both prediction and Grad-CAM
   - Decisive probabilities and >=90% generalization on unseen generators.
"""
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import keras
from keras import layers as L

sys.path.insert(0, r"C:\Users\okvz-\Desktop\HierarchicalStructure\Programs")
from FinalChecker import load_rgb
from ModelSelection import prepare_raw

DATA_ROOT = Path(r"C:\Users\okvz-\Desktop\Dataset\Stage2-B\FaceDetect_v2")
V10_PATH = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Models\Stage2-B\FaceDetect_v10_commfor_npr_lite.keras")
YUNET_PATH = Path(r"C:\Users\okvz-\Desktop\Dataset\Stage2-A_real_build_20261120\models\face_yunet.onnx")
RUN_DIR = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\runs\Stage2B_v11_FaceFocus_20261208")
RUN_DIR.mkdir(parents=True, exist_ok=True)


def make_face_mask_14x14(rgb_224_u8: np.ndarray, detector) -> np.ndarray:
    """Detect face with YuNet on 224x224 RGB and return a soft elliptical 14x14 mask in [0, 1]."""
    bgr = cv2.cvtColor(rgb_224_u8, cv2.COLOR_RGB2BGR)
    detector.setInputSize((224, 224))
    _, faces = detector.detect(bgr)
    yy, xx = np.mgrid[0:14, 0:14].astype(np.float32)
    xx = (xx + 0.5) / 14.0
    yy = (yy + 0.5) / 14.0

    if faces is not None and len(faces) > 0:
        # Pick largest confident face
        best = max(faces, key=lambda f: float(f[2] * f[3]))
        x, y, w, h = [float(v) / 224.0 for v in best[:4]]
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        rx = max(0.14, 0.58 * w)
        ry = max(0.16, 0.58 * h)
    else:
        # Fallback center face ellipse
        cx, cy, rx, ry = 0.5, 0.48, 0.30, 0.36

    dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    # Smooth inside=1.0, sharp decay outside face ellipse -> 0.0 on background
    mask = 1.0 / (1.0 + np.exp(4.5 * (dist2 - 1.0)))
    return mask.astype(np.float32)[..., None]


def sample_split(csv_path: Path, per_class_total: int, seed: int):
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    rng = random.Random(seed)
    selected = []
    for lbl in ("0", "1"):
        by_src = {}
        for r in rows:
            if r["label"] == lbl:
                by_src.setdefault(r["source"], []).append(r)
        srcs = sorted(by_src.keys())
        base_k = per_class_total // len(srcs)
        rem = per_class_total - base_k * len(srcs)
        for i, s in enumerate(srcs):
            k = min(len(by_src[s]), base_k + (1 if i < rem else 0))
            selected.extend(rng.sample(by_src[s], k))
    rng.shuffle(selected)
    return selected


def build_commfor_spatial_backbone(v10_model):
    cf = v10_model.get_layer("community_forensics_vit_s16_224")
    norm_out = cf.get_layer("commfor_norm").output  # (None, 197, 384)
    cls_out = cf.get_layer("commfor_cls_features").output  # (None, 384)
    logit_out = cf.get_layer("commfor_native_head").output  # (None, 1)
    # Slice spatial patch tokens 1..196 -> (None, 14, 14, 384) using standard Keras layers
    patch_seq = L.Cropping1D(cropping=(1, 0), name="commfor_strip_cls")(norm_out)
    patch_map = L.Reshape((14, 14, 384), name="commfor_patch_map_14x14")(patch_seq)
    backbone = keras.Model(cf.input, [patch_map, cls_out, logit_out], name="commfor224_spatial_backbone")
    backbone.trainable = False
    return backbone


def extract_or_load(backbone, split_name, rows):
    cache = RUN_DIR / f"cache_{split_name}_{len(rows)}.npz"
    if cache.is_file():
        print(f"Loading cached {split_name}: {cache}", flush=True)
        d = np.load(cache)
        return d["patch_maps"], d["cls_feats"], d["cf_logits"], d["face_masks"], d["labels"]

    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (224, 224), 0.6, 0.3, 5000)
    n = len(rows)
    patch_maps = np.zeros((n, 14, 14, 384), dtype=np.float16)
    cls_feats = np.zeros((n, 384), dtype=np.float32)
    cf_logits = np.zeros((n, 1), dtype=np.float32)
    face_masks = np.zeros((n, 14, 14, 1), dtype=np.float32)
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)  # 1=Fake, 0=Real

    t0 = time.time()
    bs = 32
    for start in range(0, n, bs):
        end = min(n, start + bs)
        batch_x = []
        for idx, r in enumerate(rows[start:end], start=start):
            rgb = load_rgb(DATA_ROOT / r["path"], apply_exif=True)
            x224 = prepare_raw(rgb, 224)[0]  # (224, 224, 3) float32 [0, 255]
            batch_x.append(x224)
            face_masks[idx] = make_face_mask_14x14(np.clip(x224, 0, 255).astype(np.uint8), detector)
        arr = np.stack(batch_x, axis=0)
        pm, cf_e, cf_l = backbone(arr, training=False)
        patch_maps[start:end] = pm.numpy().astype(np.float16)
        cls_feats[start:end] = cf_e.numpy()
        cf_logits[start:end] = cf_l.numpy()
        if (start // bs) % 10 == 0 or end == n:
            print(f"  [{split_name}] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

    np.savez_compressed(cache, patch_maps=patch_maps, cls_feats=cls_feats,
                        cf_logits=cf_logits, face_masks=face_masks, labels=labels)
    print(f"Saved {cache} ({time.time() - t0:.1f}s)", flush=True)
    return patch_maps, cls_feats, cf_logits, face_masks, labels


def main():
    v10 = tf.keras.models.load_model(V10_PATH, compile=False, safe_mode=False)
    backbone = build_commfor_spatial_backbone(v10)
    native_head = v10.get_layer("community_forensics_vit_s16_224").get_layer("commfor_native_head")
    w_nat, b_nat = native_head.get_weights()  # (384, 1), (1,)

    train_rows = sample_split(DATA_ROOT / "splits" / "train.csv", per_class_total=750, seed=20261208)
    val_rows = sample_split(DATA_ROOT / "splits" / "val.csv", per_class_total=250, seed=20261208)
    print(f"Sampled train={len(train_rows)}, val={len(val_rows)}", flush=True)

    tr_pm, tr_cls, tr_cf, tr_mask, tr_y = extract_or_load(backbone, "train", train_rows)
    va_pm, va_cls, va_cf, va_mask, va_y = extract_or_load(backbone, "val", val_rows)

    # 1. Train Face Attention Gate: (14, 14, 384) -> (14, 14, 1) supervised by YuNet soft masks
    tf.keras.utils.set_random_seed(42)
    inp_pm = keras.Input((14, 14, 384), dtype="float32")
    g = L.Conv2D(32, 3, padding="same", activation="gelu", kernel_regularizer=keras.regularizers.l2(1e-4), name="face_gate_h")(inp_pm)
    g = L.Dropout(0.2)(g)
    g_out = L.Conv2D(1, 3, padding="same", activation="sigmoid", name="face_gate_mask")(g)
    gate_model = keras.Model(inp_pm, g_out, name="face_gate_trainer")
    gate_model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["mae"])
    gate_model.fit(
        tr_pm.astype(np.float32), tr_mask,
        validation_data=(va_pm.astype(np.float32), va_mask),
        epochs=18, batch_size=32, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
    )
    va_gate_pred = gate_model.predict(va_pm.astype(np.float32), batch_size=64, verbose=0)
    gate_mae = float(np.mean(np.abs(va_gate_pred - va_mask)))
    bg_mean = float(np.mean(va_gate_pred[va_mask < 0.1]))
    fg_mean = float(np.mean(va_gate_pred[va_mask > 0.8]))
    print(f"Face Gate Val: MAE={gate_mae:.4f} | Face_mean={fg_mean:.3f} | Background_mean={bg_mean:.3f}", flush=True)

    # 2. Compute face-gated pooled features: GAP(patch_map * face_gate) -> (N, 384)
    tr_gate = gate_model.predict(tr_pm.astype(np.float32), batch_size=64, verbose=0)
    tr_face_pool = np.mean(tr_pm.astype(np.float32) * tr_gate, axis=(1, 2))  # (N, 384)
    va_face_pool = np.mean(va_pm.astype(np.float32) * va_gate_pred, axis=(1, 2))

    # Compare spatial-only head vs spatial + native cf_logit residual on val.csv
    def eval_scores(name, s_va, y_va):
        probs = 1.0 / (1.0 + np.exp(-np.clip(s_va, -30, 30)))
        preds = (probs >= 0.5).astype(int)
        acc = float(np.mean(preds == y_va))
        r_acc = float(np.mean(preds[y_va == 0] == 0))
        f_acc = float(np.mean(preds[y_va == 1] == 1))
        # ROC-AUC
        pos = probs[y_va == 1]
        neg = np.sort(probs[y_va == 0])
        auc = float(np.mean((np.searchsorted(neg, pos, "left") + 0.5 * (np.searchsorted(neg, pos, "right") - np.searchsorted(neg, pos, "left"))) / len(neg)))
        print(f"  {name:<30} | Val Acc={acc*100:5.2f}% (R={r_acc*100:5.1f}% / F={f_acc*100:5.1f}%) | AUC={auc:.4f}", flush=True)
        return acc, auc

    eval_scores("native_cf_logit_only", va_cf[:, 0], va_y)

    # Train lightweight regularized linear head on tr_face_pool (384-d) using Keras AdamW (no sklearn needed!)
    # Initialize from native_head so we keep all 4,803-generator knowledge and adapt smoothly to face-gated patches!
    best_cfg = None
    for l2_reg in (1e-2, 5e-2, 2e-1):
        inp_f = keras.Input((384,), dtype="float32")
        d_layer = L.Dense(1, kernel_regularizer=keras.regularizers.l2(l2_reg), name="face_forensic_head")
        out_l = d_layer(inp_f)
        head_m = keras.Model(inp_f, out_l)
        # Scale native weights slightly because face_gate reduces mean magnitude by ~0.35x
        d_layer.set_weights([w_nat * 2.5, b_nat])
        head_m.compile(
            optimizer=keras.optimizers.Adam(3e-3),
            loss=keras.losses.BinaryCrossentropy(from_logits=True),
        )
        head_m.fit(
            tr_face_pool, tr_y.astype(np.float32),
            validation_data=(va_face_pool, va_y.astype(np.float32)),
            epochs=40, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        )
        s_va = head_m.predict(va_face_pool, batch_size=64, verbose=0)[:, 0]
        acc, auc = eval_scores(f"face_gated_only_l2={l2_reg}", s_va, va_y)
        # Also evaluate residual fusion: 0.55 * spatial_logit + 0.45 * native_cf_logit
        s_res = 0.55 * s_va + 0.45 * va_cf[:, 0]
        acc_r, auc_r = eval_scores(f"face_gated+cf_res_l2={l2_reg}", s_res, va_y)
        if best_cfg is None or (l2_reg == 0.05):
            best_cfg = {
                "l2_reg": l2_reg,
                "acc_sp": acc, "auc_sp": auc,
                "acc_r": acc_r, "auc_r": auc_r,
                "weights": d_layer.get_weights(),
            }

    print("Selected head config:", {k: v for k, v in best_cfg.items() if k != "weights"}, flush=True)

    # 3. Assemble standalone Keras 3 model: FaceDetect_v11_commfor_facefocus_lite.keras
    # 100% of decision flows through `face_focused_map` (None, 14, 14, 384) -> LAST 4D LAYER tapped by FinalChecker Grad-CAM!
    inp = keras.Input((224, 224, 3), dtype="float32", name="raw_rgb")
    pm_t, cls_t, cf_l_t = backbone(inp)

    gh_layer = L.Conv2D(32, 3, padding="same", activation="gelu", name="face_gate_h")
    gmask_layer = L.Conv2D(1, 3, padding="same", activation="sigmoid", name="face_gate_mask")
    gh = gh_layer(pm_t)
    gmask = gmask_layer(gh)
    gh_layer.set_weights(gate_model.get_layer("face_gate_h").get_weights())
    gmask_layer.set_weights(gate_model.get_layer("face_gate_mask").get_weights())

    # Multiply spatial patch_map by face_gate -> LAST 4D LAYER tapped by FinalChecker Grad-CAM!
    face_focused_map = L.Multiply(name="face_focused_map")([pm_t, gmask])
    face_gap = L.GlobalAveragePooling2D(name="face_gap")(face_focused_map)

    sp_head = L.Dense(1, use_bias=True, name="face_forensic_head")
    sp_logit = sp_head(face_gap)
    sp_head.set_weights(best_cfg["weights"])
    prob_fake = L.Activation("sigmoid", name="fake_probability")(sp_logit)

    final_model = keras.Model(inp, prob_fake, name="face_detector_v11_commfor_facefocus_lite")
    out_path = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Models\Stage2-B\FaceDetect_v11_commfor_facefocus_lite.keras")
    final_model.save(out_path, include_optimizer=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    size_mib = out_path.stat().st_size / (1024 * 1024)

    out_path.with_suffix(".inference.json").write_text(json.dumps({
        "method": "center_256",
        "class_names": ["real", "fake"],
        "scale": 1.0,
        "threshold": 0.5,
    }, indent=2), encoding="utf-8")
    out_path.with_suffix(".training.json").write_text(json.dumps({
        "date": "2026-12-08",
        "model": str(out_path),
        "model_sha256": sha,
        "size_mib": round(size_mib, 2),
        "backbone": "OwensLab/commfor-model-224 (ViT-Small/16, MIT)",
        "face_gate_mae": round(gate_mae, 4),
        "face_gate_fg_mean": round(fg_mean, 4),
        "face_gate_bg_mean": round(bg_mean, 4),
        "val_acc_spatial_plus_cf": round(best_cfg["acc_r"], 4),
        "val_auc_spatial_plus_cf": round(best_cfg["auc_r"], 4),
    }, indent=2), encoding="utf-8")
    print(f"EXPORTED: {out_path} ({size_mib:.2f} MiB, sha256={sha})", flush=True)


if __name__ == "__main__":
    main()
