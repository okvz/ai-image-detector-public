# -*- coding: utf-8 -*-
"""Stage 2-A v3: Compare Native 1:1 224-crop CommFor-224 vs CommFor-384 (MIT, 84 MiB)
on 10,152-image 4-Fold Generator-Holdout 12-Cell CV, with OOF EER Real/Fake balance calibration.
"""
import csv
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import keras
from keras import layers as L, ops

DATA_ROOT = Path("/home/okvz/HierarchicalStructure/TrainingData/Stage2-A/ObjectDetect_v2_20261204")
V10_PATH = Path("/home/okvz/HierarchicalStructure/runs/Stage2B_loop_20261203_iter9_ultralight/candidates/FaceDetect_v10_commfor_npr_lite.keras")
RUN_DIR = Path("/home/okvz/HierarchicalStructure/runs/Stage2A_v2_20261204")
NPZ_384 = RUN_DIR / "commfor384_weights.npz"

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def build_commfor_384(sd: dict):
    def arr(k):
        return sd[k].astype(np.float32)

    inp = keras.Input((384, 384, 3), dtype="float32", name="raw_rgb_384")
    x = L.Rescaling(1.0 / 255.0, name="cf384_scale")(inp)
    x = L.Normalization(axis=-1, mean=CLIP_MEAN, variance=CLIP_STD ** 2, name="cf384_clip_norm")(x)

    conv = L.Conv2D(384, 16, strides=16, padding="valid", name="cf384_patch_proj")
    x = conv(x)
    conv.set_weights([arr("vit.patch_embed.proj.weight").transpose(2, 3, 1, 0), arr("vit.patch_embed.proj.bias")])
    x = L.Reshape((576, 384), name="cf384_patch_flat")(x)

    cls_emb = L.Embedding(1, 384, name="cf384_cls_emb")
    c = cls_emb(ops.cast(ops.zeros_like(x[:, :1, 0]), "int32"))
    cls_emb.set_weights([arr("vit.cls_token").reshape(1, 384)])
    x = L.Concatenate(axis=1, name="cf384_cat_cls")([c, x])

    pos_emb = L.Embedding(577, 384, name="cf384_pos_emb")
    pos = pos_emb(ops.cast(ops.cumsum(ops.ones_like(x[:, :, 0]), axis=1) - 1, "int32"))
    pos_emb.set_weights([arr("vit.pos_embed").reshape(577, 384)])
    x = L.Add(name="cf384_add_pos")([x, pos])

    for i in range(12):
        p = f"vit.blocks.{i}"
        ln1 = L.LayerNormalization(epsilon=1e-6, name=f"cf384_b{i}_ln1")
        h = ln1(x)
        ln1.set_weights([arr(f"{p}.norm1.weight"), arr(f"{p}.norm1.bias")])

        mha = L.MultiHeadAttention(num_heads=6, key_dim=64, dropout=0.0, name=f"cf384_b{i}_mha")
        a = mha(h, h)
        qkv_w = arr(f"{p}.attn.qkv.weight")
        qkv_b = arr(f"{p}.attn.qkv.bias")
        mha_w = []
        for j in range(3):
            mha_w.append(qkv_w[j * 384:(j + 1) * 384].T.reshape(384, 6, 64))
            mha_w.append(qkv_b[j * 384:(j + 1) * 384].reshape(6, 64))
        mha_w.append(arr(f"{p}.attn.proj.weight").T.reshape(6, 64, 384))
        mha_w.append(arr(f"{p}.attn.proj.bias"))
        mha.set_weights(mha_w)
        x = L.Add(name=f"cf384_b{i}_add1")([x, a])

        ln2 = L.LayerNormalization(epsilon=1e-6, name=f"cf384_b{i}_ln2")
        h = ln2(x)
        ln2.set_weights([arr(f"{p}.norm2.weight"), arr(f"{p}.norm2.bias")])

        fc1 = L.Dense(1536, activation=None, name=f"cf384_b{i}_fc1")
        h = fc1(h)
        fc1.set_weights([arr(f"{p}.mlp.fc1.weight").T, arr(f"{p}.mlp.fc1.bias")])
        h = L.Activation("gelu", name=f"cf384_b{i}_gelu")(h)

        fc2 = L.Dense(384, activation=None, name=f"cf384_b{i}_fc2")
        h = fc2(h)
        fc2.set_weights([arr(f"{p}.mlp.fc2.weight").T, arr(f"{p}.mlp.fc2.bias")])
        x = L.Add(name=f"cf384_b{i}_add2")([x, h])

    ln_f = L.LayerNormalization(epsilon=1e-6, name="cf384_norm")
    x = ln_f(x)
    ln_f.set_weights([arr("vit.norm.weight"), arr("vit.norm.bias")])

    cls_feat = L.Identity(name="cf384_cls_features")(x[:, 0, :])
    head = L.Dense(1, name="cf384_native_head")
    logit = head(cls_feat)
    head.set_weights([arr("vit.head.weight").T, arr("vit.head.bias")])

    return keras.Model(inp, [cls_feat, logit], name="community_forensics_vit_s16_384")


def make_3views_pil(path: Path):
    img = Image.open(path).convert("RGB")  # 256x256
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75, subsampling=2)
    buf.seek(0)
    img_j75 = Image.open(buf).convert("RGB")
    img_r160 = img.resize((160, 160), Image.Resampling.BILINEAR).resize((256, 256), Image.Resampling.BILINEAR)
    return img, img_j75, img_r160


def main():
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    rows = list(csv.DictReader((DATA_ROOT / "metadata.csv").open(encoding="utf-8")))
    y_base = np.array([int(r["label"]) for r in rows], dtype=np.int64)  # 1=Fake, 0=Real
    sources = np.array([r["source"] for r in rows])
    n = len(rows)

    cache_v3 = RUN_DIR / "features_v3_native224_and_384.npz"
    if cache_v3.is_file():
        print("Loading cached v3 features:", cache_v3, flush=True)
        d3 = np.load(cache_v3)
        c224_e, c224_l = d3["c224_e"], d3["c224_l"]
        c384_e, c384_l = d3["c384_e"], d3["c384_l"]
        sd384 = dict(np.load(NPZ_384))
        cf384 = build_commfor_384(sd384)
    else:
        print("Building CommFor-384 and loading CommFor-224...", flush=True)
        sd384 = dict(np.load(NPZ_384))
        cf384 = build_commfor_384(sd384)
        cf384.trainable = False

        v10 = tf.keras.models.load_model(V10_PATH, compile=False, safe_mode=False)
        cf224 = v10.get_layer("community_forensics_vit_s16_224")
        cf224.trainable = False

        c224_e = np.zeros((3, n, 384), dtype=np.float32)
        c224_l = np.zeros((3, n, 1), dtype=np.float32)
        c384_e = np.zeros((3, n, 384), dtype=np.float32)
        c384_l = np.zeros((3, n, 1), dtype=np.float32)

        t0 = time.time()
        bs = 32
        for start in range(0, n, bs):
            end = min(n, start + bs)
            b224 = [[], [], []]
            b384 = [[], [], []]
            for r in rows[start:end]:
                imgs = make_3views_pil(DATA_ROOT / r["file"])
                for vi, im in enumerate(imgs):
                    # Native 1:1 224x224 center crop (zero bilinear blur!)
                    b224[vi].append(np.asarray(im.crop((16, 16, 240, 240)), dtype=np.float32))
                    # 384x384 bilinear (matches EvalChecker image_size=384)
                    b384[vi].append(np.asarray(im.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float32))
            for vi in range(3):
                e2, l2 = cf224(np.stack(b224[vi], axis=0), training=False)
                c224_e[vi, start:end] = e2.numpy()
                c224_l[vi, start:end] = l2.numpy()
                e3, l3 = cf384(np.stack(b384[vi], axis=0), training=False)
                c384_e[vi, start:end] = e3.numpy()
                c384_l[vi, start:end] = l3.numpy()
            if (start // bs) % 50 == 0 or end == n:
                print(f"  Extracted {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

        np.savez_compressed(cache_v3, c224_e=c224_e, c224_l=c224_l, c384_e=c384_e, c384_l=c384_l)
        print(f"Saved {cache_v3} ({time.time() - t0:.1f}s)", flush=True)

    # 4-Fold Generator-Holdout CV (12 cells)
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

    def eval_raw_logit(name, logits_3n1):
        aucs, r_accs, f_accs, b_accs = [], [], [], []
        for f in range(4):
            va = fold_id == f
            yv = y_base[va]
            for vi in range(3):
                s = logits_3n1[vi, va, 0]
                aucs.append(roc_auc_score(yv, s))
                pr = (s >= 0.0).astype(np.int64)
                ra = float(np.mean(pr[yv == 0] == 0))
                fa = float(np.mean(pr[yv == 1] == 1))
                r_accs.append(ra); f_accs.append(fa); b_accs.append(0.5 * (ra + fa))
        print(f"  {name:<34} | AUC={np.mean(aucs):.4f} | BalAcc={np.mean(b_accs)*100:5.2f}% (Real={np.mean(r_accs)*100:5.2f}% / Fake={np.mean(f_accs)*100:5.2f}%)", flush=True)

    def eval_oof_eer(name, feat_builder, C):
        oof = np.zeros((3, n), dtype=np.float64)
        for f in range(4):
            tr, va = (fold_id != f), (fold_id == f)
            X_tr = np.concatenate([feat_builder(vi, tr) for vi in range(3)], axis=0)
            y_tr = np.concatenate([y_base[tr] for _ in range(3)], axis=0)
            sw_tr = np.concatenate([make_weights(tr) for _ in range(3)], axis=0)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(sc.transform(X_tr), y_tr, sample_weight=sw_tr)
            for vi in range(3):
                oof[vi, va] = clf.decision_function(sc.transform(feat_builder(vi, va)))

        best = None
        for t in np.linspace(-3.0, 2.0, 501):
            r_accs, f_accs, b_accs = [], [], []
            for f in range(4):
                va = fold_id == f
                yv = y_base[va]
                for vi in range(3):
                    pr = (oof[vi, va] >= t).astype(np.int64)
                    ra = float(np.mean(pr[yv == 0] == 0))
                    fa = float(np.mean(pr[yv == 1] == 1))
                    r_accs.append(ra); f_accs.append(fa); b_accs.append(0.5 * (ra + fa))
            mr, mf, mb = float(np.mean(r_accs)), float(np.mean(f_accs)), float(np.mean(b_accs))
            gap = abs(mr - mf)
            key = (gap <= 0.015, mb, -gap)
            if best is None or key > best[0]:
                best = (key, t, mr, mf, mb, gap)
        _, t_opt, mr, mf, mb, gap = best
        aucs = [roc_auc_score(y_base[fold_id == f], oof[vi, fold_id == f]) for f in range(4) for vi in range(3)]
        gen_b = {}
        for fi, g in enumerate(fake_gens):
            va = fold_id == fi
            yv = y_base[va]
            gen_b[g] = round(100.0 * float(np.mean([
                0.5 * (np.mean((oof[vi, va] >= t_opt)[yv == 0] == 0) + np.mean((oof[vi, va] >= t_opt)[yv == 1] == 1))
                for vi in range(3)
            ])), 1)
        print(f"  {name:<34} | AUC={np.mean(aucs):.4f} | t={t_opt:+.3f} | BalAcc={mb*100:5.2f}% (Real={mr*100:5.2f}% / Fake={mf*100:5.2f}%) | gens={gen_b}", flush=True)
        return {"name": name, "auc": float(np.mean(aucs)), "t_opt": float(t_opt), "bal_acc": mb, "real_acc": mr, "fake_acc": mf, "gens": gen_b}

    print("\n=== ZERO-SHOT 12-CELL CV ===", flush=True)
    eval_raw_logit("zeroshot_cf224_native_crop", c224_l)
    eval_raw_logit("zeroshot_cf384", c384_l)

    print("\n=== OOF-EER CALIBRATED 12-CELL CV ===", flush=True)
    r1 = eval_oof_eer("cf224_native_logit_cal", lambda vi, m: c224_l[vi, m], C=10.0)
    r2 = eval_oof_eer("cf224_native_emb_C0.002", lambda vi, m: np.concatenate([c224_l[vi, m], c224_e[vi, m]], axis=1), C=0.002)
    r3 = eval_oof_eer("cf384_logit_cal", lambda vi, m: c384_l[vi, m], C=10.0)
    r4 = eval_oof_eer("cf384_emb_C0.002", lambda vi, m: np.concatenate([c384_l[vi, m], c384_e[vi, m]], axis=1), C=0.002)
    r5 = eval_oof_eer("cf224nat_plus_cf384_logit", lambda vi, m: np.concatenate([c224_l[vi, m], c384_l[vi, m]], axis=1), C=10.0)
    r6 = eval_oof_eer("cf224nat_plus_cf384_emb_C0.001", lambda vi, m: np.concatenate([c224_l[vi, m], c224_e[vi, m], c384_l[vi, m], c384_e[vi, m]], axis=1), C=0.001)

    (RUN_DIR / "cv_v3_results.json").write_text(json.dumps([r1, r2, r3, r4, r5, r6], indent=2), encoding="utf-8")

    # Export TWO clean lightweight candidates for final comparison:
    # (A) ObjectDetect_v3_commfor224_native256.keras (~83 MiB, 256x256 input -> Cropping2D(16) -> CommFor-224, ultra-fast!)
    # (B) ObjectDetect_v3_commfor384.keras (~84 MiB, 384x384 input -> CommFor-384, high-res!)
    y_all = np.concatenate([y_base for _ in range(3)], axis=0)
    sw_all = np.concatenate([make_weights(np.ones(n, dtype=bool)) for _ in range(3)], axis=0)

    # Export (A): cf224_native_emb_C0.002 (or logit_cal if better)
    v10 = tf.keras.models.load_model(V10_PATH, compile=False, safe_mode=False)
    cf224 = v10.get_layer("community_forensics_vit_s16_224")
    cf224.trainable = False

    best_224 = r2 if r2["bal_acc"] >= r1["bal_acc"] else r1
    inp256 = keras.Input((256, 256, 3), dtype="float32", name="raw_rgb_256")
    crop224 = L.Cropping2D(cropping=((16, 16), (16, 16)), name="native_center_crop_224")(inp256)
    e2_t, l2_t = cf224(crop224)
    if best_224["name"] == "cf224_native_emb_C0.002":
        X_all = np.concatenate([np.concatenate([c224_l[vi], c224_e[vi]], axis=1) for vi in range(3)], axis=0)
        sc = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=0.002, max_iter=1000, solver="lbfgs").fit(sc.transform(X_all), y_all, sample_weight=sw_all)
        w_raw = (clf.coef_[0] / sc.scale_).astype(np.float32)
        b_raw = float(clf.intercept_[0] - np.dot(w_raw, sc.mean_) - best_224["t_opt"])
        feat = L.Concatenate(name="concat_cf224")([l2_t, e2_t])
        dense = L.Dense(1, use_bias=True, name="real_logit_head")
        logit_real = dense(feat)
        dense.set_weights([(-w_raw).reshape(-1, 1), np.array([-b_raw], dtype=np.float32)])
    else:
        X_all = np.concatenate([c224_l[vi] for vi in range(3)], axis=0)
        clf = LogisticRegression(C=10.0, max_iter=500).fit(X_all, y_all, sample_weight=sw_all)
        w0 = float(clf.coef_[0, 0])
        b0 = float(clf.intercept_[0] - best_224["t_opt"])
        logit_real = L.Rescaling(-w0, offset=-b0, name="logit_real")(l2_t)
    prob_real = L.Activation("sigmoid", name="real_probability")(logit_real)
    m224 = keras.Model(inp256, prob_real, name="object_detector_v3_commfor224_native256")
    p224 = RUN_DIR / "ObjectDetect_v3_commfor224_native256.keras"
    m224.save(p224, include_optimizer=False)
    p224.with_suffix(".json").write_text(json.dumps({"class_names": ["fake", "real"], "image_size": 256}, indent=2), encoding="utf-8")
    print(f"EXPORTED A: {p224.name} ({p224.stat().st_size/1048576:.2f} MiB, sha={hashlib.sha256(p224.read_bytes()).hexdigest()})", flush=True)

    # Export (B): best CommFor-384 (r4 vs r3)
    best_384 = r4 if r4["bal_acc"] >= r3["bal_acc"] else r3
    inp384 = keras.Input((384, 384, 3), dtype="float32", name="raw_rgb_384")
    e3_t, l3_t = cf384(inp384)
    if best_384["name"] == "cf384_emb_C0.002":
        X_all = np.concatenate([np.concatenate([c384_l[vi], c384_e[vi]], axis=1) for vi in range(3)], axis=0)
        sc = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=0.002, max_iter=1000, solver="lbfgs").fit(sc.transform(X_all), y_all, sample_weight=sw_all)
        w_raw = (clf.coef_[0] / sc.scale_).astype(np.float32)
        b_raw = float(clf.intercept_[0] - np.dot(w_raw, sc.mean_) - best_384["t_opt"])
        feat = L.Concatenate(name="concat_cf384")([l3_t, e3_t])
        dense = L.Dense(1, use_bias=True, name="real_logit_head")
        logit_real = dense(feat)
        dense.set_weights([(-w_raw).reshape(-1, 1), np.array([-b_raw], dtype=np.float32)])
    else:
        X_all = np.concatenate([c384_l[vi] for vi in range(3)], axis=0)
        clf = LogisticRegression(C=10.0, max_iter=500).fit(X_all, y_all, sample_weight=sw_all)
        w0 = float(clf.coef_[0, 0])
        b0 = float(clf.intercept_[0] - best_384["t_opt"])
        logit_real = L.Rescaling(-w0, offset=-b0, name="logit_real")(l3_t)
    prob_real = L.Activation("sigmoid", name="real_probability")(logit_real)
    m384 = keras.Model(inp384, prob_real, name="object_detector_v3_commfor384")
    p384 = RUN_DIR / "ObjectDetect_v3_commfor384.keras"
    m384.save(p384, include_optimizer=False)
    p384.with_suffix(".json").write_text(json.dumps({"class_names": ["fake", "real"], "image_size": 384}, indent=2), encoding="utf-8")
    print(f"EXPORTED B: {p384.name} ({p384.stat().st_size/1048576:.2f} MiB, sha={hashlib.sha256(p384.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
