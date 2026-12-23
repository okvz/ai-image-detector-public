# -*- coding: utf-8 -*-
"""Stage 2-A v5: CommFor-384 + DINOv2-B/14 (1536-d) 2-Backbone Fusion on 12-Cell Generator-Holdout CV."""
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
from keras import layers as L

DATA_ROOT = Path("/home/okvz/HierarchicalStructure/TrainingData/Stage2-A/ObjectDetect_v2_20261204")
V9_PATH = Path("/home/okvz/HierarchicalStructure/runs/Stage2B_loop_20261203_iter7/candidates/FaceDetect_v9_commfor_ultralite_calibrated.keras")
V4_PATH = Path("/home/okvz/HierarchicalStructure/runs/Stage2A_v2_20261204/ObjectDetect_v4_commfor384_balanced.keras")
RUN_DIR = Path("/home/okvz/HierarchicalStructure/runs/Stage2A_v2_20261204")


def make_3views_224(path: Path):
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75, subsampling=2)
    buf.seek(0)
    img_j75 = Image.open(buf).convert("RGB")
    img_r160 = img.resize((160, 160), Image.Resampling.BILINEAR).resize((256, 256), Image.Resampling.BILINEAR)
    return [
        np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
        for im in (img, img_j75, img_r160)
    ]


def main():
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    rows = list(csv.DictReader((DATA_ROOT / "metadata.csv").open(encoding="utf-8")))
    y_base = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    sources = np.array([r["source"] for r in rows])
    n = len(rows)

    d3 = np.load(RUN_DIR / "features_v3_native224_and_384.npz")
    c384_e, c384_l = d3["c384_e"], d3["c384_l"]

    dino_cache = RUN_DIR / "features_dinov2_3views.npz"
    if dino_cache.is_file():
        print("Loading cached DINOv2 features:", dino_cache, flush=True)
        dino_e = np.load(dino_cache)["dino_e"]
    else:
        print("Loading DINOv2-B/14 from V9 Ultralite...", flush=True)
        v9 = tf.keras.models.load_model(V9_PATH, compile=False, safe_mode=False)
        dino = v9.get_layer("generic_dinov2_b14_raw_encoder")
        dino.trainable = False
        dino_e = np.zeros((3, n, 1536), dtype=np.float32)
        t0 = time.time()
        bs = 16
        for start in range(0, n, bs):
            end = min(n, start + bs)
            batches = [[], [], []]
            for r in rows[start:end]:
                vs = make_3views_224(DATA_ROOT / r["file"])
                for vi in range(3):
                    batches[vi].append(vs[vi])
            for vi in range(3):
                arr = np.stack(batches[vi], axis=0)
                emb = dino(arr, training=False).numpy()
                norms = np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-6
                dino_e[vi, start:end] = emb / norms
            if (start // bs) % 100 == 0 or end == n:
                print(f"  Extracted DINOv2 {end}/{n} ({time.time() - t0:.1f}s)", flush=True)
        np.savez_compressed(dino_cache, dino_e=dino_e)
        print(f"Saved {dino_cache} ({time.time() - t0:.1f}s)", flush=True)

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

    def eval_fusion(name, mode, C, w_cf=None):
        oof = np.zeros((3, n), dtype=np.float64)
        for f in range(4):
            tr, va = (fold_id != f), (fold_id == f)
            y_tr = np.concatenate([y_base[tr] for _ in range(3)], axis=0)
            sw_tr = np.concatenate([make_weights(tr) for _ in range(3)], axis=0)

            if mode == "joint":
                X_tr = np.concatenate([np.concatenate([c384_l[vi, tr], c384_e[vi, tr], dino_e[vi, tr]], axis=1) for vi in range(3)], axis=0)
                sc = StandardScaler().fit(X_tr)
                clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(sc.transform(X_tr), y_tr, sample_weight=sw_tr)
                for vi in range(3):
                    X_va = np.concatenate([c384_l[vi, va], c384_e[vi, va], dino_e[vi, va]], axis=1)
                    oof[vi, va] = clf.decision_function(sc.transform(X_va))
            elif mode == "score_fusion":
                # Separate regularized heads on cf384_emb+logit and dino_e, then weighted sum of standardized scores
                X_cf_tr = np.concatenate([np.concatenate([c384_l[vi, tr], c384_e[vi, tr]], axis=1) for vi in range(3)], axis=0)
                sc_cf = StandardScaler().fit(X_cf_tr)
                clf_cf = LogisticRegression(C=0.002, max_iter=1000, solver="lbfgs").fit(sc_cf.transform(X_cf_tr), y_tr, sample_weight=sw_tr)
                s_cf_tr = clf_cf.decision_function(sc_cf.transform(X_cf_tr))
                mu_cf, sd_cf = float(s_cf_tr.mean()), float(s_cf_tr.std() + 1e-6)

                X_di_tr = np.concatenate([dino_e[vi, tr] for vi in range(3)], axis=0)
                clf_di = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(X_di_tr, y_tr, sample_weight=sw_tr)
                s_di_tr = clf_di.decision_function(X_di_tr)
                mu_di, sd_di = float(s_di_tr.mean()), float(s_di_tr.std() + 1e-6)

                for vi in range(3):
                    s_cf_va = clf_cf.decision_function(sc_cf.transform(np.concatenate([c384_l[vi, va], c384_e[vi, va]], axis=1)))
                    s_di_va = clf_di.decision_function(dino_e[vi, va])
                    oof[vi, va] = w_cf * ((s_cf_va - mu_cf) / sd_cf) + (1.0 - w_cf) * ((s_di_va - mu_di) / sd_di)

        aucs_12 = [roc_auc_score(y_base[fold_id == f], oof[vi, fold_id == f]) for f in range(4) for vi in range(3)]
        aucs_clean = [roc_auc_score(y_base[fold_id == f], oof[0, fold_id == f]) for f in range(4)]

        # 4-fold median clean-OOF EER threshold
        fold_ts, fold_bals = [], {}
        for f, g in enumerate(fake_gens):
            va = fold_id == f
            yv = y_base[va]
            sv = oof[0, va]
            best = None
            for t in np.linspace(-4.0, 4.0, 801):
                pr = (sv >= t).astype(np.int64)
                ra = float(np.mean(pr[yv == 0] == 0))
                fa = float(np.mean(pr[yv == 1] == 1))
                mb = 0.5 * (ra + fa)
                gap = abs(ra - fa)
                key = (gap <= 0.02, mb, -gap)
                if best is None or key > best[0]:
                    best = (key, t, mb)
            fold_ts.append(best[1])
            fold_bals[g] = round(100.0 * best[2], 1)
        t_med = float(np.median(fold_ts))
        # Evaluate at t_med on clean and 12-cell
        c_ra = [float(np.mean((oof[0, fold_id==f] >= t_med)[y_base[fold_id==f]==0] == 0)) for f in range(4)]
        c_fa = [float(np.mean((oof[0, fold_id==f] >= t_med)[y_base[fold_id==f]==1] == 1)) for f in range(4)]
        print(
            f"  {name:<34} | AUC12={np.mean(aucs_12):.4f} | AUC_cl={np.mean(aucs_clean):.4f} | t_med={t_med:+.3f} "
            f"| clBal={50*(np.mean(c_ra)+np.mean(c_fa)):5.2f}% (R={100*np.mean(c_ra):5.1f}%/F={100*np.mean(c_fa):5.1f}%) | gens={fold_bals}",
            flush=True,
        )
        return {"name": name, "mode": mode, "C": C, "w_cf": w_cf, "auc12": float(np.mean(aucs_12)),
                "auc_clean": float(np.mean(aucs_clean)), "t_med": t_med,
                "clean_bal": 0.5 * (float(np.mean(c_ra)) + float(np.mean(c_fa))), "gens": fold_bals}

    print("\n=== STAGE 2-A v5: CommFor-384 + DINOv2-B/14 12-CELL CV ===", flush=True)
    res = []
    for C in (0.0005, 0.002):
        res.append(eval_fusion(f"joint_cf384_dino_C{C}", "joint", C))
    for C in (0.5, 2.0):
        for w_cf in (0.6, 0.7, 0.8):
            res.append(eval_fusion(f"score_cf384_dino_C{C}_w{w_cf}", "score_fusion", C, w_cf=w_cf))

    winner = max(res, key=lambda r: (r["auc12"], r["clean_bal"]))
    print("\n=== WINNER ===", json.dumps(winner, indent=2), flush=True)
    (RUN_DIR / "cv_v5_dinov2_results.json").write_text(json.dumps({"results": res, "winner": winner}, indent=2), encoding="utf-8")

    # Export winner as standalone Keras 3 model: ObjectDetect_v5_commfor384_dinov2.keras
    v4 = tf.keras.models.load_model(V4_PATH, compile=False, safe_mode=False)
    cf384 = v4.get_layer("community_forensics_vit_s16_384")
    cf384.trainable = False
    v9 = tf.keras.models.load_model(V9_PATH, compile=False, safe_mode=False)
    dino = v9.get_layer("generic_dinov2_b14_raw_encoder")
    dino.trainable = False

    y_all = np.concatenate([y_base for _ in range(3)], axis=0)
    sw_all = np.concatenate([make_weights(np.ones(n, dtype=bool)) for _ in range(3)], axis=0)

    inp = keras.Input((384, 384, 3), dtype="float32", name="raw_rgb_384")
    cf_e_t, cf_l_t = cf384(inp)
    inp_224 = L.Resizing(224, 224, interpolation="bilinear", name="resize_224_for_dino")(inp)
    di_raw_t = dino(inp_224)
    di_u_t = L.UnitNormalization(axis=-1, name="dino_unit_norm")(di_raw_t)

    t_med = winner["t_med"]
    if winner["mode"] == "joint":
        X_all = np.concatenate([np.concatenate([c384_l[vi], c384_e[vi], dino_e[vi]], axis=1) for vi in range(3)], axis=0)
        sc = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=winner["C"], max_iter=1000, solver="lbfgs").fit(sc.transform(X_all), y_all, sample_weight=sw_all)
        w_raw = (clf.coef_[0] / sc.scale_).astype(np.float32)
        b_raw = float(clf.intercept_[0] - np.dot(w_raw, sc.mean_) - t_med)
        feat = L.Concatenate(name="concat_cf384_dino")([cf_l_t, cf_e_t, di_u_t])
        dense = L.Dense(1, use_bias=True, name="real_logit_head")
        logit_real = dense(feat)
        dense.set_weights([(-w_raw).reshape(-1, 1), np.array([-b_raw], dtype=np.float32)])
    else:
        w_cf = winner["w_cf"]
        X_cf_all = np.concatenate([np.concatenate([c384_l[vi], c384_e[vi]], axis=1) for vi in range(3)], axis=0)
        sc_cf = StandardScaler().fit(X_cf_all)
        clf_cf = LogisticRegression(C=0.002, max_iter=1000, solver="lbfgs").fit(sc_cf.transform(X_cf_all), y_all, sample_weight=sw_all)
        s_cf_all = clf_cf.decision_function(sc_cf.transform(X_cf_all))
        mu_cf, sd_cf = float(s_cf_all.mean()), float(s_cf_all.std() + 1e-6)
        w_cf_raw = (clf_cf.coef_[0] / sc_cf.scale_).astype(np.float32)
        b_cf_raw = float(clf_cf.intercept_[0] - np.dot(w_cf_raw, sc_cf.mean_))

        X_di_all = np.concatenate([dino_e[vi] for vi in range(3)], axis=0)
        clf_di = LogisticRegression(C=winner["C"], max_iter=1000, solver="lbfgs").fit(X_di_all, y_all, sample_weight=sw_all)
        s_di_all = clf_di.decision_function(X_di_all)
        mu_di, sd_di = float(s_di_all.mean()), float(s_di_all.std() + 1e-6)
        w_di_raw = clf_di.coef_[0].astype(np.float32)
        b_di_raw = float(clf_di.intercept_[0])

        # Combined linear logit_fake = (w_cf/sd_cf)*(w_cf_raw.x_cf + b_cf_raw - mu_cf) + ((1-w_cf)/sd_di)*(w_di_raw.x_di + b_di_raw - mu_di) - t_med
        k1 = w_cf / sd_cf
        k2 = (1.0 - w_cf) / sd_di
        w_total = np.concatenate([k1 * w_cf_raw, k2 * w_di_raw], axis=0).astype(np.float32)
        b_total = float(k1 * (b_cf_raw - mu_cf) + k2 * (b_di_raw - mu_di) - t_med)
        feat = L.Concatenate(name="concat_cf384_dino")([cf_l_t, cf_e_t, di_u_t])
        dense = L.Dense(1, use_bias=True, name="real_logit_head")
        logit_real = dense(feat)
        dense.set_weights([(-w_total).reshape(-1, 1), np.array([-b_total], dtype=np.float32)])

    prob_real = L.Activation("sigmoid", name="real_probability")(logit_real)
    model = keras.Model(inp, prob_real, name="object_detector_v5_commfor384_dinov2")
    out_path = RUN_DIR / "ObjectDetect_v5_commfor384_dinov2.keras"
    model.save(out_path, include_optimizer=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    size_mib = out_path.stat().st_size / (1024 * 1024)
    out_path.with_suffix(".json").write_text(json.dumps({"class_names": ["fake", "real"], "image_size": 384}, indent=2), encoding="utf-8")
    out_path.with_suffix(".training.json").write_text(json.dumps({
        "model_file": out_path.name,
        "sha256": sha,
        "size_mib": round(size_mib, 2),
        "winner": winner,
        "class_names": ["fake", "real"],
        "image_size": 384,
    }, indent=2), encoding="utf-8")
    print(f"EXPORTED: {out_path.name} ({size_mib:.2f} MiB, sha256={sha})", flush=True)


if __name__ == "__main__":
    main()
