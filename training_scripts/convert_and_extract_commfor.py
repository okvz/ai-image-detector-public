"""Convert CommunityForensics ViT-Small/16 (224x224, MIT) to pure Keras 3, verify exact parity
against independent PyTorch forward, extract V7 79,554-view features + native logits, and report
zero-shot 12-cell source-holdout CV AUC.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path.home() / "HierarchicalStructure"
REF = ROOT / "TrainingData/Stage2-B/CommunityForensics_Reference_20261203"
V7 = ROOT / "TrainingData/Stage2-B/Generalization_v7_RobustViews_20261121"
ROUND2 = ROOT / "runs/Stage2B_loop_20261121_round2"
sys.path.insert(0, str(ROUND2 / "scripts"))
from robust_views import render  # noqa: E402

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def pytorch_forward(sd: dict, x_rgb_nhwc: np.ndarray):
    x = torch.from_numpy(x_rgb_nhwc.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    x = (x - mean) / std

    x = F.conv2d(x, sd["vit.patch_embed.proj.weight"].float(), sd["vit.patch_embed.proj.bias"].float(), stride=16)
    B = x.shape[0]
    x = x.flatten(2).transpose(1, 2)
    cls = sd["vit.cls_token"].float().expand(B, -1, -1)
    x = torch.cat([cls, x], dim=1) + sd["vit.pos_embed"].float()

    for i in range(12):
        p = f"vit.blocks.{i}"
        h = F.layer_norm(x, (384,), sd[f"{p}.norm1.weight"].float(), sd[f"{p}.norm1.bias"].float(), eps=1e-6)
        qkv = F.linear(h, sd[f"{p}.attn.qkv.weight"].float(), sd[f"{p}.attn.qkv.bias"].float())
        qkv = qkv.reshape(B, 197, 3, 6, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax((q @ k.transpose(-2, -1)) * (64 ** -0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, 197, 384)
        out = F.linear(out, sd[f"{p}.attn.proj.weight"].float(), sd[f"{p}.attn.proj.bias"].float())
        x = x + out

        h = F.layer_norm(x, (384,), sd[f"{p}.norm2.weight"].float(), sd[f"{p}.norm2.bias"].float(), eps=1e-6)
        h = F.linear(h, sd[f"{p}.mlp.fc1.weight"].float(), sd[f"{p}.mlp.fc1.bias"].float())
        h = F.gelu(h, approximate="none")
        h = F.linear(h, sd[f"{p}.mlp.fc2.weight"].float(), sd[f"{p}.mlp.fc2.bias"].float())
        x = x + h

    x = F.layer_norm(x, (384,), sd["vit.norm.weight"].float(), sd["vit.norm.bias"].float(), eps=1e-6)
    cls_feat = x[:, 0, :]
    logit = F.linear(cls_feat, sd["vit.head.weight"].float(), sd["vit.head.bias"].float())
    return cls_feat.numpy(), logit.numpy()


def build_keras_model(sd: dict):
    import keras
    from keras import layers as L, ops

    def arr(k):
        return sd[k].float().numpy()

    inp = keras.Input((224, 224, 3), dtype="float32", name="raw_rgb")
    x = L.Rescaling(1.0 / 255.0, name="commfor_scale")(inp)
    x = L.Normalization(axis=-1, mean=CLIP_MEAN, variance=CLIP_STD ** 2, name="commfor_clip_norm")(x)

    conv = L.Conv2D(384, 16, strides=16, padding="valid", name="commfor_patch_proj")
    x = conv(x)
    conv.set_weights([arr("vit.patch_embed.proj.weight").transpose(2, 3, 1, 0), arr("vit.patch_embed.proj.bias")])
    x = L.Reshape((196, 384), name="commfor_patch_flat")(x)

    cls_emb = L.Embedding(1, 384, name="commfor_cls_emb")
    c = cls_emb(ops.cast(ops.zeros_like(x[:, :1, 0]), "int32"))
    cls_emb.set_weights([arr("vit.cls_token").reshape(1, 384)])
    x = L.Concatenate(axis=1, name="commfor_cat_cls")([c, x])

    pos_emb = L.Embedding(197, 384, name="commfor_pos_emb")
    pos = pos_emb(ops.cast(ops.cumsum(ops.ones_like(x[:, :, 0]), axis=1) - 1, "int32"))
    pos_emb.set_weights([arr("vit.pos_embed").reshape(197, 384)])
    x = L.Add(name="commfor_add_pos")([x, pos])

    for i in range(12):
        p = f"vit.blocks.{i}"
        ln1 = L.LayerNormalization(epsilon=1e-6, name=f"commfor_b{i}_ln1")
        h = ln1(x)
        ln1.set_weights([arr(f"{p}.norm1.weight"), arr(f"{p}.norm1.bias")])

        mha = L.MultiHeadAttention(num_heads=6, key_dim=64, dropout=0.0, name=f"commfor_b{i}_mha")
        a = mha(h, h)
        qkv_w = arr(f"{p}.attn.qkv.weight")  # (1152, 384)
        qkv_b = arr(f"{p}.attn.qkv.bias")    # (1152,)
        mha_weights = []
        for j in range(3):
            mha_weights.append(qkv_w[j * 384 : (j + 1) * 384].T.reshape(384, 6, 64))
            mha_weights.append(qkv_b[j * 384 : (j + 1) * 384].reshape(6, 64))
        mha_weights.append(arr(f"{p}.attn.proj.weight").T.reshape(6, 64, 384))
        mha_weights.append(arr(f"{p}.attn.proj.bias"))
        mha.set_weights(mha_weights)
        x = L.Add(name=f"commfor_b{i}_add1")([x, a])

        ln2 = L.LayerNormalization(epsilon=1e-6, name=f"commfor_b{i}_ln2")
        h = ln2(x)
        ln2.set_weights([arr(f"{p}.norm2.weight"), arr(f"{p}.norm2.bias")])

        fc1 = L.Dense(1536, activation=None, name=f"commfor_b{i}_fc1")
        h = fc1(h)
        fc1.set_weights([arr(f"{p}.mlp.fc1.weight").T, arr(f"{p}.mlp.fc1.bias")])
        h = L.Activation("gelu", name=f"commfor_b{i}_gelu")(h)

        fc2 = L.Dense(384, activation=None, name=f"commfor_b{i}_fc2")
        h = fc2(h)
        fc2.set_weights([arr(f"{p}.mlp.fc2.weight").T, arr(f"{p}.mlp.fc2.bias")])
        x = L.Add(name=f"commfor_b{i}_add2")([x, h])

    ln_f = L.LayerNormalization(epsilon=1e-6, name="commfor_norm")
    x = ln_f(x)
    ln_f.set_weights([arr("vit.norm.weight"), arr("vit.norm.bias")])

    cls_feat = L.Identity(name="commfor_cls_features")(x[:, 0, :])
    head = L.Dense(1, name="commfor_native_head")
    logit = head(cls_feat)
    head.set_weights([arr("vit.head.weight").T, arr("vit.head.bias")])

    return keras.Model(inp, [cls_feat, logit], name="community_forensics_vit_s16_224")


def list_next(it, count):
    res = []
    for _ in range(count):
        try:
            res.append(next(it))
        except StopIteration:
            break
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    import keras
    tf.config.experimental.enable_tensor_float_32_execution(False)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    ext_path = REF / "extractor_224.keras"
    if not ext_path.exists():
        ckpt_path = REF / "pretrained_weights/model_v11_ViT_224_base_ckpt.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"]
        rng = np.random.default_rng(20261203)
        samples = rng.integers(0, 256, size=(4, 224, 224, 3), dtype=np.uint8).astype(np.float32)
        exp_f, exp_z = pytorch_forward(sd, samples)

        model = build_keras_model(sd)
        act_f, act_z = [np.asarray(v) for v in model(samples, training=False)]
        f_err = float(np.max(np.abs(act_f - exp_f)))
        z_err = float(np.max(np.abs(act_z - exp_z)))
        print(f"Conversion parity: feat_err={f_err:.3e}, logit_err={z_err:.3e}", flush=True)
        assert f_err < 2e-4 and z_err < 2e-4, (f_err, z_err)

        model.save(ext_path)
        del model
        keras.backend.clear_session()
        reloaded = keras.saving.load_model(ext_path, compile=False)
        rel_f, rel_z = [np.asarray(v) for v in reloaded(samples, training=False)]
        rf_err = float(np.max(np.abs(rel_f - exp_f)))
        rz_err = float(np.max(np.abs(rel_z - exp_z)))
        print(f"Reload parity: feat_err={rf_err:.3e}, logit_err={rz_err:.3e}", flush=True)
        assert rf_err < 2e-4 and rz_err < 2e-4, (rf_err, rz_err)
        (REF / "conversion_check_224.json").write_text(json.dumps(dict(
            feat_max_abs_error=f_err, logit_max_abs_error=z_err,
            reload_feat_max_abs_error=rf_err, reload_logit_max_abs_error=rz_err,
            encoder_sha256=hashlib.sha256(ext_path.read_bytes()).hexdigest(),
            input="raw RGB 0..255, 224x224; CLIP normalization inside model",
        ), indent=2))
    else:
        reloaded = keras.saving.load_model(ext_path, compile=False)

    # Extract V7 79,554 views
    protocol = json.loads((V7 / "protocol.json").read_text())
    for name, sha in protocol["csv_sha256"].items():
        assert hashlib.sha256((V7 / "splits" / name).read_bytes()).hexdigest() == sha
    with (V7 / "splits/pool.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    pool_sha = hashlib.sha256((V7 / "splits/pool.csv").read_bytes()).hexdigest()
    enc_sha = hashlib.sha256(ext_path.read_bytes()).hexdigest()
    sig = dict(kind="commfor224", encoder_sha256=enc_sha, pool_csv_sha256=pool_sha,
               renderer_sha256=protocol["renderer_sha256"], n=n, dimension=384)

    cache_dir = args.out / "cache/commfor224"
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_f = cache_dir / "raw_features.npy"
    final_z = cache_dir / "native_logits.npy"

    if not (cache_dir / "COMPLETE.json").exists():
        (cache_dir / "cache_meta.json").write_text(json.dumps(sig, indent=2))
        feats = np.empty((n, 384), dtype=np.float32)
        logits = np.empty((n,), dtype=np.float32)

        def load(i):
            r = rows[i]
            with Image.open(V7.parent / r["parent_dataset"] / r["parent_path"]) as im:
                return render(im, r["condition"])

        def gen():
            it = iter(range(n))
            with ThreadPoolExecutor(max_workers=4) as ex:
                q = deque(ex.submit(load, i) for i in list_next(it, 64))
                while q:
                    fut = q.popleft()
                    nxt = list_next(it, 1)
                    if nxt:
                        q.append(ex.submit(load, nxt[0]))
                    yield fut.result()

        ds = tf.data.Dataset.from_generator(gen, output_signature=tf.TensorSpec((224, 224, 3), tf.uint8)).batch(args.batch).prefetch(2)

        @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
        def predict(x):
            return reloaded(x, training=False)

        t0 = time.time()
        off = 0
        for bno, batch in enumerate(ds):
            f_out, z_out = predict(tf.cast(batch, tf.float32))
            fv = f_out.numpy().astype(np.float32)
            zv = z_out.numpy().reshape(-1).astype(np.float32)
            feats[off : off + len(fv)] = fv
            logits[off : off + len(zv)] = zv
            off += len(fv)
            if (bno + 1) % 200 == 0:
                print(f"CommFor224 {off}/{n} ({time.time()-t0:.1f}s)", flush=True)
        assert off == n and np.isfinite(feats).all() and np.isfinite(logits).all()
        np.save(final_f, feats)
        np.save(final_z, logits)
        (cache_dir / "COMPLETE.json").write_text(json.dumps(dict(sig, complete=True), indent=2))
        print(f"COMMFOR224 EXTRACT COMPLETE {n} ({time.time()-t0:.1f}s)", flush=True)
    else:
        logits = np.load(final_z)

    # Zero-shot 12-cell source-holdout CV evaluation
    y = np.array([int(r["label"]) for r in rows], dtype=np.int32)
    cond = np.array([r["condition"] for r in rows])
    idx = {r["view_id"]: i for i, r in enumerate(rows)}
    conditions = tuple(protocol["rendering"]["conditions"])
    probs = expit(logits.astype(np.float64))
    cells = {}
    src_means = {}
    for fname in protocol["folds"]:
        with (V7 / f"splits/{fname}_val.csv").open(encoding="utf-8-sig", newline="") as f:
            va = np.array([idx[r["view_id"]] for r in csv.DictReader(f)], dtype=np.int64)
        cells[fname] = {}
        for c in conditions:
            m = va[cond[va] == c]
            cells[fname][c] = dict(
                auc=float(roc_auc_score(y[m], probs[m])),
                acc=float(np.mean((probs[m] >= 0.5) == y[m])),
                bal_acc=float(balanced_accuracy_score(y[m], probs[m] >= 0.5)),
            )
        src_means[fname] = float(np.mean([v["auc"] for v in cells[fname].values()]))
    mean_auc = float(np.mean(list(src_means.values())))
    worst_src = float(min(src_means.values()))
    worst_cell = float(min(v["auc"] for p_ in cells.values() for v in p_.values()))
    print(f"\n=== ZERO-SHOT CommunityForensics-224 (12-cell V7) ===", flush=True)
    print(f"mean_auc={mean_auc:.5f}  worst_src={worst_src:.5f}  worst_cell={worst_cell:.5f}", flush=True)
    for fname, cd in cells.items():
        s = ", ".join(f"{c}:auc={v['auc']:.4f}/acc={v['acc']:.3f}" for c, v in cd.items())
        print(f"  {fname:25s}: {s} (mean={src_means[fname]:.4f})", flush=True)
    (args.out / "commfor224_zeroshot.json").write_text(json.dumps(dict(
        mean_auc=mean_auc, worst_source_mean_auc=worst_src, worst_cell_auc=worst_cell,
        source_mean_auc=src_means, cells=cells
    ), indent=2))


if __name__ == "__main__":
    main()
