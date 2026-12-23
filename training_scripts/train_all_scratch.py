# -*- coding: utf-8 -*-
"""全3ステージのスクラッチ学習モデル（ベースモデル無し: weights=None, ランダム初期化）を
WSL RTX 4070 Ti で一から学習し、モデル (.keras) とエポック別学習履歴 JSON を保存する。
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers as L

ROOT = Path("/home/okvz/HierarchicalStructure")
OUT_DIR = ROOT / "runs" / "ScratchComparison_20261215"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 15
BATCH = 64


def build_scratch_b0(img_size: int, input_is_01: bool, model_name: str):
    inp = keras.Input((img_size, img_size, 3), dtype="float32", name="raw_rgb")
    x = L.Rescaling(255.0, name="to_255")(inp) if input_is_01 else inp
    x = L.RandomFlip("horizontal")(x)
    x = L.RandomContrast(0.1)(x)
    base = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights=None,  # ベースモデル無し（完全ランダム初期化・一から学習）
        input_shape=(img_size, img_size, 3),
        pooling="avg",
    )
    h = base(x)
    h = L.Dropout(0.3)(h)
    out = L.Dense(1, activation="sigmoid", name="prob_out")(h)
    return keras.Model(inp, out, name=model_name)


def make_path_ds(paths, labels, img_size: int, scale: float, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((paths, np.array(labels, dtype=np.float32)))
    if training:
        ds = ds.shuffle(min(len(paths), 8000), seed=42, reshuffle_each_iteration=True)

    def _load(p, y):
        raw = tf.io.read_file(p)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        img = tf.cast(img, tf.float32) * scale
        img.set_shape((img_size, img_size, 3))
        return img, y

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return ds


def train_one(stage_key, train_ds, val_ds, img_size, input_is_01, model_name, out_keras):
    print(f"\n==================== {stage_key} (SCRATCH weights=None) ====================", flush=True)
    tf.keras.utils.set_random_seed(42)
    t0 = time.time()
    model = build_scratch_b0(img_size, input_is_01, model_name)
    steps_per_ep = int(tf.data.experimental.cardinality(train_ds).numpy())
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3,
        decay_steps=max(1, steps_per_ep * EPOCHS),
        alpha=1e-2,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-2),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    best_path = OUT_DIR / f"{stage_key}_best_tmp.keras"
    cb = [
        keras.callbacks.ModelCheckpoint(
            str(best_path), monitor="val_auc", mode="max", save_best_only=True, verbose=0
        )
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cb, verbose=2).history
    best_ep = int(np.argmax(hist["val_auc"])) + 1
    best_m = keras.models.load_model(best_path, compile=False)
    best_m.save(out_keras, include_optimizer=False)
    best_path.unlink(missing_ok=True)
    elapsed = time.time() - t0
    print(
        f"[{stage_key}] DONE in {elapsed:.1f}s | best_ep={best_ep} | "
        f"val_acc={hist['val_accuracy'][best_ep-1]*100:.2f}% | val_auc={hist['val_auc'][best_ep-1]:.4f}",
        flush=True,
    )
    return {
        "epochs": list(range(1, len(hist["loss"]) + 1)),
        "train_loss": [float(v) for v in hist["loss"]],
        "val_loss": [float(v) for v in hist["val_loss"]],
        "train_acc": [float(v) for v in hist["accuracy"]],
        "val_acc": [float(v) for v in hist["val_accuracy"]],
        "train_auc": [float(v) for v in hist["auc"]],
        "val_auc": [float(v) for v in hist["val_auc"]],
        "best_epoch": best_ep,
        "elapsed_sec": round(elapsed, 1),
        "model_path": str(out_keras),
    }


def main():
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    histories = {}

    # 1. Stage 1 (Human=1, Object=0, input [0,1] 256x256)
    s1_root = ROOT / "TrainingData/Stage1/HumanVsObject_v2_20261203"
    tr1_p, tr1_y, va1_p, va1_y = [], [], [], []
    for cls_name, yv in (("object", 0), ("human", 1)):
        for p in sorted((s1_root / "train" / cls_name).glob("*")):
            if p.is_file():
                tr1_p.append(str(p)); tr1_y.append(yv)
        for p in sorted((s1_root / "val" / cls_name).glob("*")):
            if p.is_file():
                va1_p.append(str(p)); va1_y.append(yv)
    histories["stage1"] = train_one(
        "stage1",
        make_path_ds(tr1_p, tr1_y, 256, 1.0 / 255.0, True),
        make_path_ds(va1_p, va1_y, 256, 1.0 / 255.0, False),
        256, True, "stage1_scratch_b0", OUT_DIR / "Stage1_scratch_b0.keras",
    )

    # 2. Stage 2-A (Real=1, Fake=0 -> class_names=["fake", "real"], input [0,255] 224x224)
    s2a_root = ROOT / "TrainingData/Stage2-A/ObjectDetect_v2_20261204"
    rows_2a = list(csv.DictReader((s2a_root / "metadata.csv").open(encoding="utf-8")))
    rng = random.Random(42)
    by_src = {}
    for r in rows_2a:
        by_src.setdefault(r["source"], []).append(r)
    tr2a_p, tr2a_y, va2a_p, va2a_y = [], [], [], []
    for src, items in sorted(by_src.items()):
        rng.shuffle(items)
        n_val = max(1, int(len(items) * 0.15))
        for r in items[:n_val]:
            va2a_p.append(str(s2a_root / r["file"]))
            va2a_y.append(1 if int(r["label"]) == 0 else 0)  # Real=1, Fake=0
        for r in items[n_val:]:
            tr2a_p.append(str(s2a_root / r["file"]))
            tr2a_y.append(1 if int(r["label"]) == 0 else 0)
    histories["stage2a"] = train_one(
        "stage2a",
        make_path_ds(tr2a_p, tr2a_y, 224, 1.0, True),
        make_path_ds(va2a_p, va2a_y, 224, 1.0, False),
        224, False, "object_detector_scratch_b0", OUT_DIR / "ObjectDetect_scratch_b0.keras",
    )

    # 3. Stage 2-B (Fake=1, Real=0 -> class_names=["real", "fake"], input [0,255] 224x224)
    s2b_root = ROOT / "TrainingData/Stage2-B/FaceDetect_v2"
    tr2b_rows = list(csv.DictReader((s2b_root / "splits/train.csv").open(encoding="utf-8-sig")))
    va2b_rows = list(csv.DictReader((s2b_root / "splits/val.csv").open(encoding="utf-8-sig")))
    tr2b_p = [str(s2b_root / r["path"]) for r in tr2b_rows]
    tr2b_y = [int(r["label"]) for r in tr2b_rows]  # Fake=1, Real=0
    va2b_p = [str(s2b_root / r["path"]) for r in va2b_rows]
    va2b_y = [int(r["label"]) for r in va2b_rows]
    histories["stage2b"] = train_one(
        "stage2b",
        make_path_ds(tr2b_p, tr2b_y, 224, 1.0, True),
        make_path_ds(va2b_p, va2b_y, 224, 1.0, False),
        224, False, "face_detector_scratch_b0", OUT_DIR / "FaceDetect_scratch_b0.keras",
    )

    out_json = OUT_DIR / "scratch_all_histories.json"
    out_json.write_text(json.dumps(histories, indent=2), encoding="utf-8")
    print("ALL_SCRATCH_DONE:", out_json, flush=True)


if __name__ == "__main__":
    main()
