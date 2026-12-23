"""Train Stage 1 (Human vs Object) EfficientNetV2-S model with anti-simulacra robustness.

Interface strictly matches EvalChecker.py / FinalChecker.py / ModelChecker.py for Stage 1:
- Input: (None, 256, 256, 3) float32 in [0.0, 1.0] (cheker multiplies uint8 by 1/255).
  Internal Rescaling(255.0) converts back to [0, 255] for EfficientNetV2-S.
- Output: (None, 1) float32 sigmoid probability of Human (Human=1, Object=0).
- Grad-CAM: EfficientNetV2-S top_activation (8x8x1280) is automatically picked by FinalChecker.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path.home() / "HierarchicalStructure"
DATA = ROOT / "TrainingData/Stage1/HumanVsObject_v2_20261203"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=ROOT / "runs/Stage1_v2_20261203")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    import keras
    from keras import layers as L

    tf.config.experimental.enable_tensor_float_32_execution(False)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    assert tf.config.list_physical_devices("GPU"), "GPU required"
    keras.utils.set_random_seed(args.seed)

    # class_names=["object", "human"] -> object=0, human=1 (matches EvalChecker Stage 1 pos="human")
    tr_raw = keras.utils.image_dataset_from_directory(
        args.data / "train",
        class_names=["object", "human"],
        image_size=(256, 256),
        batch_size=args.batch,
        shuffle=True,
        seed=args.seed,
    )
    va_raw = keras.utils.image_dataset_from_directory(
        args.data / "val",
        class_names=["object", "human"],
        image_size=(256, 256),
        batch_size=args.batch,
        shuffle=False,
    )
    va_paths = list(va_raw.file_paths)
    va_y = np.array([1 if Path(fp).parent.name == "human" else 0 for fp in va_paths], dtype=np.int32)

    # Augmentation pipeline applied on [0, 1] images during training only
    aug = keras.Sequential([
        L.RandomFlip("horizontal"),
        L.RandomRotation(0.08),
        L.RandomZoom(0.15),
        L.RandomTranslation(0.08, 0.08),
        L.RandomContrast(0.15),
    ], name="stage1_aug")

    def prep_train(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        x = aug(x, training=True)
        x = tf.clip_by_value(x, 0.0, 1.0)
        return x, tf.cast(y, tf.float32)

    def prep_val(x, y):
        return tf.cast(x, tf.float32) / 255.0, tf.cast(y, tf.float32)

    tr_ds = tr_raw.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    va_ds = va_raw.map(prep_val, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    base = keras.applications.EfficientNetV2S(
        include_top=False, weights="imagenet", input_shape=(256, 256, 3), pooling="avg"
    )
    inp = keras.Input((256, 256, 3), dtype="float32", name="rgb_01")
    x = L.Rescaling(255.0, name="to_rgb_255")(inp)
    feat = base(x)
    feat = L.Dropout(0.3, name="head_dropout")(feat)
    out = L.Dense(1, activation="sigmoid", dtype="float32", name="human_probability")(feat)
    model = keras.Model(inp, out, name="stage1_effv2s_v2")

    loss_fn = keras.losses.BinaryCrossentropy(label_smoothing=0.02)

    # Stage A: Head warmup (backbone frozen)
    t0 = time.time()
    base.trainable = False
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=args.wd),
        loss=loss_fn,
        metrics=[keras.metrics.BinaryAccuracy(name="acc"), keras.metrics.AUC(name="auc")],
    )
    print(f"=== Phase 1: Head warmup ({args.warmup_epochs} epochs) ===", flush=True)
    model.fit(tr_ds, validation_data=va_ds, epochs=args.warmup_epochs, verbose=2)

    # Stage B: Full fine-tuning with CosineDecay
    base.trainable = True
    steps_per_ep = len(tr_raw)
    total_steps = steps_per_ep * args.ft_epochs
    lr_sched = keras.optimizers.schedules.CosineDecay(args.lr, total_steps, alpha=0.02)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=args.wd),
        loss=loss_fn,
        metrics=[keras.metrics.BinaryAccuracy(name="acc"), keras.metrics.AUC(name="auc")],
    )
    best_path = args.out / "Stage1_effv2s_v2_best.keras"
    cbs = [
        keras.callbacks.ModelCheckpoint(
            str(best_path), monitor="val_auc", mode="max", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3, restore_best_weights=True, verbose=1
        ),
    ]
    print(f"=== Phase 2: Full fine-tuning ({args.ft_epochs} epochs) ===", flush=True)
    model.fit(tr_ds, validation_data=va_ds, epochs=args.ft_epochs, callbacks=cbs, verbose=2)

    # Reload best and evaluate on COCO val + unseen simulacra QA
    best = keras.saving.load_model(best_path, compile=False)
    va_probs = best.predict(va_ds, verbose=0).reshape(-1).astype(np.float64)
    va_pred = va_probs >= 0.5
    h_m = va_y == 1
    o_m = va_y == 0
    val_metrics = dict(
        n=int(len(va_y)),
        accuracy=float(np.mean(va_pred == va_y)),
        human_acc=float(np.mean(va_pred[h_m])),
        object_acc=float(np.mean(~va_pred[o_m])),
        balanced_accuracy=float(balanced_accuracy_score(va_y, va_pred)),
        auc=float(roc_auc_score(va_y, va_probs)),
    )

    # Dedicated unseen simulacra QA check
    sim_dir = args.data / "simulacra_qa"
    sim_files = sorted(sim_dir.glob("*"))
    sim_imgs = []
    for fp in sim_files:
        with Image.open(fp) as im:
            im = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            sim_imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
    sim_probs = best.predict(np.stack(sim_imgs), batch_size=32, verbose=0).reshape(-1).astype(np.float64)
    exact_idx = [i for i, fp in enumerate(sim_files) if fp.name == "exact_three_black_dots.png"][0]
    sim_report = dict(
        n=len(sim_files),
        correctly_classified_as_object=int(np.sum(sim_probs < 0.5)),
        object_rate=float(np.mean(sim_probs < 0.5)),
        max_human_prob=float(np.max(sim_probs)),
        mean_human_prob=float(np.mean(sim_probs)),
        exact_three_black_dots_human_prob=float(sim_probs[exact_idx]),
    )

    sha = hashlib.sha256(best_path.read_bytes()).hexdigest()
    size_mib = round(best_path.stat().st_size / (1024 ** 2), 1)
    report = dict(
        date=time.strftime("%Y-%m-%d"),
        model=str(best_path),
        size_mib=size_mib,
        sha256=sha,
        elapsed_sec=round(time.time() - t0, 1),
        val_metrics=val_metrics,
        simulacra_qa=sim_report,
    )
    (args.out / "stage1_v2_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== STAGE 1 V2 REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
