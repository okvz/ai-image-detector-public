# -*- coding: utf-8 -*-
"""
EvalChecker.py  --  階層型モデルの定量評価

評価データ (Test_data/evaluation) の構成:
    Stage1/    human/  object/      ... coco_model_v1.keras             (人 / モノ)
    Stage2-A/  real/   fake/        ... ObjectModel.keras               (モノの 実写 / AI生成)
    Stage2-B/  real/   fake/        ... FaceDetect_v3_balanced_ft_b0_s0.keras (人の 実写 / AI生成)

各ステージについて、精度・損失・AUC・混同行列・クラスごとの的中数を計算し、
間違えた画像の一覧(しきい値から遠い順)をコンソールに出し、最後にサマリー画面を表示します。

使い方:
    python EvalChecker.py                    ステージとモデルを選んで評価
    python EvalChecker.py --no-gui           サマリー画面を出さず、コンソール出力だけ
    python EvalChecker.py --csv result.csv   全画像の予測結果をCSVに書き出す(指定したときだけ保存)
    python EvalChecker.py --stage 2-B --no-gui --stage2b-report evaluation.json
    python EvalChecker.py --stage 2-B --stage2b-data main2000  既定2,000枚を使用
    python EvalChecker.py --stage 2-B --stage2b-data unseen-sources  出典分離1,000枚を使用

Stage 2-Bでは、指定した学習レポートかモデル名に対応する .evaluation.json から threshold_real を読み込みます。
既定モデルではモデル横の evaluation.json も読み込みます。
どちらもない場合のしきい値は0.5です。
Stage 2-Bの顔クロップは FaceDetect_ / Hardcoreモデルで既定off、従来モデルで既定onです。
顔クロップなしは --stage2b-crop off、evaluation2と同じ顔切り出しは --stage2b-crop aligned です。
処理済み画像は --stage2b-already-cropped を指定します。
新学習コードのface_detector_内部名は、保存ファイル名に関係なくFake出力として認識します。
--stage2b-tta auto は学習レポートのttaを参照し、on/offで明示指定もできます。
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlowの冗長な警告を抑える

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from ModelSelection import (
    STAGE_IDS, add_model_arguments, choose_models, input_size, is_new_model, prepare_raw,
    stage2a_settings,
)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR
while not (PROJECT_ROOT / "Models").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / "Models").exists():
    raise FileNotFoundError("Models フォルダが見つかりません。プロジェクト内にスクリプトを置いてください。")

# 評価データのルート (Test_data/evaluation)。プロジェクト直下 → カレントの順に探す
EVAL_ROOT = next(
    (p for p in (PROJECT_ROOT / "Test_data" / "evaluation", Path.cwd() / "Test_data" / "evaluation") if p.exists()),
    PROJECT_ROOT / "Test_data" / "evaluation",
)

FACEDETECT_V2_LOCATIONS = (
    PROJECT_ROOT / "TrainingData" / "Stage2-B" / "FaceDetect_v2",
    PROJECT_ROOT.parent / "Dataset" / "Stage2-B" / "FaceDetect_v2",
)
FACEDETECT_V2_ROOT = next(
    (path for path in FACEDETECT_V2_LOCATIONS
     if all((path / "splits" / name).is_file() for name in ("test_seen.csv", "test_unseen.csv"))),
    FACEDETECT_V2_LOCATIONS[0],
)

DEFAULT_STAGE1_DATASET = "eval2000"
DEFAULT_STAGE2B_DATASET = "main2000"
DEFAULT_STAGE2A_DATASET = "evaluation"
STAGE1_DATASETS = {
    "eval2000": {"data": PROJECT_ROOT / "Test_data" / "Stage1_Eval2000",
                 "data_label": "Stage1_Eval2000（既定・人物1000 / 物体900＋シミュラクラ100）"},
    "external2000": {"data": PROJECT_ROOT.parent / "Dataset" / "Hierarchical_External2000_20261203",
                     "data_label": "Hierarchical_External2000（通し評価用・人物1000 / 物体1000）"},
    "evaluation": {"data": EVAL_ROOT / "Stage1",
                   "data_label": "evaluation/Stage1（従来・VOC2007 92枚）"},
}
STAGE2A_DATASETS = {
    "evaluation": {"data": EVAL_ROOT / "Stage2-A", "data_label": "evaluation/Stage2-A（従来）"},
    "external2000": {"data": PROJECT_ROOT.parent / "Dataset" / "Stage2A_External2000_20261203",
                     "data_label": "Stage2A_External2000（物体Real1000 / Fake1000）"},
}
STAGE2B_DATASETS = {
    "main2000": {"data": PROJECT_ROOT / "Test_data" / "Stage2B_Main2000",
                  "data_label": "Stage2B_Main2000（既定・旧1000＋出典分離1000）"},
    "unseen-sources": {"data": PROJECT_ROOT / "Test_data" / "Stage2B_UnseenSources1000",
                       "data_label": "Stage2B_UnseenSources1000（出典分離・1,000枚）"},
    "main": {"data": PROJECT_ROOT / "Test_data" / "Stage2B_Main1000",
             "data_label": "Stage2B_Main1000（従来・1,000枚）"},
    "evaluation": {"data": EVAL_ROOT / "Stage2-B", "data_label": "evaluation/Stage2-B（元の100枚）"},
    "evaluation2": {"data": PROJECT_ROOT / "Test_data" / "evaluation2",
                    "data_label": "evaluation2（LFW / FLUX.2・顔揃え済み）"},
    "evaluation2_center": {"data": PROJECT_ROOT / "Test_data" / "evaluation2_center",
                           "data_label": "evaluation2_center（同じ200枚・中央切り出し）"},
    "evaluation3": {"data": PROJECT_ROOT / "Test_data" / "evaluation3",
                    "data_label": "evaluation3（DALL·E 3 / Midjourney）"},
    "v2-seen": {"data": FACEDETECT_V2_ROOT, "manifest": "test_seen.csv",
                "data_label": "FaceDetect_v2 / test_seen（既知・写真のみ）"},
    "v2-unseen": {"data": FACEDETECT_V2_ROOT, "manifest": "test_unseen.csv",
                  "data_label": "FaceDetect_v2 / test_unseen（固定評価）"},
    "hardfake": {"data": FACEDETECT_V2_ROOT, "manifest": "test_unseen.csv", "source_filter": "hardfake",
                 "data_label": "HardFake（FaceDetect_v2固定テスト内）"},
}

BATCH_SIZE = 32
THRESHOLD = 0.5        # この値以上なら「正例(human / real)」と判定
MAX_WRONG_LIST = 10    # 誤分類の一覧を、ステージごとに何件まで表示するか

# pos は評価上の正例(ラベル1)
STAGES = [
    {
        "id": "1",
        "title": "Stage 1 (Human vs Object)",
        "model": PROJECT_ROOT / "Models" / "Stage1" / "coco_model_v1.keras",
        **STAGE1_DATASETS[DEFAULT_STAGE1_DATASET],
        "size": 256,
        "scale": 1.0 / 255.0,   # このモデルだけ、画素値を0〜1にして入力する
        "pos": "human", "pos_label": "Human",
        "neg": "object", "neg_label": "Object",
    },
    {
        "id": "2-A",
        "title": "Stage 2-A (Object: Real vs Fake)",
        "model": PROJECT_ROOT / "Models" / "Stage2-A" / "ObjectModel.keras",
        "data": EVAL_ROOT / "Stage2-A",
        "size": 224,
        "scale": 1.0,
        "pos": "real", "pos_label": "Real",
        "neg": "fake", "neg_label": "Fake",
    },
    {
        "id": "2-B",
        "title": "Stage 2-B (Human: Real vs Fake)",
        "model": PROJECT_ROOT / "Models" / "Stage2-B" / "FaceDetect_v3_balanced_ft_b0_s0.keras",
        **STAGE2B_DATASETS[DEFAULT_STAGE2B_DATASET],
        "size": 224,
        "scale": 1.0,
        "pos": "real", "pos_label": "Real",
        "neg": "fake", "neg_label": "Fake",
    },
]

@tf.keras.utils.register_keras_serializable(package="Custom")
class AdvancedAugmentation(tf.keras.layers.Layer):
    def __init__(self, image_size=None, **kwargs):
        super().__init__(**kwargs)
        self.image_size = image_size

    def call(self, inputs, training=False):
        return inputs

    def get_config(self):
        config = super().get_config()
        config.update({"image_size": self.image_size})
        return config


@tf.keras.utils.register_keras_serializable(package="Deepfake")
class DeepfakeAdvancedAugmentation(tf.keras.layers.Layer):
    def __init__(self, image_size=(224, 224), **kwargs):
        super().__init__(**kwargs)
        self.image_size = image_size
        self.random_flip = tf.keras.layers.RandomFlip("horizontal")
        self.random_brightness = tf.keras.layers.RandomBrightness(factor=0.1)
        self.random_contrast = tf.keras.layers.RandomContrast(factor=0.1)

    def call(self, inputs, training=None):
        if not training:
            return inputs
        x = self.random_flip(inputs)
        x = self.random_brightness(x)
        x = self.random_contrast(x)
        noise = tf.random.normal(
            shape=tf.shape(x), mean=0.0, stddev=1.2, dtype=x.dtype
        )
        x = x + noise
        return tf.clip_by_value(x, 0.0, 255.0)

    def get_config(self):
        config = super().get_config()
        config.update({"image_size": self.image_size})
        return config


CUSTOM_OBJECTS = {
    "AdvancedAugmentation": AdvancedAugmentation,
    "Custom>AdvancedAugmentation": AdvancedAugmentation,
    "Deepfake>AdvancedAugmentation": DeepfakeAdvancedAugmentation,
}


def load_keras_model(path: Path):
    """推論専用でロード(compile=False)。Lambda層などで止まった場合は safe_mode=False で再試行。"""
    try:
        return tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)
    except Exception as e:
        print(f"   [WARN] 通常のロードに失敗: {str(e)[:120]}\n   → safe_mode=False で再試行します")
        return tf.keras.models.load_model(
            path, custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False
        )


def find_subdir(data_dir: Path, name: str):
    """大文字小文字を区別せずにサブフォルダを探し、実際の名前を返す。"""
    for p in data_dir.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p.name
    return None


def resolve_threshold(cfg, report_path):
    if cfg["id"] != "2-B":
        return THRESHOLD, "既定値"
    if report_path is None:
        model_path = cfg["model"]
        report_path = model_path.with_suffix(".evaluation.json")
        if not report_path.is_file() and model_path.name == "2-B_robust.keras":
            report_path = model_path.with_name("evaluation.json")
        if not report_path.is_file():
            return THRESHOLD, "既定値（学習時の evaluation.json なし）"
    try:
        threshold = float(json.loads(report_path.read_text(encoding="utf-8-sig"))["threshold_real"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"しきい値を読み込めません: {report_path} ({exc})") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold_real は0〜1である必要があります: {report_path}")
    return threshold, str(report_path)


def resolve_stage2b_tta(cfg, report_path=None, mode="auto"):
    """Match the supplied trainer's optional original/flip score average."""
    if cfg["id"] != "2-B":
        return False
    if mode in ("on", "off"):
        return mode == "on"
    if mode != "auto":
        raise ValueError("TTAはauto/on/offから指定してください。")
    if report_path is None:
        report_path = cfg["model"].with_suffix(".evaluation.json")
        if not report_path.is_file() and cfg["model"].name == "2-B_robust.keras":
            report_path = cfg["model"].with_name("evaluation.json")
    if not report_path.is_file():
        training = cfg["model"].with_suffix(".training.json")
        if not training.is_file():
            return False
        metadata = json.loads(training.read_text(encoding="utf-8-sig"))
        value = metadata.get("training_args", {}).get("tta", False)
        report_path = training
    else:
        value = json.loads(report_path.read_text(encoding="utf-8-sig")).get("tta", False)
    if type(value) is not bool:
        raise ValueError(f"ttaはJSONのtrue/falseで指定してください: {report_path}")
    return value


def crop_stage2b_image(path, detector, cv2):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"評価画像を読み込めません: {path}")
    height, width = image.shape[:2]
    faces = detector.detect_faces(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if faces:
        x, y, box_w, box_h = max(faces, key=lambda face: face["confidence"])["box"]
        x, y = max(0, x), max(0, y)
        margin_x, margin_y = int(box_w * 0.05), int(box_h * 0.05)
        x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
        x2, y2 = min(width, x + box_w + margin_x), min(height, y + box_h + margin_y)
        crop = image[y1:y2, x1:x2]
        method = "face"
    else:
        crop_w, crop_h = int(width * 0.75), int(height * 0.75)
        x1, y1 = (width - crop_w) // 2, (height - crop_h) // 2
        crop = image[y1:y1 + crop_h, x1:x1 + crop_w]
        method = "center"

    if crop.size == 0:
        raise ValueError(f"クロップ結果が空です: {path}")
    # 学習データの保存と同じ拡張子で再エンコードする。JPEGの再圧縮も再現する。
    ok, encoded = cv2.imencode(Path(path).suffix, crop)
    if not ok:
        raise ValueError(f"クロップ画像をエンコードできません: {path}")
    return encoded.tobytes(), method


def stage2b_manifest_files(data_dir, manifest, source_filter):
    csv_path = data_dir / "splits" / manifest
    required = {"path", "label", "source"} if source_filter is not None else {"path", "label"}
    paths, labels = [], []
    seen_paths = set()
    root = data_dir.resolve()
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"評価CSVに必要な列がありません: {csv_path}")
        for row in reader:
            if source_filter is not None and row["source"] != source_filter:
                continue
            if row["label"] not in ("0", "1") or not row["path"]:
                raise ValueError(f"評価CSVに不正なラベルまたはパスがあります: {csv_path}")
            path = data_dir / row["path"]
            resolved = path.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError(f"評価CSVの画像が見つからないか、範囲外です: {path}")
            if resolved in seen_paths:
                raise ValueError(f"評価CSVの画像が重複しています: {path}")
            seen_paths.add(resolved)
            paths.append(str(path))
            # 学習CSVはFake=1。評価結果はReal=1を正例とする。
            labels.append(int(row["label"] == "0"))
    if set(labels) != {0, 1}:
        raise ValueError(f"評価にはRealとFakeの両方が必要です: {csv_path}")
    return paths, labels


def build_stage2b_dataset(data_dir, neg, pos, size, already_cropped=False, *,
                          crop=True, new_model=False, manifest=None, source_filter=None):
    if manifest is not None:
        paths, labels = stage2b_manifest_files(data_dir, manifest, source_filter)
    else:
        paths, labels = [], []
        for folder, label in ((neg, 0), (pos, 1)):
            class_paths = [
                str(path) for path in sorted((data_dir / folder).rglob("*"))
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
            if not class_paths:
                raise ValueError(f"評価画像が見つかりません: {data_dir / folder}")
            paths.extend(class_paths)
            labels.extend([label] * len(class_paths))

    y_true = np.asarray(labels, dtype=np.int64)
    if new_model:
        from FinalChecker import aligned_stage2b_input, crop_face, get_mtcnn, load_rgb

        use_aligned = crop == "aligned" and not already_cropped
        detector = get_mtcnn() if use_aligned else None
        detect_face = crop and not already_cropped
        initial_method = "already_cropped" if already_cropped else "off"
        methods = [initial_method] * len(paths)
        if detect_face:
            print(f"顔クロップ中... (MTCNN、{len(paths)}枚)", flush=True)

        def generate():
            for index, path in enumerate(paths):
                if use_aligned:
                    inputs, methods[index] = aligned_stage2b_input(Path(path), size, detector)
                    yield inputs[0], y_true[index]
                    continue
                rgb = load_rgb(Path(path), apply_exif=True)
                if detect_face:
                    rgb, _, found = crop_face(rgb)
                    methods[index] = "face" if found else "center"
                yield prepare_raw(rgb, size)[0], y_true[index]

        ds = tf.data.Dataset.from_generator(
            generate,
            output_signature=(
                tf.TensorSpec((size, size, 3), tf.float32),
                tf.TensorSpec((), tf.int64),
            ),
        ).apply(tf.data.experimental.assert_cardinality(len(paths)))
        return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE), paths, y_true, methods

    read_original = already_cropped or not crop
    if read_original:
        images = paths
        crop_methods = ["already_cropped" if already_cropped else "off"] * len(paths)
    else:
        import cv2
        from mtcnn import MTCNN

        print(f"顔クロップ中... (MTCNN、{len(paths)}枚)", flush=True)
        detector = MTCNN()
        images, crop_methods = [], []
        for index, path in enumerate(paths, start=1):
            encoded, method = crop_stage2b_image(path, detector, cv2)
            images.append(encoded)
            crop_methods.append(method)
            if index % 10 == 0 or index == len(paths):
                print(f"   {index}/{len(paths)}枚", flush=True)

    def parse_image(value, label):
        image_bytes = tf.io.read_file(value) if read_original else value
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image = tf.image.resize(image, (size, size), antialias=True)
        return tf.ensure_shape(image, (size, size, 3)), label

    ds = tf.data.Dataset.from_tensor_slices((images, y_true))
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
    return ds.prefetch(tf.data.AUTOTUNE), paths, y_true, crop_methods


def build_dataset(cfg, stage2b_already_cropped=False, *, stage2b_crop=None, stage2b_fake_output=None):
    """ラベルは「neg=0, pos=1」に固定する(アルファベット順に頼らないので、反転補正が不要)。"""
    data_dir = cfg["data"]
    manifest = cfg.get("manifest")
    neg, pos = cfg["neg"], cfg["pos"]
    if manifest is None:
        neg, pos = find_subdir(data_dir, neg), find_subdir(data_dir, pos)
        if neg is None or pos is None:
            found = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
            raise ValueError(f"'{cfg['neg']}' と '{cfg['pos']}' のフォルダが必要です (見つかったフォルダ: {found})")

    if cfg["id"] == "2-B":
        if stage2b_fake_output is None:
            stage2b_fake_output = is_new_model(cfg["model"])
        return build_stage2b_dataset(
            data_dir, neg, pos, cfg["size"], stage2b_already_cropped,
            crop=not stage2b_fake_output if stage2b_crop is None else stage2b_crop,
            new_model=stage2b_fake_output, manifest=manifest, source_filter=cfg.get("source_filter"),
        )

    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=[neg, pos],
        image_size=(cfg["size"], cfg["size"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    paths = list(ds.file_paths)  # map/prefetch の前に取得しておく
    y_true = np.array([Path(p).relative_to(data_dir).parts[0] == pos for p in paths], dtype=np.int64)

    scale = cfg["scale"]
    if scale != 1.0:
        ds = ds.map(lambda x, y: (x * scale, y))
    return ds.prefetch(tf.data.AUTOTUNE), paths, y_true, [""] * len(paths)


def safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def roc_auc(y_true, scores):
    """しきい値に依らない分離性能(1.0 が完全、0.5 が当てずっぽう)。"""
    pos = scores[y_true == 1]
    neg = np.sort(scores[y_true == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float(np.mean((left + 0.5 * (right - left)) / len(neg)))


def compute_metrics(y_true, probs, threshold=THRESHOLD, *, y_pred=None):
    if y_pred is None:
        y_pred = probs >= threshold
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    n = len(y_true)

    eps = 1e-7
    pc = np.clip(probs, eps, 1.0 - eps)
    loss = float(-np.mean(y_true * np.log(pc) + (1 - y_true) * np.log(1.0 - pc)))

    rec_pos = safe_div(tp, tp + fn)
    rec_neg = safe_div(tn, tn + fp)
    prec_pos = safe_div(tp, tp + fp)
    return {
        "n": n, "correct": tp + tn, "acc": safe_div(tp + tn, n),
        "loss": loss, "auc": roc_auc(y_true, probs),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "rec_pos": rec_pos, "rec_neg": rec_neg, "prec_pos": prec_pos,
        "f1_pos": safe_div(2 * prec_pos * rec_pos, prec_pos + rec_pos) if tp else 0.0,
        "bal_acc": float(np.nanmean([rec_pos, rec_neg])),   # クラスの枚数が偏っていても公平な精度
    }


def pct(x, digits=1):
    return "N/A" if x != x else f"{x * 100:.{digits}f}%"


def num(x, digits=4):
    return "N/A" if x != x else f"{x:.{digits}f}"


BENCHMARK_SUBSET_LABELS = {"main1000": "従来1000枚", "unseen1000": "追加1000枚"}


def benchmark_membership(cfg, paths):
    """Read the combined dataset's membership in inference order."""
    manifest = cfg["data"] / "manifest.csv"
    if cfg["id"] != "2-B" or not manifest.is_file():
        return None
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "benchmark_subset" not in (reader.fieldnames or ()):
            return None
        membership = {}
        for row in reader:
            relative = row.get("path", "").replace("\\", "/")
            subset = row["benchmark_subset"]
            if not relative or not subset or relative in membership:
                raise ValueError(f"評価セットの内訳に空欄または重複があります: {manifest}")
            membership[relative] = subset
    relative_paths = [Path(path).relative_to(cfg["data"]).as_posix() for path in paths]
    if set(relative_paths) != set(membership):
        raise ValueError(f"評価画像と内訳manifest.csvの一覧が一致しません: {manifest}")
    return np.asarray([membership[path] for path in relative_paths])


def evaluate_stage(cfg, report_path=None, stage2b_already_cropped=False, *, stage2b_crop=None, stage2b_tta="auto"):
    title = cfg["title"]
    print("\n" + "=" * 64)
    print(f"▶ {title}")
    print("=" * 64)
    result = {"title": title, "cfg": cfg, "status": "skip", "message": "", "metrics": None, "rows": []}

    if not cfg["model"].exists():
        result["message"] = f"モデルが見つかりません: {cfg['model']}"
        print(f"【スキップ】{result['message']}")
        return result
    if not cfg["data"].exists():
        result["message"] = f"評価データが見つかりません: {cfg['data']}"
        print(f"【スキップ】{result['message']}")
        return result

    try:
        threshold, threshold_source = resolve_threshold(cfg, report_path)
        use_tta = resolve_stage2b_tta(cfg, report_path, stage2b_tta)
        print(f"モデル: {cfg['model']}")
        print(f"評価データ: {cfg.get('data_label', cfg['data'])}")
        location = cfg["data"] / "splits" / cfg["manifest"] if "manifest" in cfg else cfg["data"]
        print(f"読み込み元: {location}")
        print(f"しきい値: {threshold:.6g} ({threshold_source})")
        if cfg["id"] == "2-B":
            print(f"左右反転TTA: {'原画像と反転画像のスコア平均' if use_tta else 'なし'}")
        model = load_keras_model(cfg["model"])
        invert_scores = False
        if cfg["id"] == "2-A":
            names, size = stage2a_settings(cfg["model"], model)
            invert_scores = names[1] != cfg["pos"]
        else:
            size = input_size(model, cfg["size"])
        stage2b_fake_output = False
        if cfg["id"] == "2-B":
            # 学習コードの内部名も確認し、任意の--nameやConvNeXtでもFake出力を認識する。
            stage2b_fake_output = is_new_model(cfg["model"], model)
            invert_scores = stage2b_fake_output
            if stage2b_crop is None:
                stage2b_crop = not stage2b_fake_output
            if stage2b_fake_output:
                print(f"出力: Fakeスコア (Fake判定 >= {1.0 - threshold:.6g})")
                print(f"入力: RGB 0〜255 / 256pxから中央{size}px")
            if stage2b_crop == "aligned" and not stage2b_fake_output:
                raise ValueError("aligned は FaceDetect_ / Hardcore 系 Stage 2-B モデルで使用してください。")
            if stage2b_already_cropped:
                print("顔クロップ: 処理済み画像を使用")
            elif stage2b_crop == "aligned":
                print("顔クロップ: 顔サイズ・位置を統一 (evaluation2)")
            else:
                print(f"顔クロップ: {'あり' if stage2b_crop else 'なし'}")
        ds, paths, y_true, crop_methods = build_dataset(
            {**cfg, "size": size}, stage2b_already_cropped,
            stage2b_crop=stage2b_crop, stage2b_fake_output=stage2b_fake_output,
        )
        membership = benchmark_membership(cfg, paths)
        print(f"推論中... ({len(paths)}枚)")
        out = np.asarray(model.predict(ds, verbose=0))
        if use_tta:
            flipped = ds.map(lambda images, labels: (tf.image.flip_left_right(images), labels))
            flipped_out = np.asarray(model.predict(flipped, verbose=0))
            if flipped_out.shape != out.shape:
                raise ValueError("TTAの原画像と反転画像で出力形状が一致しません")
            if not np.all(np.isfinite(flipped_out) & (flipped_out >= 0) & (flipped_out <= 1)):
                raise ValueError("TTAの反転画像で無効な確率出力がありました")
            out = 0.5 * (out.astype(np.float64) + flipped_out.astype(np.float64))
        if out.shape not in {(len(paths),), (len(paths), 1), (len(paths), 2)}:
            raise ValueError(f"予測の形状 {out.shape} が評価画像数 ({len(paths)}) または二値分類と一致しません")
        probs = out.reshape(len(paths), -1)[:, -1].astype(np.float64)
        if not np.all(np.isfinite(probs) & (probs >= 0) & (probs <= 1)):
            raise ValueError("予測スコアに非有限値または0〜1の範囲外の値があります")
        if stage2b_fake_output:
            # 学習時と同じく、Fakeスコアが境界値に達した場合もFake。
            y_pred = probs < (1.0 - threshold)
        if invert_scores:
            probs = 1.0 - probs
        if not stage2b_fake_output:
            y_pred = probs >= threshold
    except Exception as e:
        result["message"] = str(e)
        print(f"【スキップ】{e}")
        return result

    m = compute_metrics(y_true, probs, threshold, y_pred=y_pred)
    subset_metrics = {}
    if membership is not None:
        for subset in dict.fromkeys(membership):
            mask = membership == subset
            subset_metrics[subset] = {
                "label": BENCHMARK_SUBSET_LABELS.get(subset, subset),
                "metrics": compute_metrics(y_true[mask], probs[mask], threshold, y_pred=y_pred[mask]),
            }
    pos_l, neg_l = cfg["pos_label"], cfg["neg_label"]
    print(f"枚数: {m['n']} ({pos_l} {m['tp'] + m['fn']}, {neg_l} {m['tn'] + m['fp']})")
    print(f"[結果] 精度 {pct(m['acc'], 2)} ({m['correct']}/{m['n']}枚的中) | Loss {num(m['loss'])} | "
          f"AUC {num(m['auc'])} | バランス精度 {pct(m['bal_acc'], 2)}")
    print(f"       {pos_l} {m['tp']}/{m['tp'] + m['fn']}枚 ({pct(m['rec_pos'])}), "
          f"{neg_l} {m['tn']}/{m['tn'] + m['fp']}枚 ({pct(m['rec_neg'])})")
    print(f"       {pos_l}の 適合率 {pct(m['prec_pos'])} / 再現率 {pct(m['rec_pos'])} / F1 {num(m['f1_pos'], 3)}")
    print(f"       混同行列 (行=正解, 列=予測)")
    print(f"                 予測:{pos_l:<8} 予測:{neg_l:<8}")
    print(f"         正解:{pos_l:<8} {m['tp']:>8} {m['fn']:>12}")
    print(f"         正解:{neg_l:<8} {m['fp']:>8} {m['tn']:>12}")
    crop_note = ""
    if cfg["id"] == "2-B":
        methods = np.asarray(crop_methods)
        if stage2b_already_cropped:
            crop_note = "処理済みのクロップ画像を使用"
        elif not stage2b_crop:
            crop_note = "顔クロップなし"
        elif stage2b_crop == "aligned":
            crop_note = f"顔サイズ・位置統一 {np.sum(methods == 'aligned')}枚 / 中央 {np.sum(methods == 'aligned_fallback')}枚"
            print(f"       {crop_note}")
        else:
            crop_note = f"顔検出 {np.sum(methods == 'face')}枚 / 中央クロップ {np.sum(methods == 'center')}枚"
            for label, name in ((1, pos_l), (0, neg_l)):
                subset = methods[y_true == label]
                print(f"       クロップ ({name}): 顔検出 {np.sum(subset == 'face')}枚 / "
                      f"中央クロップ {np.sum(subset == 'center')}枚")
        print("       Realスコア (10 / 50 / 90パーセンタイル)")
        for label, name in ((1, pos_l), (0, neg_l)):
            quantiles = np.percentile(probs[y_true == label], [10, 50, 90])
            print(f"         正解={name}: " + " / ".join(f"{value:.5f}" for value in quantiles))

    # 各画像の結果と、誤分類の一覧
    rows = []
    for index, (path, y, p, crop_method, pred) in enumerate(zip(paths, y_true, probs, crop_methods, y_pred)):
        rows.append({
            "stage": title,
            "file": str(Path(path).relative_to(cfg["data"])) if Path(path).is_relative_to(cfg["data"]) else path,
            "true": pos_l if y == 1 else neg_l,
            "pred": pos_l if pred == 1 else neg_l,
            "prob_positive": float(p),
            "correct": bool(pred == y),
            "crop_method": crop_method,
            "benchmark_subset": "" if membership is None else str(membership[index]),
        })
    wrong = sorted((r for r in rows if not r["correct"]),
                   key=lambda r: abs(r["prob_positive"] - threshold), reverse=True)
    if wrong:
        print(f"\n   誤分類 {len(wrong)}枚 (しきい値から遠い順、上位{min(MAX_WRONG_LIST, len(wrong))}件)")
        for r in wrong[:MAX_WRONG_LIST]:
            print(f"      {r['file']}  正解={r['true']} → 予測={r['pred']} ({pos_l}スコア {r['prob_positive']:.6f})")
    else:
        print("\n   誤分類はありません")

    if use_tta:
        crop_note += " / 左右反転TTA平均"
    result.update(status="ok", metrics=m, rows=rows, threshold=threshold, crop_note=crop_note, tta=use_tta,
                  subset_metrics=subset_metrics)
    return result


def print_summary(results):
    print("\n" + "=" * 64)
    print(" 評価サマリー")
    print("=" * 64)
    print(f"{'Stage':<34}{'Accuracy':>10}{'AUC':>8}{'Loss':>9}{'枚数':>7}")
    for r in results:
        if r["status"] == "ok":
            m = r["metrics"]
            print(f"{r['title']:<34}{pct(m['acc'], 2):>10}{num(m['auc'], 3):>8}{num(m['loss']):>9}{m['n']:>7}")
            if r.get("subset_metrics"):
                print(f"  全体の正答率  {pct(m['acc'], 2)} ({m['correct']}/{m['n']}枚)")
                for subset in r["subset_metrics"].values():
                    sm = subset["metrics"]
                    print(f"  {subset['label']}の正答率  {pct(sm['acc'], 2)} ({sm['correct']}/{sm['n']}枚)")
        else:
            print(f"{r['title']:<34}{'(未評価)':>10}")


def write_csv(results, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # Excelで文字化けしないBOM付き
        w = csv.writer(f)
        w.writerow(["stage", "file", "true", "pred", "prob_positive", "correct", "threshold", "crop_method", "model", "benchmark_subset"])
        for r in results:
            for row in r["rows"]:
                w.writerow([row["stage"], row["file"], row["true"], row["pred"],
                            row["prob_positive"], row["correct"], r["threshold"], row["crop_method"], r["cfg"]["model"].name,
                            row.get("benchmark_subset", "")])
    print(f"\n全画像の予測結果をCSVに保存しました: {path}")


def show_gui(results):
    import tkinter as tk

    BG, CARD = "#f4f6f8", "#ffffff"
    font = "Meiryo UI" if platform.system() == "Windows" else "TkDefaultFont"

    root = tk.Tk()
    root.title("階層型モデル 定量評価サマリー")
    root.configure(bg=BG)
    tk.Label(root, text="階層型モデル 評価結果", font=(font, 16, "bold"), bg=BG, fg="#333333").pack(pady=(14, 4))

    for r in results:
        card = tk.Frame(root, bg=CARD, bd=1, relief="solid", padx=16, pady=10)
        card.pack(fill="x", padx=18, pady=7)
        tk.Label(card, text=f"{r['title']}\n{r['cfg']['model'].name}", justify="left",
                 font=(font, 12, "bold"), bg=CARD, fg="#1a73e8").pack(anchor="w")

        if r["cfg"]["id"] == "2-B" or r["cfg"].get("data_label"):
            cfg = r["cfg"]
            data = cfg["data"]
            data_label = cfg.get("data_label", f"{data.parent.name}/{data.name}")
            tk.Label(card, text=f"評価データ: {data_label}", font=(font, 9),
                     bg=CARD, fg="#757575").pack(anchor="w")

        if r["status"] != "ok":
            tk.Label(card, text=f"未評価: {r['message']}", font=(font, 10), bg=CARD, fg="#c62828",
                     wraplength=520, justify="left").pack(anchor="w", pady=4)
            continue

        m, cfg = r["metrics"], r["cfg"]
        pos_l, neg_l = cfg["pos_label"], cfg["neg_label"]
        accuracy_label = "全体の正答率 (Accuracy)" if r.get("subset_metrics") else "精度 (Accuracy)"
        tk.Label(card, text=f"{accuracy_label}  {pct(m['acc'], 2)}   ({m['correct']}/{m['n']}枚的中)",
                 font=(font, 13, "bold"), bg=CARD, fg="#2e7d32").pack(anchor="w", pady=(4, 2))
        for subset in r.get("subset_metrics", {}).values():
            sm = subset["metrics"]
            tk.Label(card, text=f"{subset['label']}の正答率  {pct(sm['acc'], 2)}   ({sm['correct']}/{sm['n']}枚的中)",
                     font=(font, 11, "bold"), bg=CARD, fg="#444444").pack(anchor="w", pady=(1, 1))
        tk.Label(card, text=f"損失 (Loss) {num(m['loss'])}    AUC {num(m['auc'])}    バランス精度 {pct(m['bal_acc'], 2)}",
                 font=(font, 10), bg=CARD, fg="#555555").pack(anchor="w")
        tk.Label(card, text=f"{pos_l} {m['tp']}/{m['tp'] + m['fn']}枚 ({pct(m['rec_pos'])})    "
                            f"{neg_l} {m['tn']}/{m['tn'] + m['fp']}枚 ({pct(m['rec_neg'])})",
                 font=(font, 10, "bold"), bg=CARD, fg="#444444").pack(anchor="w", pady=(2, 0))
        tk.Label(card, text=f"{pos_l}: 適合率 {pct(m['prec_pos'])} / 再現率 {pct(m['rec_pos'])} / F1 {num(m['f1_pos'], 3)}",
                 font=(font, 10), bg=CARD, fg="#757575").pack(anchor="w")

        # 混同行列(緑=正解、赤=誤り)
        grid = tk.Frame(card, bg=CARD)
        grid.pack(anchor="w", pady=(8, 0))
        cells = [
            ["", f"予測: {pos_l}", f"予測: {neg_l}"],
            [f"正解: {pos_l}", m["tp"], m["fn"]],
            [f"正解: {neg_l}", m["fp"], m["tn"]],
        ]
        for i, row in enumerate(cells):
            for j, val in enumerate(row):
                if i == 0 or j == 0:
                    bg, fg, weight = CARD, "#555555", "normal"
                else:
                    ok = (i == j)
                    bg, fg, weight = ("#e8f5e9" if ok else "#ffebee"), ("#1b5e20" if ok else "#b71c1c"), "bold"
                tk.Label(grid, text=str(val), width=13, font=(font, 10, weight), bg=bg, fg=fg,
                         relief="flat" if (i == 0 or j == 0) else "solid", bd=1).grid(row=i, column=j, padx=1, pady=1)

        wrong = m["n"] - m["correct"]
        note = f"誤分類 {wrong}枚 (一覧はコンソールに表示)" if wrong else "誤分類なし"
        tk.Label(card, text=f"{note}    しきい値 {r['threshold']:.6g}",
                 font=(font, 9), bg=CARD, fg="#757575").pack(anchor="w", pady=(6, 0))
        if r["crop_note"]:
            tk.Label(card, text=r["crop_note"], font=(font, 9), bg=CARD, fg="#757575").pack(anchor="w")

    tk.Button(root, text="閉じる", command=root.destroy, font=(font, 11), bg="#1a73e8", fg="#ffffff",
              relief="flat", padx=24, pady=5).pack(pady=14)
    root.mainloop()


def select_evaluation_stage():
    choices = {str(index): stage for index, stage in enumerate(STAGE_IDS, start=1)}
    print("\n評価するステージ")
    print("  [0] 各ステージを個別評価 (既定・通しではありません)")
    for number, stage in choices.items():
        print(f"  [{number}] Stage {stage}")
    choices["4"] = "pipeline"
    print("  [4] 通し評価 (Stage1 → Stage2-A / Stage2-B)")
    while True:
        try:
            answer = input("番号 (0〜4) / Enterで個別全ステージ / qで終了: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == "q":
            return None
        if answer in ("", "0"):
            return "all"
        if answer in choices:
            return choices[answer]
        print("一覧にある番号を入力してください。")


def select_stage_data(stage_label, datasets, default_name):
    print(f"\nStage {stage_label} の評価データ")
    choices = {str(index): name for index, name in enumerate(datasets, start=1)}
    for index, name in choices.items():
        suffix = " (既定)" if name == default_name else ""
        print(f"  [{index}] {datasets[name]['data_label']}{suffix}")
    while True:
        try:
            answer = input(f"番号 (1〜{len(choices)}) / Enterで既定 / qで終了: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == "q":
            return None
        if not answer:
            return default_name
        if answer in choices:
            return choices[answer]
        print("一覧にある番号を入力してください。")


def select_stage2b_data():
    return select_stage_data("2-B", STAGE2B_DATASETS, DEFAULT_STAGE2B_DATASET)


def main():
    parser = argparse.ArgumentParser(description="階層型モデルの定量評価")
    parser.add_argument("--no-gui", action="store_true", help="サマリー画面を出さず、コンソール出力だけにする")
    parser.add_argument("--csv", metavar="PATH", help="全画像の予測結果をCSVに書き出す(指定したときだけ保存)")
    parser.add_argument("--stage", choices=("all", "pipeline", *STAGE_IDS),
                        help="評価対象 (all=個別全ステージ、pipeline=通し評価)")
    parser.add_argument("--stage1-data", choices=tuple(STAGE1_DATASETS),
                        help="Stage 1の評価データ (既定: eval2000 / evaluation)")
    parser.add_argument("--stage2a-data", choices=tuple(STAGE2A_DATASETS),
                        help="Stage2-Aのデータ (evaluation / external2000)")
    parser.add_argument("--pipeline-data", type=Path, help="通し評価セットのルート")
    parser.add_argument("--pipeline-batch", type=int, default=16)
    parser.add_argument("--pipeline-limit", type=int, help="通し評価の少数QA用枚数")
    parser.add_argument("--stage2b-data", choices=tuple(STAGE2B_DATASETS),
                        help="Stage 2-Bの評価データ (既定: main2000 / Stage2B_Main2000)")
    parser.add_argument("--stage2b-report", type=Path, metavar="PATH",
                        help="2-Bのモデルに対応する学習時の evaluation.json")
    parser.add_argument("--stage2b-tta", choices=("auto", "on", "off"), default="auto",
                        help="左右反転スコア平均 (auto=評価レポート／学習設定のttaを参照、記載なしはoff)")
    crop_options = parser.add_mutually_exclusive_group()
    crop_options.add_argument("--stage2b-crop", choices=("on", "off", "aligned"),
                              help="2-Bの顔クロップ (aligned=顔サイズ・位置統一、既定: FaceDetect_ / Hardcoreはoff、従来はon)")
    crop_options.add_argument("--stage2b-already-cropped", action="store_true",
                        help="2-Bの画像が学習時と同じ方法でクロップ済みの場合に指定")
    add_model_arguments(parser)
    args = parser.parse_args()
    stage = args.stage
    model_given = any((args.stage1_model, args.stage2a_model, args.stage2b_model))
    interactive = sys.stdin.isatty() and not (args.default_models or model_given)
    if stage is None and interactive:
        stage = select_evaluation_stage()
        if stage is None:
            return
    stage = stage or "all"
    if stage == "pipeline":
        if args.stage2b_report or args.stage2b_already_cropped or args.stage1_data or args.stage2a_data or args.stage2b_data:
            parser.error("通し評価では--pipeline-dataとモデル横の推論設定を使用してください。")
        from PipelineChecker import main as pipeline_main
        forwarded = ["--batch", str(args.pipeline_batch)]
        for flag, value in (("--data", args.pipeline_data), ("--limit", args.pipeline_limit),
                            ("--stage2b-tta", args.stage2b_tta),
                            ("--csv", args.csv), ("--stage2b-crop", args.stage2b_crop),
                            ("--stage1-model", args.stage1_model), ("--stage2a-model", args.stage2a_model),
                            ("--stage2b-model", args.stage2b_model)):
            if value is not None:
                forwarded.extend((flag, str(value)))
        if args.default_models:
            forwarded.append("--default-models")
        if args.no_gui:
            forwarded.append("--no-gui")
        return pipeline_main(forwarded)
    if args.pipeline_data is not None or args.pipeline_limit is not None:
        parser.error("--pipeline-data/--pipeline-limitは--stage pipelineで指定してください。")
    if args.stage1_data is not None and stage not in ("all", "1"):
        parser.error("--stage1-dataはStage 1の評価で指定してください。")
    if args.stage2a_data is not None and stage not in ("all", "2-A"):
        parser.error("--stage2a-dataはStage2-Aの評価で指定してください。")
    if args.stage2b_data is not None and stage not in ("all", "2-B"):
        parser.error("--stage2b-data は Stage 2-B を評価するときに指定してください")
    if args.stage2b_report is not None and stage not in ("all", "2-B"):
        parser.error("--stage2b-report は Stage 2-B を評価するときに指定してください")
    if args.stage2b_tta != "auto" and stage not in ("all", "2-B"):
        parser.error("--stage2b-ttaはStage2-Bの個別評価で指定してください。")
    if (args.stage2b_already_cropped or args.stage2b_crop) and stage not in ("all", "2-B"):
        parser.error("顔クロップのオプションは Stage 2-B を評価するときに指定してください")

    print("==========================================")
    print(" 階層型モデル 定量評価")
    print("==========================================")
    dataset_1 = args.stage1_data
    if dataset_1 is None and stage in ("all", "1") and interactive:
        dataset_1 = select_stage_data("1", STAGE1_DATASETS, DEFAULT_STAGE1_DATASET)
        if dataset_1 is None:
            return

    dataset = args.stage2b_data
    if dataset is None and stage in ("all", "2-B") and interactive:
        dataset = select_stage2b_data()
        if dataset is None:
            return

    stages = [
        {**cfg, **STAGE1_DATASETS[dataset_1 or DEFAULT_STAGE1_DATASET]} if cfg["id"] == "1"
        else ({**cfg, **STAGE2B_DATASETS[dataset or DEFAULT_STAGE2B_DATASET]} if cfg["id"] == "2-B" else cfg)
        for cfg in STAGES if stage == "all" or cfg["id"] == stage
    ]
    dataset_a = args.stage2a_data
    if dataset_a is None and stage in ("all", "2-A") and interactive:
        dataset_a = select_stage_data("2-A", STAGE2A_DATASETS, DEFAULT_STAGE2A_DATASET)
        if dataset_a is None:
            return
    stages = [{**cfg, **STAGE2A_DATASETS[dataset_a or DEFAULT_STAGE2A_DATASET]} if cfg["id"] == "2-A" else cfg
              for cfg in stages]
    paths = choose_models(parser, args, {cfg["id"]: cfg["model"] for cfg in stages})
    if paths is None:
        return
    stage2b_crop = {"on": True, "off": False}.get(args.stage2b_crop, args.stage2b_crop)
    results = [evaluate_stage({**cfg, "model": paths[cfg["id"]]},
                              args.stage2b_report, args.stage2b_already_cropped,
                              stage2b_crop=stage2b_crop, stage2b_tta=args.stage2b_tta)
               for cfg in stages]
    print_summary(results)

    if args.csv:
        write_csv(results, args.csv)
    if not args.no_gui:
        try:
            show_gui(results)
        except Exception as e:   # tkinterが使えない環境(SSH先のWSLなど)
            print(f"\n[WARN] サマリー画面を表示できませんでした ({type(e).__name__}: {e})。コンソールの結果をご覧ください。")


if __name__ == "__main__":
    main()
