# -*- coding: utf-8 -*-
"""
FinalChecker3.py  --  3段階 階層型 AI生成画像チェッカー

    Stage 1    coco_model_v1            人か、モノか
    Stage 2-A  ObjectModel              モノ → 実写(Real) か AI生成(Fake) か
    Stage 2-B  FaceDetect_v3_balanced_ft_b0_s0    人 → 実写 か AI生成 か

最後に、各モデルの関心領域(Grad-CAM)を表示します(画像ファイルは保存しません)。

使い方:
    python FinalChecker3.py                  画像を番号で選ぶ(何枚でも繰り返し可、q で終了)
    python FinalChecker3.py --image a.jpg    Test_data/image 内の画像を直接指定
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlowの冗長な警告を抑える

import argparse
import platform
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from ModelSelection import (
    add_model_arguments, choose_models, input_size, is_new_model, prepare_raw,
    stage2a_settings, stage2b_class_names, stage2b_crop_enabled,
)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR
while not (PROJECT_ROOT / "Models").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / "Models").exists():
    raise FileNotFoundError("Models フォルダが見つかりません。プロジェクト内にスクリプトを置いてください。")

MODEL_STAGE1_PATH = PROJECT_ROOT / "Models" / "Stage1" / "coco_model_v1.keras"
MODEL_STAGE2A_PATH = PROJECT_ROOT / "Models" / "Stage2-A" / "ObjectModel.keras"
MODEL_STAGE2B_PATH = PROJECT_ROOT / "Models" / "Stage2-B" / "FaceDetect_v3_balanced_ft_b0_s0.keras"
LEGACY_STAGE2B_CROP_PATH = PROJECT_ROOT / "Models" / "Stage2-B" / "2-B_robust.keras"
DEFAULT_MODELS = {"1": MODEL_STAGE1_PATH, "2-A": MODEL_STAGE2A_PATH, "2-B": MODEL_STAGE2B_PATH}

# テスト画像フォルダ(./Test_data/image)。プロジェクト直下 → カレントの順に探す
TEST_IMAGE_DIR = next(
    (p for p in (PROJECT_ROOT / "Test_data" / "image", Path.cwd() / "Test_data" / "image") if p.exists()),
    PROJECT_ROOT / "Test_data" / "image",
)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STAGE1_SIZE = 256
STAGE1_SCALE = 1.0 / 255.0      # このモデルだけ、画素値を0〜1にして入力する
STAGE1_THRESHOLD = 0.5          # 以上なら「人」

STAGE2B_SIZE = 224
FACE_MARGIN = 0.2       # 顔の周りの余白
FACE_MIN_CONF = 0.90    # MTCNNの検出信頼度がこれ未満の顔は無視する

CAM_ALPHA = 0.45        # ヒートマップの濃さ (0〜1)
CAM_GAMMA = 1.5         # 大きいほど、強く反応した場所だけが目立つ

if platform.system() == "Windows":
    plt.rcParams["font.family"] = "Meiryo"  # 日本語ファイル名の文字化け対策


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


CUSTOM_OBJECTS = {
    "AdvancedAugmentation": AdvancedAugmentation,
    "Custom>AdvancedAugmentation": AdvancedAugmentation,
}


def load_keras_model(path: Path):
    """推論専用でロード(compile=False)。Lambda層などで止まった場合は safe_mode=False で再試行。"""
    if path.parent == MODEL_STAGE2B_PATH.parent:
        from EvalChecker import load_keras_model as load_stage2b_model

        return load_stage2b_model(path)
    try:
        return tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)
    except Exception as e:
        print(f"   [WARN] 通常のロードに失敗: {str(e)[:120]}\n   → safe_mode=False で再試行します")
        return tf.keras.models.load_model(
            path, custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False
        )


def load_rgb(path: Path, *, apply_exif=True) -> np.ndarray:
    """RGBのuint8配列で読み、既定ではEXIFの向きを反映する。"""
    with Image.open(path) as image:
        if apply_exif:
            image = ImageOps.exif_transpose(image)
        return np.array(image.convert("RGB"))


def to_input(rgb: np.ndarray, size: int, scale: float) -> np.ndarray:
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(resized.astype(np.float32) * scale, axis=0)


def predict(model, x: np.ndarray) -> float:
    """モデルのクラス1のスコアを返す。"""
    out = np.asarray(model(x, training=False))
    return float(out.reshape(out.shape[0], -1)[0, -1])


_mtcnn = None


def get_mtcnn():
    global _mtcnn
    if _mtcnn is None:
        from mtcnn import MTCNN

        print("⏳ MTCNN (顔検出) を初期化しています...")
        _mtcnn = MTCNN()
    return _mtcnn


def crop_face(rgb: np.ndarray):
    """最も大きい顔を、余白つきで切り出す。見つからなければ中央75%を切り出す。
    戻り値: (切り出し画像, (x, y, w, h), 顔を検出できたか)"""
    h, w = rgb.shape[:2]
    faces = []
    try:
        faces = get_mtcnn().detect_faces(rgb)
    except ImportError:
        print("[WARN] mtcnn が入っていません (pip install mtcnn)。中央クロップで代用します。")
    faces = [f for f in faces if f.get("confidence", 1.0) >= FACE_MIN_CONF]

    if faces:
        face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
        x, y, bw, bh = face["box"]
        x, y = max(0, x), max(0, y)
        nx = max(0, int(x - bw * FACE_MARGIN / 2))
        ny = max(0, int(y - bh * FACE_MARGIN / 2))
        nw = min(w - nx, int(bw * (1 + FACE_MARGIN)))
        nh = min(h - ny, int(bh * (1 + FACE_MARGIN)))
        return rgb[ny:ny + nh, nx:nx + nw], (nx, ny, nw, nh), True

    print("[WARN] 顔が検出できませんでした。中央75%を切り出して判定します。")
    cw, ch = int(w * 0.75), int(h * 0.75)
    sx, sy = (w - cw) // 2, (h - ch) // 2
    return rgb[sy:sy + ch, sx:sx + cw], (sx, sy, cw, ch), False


def aligned_stage2b_input(path, size, detector):
    """evaluation2と同じ顔周りの切り出し・600px JPEG化を再現する。"""
    import io

    rgb = load_rgb(path)
    h, w = rgb.shape[:2]
    faces = [face for face in detector.detect_faces(rgb) if face["confidence"] >= 0.90]
    if len(faces) == 1:
        x, y, bw, bh = faces[0]["box"]
        if min(bw, bh) >= 40:
            side = min(w, h, round(max(bw, bh) * 1.50))
            left = min(max(0, round(x + bw * 0.50 - side * 0.50)), w - side)
            top = min(max(0, round(y + bh * 0.48 - side * 0.50)), h - side)
            width = max(0, min(x + bw, left + side) - max(x, left))
            height = max(0, min(y + bh, top + side) - max(y, top))
            if 0.28 <= width * height / side**2 <= 0.60:
                crop = Image.fromarray(rgb[top:top + side, left:left + side])
                crop = crop.resize((224, 224), Image.LANCZOS).resize((600, 600), Image.BICUBIC)
                with io.BytesIO() as buffer:
                    crop.save(buffer, "JPEG", quality=90, subsampling=2, optimize=True)
                    buffer.seek(0)
                    with Image.open(buffer) as encoded:
                        return prepare_raw(np.asarray(encoded), size), "aligned"
    return prepare_raw(load_rgb(path, apply_exif=False), size), "aligned_fallback"


def stage2b_input(path, rgb, model_path, size, *, prepare_new=False, crop=True):
    if not crop:
        if prepare_new and is_new_model(model_path):
            # 呼び出し側でEXIFの向きを反映したRGBをそのまま使う。
            inputs = prepare_raw(rgb, size)
            return inputs[0].astype(np.uint8), inputs, None, False
        return rgb, to_input(rgb, size, 1.0), None, False
    if model_path == LEGACY_STAGE2B_CROP_PATH:
        from EvalChecker import crop_stage2b_image

        encoded, method = crop_stage2b_image(str(path), get_mtcnn(), cv2)
        image = tf.io.decode_image(encoded, channels=3, expand_animations=False)
        resized = tf.image.resize(image, (size, size), antialias=True)
        return image.numpy(), resized.numpy()[None], None, method == "face"
    image, box, found = crop_face(rgb)
    if prepare_new and is_new_model(model_path):
        inputs = prepare_raw(image, size)
        return inputs[0].astype(np.uint8), inputs, box, found
    return image, to_input(image, size, 1.0), box, found


def _rank(layer):
    try:
        return len(layer.output.shape)
    except Exception:
        return None


def find_tap_layer(model):
    """最後の特徴マップ(4次元出力)を作る層を探す。入れ子のモデル(MobileNetV2など)にも対応。"""
    nested = [l for l in model.layers if isinstance(l, tf.keras.Model) and _rank(l) == 4]
    if nested:
        return max(nested, key=lambda m: len(m.layers))
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.Model):
            found = find_tap_layer(layer)
            if found is not None:
                return found
        elif _rank(layer) == 4:
            return layer
    return None


class GradCam:
    """モデル本体をそのまま呼び出し、特徴マップを途中で捕まえて勾配を取る方式。
    (前処理層や入れ子構造がどうなっていても、元のモデルと同じ計算になる)"""

    def __init__(self, model, name):
        self.model = model
        self.tap = find_tap_layer(model)
        if self.tap is None:
            raise ValueError("特徴マップ(4次元出力)の層が見つかりません")
        print(f"   {name}: Grad-CAMの対象層 = {self.tap.name} (出力 {tuple(self.tap.output.shape)})")

    def __call__(self, x: np.ndarray, positive: bool) -> np.ndarray:
        box = {}
        original_call = self.tap.call
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        with tf.GradientTape() as tape:

            def tapped(*args, **kwargs):
                out = original_call(*args, **kwargs)
                tape.watch(out)  # 凍結(trainable=False)された層でも勾配を追えるようにする
                box["feat"] = out
                return out

            object.__setattr__(self.tap, "call", tapped)
            try:
                preds = self.model(x, training=False)
            finally:
                object.__delattr__(self.tap, "call")
            value = preds[0, -1]

        feats = box["feat"]
        grads = tape.gradient(value, feats)
        if grads is None:
            raise RuntimeError("勾配を計算できませんでした")
        if not positive:          # 予測がクラス0側のときは、クラス0の根拠を見せる
            grads = -grads
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(feats[0] * weights, axis=-1))
        peak = float(tf.reduce_max(cam))
        if peak <= 0 or np.isnan(peak):
            return np.zeros(cam.shape, dtype=np.float32)
        return (cam / peak).numpy()


def saliency_map(model, x: np.ndarray) -> np.ndarray:
    """Grad-CAMが使えないときの代用(入力画素ごとの勾配の大きさ)。"""
    xt = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(xt)
        value = model(xt, training=False)[0, -1]
    grads = tape.gradient(value, xt)[0]
    sal = tf.reduce_max(tf.abs(grads), axis=-1).numpy()
    sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=3)
    peak = sal.max()
    return sal / peak if peak > 0 else np.zeros_like(sal)


def explain(engine, model, x, p, threshold, tag, *, positive=None):
    if engine is not None:
        try:
            return engine(x, p >= threshold if positive is None else positive)
        except Exception as e:
            print(f"[WARN] [{tag}] Grad-CAMに失敗 ({type(e).__name__}: {e})。勾配サリエンシーで代用します。")
    return saliency_map(model, x)


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    cam = np.clip(cam.astype(np.float32), 0, 1) ** CAM_GAMMA
    cam = np.clip(cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    colored = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1.0 - CAM_ALPHA, colored, CAM_ALPHA, 0)


def list_images():
    if not TEST_IMAGE_DIR.exists():
        raise FileNotFoundError(f"テスト画像フォルダが見つかりません: {TEST_IMAGE_DIR}")
    images = sorted(p for p in TEST_IMAGE_DIR.iterdir() if p.suffix.lower() in VALID_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"'{TEST_IMAGE_DIR}' に画像(jpg/png/bmp/webp)がありません。")
    return images


def select_image(images):
    print("\n" + "=" * 60)
    print(f"{TEST_IMAGE_DIR} の画像一覧")
    print("=" * 60)
    for i, p in enumerate(images):
        print(f"  [{i}] {p.name}")
    print("=" * 60)
    while True:
        try:
            s = input(f"番号を入力 (0〜{len(images) - 1}) / q で終了: ").strip()
        except EOFError:
            return None
        if s.lower() in ("q", "quit", "exit"):
            return None
        if s.isdigit() and 0 <= int(s) < len(images):
            return images[int(s)]
        print("[WARN] 正しい番号を半角で入力してください。")


def analyze(path: Path, ctx: dict):
    print("\n" + "-" * 60)
    print(f"判定を開始します: {path.name}")
    rgb = load_rgb(path)

    x1 = to_input(rgb, ctx["size_1"], STAGE1_SCALE)
    p1 = predict(ctx["m1"], x1)
    is_person = p1 >= STAGE1_THRESHOLD
    s1_label = "PERSON" if is_person else "OBJECT"
    conf1 = (p1 if is_person else 1.0 - p1) * 100
    print(f"[Stage 1] {'人' if is_person else 'モノ'} ({conf1:.1f}%)")
    cam1 = explain(ctx["cam1"], ctx["m1"], x1, p1, STAGE1_THRESHOLD, "Stage 1")

    face_box, face_found, face_crop = None, True, False
    if is_person:
        stage_tag = "Stage 2-B (Human)"
        face_crop = stage2b_crop_enabled(ctx["paths"]["2-B"], ctx.get("stage2b_crop"))
        img2, x2, face_box, face_found = stage2b_input(
            path, rgb, ctx["paths"]["2-B"], ctx["size_b"], prepare_new=True, crop=face_crop,
        )
        if not face_crop:
            print("   顔検出クロップなし")
        model2, engine2 = ctx["m2b"], ctx["cam2b"]
        names = stage2b_class_names(ctx["paths"]["2-B"])
    else:
        stage_tag = "Stage 2-A (Object)"
        img2 = rgb
        x2 = to_input(img2, ctx["size_a"], 1.0)
        model2, engine2, names = ctx["m2a"], ctx["cam2a"], ctx["names_a"]

    p2 = predict(model2, x2)
    positive = p2 >= 0.5
    label2 = names[int(positive)]
    is_real = label2 == "real"
    conf2 = (p2 if positive else 1.0 - p2) * 100
    print(f"[{stage_tag}] {label2.upper()} ({conf2:.1f}%)  ※生の出力値 = {p2:.4f}")
    cam2 = explain(engine2, model2, x2, p2, 0.5, stage_tag, positive=positive)

    verdict = "REAL (実写)" if is_real else "FAKE (AI生成)"
    print(f"最終判定: {verdict}")
    print("-" * 60)

    color2 = "green" if is_real else "red"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))

    t0 = f"Input: {path.name}\nStage 1: {s1_label} ({conf1:.1f}%)"
    if face_crop and not face_found:
        t0 += "\n(face not found: center crop used)"
    axes[0].imshow(rgb)
    axes[0].set_title(t0, fontsize=11)
    if face_box is not None:
        x, y, bw, bh = face_box
        axes[0].add_patch(patches.Rectangle((x, y), bw, bh, fill=False, edgecolor="yellow", linewidth=2))

    axes[1].imshow(overlay_heatmap(rgb, cam1))
    axes[1].set_title(f"Stage 1 attention\n(evidence for {s1_label})", fontsize=11)

    axes[2].imshow(overlay_heatmap(img2, cam2))
    axes[2].set_title(
        f"{stage_tag}: {label2.upper()} ({conf2:.1f}%)\nattention on the {'face' if is_person else 'image'}",
        fontsize=12, fontweight="bold", color=color2,
    )
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"FINAL: {s1_label}  ->  {label2.upper()}", fontsize=16, fontweight="bold",
                 color=color2, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.91))  # 上に、最終判定の見出し用の余白を残す(タイトルと重ならないように)

    print("ウィンドウを表示します。閉じると次に進みます。")
    plt.show()
    plt.close(fig)


def build_engine(model, name):
    try:
        return GradCam(model, name)
    except Exception as e:
        print(f"   [WARN] {name}: Grad-CAMを準備できませんでした ({e})。サリエンシーで代用します。")
        return None


def main():
    parser = argparse.ArgumentParser(description="3段階 階層型 AI生成画像チェッカー")
    parser.add_argument("--image", help="Test_data/image 内のファイル名を指定し、画像選択を省略")
    parser.add_argument("--stage2b-crop", choices=("on", "off"),
                        help="Stage 2-Bの顔クロップ (既定: FaceDetect_はoff、従来モデルはon)")
    add_model_arguments(parser)
    args = parser.parse_args()

    paths = choose_models(parser, args, DEFAULT_MODELS)
    if paths is None:
        return
    images = list_images()

    print("⏳ 3つのモデルを読み込んでいます...")
    ctx = {"paths": paths, "stage2b_crop": args.stage2b_crop}
    for stage, key in (("1", "m1"), ("2-A", "m2a"), ("2-B", "m2b")):
        print(f"Stage {stage}: {paths[stage].name}")
        ctx[key] = load_keras_model(paths[stage])
    ctx["size_1"] = input_size(ctx["m1"], STAGE1_SIZE)
    ctx["names_a"], ctx["size_a"] = stage2a_settings(paths["2-A"], ctx["m2a"])
    ctx["size_b"] = input_size(ctx["m2b"], STAGE2B_SIZE)
    ctx["cam1"] = build_engine(ctx["m1"], "Stage 1")
    ctx["cam2a"] = build_engine(ctx["m2a"], "Stage 2-A")
    ctx["cam2b"] = build_engine(ctx["m2b"], "Stage 2-B")
    print("準備が完了しました。")

    if args.image:
        target = TEST_IMAGE_DIR / args.image
        if not target.exists():
            raise FileNotFoundError(f"画像が見つかりません: {target}")
        analyze(target, ctx)
        return

    while True:
        path = select_image(images)
        if path is None:
            print("終了します。")
            break
        try:
            analyze(path, ctx)
        except Exception as e:
            print(f"処理中にエラーが発生しました: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
