"""Test one stage using the selected model's inference settings."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass

from FinalChecker import (
    DEFAULT_MODELS,
    FACE_MIN_CONF,
    STAGE1_SCALE,
    STAGE1_SIZE,
    STAGE2B_SIZE,
    TEST_IMAGE_DIR,
    aligned_stage2b_input,
    build_engine,
    crop_face,
    cv2,
    explain,
    get_mtcnn,
    list_images,
    load_keras_model,
    load_rgb,
    np,
    overlay_heatmap,
    plt,
    predict,
    select_image,
    tf,
    to_input,
)
from ModelSelection import STAGE_IDS, choose_model, input_size, prepare_raw, stage2a_settings


STAGE_LABELS = {"1": "人 / モノ", "2-A": "モノの Real / Fake", "2-B": "人の Real / Fake"}
METHODS = {
    "resize": "画像全体をリサイズ",
    "center_256": "中央の正方形 → Lanczos 256px → 中央切り出し",
    "robust_face": "MTCNN (最高信頼度・各辺5%) → 保存時の圧縮 → TFリサイズ",
    "beta_tight": "MTCNN (最大面積・全幅3%) → リサイズ → JPEG",
    "beta_black": "MTCNN (最大面積・全幅3%) → リサイズ → Cutout → JPEG",
}
FACE_METHODS = {"robust_face", "beta_tight", "beta_black"}


@dataclass(frozen=True)
class InferenceSettings:
    method: str
    class_names: tuple[str, str]
    size: int
    scale: float = 1.0
    threshold: float = 0.5


def inference_settings(stage, path, model):
    sidecar = path.with_suffix(".inference.json")
    fallback_sizes = {"1": STAGE1_SIZE, "2-A": 224, "2-B": STAGE2B_SIZE}
    allowed_names = {"object", "human"} if stage == "1" else {"real", "fake"}
    size = input_size(model, fallback_sizes[stage])
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        if not isinstance(metadata, dict):
            raise ValueError(f"{sidecar.name} にはJSONオブジェクトを指定してください。")
        unknown = set(metadata) - {"method", "class_names", "scale", "threshold"}
        if unknown:
            raise ValueError(f"{sidecar.name} に未対応の項目があります ({', '.join(sorted(unknown))})")
        method = metadata.get("method")
        names = metadata.get("class_names")
        scale = metadata.get("scale", 1.0)
        threshold = metadata.get("threshold", 0.5)
        allowed_methods = METHODS if stage == "2-B" else {"resize", "center_256"}
        if not isinstance(method, str) or method not in allowed_methods:
            raise ValueError(f"method は {', '.join(sorted(allowed_methods))} から指定してください。")
        if (not isinstance(names, list) or len(names) != 2
                or not all(isinstance(name, str) for name in names)
                or set(names) != allowed_names):
            raise ValueError(f"class_names に {' と '.join(sorted(allowed_names))} をクラス0, 1の順で指定してください。")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale には有限の正数を指定してください。")
        if type(threshold) not in (int, float) or not 0 < threshold < 1:
            raise ValueError("threshold には0と1の間の数を指定してください。")
        print(f"推論設定 {sidecar}")
        return InferenceSettings(method, tuple(names), size, scale, threshold)

    if stage == "1" and path.name == "coco_model_v1.keras":
        return InferenceSettings("resize", ("object", "human"), size, STAGE1_SCALE)
    if stage == "2-A" and (path.name in {
        "ObjectModel.keras", "2-A_DRAGON_Finetuned.keras", "2-A_DRAGON_random.keras",
    } or path.with_suffix(".json").is_file()):
        names, size = stage2a_settings(path, model)
        if path.name.startswith("2-A_DRAGON_"):
            print("DRAGON の学習コードを確認できなかったため、既存のStage 2-A設定を使用します。")
        return InferenceSettings("resize", tuple(names), size)
    if stage == "2-B":
        if (path.name in {
            "2-B_claude.keras", "2-B_hardcore.keras",
            "FaceDetect_v1_efficientnetv2b0.keras", "FaceDetect_v2_baseline_b0.keras",
            "FaceDetect_v2_controlled_b0.keras", "FaceDetect_v2_more_sources_b0.keras",
        }
                or model.name.startswith(("face_detector_", "hardcore_detector_"))):
            return InferenceSettings("center_256", ("real", "fake"), size)
        method = {
            "2-B_robust.keras": "robust_face",
            "HumanModel_Beta_tight.keras": "beta_tight",
            "HumanModel_Beta_black.keras": "beta_black",
        }.get(path.name)
        if method:
            return InferenceSettings(method, ("fake", "real"), size)
    raise ValueError(
        f"{path.name} の学習時の前処理設定が見つかりません。"
        f"モデルと同じフォルダに {sidecar.name} を作り、method と class_names を指定してください。"
    )


def select_stage():
    choices = {str(number): stage for number, stage in enumerate(STAGE_IDS, start=1)}
    print("テストするステージ")
    for number, stage in choices.items():
        print(f"  [{number}] Stage {stage} ({STAGE_LABELS[stage]})")
    while True:
        try:
            answer = input("番号 (1〜3) / qで終了: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == "q":
            return None
        if answer in choices:
            return choices[answer]
        print("一覧にある番号を入力してください。")


def select_crop(default_crop, *, allow_aligned=False):
    """顔のクロップ設定を選ぶ。qで None。"""
    options = {"1": [True], "2": [False], "3": [True, False]}
    print("顔のクロップ(Stage 2-B)")
    print("  [1] あり   顔を検出して切り出す" + (" (既定)" if default_crop else ""))
    print("  [2] なし   顔検出せずに判定する" + ("" if default_crop else " (既定)"))
    print("  [3] 両方   同じ画像を あり / なし で続けて判定して比較する")
    if allow_aligned:
        options["4"] = ["aligned"]
        print("  [4] 顔サイズ・位置を統一 (evaluation2 と同じ処理)")
        options["5"] = ["wide"]
        print("  [5] 広めの顔クロップ (最大の顔・長辺1.5倍の正方形)")
    while True:
        try:
            answer = input(f"番号 (1〜{len(options)}) / Enterで既定 / qで終了: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == "q":
            return None
        if not answer:
            return [default_crop]
        if answer in options:
            return options[answer]
        print("一覧にある番号を入力してください。")


def training_face_input(path, size, method):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"画像を読み込めません ({path})")
    height, width = bgr.shape[:2]
    robust = method == "robust_face"
    # Betaのデータ生成スクリプトはOpenCVのBGRをそのままMTCNNに渡す。
    detection_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if robust else bgr
    faces = get_mtcnn().detect_faces(detection_image)
    if faces and robust:
        x, y, w, h = max(faces, key=lambda face: face["confidence"])["box"]
        x, y = max(0, x), max(0, y)
        mx, my = int(w * 0.05), int(h * 0.05)
        x1, y1 = max(0, x - mx), max(0, y - my)
        x2, y2 = min(width, x + w + mx), min(height, y + h + my)
    elif faces:
        x, y, w, h = max(faces, key=lambda face: face["box"][2] * face["box"][3])["box"]
        x1, y1 = max(0, int(x - w * 0.03 / 2)), max(0, int(y - h * 0.03 / 2))
        x2 = min(width, x1 + int(w * 1.03))
        y2 = min(height, y1 + int(h * 1.03))
    else:
        fraction = 0.75 if robust else 0.60
        w, h = max(1, int(width * fraction)), max(1, int(height * fraction))
        x1, y1 = (width - w) // 2, (height - h) // 2
        x2, y2 = x1 + w, y1 + h
    cropped = bgr[y1:y2, x1:x2]
    if not cropped.size:
        raise ValueError(f"顔の切り出し結果が空です ({path})")

    if not robust:
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_LINEAR)
        if method == "beta_black":
            # 学習データと同じマスク範囲。同一画像の判定を再現できるようにする。
            rng = random.Random(hashlib.sha256(cropped.tobytes()).digest())
            for _ in range(3):
                h, w = int(size * rng.uniform(0.1, 0.3)), int(size * rng.uniform(0.1, 0.3))
                y, x = rng.randint(0, size - h), rng.randint(0, size - w)
                cropped[y:y + h, x:x + w] = 0

    extension = ".png" if robust and path.suffix.lower() == ".png" else ".jpg"
    success, encoded = cv2.imencode(extension, cropped)
    if not success:
        raise ValueError(f"切り出し画像を {extension} に変換できません ({path})")
    image = tf.io.decode_image(encoded.tobytes(), channels=3, expand_animations=False)
    resized = tf.image.resize(image, (size, size), antialias=robust)
    return resized.numpy()[None], bool(faces)


def wide_face_input(rgb, size):
    faces = [face for face in get_mtcnn().detect_faces(rgb)
             if face.get("confidence", 1.0) >= FACE_MIN_CONF]
    if not faces:
        return prepare_raw(rgb, size), False
    face = max(faces, key=lambda item: item["box"][2] * item["box"][3])
    x, y, width, height = face["box"]
    image_height, image_width = rgb.shape[:2]
    side = min(image_width, image_height, max(1, round(max(width, height) * 1.5)))
    left = min(max(0, round(x + width / 2 - side / 2)), image_width - side)
    top = min(max(0, round(y + height / 2 - side / 2)), image_height - side)
    return prepare_raw(rgb[top:top + side, left:left + side], size), True


def prepare_input(path, rgb, settings, crop):
    size, method = settings.size, settings.method
    mode, mode_en = "", ""
    if crop == "aligned":
        inputs, method = aligned_stage2b_input(path, size, get_mtcnn())
        mode = "顔サイズ・位置を統一" if method == "aligned" else "統一条件外・通常の中央切り出し"
        mode_en = "matched face framing" if method == "aligned" else "standard center crop fallback"
    elif crop == "wide":
        inputs, found = wide_face_input(rgb, size)
        mode = "広めの顔クロップ (長辺1.5倍)" if found else "顔未検出・通常の中央切り出し"
        mode_en = "wide face crop (1.5x)" if found else "face not found, center crop"
    elif crop and method in FACE_METHODS:
        inputs, found = training_face_input(path, size, method)
        mode = "学習条件の顔クロップ" if found else "顔未検出・学習条件の中央クロップ"
        mode_en = "training face crop" if found else "training center fallback"
    else:
        if crop:
            rgb, _, found = crop_face(rgb)
            mode = "顔検出クロップ" if found else "顔未検出・中央クロップ"
            mode_en = "face crop" if found else "face not found, center crop"
        elif crop is False:
            mode = "顔検出なし・中央切り出し" if method == "center_256" else "顔クロップなし"
            mode_en = "center crop" if method == "center_256" else "no face crop"
        if method == "center_256":
            inputs = prepare_raw(rgb, size)
        elif method in FACE_METHODS:
            inputs = tf.image.resize(rgb, (size, size), antialias=(method == "robust_face")).numpy()[None]
        else:
            inputs = to_input(rgb, size, 1.0)
    display = np.clip(np.rint(inputs[0]), 0, 255).astype(np.uint8)
    return display, inputs * settings.scale, mode, mode_en


def analyze_once(path, model_path, model, engine, settings, no_gui, stage, crop):
    rgb = load_rgb(path, apply_exif=True)
    display, inputs, mode, mode_en = prepare_input(path, rgb, settings, crop)
    if mode:
        print(f"[{mode}]")
    score = predict(model, inputs)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"モデル出力が0〜1の範囲外です ({score})")
    positive = score >= settings.threshold
    label = settings.class_names[int(positive)].upper()
    scores = dict(zip(settings.class_names, (1.0 - score, score)))
    primary, secondary = ("human", "object") if stage == "1" else ("real", "fake")
    breakdown = f"{primary.title()} {scores[primary]:.2%} / {secondary.title()} {scores[secondary]:.2%}"
    print(f"{path.name} → {label}  |  {breakdown}")
    if no_gui:
        return

    attention = explain(engine, model, inputs, score, settings.threshold, f"Stage {stage}", positive=positive)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    try:
        axes[0].imshow(rgb)
        axes[0].set_title(path.name)
        axes[1].imshow(overlay_heatmap(display, attention))
        axes[1].set_title(f"Stage {stage} attention" + (f" / {mode_en}" if mode_en else ""))
        for axis in axes:
            axis.axis("off")
        fig.suptitle(f"{model_path.name}  |  {label}\n{breakdown}")
        fig.tight_layout()
        plt.show()
    finally:
        plt.close(fig)


def analyze(path, model_path, model, engine, settings, no_gui, stage, crop_modes):
    for crop in crop_modes:
        analyze_once(path, model_path, model, engine, settings, no_gui, stage, crop)


def main(stage=None):
    parser = argparse.ArgumentParser(
        description="ステージ・モデル・画像を選び、モデルごとの前処理で単体判定",
        epilog='追加モデルは隣の <モデル名>.inference.json で設定できます。'
               '例: {"method":"resize","class_names":["fake","real"],"scale":1,"threshold":0.5} '
               f'method: {", ".join(METHODS)}。class_names は出力0, 1の順です。',
    )
    if stage is None:
        parser.add_argument("--stage", choices=STAGE_IDS, help="テストするステージ")
    parser.add_argument("--model", help="選択したステージのフォルダ内の .keras ファイル名")
    parser.add_argument("--image", help="Test_data/image 内の画像ファイル名")
    parser.add_argument("--crop", choices=["on", "off", "both", "aligned", "wide"],
                        help="Stage 2-B の顔クロップ (on=あり / off=なし / both=両方を比較 / aligned=顔サイズ・位置統一 / wide=広め・長辺1.5倍)")
    parser.add_argument("--no-gui", action="store_true", help="コンソールに結果を表示")
    args = parser.parse_args()
    if stage is None:
        stage = args.stage or select_stage()
    if stage is None:
        return
    if args.crop in ("aligned", "wide") and stage != "2-B":
        parser.error(f"--crop {args.crop} は Stage 2-B のオプションです。")

    try:
        model_path = choose_model(stage, DEFAULT_MODELS[stage], args.model)
        if model_path is None:
            return
        print(f"Stage {stage} のモデルを読み込みます: {model_path.name}")
        model = load_keras_model(model_path)
        if model.output_shape not in ((None, 1), (None, 2)):
            raise ValueError(f"モデルには1値または2値の分類出力が必要です ({model.output_shape})")
        settings = inference_settings(stage, model_path, model)
        print(f"既定の前処理 {METHODS[settings.method]}")
        print(f"入力 {settings.size}×{settings.size} RGB / 画素倍率 {settings.scale:g}"
              f" / クラス順 {', '.join(settings.class_names)} / しきい値 {settings.threshold:g}")
        crop_modes = [None]
        if stage == "2-B":
            default_crop = settings.method in FACE_METHODS
            allow_aligned = settings.method == "center_256"
            if args.crop in ("aligned", "wide") and not allow_aligned:
                raise ValueError(f"{args.crop} は中央切り出しを使う Stage 2-B モデルで使用してください。")
            if args.crop:
                crop_modes = {"on": [True], "off": [False], "both": [True, False],
                              "aligned": ["aligned"], "wide": ["wide"]}[args.crop]
            elif args.image:
                crop_modes = [default_crop]
            else:
                crop_modes = select_crop(default_crop, allow_aligned=allow_aligned)
                if crop_modes is None:
                    return
        images = {path.name: path for path in list_images() if path.is_file()}
        if not images:
            raise ValueError(f"画像が見つかりません ({TEST_IMAGE_DIR})")
        if args.image and args.image not in images:
            raise ValueError(f"{TEST_IMAGE_DIR} に画像 {args.image!r} が見つかりません。")
        image_paths = list(images.values())
        path = images[args.image] if args.image else select_image(image_paths)
        if path is None:
            return

        engine = None if args.no_gui else build_engine(model, f"Stage {stage}")
        if args.image:
            analyze(path, model_path, model, engine, settings, args.no_gui, stage, crop_modes)
            return
    except Exception as exc:
        parser.exit(1, f"エラー ({type(exc).__name__}) {exc}\n")

    while path is not None:
        try:
            analyze(path, model_path, model, engine, settings, args.no_gui, stage, crop_modes)
        except Exception as exc:
            print(f"判定エラー ({type(exc).__name__}) {exc}")
        path = select_image(image_paths)


if __name__ == "__main__":
    main()
