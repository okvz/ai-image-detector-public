"""Test an individual stage on images in Test_data/image.

変更点 (Stage 2-B のみ):
  * 顔のクロップを「あり / なし / 両方(比較)」から選べる  (--crop on|off|both でも指定可)
  * 新モデル(ファイル名が FaceDetect_ で始まる)に対応
      - 出力は「Fakeの確率」(1に近いほどFake)。従来モデルは「Realの確率」
      - 入力は 0〜255 のRGB。学習時と同じ前処理(中央の正方形 → 256px → 中央から224px)を行う
"""

import argparse
import math

import numpy as np
from PIL import Image

from FinalChecker import (
    DEFAULT_MODELS,
    STAGE1_SCALE,
    STAGE1_SIZE,
    STAGE2B_SIZE,
    TEST_IMAGE_DIR,
    build_engine,
    explain,
    list_images,
    load_keras_model,
    load_rgb,
    overlay_heatmap,
    plt,
    predict,
    select_image,
    stage2b_input,
    to_input,
)
from ModelSelection import STAGE_IDS, choose_model, input_size, stage2a_settings


THRESHOLD = 0.5
STAGE_LABELS = {"1": "人 / モノ", "2-A": "モノの Real / Fake", "2-B": "人の Real / Fake"}

NEW_MODEL_PREFIX = "FaceDetect_"   # 今回学習したモデルのファイル名の先頭
TRAIN_BASE = 256                   # 学習データの画像サイズ
# 従来モデルでクロップなしにするときの値の倍率。FinalChecker.stage2b_input は
# 従来モデルに 0〜255 のまま (scale=1.0) 入力しているので、同じ値にしています。
OLD_STAGE2B_SCALE = 1.0


def is_new_model(model_path):
    return model_path.name.startswith(NEW_MODEL_PREFIX)


def prepare_raw(image, size):
    """学習時と同じ前処理。中央の正方形 → 256px(LANCZOS) → 中央から size px。値は0〜255のまま。
    戻り値は (1, size, size, 3) の float32。"""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr * 255.0 if arr.max() <= 1.0 else arr
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    base = max(TRAIN_BASE, size)
    img = img.resize((base, base), Image.LANCZOS)
    offset = (base - size) // 2
    out = np.asarray(img, dtype=np.float32)[offset:offset + size, offset:offset + size]
    return out[None]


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


def select_crop():
    """顔のクロップの設定を選ぶ。戻り値は試すモードのリスト(True=クロップあり)。qで None。"""
    options = {"1": [True], "2": [False], "3": [True, False]}
    print("顔のクロップ(Stage 2-B)")
    print("  [1] あり   顔を検出して切り出す")
    print("  [2] なし   画像の中央を切り出す")
    print("  [3] 両方   同じ画像を あり / なし で続けて判定して比較する")
    while True:
        try:
            answer = input("番号 (1〜3) / qで終了: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == "q":
            return None
        if answer in options:
            return options[answer]
        print("一覧にある番号を入力してください。")


def analyze_once(path, model_path, model, engine, names, size, no_gui, stage, crop):
    rgb = load_rgb(path)
    new_model = stage == "2-B" and is_new_model(model_path)
    mode, mode_en = "", ""
    if stage == "2-B":
        if crop:
            display, inputs, _, found = stage2b_input(path, rgb, model_path, size)
            mode = "顔検出クロップ" if found else "顔未検出・中央クロップ"
            mode_en = "face crop" if found else "face not found, center crop"
            if new_model:  # 新モデルは学習時と同じ前処理で作り直す(値は0〜255)
                inputs = prepare_raw(display, size)
        else:
            mode = "クロップなし(中央切り出し)"
            mode_en = "no crop (center)"
            if new_model:
                inputs = prepare_raw(rgb, size)
            else:
                display, inputs = rgb, to_input(rgb, size, OLD_STAGE2B_SCALE)
        if new_model:  # ヒートマップは、モデルに入れた範囲に重ねる
            display = inputs[0].astype(np.uint8)
        print(f"[{mode}]")
    else:
        display = rgb
        inputs = to_input(rgb, size, STAGE1_SCALE if stage == "1" else 1.0)
    score = predict(model, inputs)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"モデル出力が0〜1の範囲外です ({score})")
    label = names[int(score >= THRESHOLD)].upper()
    scores = dict(zip(names, (1.0 - score, score)))
    primary, secondary = ("human", "object") if stage == "1" else ("real", "fake")
    breakdown = f"{primary.title()} {scores[primary]:.2%} / {secondary.title()} {scores[secondary]:.2%}"
    print(f"{path.name} → {label}  |  {breakdown}")
    if no_gui:
        return

    attention = explain(engine, model, inputs, score, THRESHOLD, f"Stage {stage}")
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


def analyze(path, model_path, model, engine, names, size, no_gui, stage, crop_modes):
    if stage != "2-B":
        crop_modes = [None]
    for crop in crop_modes:
        analyze_once(path, model_path, model, engine, names, size, no_gui, stage, crop)


def main(stage=None):
    parser = argparse.ArgumentParser(description="ステージ・モデル・画像を選んで単体判定")
    if stage is None:
        parser.add_argument("--stage", choices=STAGE_IDS, help="テストするステージ")
    parser.add_argument("--model", help="選択したステージのフォルダ内の .keras ファイル名")
    parser.add_argument("--image", help="Test_data/image 内の画像ファイル名")
    parser.add_argument("--crop", choices=["on", "off", "both"],
                        help="Stage 2-B の顔クロップ (on=あり / off=なし / both=両方を比較)")
    parser.add_argument("--no-gui", action="store_true", help="コンソールに結果を表示")
    args = parser.parse_args()
    if stage is None:
        stage = args.stage or select_stage()
    if stage is None:
        return

    try:
        model_path = choose_model(stage, DEFAULT_MODELS[stage], args.model)
        if model_path is None:
            return
        crop_modes = [None]
        if stage == "2-B":
            if args.crop:
                crop_modes = {"on": [True], "off": [False], "both": [True, False]}[args.crop]
            else:
                crop_modes = select_crop()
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

        print(f"Stage {stage} のモデルを読み込みます: {model_path.name}")
        model = load_keras_model(model_path)
        if model.output_shape not in ((None, 1), (None, 2)):
            raise ValueError(f"モデルには1値または2値の分類出力が必要です ({model.output_shape})")
        if stage == "2-A":
            names, size = stage2a_settings(model_path, model)
        elif stage == "1":
            names, size = ("object", "human"), input_size(model, STAGE1_SIZE)
        elif is_new_model(model_path):
            names, size = ("real", "fake"), input_size(model, STAGE2B_SIZE)   # 1に近いほど Fake
        else:
            names, size = ("fake", "real"), input_size(model, STAGE2B_SIZE)   # 1に近いほど Real
        print(f"入力 {size}×{size} RGB / クラス順 {', '.join(names)}")
        engine = None if args.no_gui else build_engine(model, f"Stage {stage}")
        if args.image:
            analyze(path, model_path, model, engine, names, size, args.no_gui, stage, crop_modes)
            return
    except Exception as exc:
        parser.exit(1, f"エラー ({type(exc).__name__}) {exc}\n")

    while path is not None:
        try:
            analyze(path, model_path, model, engine, names, size, args.no_gui, stage, crop_modes)
        except Exception as exc:
            print(f"判定エラー ({type(exc).__name__}) {exc}")
        path = select_image(image_paths)


if __name__ == "__main__":
    main()
