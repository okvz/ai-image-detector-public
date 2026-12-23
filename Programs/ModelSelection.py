"""Shared model selection for the stage checkers."""

import json

STAGE_IDS = ("1", "2-A", "2-B")


def choose_model(stage, default, filename=None, use_default=False):
    directory = default.parent
    models = sorted(path for path in directory.glob("*")
                    if path.is_file() and path.suffix.lower() == ".keras")
    if filename is not None or use_default:
        name = filename if filename is not None else default.name
        model = next((path for path in models if path.name == name), None)
        if model is None:
            raise ValueError(f"{directory} にモデル {name!r} がありません。")
        return model
    if not models:
        raise ValueError(f".keras モデルがありません ({directory})")

    print(f"\nStage {stage} のモデル ({directory})")
    for index, path in enumerate(models, 1):
        suffix = " (既定)" if path == default else ""
        print(f"  [{index}] {path.name}{suffix}")
    while True:
        try:
            answer = input(f"番号 (1〜{len(models)}) / Enterで既定 / qで終了: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer.lower() == "q":
            return None
        if not answer and default in models:
            return default
        for index, path in enumerate(models, 1):
            if answer == str(index):
                return path
        print("一覧にある番号を入力してください。")


def add_model_arguments(parser):
    for stage in STAGE_IDS:
        parser.add_argument(f"--stage{stage.replace('-', '').lower()}-model", metavar="FILE",
                            help=f"Stage {stage} のフォルダ内のモデルファイル名")
    parser.add_argument("--default-models", action="store_true",
                        help="モデル選択を省略し、個別指定がなければ既定モデルを使用")


def choose_models(parser, args, defaults):
    selected = {}
    for stage, default in defaults.items():
        filename = getattr(args, f"stage{stage.replace('-', '').lower()}_model")
        try:
            model = choose_model(stage, default, filename, args.default_models)
        except ValueError as exc:
            parser.error(str(exc))
        if model is None:
            return None
        selected[stage] = model
    return selected


def input_size(model, fallback):
    shape = model.input_shape
    if isinstance(shape, list) or len(shape) != 4 or shape[-1] != 3:
        raise ValueError(f"単一のRGB画像入力を持つモデルが必要です ({shape})")
    size = shape[1] or shape[2] or fallback
    if any(dimension not in (None, size) for dimension in shape[1:3]):
        raise ValueError(f"正方形の画像入力を持つモデルが必要です ({shape})")
    return size


def stage2a_settings(path, model):
    candidates = [path.with_suffix(".json"), path.parent / "metadata.json"]
    if path.name == "ObjectModel.keras":
        candidates.append(path.parents[2] / "output" / "metadata.json")
    metadata = {}
    for candidate in candidates:
        if candidate.is_file():
            metadata = json.loads(candidate.read_text(encoding="utf-8-sig"))
            print(f"メタデータ {candidate}")
            break
    names = [name.lower() for name in metadata.get("class_names", ["fake", "real"])]
    if sorted(names) != ["fake", "real"]:
        raise ValueError("class_names に fake と real をモデルのクラス順で指定してください。")
    size = metadata.get("image_size", 224)
    if isinstance(size, (list, tuple)):
        if len(size) not in (1, 2) or size[0] != size[-1]:
            raise ValueError("image_size には正方形のサイズを指定してください。")
        size = size[0]
    size = int(size)
    actual_size = input_size(model, size)
    if actual_size < 1 or ("image_size" in metadata and actual_size != size):
        raise ValueError(f"画像サイズ {size} がモデルの入力形状 {model.input_shape} と一致しません。")
    return names, actual_size



def is_new_model(model_path, model=None):
    """Recognize Fake-positive training families even after a custom --name."""
    return (
        model_path.name.startswith("FaceDetect_")
        or model_path.name in ("2-B_claude.keras", "2-B_hardcore.keras", "2-B_gemini.keras")
        or (model is not None and getattr(model, "name", "").startswith(
            ("face_detector_", "hardcore_detector_")
        ))
    )


def stage2b_crop_enabled(model_path, mode=None):
    if mode is None:
        return not is_new_model(model_path)
    return mode == "on"


def stage2b_class_names(model_path):
    return ("real", "fake") if is_new_model(model_path) else ("fake", "real")


def prepare_raw(image, size):
    """学習時と同じ前処理。中央の正方形 → 256px(LANCZOS) → 中央から size px。値は0〜255のまま。
    戻り値は (1, size, size, 3) の float32。"""
    import numpy as np
    from PIL import Image

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr * 255.0 if arr.max() <= 1.0 else arr
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    base = max(256, size)
    img = img.resize((base, base), Image.LANCZOS)
    offset = (base - size) // 2
    out = np.asarray(img, dtype=np.float32)[offset:offset + size, offset:offset + size]
    return out[None]
