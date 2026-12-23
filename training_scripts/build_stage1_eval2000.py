# -*- coding: utf-8 -*-
"""Stage 1 専用 2,000枚定量評価セット (Stage1_Eval2000) の構築スクリプト。

構成 (計 2,000 枚、すべて 256x256 RGB JPEG quality=90):
  human/ (1,000枚)
    - FairFace 実写人物ポートレート: 350枚 (Hierarchical_External2000_20261203/human/real)
    - SDXL/FLUX.1 AI生成人物ポートレート: 350枚 (Hierarchical_External2000_20261203/human/fake)
    - COCO val2017 自然シーン・全身人物 (学習/検証未使用分, 人物面積>=8%): 300枚
  object/ (1,000枚)
    - ImageNet 実写物体 (人物・顔・手スクリーニング済み): 450枚 (Hierarchical_External2000_20261203/object/real)
    - GenImage (ADM/GLIDE) AI生成物体 (人物・顔・手スクリーニング済み): 450枚 (Hierarchical_External2000_20261203/object/fake)
    - シミュラクラ／パレイドリア (新規シード 20261204, 3黒丸含む): 100枚
"""
import csv
import hashlib
import math
import random
import shutil
import tarfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SEED = 20261204
EXT_ROOT = Path(r"C:\Users\okvz-\Desktop\Dataset\Hierarchical_External2000_20261203")
COCO_TAR = Path(r"C:\Users\okvz-\Documents\Codex\2026-11-18\c\work\hardfake_v4_20261203\stage1_eval_coco300.tar")
OUT_ROOT = Path(r"C:\Users\okvz-\Desktop\HierarchicalStructure\Test_data\Stage1_Eval2000")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_simulacra_image(idx: int, rng: random.Random) -> Image.Image:
    """シミュラクラ／パレイドリア評価用の新規合成画像 (256x256 RGB) を生成する。"""
    W, H = 256, 256
    # 1枚目は報告された典型例「白背景に逆三角形の3つの黒丸」を厳密再現
    if idx == 0:
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        r = 26
        for cx, cy in ((86, 94), (170, 94), (128, 170)):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0))
        return img

    kind = idx % 7
    # 背景色（単色 or グラデーション風 or 微妙なノイズ）
    if rng.random() < 0.55:
        v = rng.randint(215, 255)
        bg = (v, max(0, v - rng.randint(0, 12)), max(0, v - rng.randint(0, 12)))
    else:
        bg = (rng.randint(30, 230), rng.randint(30, 230), rng.randint(30, 230))
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    # 補色に近い前景色
    lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    if lum > 130:
        fg = (rng.randint(0, 65), rng.randint(0, 65), rng.randint(0, 65))
    else:
        fg = (rng.randint(195, 255), rng.randint(195, 255), rng.randint(195, 255))
    accent = (rng.randint(40, 220), rng.randint(40, 220), rng.randint(40, 220))

    cx0 = W // 2 + rng.randint(-28, 28)
    cy0 = H // 2 + rng.randint(-24, 24)

    if kind in (0, 1):
        # 3つの丸（逆三角形配置・サイズ/間隔/色バリエーション）
        dx = rng.randint(28, 62)
        dy_top = rng.randint(20, 48)
        dy_bot = rng.randint(28, 62)
        r_eye = rng.randint(10, 30)
        r_mouth = rng.randint(10, 32)
        if rng.random() < 0.35:
            # 外枠の円や角丸四角を追加（ボタン・標識・皿など）
            pad = rng.randint(76, 106)
            draw.ellipse((cx0 - pad, cy0 - pad, cx0 + pad, cy0 + pad),
                         outline=fg, width=rng.randint(3, 8))
        for x, y, r in ((cx0 - dx, cy0 - dy_top, r_eye),
                        (cx0 + dx, cy0 - dy_top, r_eye),
                        (cx0, cy0 + dy_bot, r_mouth)):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=fg)
    elif kind == 2:
        # コンセント（2本の縦スリット＋下のアース穴＋プレート）
        pw, ph = rng.randint(70, 96), rng.randint(90, 112)
        plate_col = (min(255, bg[0] + 20), min(255, bg[1] + 20), min(255, bg[2] + 20)) if lum < 220 else (245, 245, 240)
        draw.rounded_rectangle((cx0 - pw, cy0 - ph, cx0 + pw, cy0 + ph), radius=14,
                               fill=plate_col, outline=fg, width=4)
        sw, sh = rng.randint(7, 13), rng.randint(24, 38)
        dx = rng.randint(24, 40)
        draw.rectangle((cx0 - dx - sw // 2, cy0 - 38, cx0 - dx + sw // 2, cy0 - 38 + sh), fill=fg)
        draw.rectangle((cx0 + dx - sw // 2, cy0 - 38, cx0 + dx + sw // 2, cy0 - 38 + sh), fill=fg)
        r = rng.randint(11, 18)
        draw.chord((cx0 - r, cy0 + 18, cx0 + r, cy0 + 18 + 2 * r), start=180, end=360, fill=fg)
        draw.rectangle((cx0 - r, cy0 + 18 + r, cx0 + r, cy0 + 18 + 2 * r), fill=fg)
    elif kind == 3:
        # 車のフロントマスク風（ヘッドライト2つ＋中央グリル）
        bw, bh = rng.randint(85, 112), rng.randint(46, 68)
        draw.rounded_rectangle((cx0 - bw, cy0 - bh, cx0 + bw, cy0 + bh), radius=20,
                               fill=accent, outline=fg, width=4)
        lr = rng.randint(15, 24)
        dx = bw - lr - rng.randint(10, 18)
        draw.ellipse((cx0 - dx - lr, cy0 - 18 - lr, cx0 - dx + lr, cy0 - 18 + lr), fill=(250, 250, 220), outline=fg, width=3)
        draw.ellipse((cx0 + dx - lr, cy0 - 18 - lr, cx0 + dx + lr, cy0 - 18 + lr), fill=(250, 250, 220), outline=fg, width=3)
        gw, gh = rng.randint(36, 56), rng.randint(14, 24)
        draw.rounded_rectangle((cx0 - gw, cy0 + 8, cx0 + gw, cy0 + 8 + gh), radius=6, fill=fg)
    elif kind == 4:
        # 時計・メーター風（文字盤＋10時10分の針＋丸い目盛り）
        rad = rng.randint(72, 102)
        draw.ellipse((cx0 - rad, cy0 - rad, cx0 + rad, cy0 + rad), fill=(250, 250, 250), outline=fg, width=6)
        for deg in range(0, 360, 30):
            a = math.radians(deg)
            x1 = cx0 + int((rad - 14) * math.cos(a))
            y1 = cy0 + int((rad - 14) * math.sin(a))
            x2 = cx0 + int((rad - 5) * math.cos(a))
            y2 = cy0 + int((rad - 5) * math.sin(a))
            draw.line((x1, y1, x2, y2), fill=fg, width=3)
        draw.ellipse((cx0 - 30, cy0 - 28, cx0 - 14, cy0 - 12), fill=fg)
        draw.ellipse((cx0 + 14, cy0 - 28, cx0 + 30, cy0 - 12), fill=fg)
        draw.arc((cx0 - 34, cy0 - 6, cx0 + 34, cy0 + 44), start=15, end=165, fill=fg, width=5)
    elif kind == 5:
        # ボタン・ネジ穴・工業部品（円盤＋2〜4穴）
        rad = rng.randint(68, 100)
        draw.ellipse((cx0 - rad, cy0 - rad, cx0 + rad, cy0 + rad), fill=accent, outline=fg, width=5)
        draw.ellipse((cx0 - rad + 12, cy0 - rad + 12, cx0 + rad - 12, cy0 + rad - 12), outline=fg, width=2)
        r = rng.randint(10, 18)
        pts = [(cx0 - 26, cy0 - 22), (cx0 + 26, cy0 - 22), (cx0, cy0 + 28)]
        for x, y in pts:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=bg, outline=fg, width=2)
    else:
        # 幾何学的な顔風マーク（三角・四角・弧の組み合わせ）
        s = rng.randint(14, 28)
        dx = rng.randint(32, 54)
        draw.rectangle((cx0 - dx - s, cy0 - 36 - s, cx0 - dx + s, cy0 - 36 + s), fill=fg)
        draw.rectangle((cx0 + dx - s, cy0 - 36 - s, cx0 + dx + s, cy0 - 36 + s), fill=fg)
        draw.polygon([(cx0, cy0 - 6), (cx0 - 16, cy0 + 22), (cx0 + 16, cy0 + 22)], fill=fg)
        draw.arc((cx0 - 44, cy0 + 18, cx0 + 44, cy0 + 68), start=10, end=170, fill=fg, width=rng.randint(5, 10))

    # 軽い回転やぼかしで自然な撮影ばらつきを付与
    if rng.random() < 0.45:
        img = img.rotate(rng.uniform(-14, 14), resample=Image.Resampling.BICUBIC, fillcolor=bg)
    if rng.random() < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.3)))
    return img


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    human_dir = OUT_ROOT / "human"
    object_dir = OUT_ROOT / "object"
    human_dir.mkdir(parents=True, exist_ok=True)
    object_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    manifest_rows = []

    def copy_subset(src_dir: Path, dst_dir: Path, count: int, prefix: str, label: str, subset: str):
        files = sorted(src_dir.glob("*.jpg"))
        assert len(files) >= count, f"{src_dir} has only {len(files)} files (need {count})"
        chosen = sorted(rng.sample(files, count))
        for i, src in enumerate(chosen, start=1):
            dst = dst_dir / f"{prefix}_{i:04d}.jpg"
            shutil.copy2(src, dst)
            manifest_rows.append({
                "file": f"{label}/{dst.name}",
                "label": label,
                "subset": subset,
                "source_origin": str(src.relative_to(EXT_ROOT)),
                "sha256": sha256_file(dst),
            })

    # 1. Human (1,000枚)
    copy_subset(EXT_ROOT / "human" / "real", human_dir, 350, "human_real_fairface", "human", "human_real_portrait")
    copy_subset(EXT_ROOT / "human" / "fake", human_dir, 350, "human_fake_sdxlflux", "human", "human_fake_portrait")

    # COCO val2017 unused prominent person scenes (300枚)
    assert COCO_TAR.is_file(), f"Missing {COCO_TAR}"
    with tarfile.open(COCO_TAR, "r") as tf:
        members = sorted(tf.getmembers(), key=lambda m: m.name)
        assert len(members) == 300, f"Expected 300 COCO scenes, got {len(members)}"
        for i, m in enumerate(members, start=1):
            dst = human_dir / f"human_scene_coco_{i:04d}.jpg"
            data = tf.extractfile(m).read()
            dst.write_bytes(data)
            manifest_rows.append({
                "file": f"human/{dst.name}",
                "label": "human",
                "subset": "human_scene_coco",
                "source_origin": f"coco_val2017_unused/{m.name}",
                "sha256": sha256_file(dst),
            })

    # 2. Object (1,000枚)
    copy_subset(EXT_ROOT / "object" / "real", object_dir, 450, "object_real_imagenet", "object", "object_real_clean")
    copy_subset(EXT_ROOT / "object" / "fake", object_dir, 450, "object_fake_genimage", "object", "object_fake_clean")

    # Simulacra / Pareidolia (100枚, 新規シード)
    sim_rng = random.Random(SEED + 99)
    for i in range(100):
        img = make_simulacra_image(i, sim_rng)
        dst = object_dir / f"object_simulacra_{i + 1:04d}.jpg"
        img.save(dst, format="JPEG", quality=90, subsampling=2)
        manifest_rows.append({
            "file": f"object/{dst.name}",
            "label": "object",
            "subset": "object_simulacra",
            "source_origin": "synthetic_simulacra_seed20261204_exact3dots" if i == 0 else f"synthetic_simulacra_seed20261204_kind{i % 7}",
            "sha256": sha256_file(dst),
        })

    # manifest.csv & README.txt
    with (OUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "subset", "source_origin", "sha256"])
        w.writeheader()
        w.writerows(manifest_rows)

    readme = """Stage1_Eval2000 (Stage 1 専用 定量評価セット・2,000枚)
作成日: 2026-12-04 (学習への使用禁止)

全画像: 256x256 RGB JPEG (quality=90)

構成:
  human/ (1,000枚)
    - human_real_portrait (350枚): FairFace 実写人物ポートレート
    - human_fake_portrait (350枚): SDXL / FLUX.1 AI生成人物ポートレート
    - human_scene_coco    (300枚): COCO val2017 未使用分 (人物面積>=8%の明確な人物シーン)
  object/ (1,000枚)
    - object_real_clean   (450枚): GenImage ImageNet 実写物体 (人物・顔・手スクリーニング済み)
    - object_fake_clean   (450枚): GenImage ADM/GLIDE AI生成物体 (人物・顔・手スクリーニング済み)
    - object_simulacra    (100枚): シミュラクラ／パレイドリア対策テスト (3つの黒丸含む新規シード)

特徴:
  - Stage 1 学習・検証データ (HumanVsObject_v2_20261203) との重複ゼロ
  - 従来の evaluation/Stage1 (92枚) で見つかった「Objectへの人物混入」を排除
  - 実写・AI生成の両方の人物/物体＋シミュラクラをバランスよく定量評価可能
"""
    (OUT_ROOT / "README.txt").write_text(readme, encoding="utf-8")

    h_cnt = len(list(human_dir.glob("*.jpg")))
    o_cnt = len(list(object_dir.glob("*.jpg")))
    unique_hashes = len({r["sha256"] for r in manifest_rows})
    total_bytes = sum(p.stat().st_size for p in OUT_ROOT.rglob("*") if p.is_file())
    print(f"DONE: human={h_cnt}, object={o_cnt}, total={h_cnt + o_cnt}, unique_sha256={unique_hashes}, size_mib={total_bytes / (1024 * 1024):.2f}")


if __name__ == "__main__":
    main()
