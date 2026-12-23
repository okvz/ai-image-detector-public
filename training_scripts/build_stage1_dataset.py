"""Build Stage 1 (Human vs Object) dataset on WSL with anti-simulacra hard negatives.

Train (~17,000 images):
  - Human (8,500): COCO train2017 person (4,500) + V5 SourceCV train real faces (2,000) + AI faces (2,000)
  - Object (8,500): COCO train2017 non-person (6,500) + synthetic simulacra/pareidolia hard negatives (2,000)
Val (~2,100 images):
  - Human (1,000): COCO val2017 person
  - Object (1,100): COCO val2017 non-person (1,000) + unseen synthetic simulacra hard negatives (100)

Strictly independent from Windows fixed test Test_data/evaluation/Stage1 (VOC2007 92 images).
"""
import csv
import io
import json
import math
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path.home() / "HierarchicalStructure"
OUT = ROOT / "TrainingData/Stage1/HumanVsObject_v2_20261203"
V5 = ROOT / "TrainingData/Stage2-B/Generalization_v5_SourceCV"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def ensure_annotations(ann_dir: Path):
    tr_json = ann_dir / "annotations/instances_train2017.json"
    va_json = ann_dir / "annotations/instances_val2017.json"
    if tr_json.exists() and va_json.exists():
        return tr_json, va_json
    ann_dir.mkdir(parents=True, exist_ok=True)
    zpath = ann_dir / "annotations_trainval2017.zip"
    if not zpath.exists():
        print("Downloading COCO 2017 annotations (~241MB)...", flush=True)
        urllib.request.urlretrieve(ANN_URL, zpath)
    with zipfile.ZipFile(zpath) as zf:
        for member in ("annotations/instances_train2017.json", "annotations/instances_val2017.json"):
            zf.extract(member, ann_dir)
    zpath.unlink(missing_ok=True)
    return tr_json, va_json


def split_coco_ids(ann_path: Path):
    data = json.loads(ann_path.read_text())
    person_img_ids = {a["image_id"] for a in data["annotations"] if a["category_id"] == 1}
    humans, objects = [], []
    for img in data["images"]:
        if img["id"] in person_img_ids:
            humans.append(img["file_name"])
        else:
            objects.append(img["file_name"])
    return sorted(humans), sorted(objects)


def download_one(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 500:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                # Resize keeping aspect ratio if huge to save disk/IO
                if max(im.size) > 512:
                    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                im.save(dst, format="JPEG", quality=92)
            return True
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return False


def download_batch(split_name: str, filenames, dst_dir: Path, target_n: int, prefix: str):
    dst_dir.mkdir(parents=True, exist_ok=True)
    existing = list(dst_dir.glob(f"{prefix}_*.jpg"))
    if len(existing) >= target_n:
        print(f"[{prefix}] already has {len(existing)} >= {target_n}", flush=True)
        return len(existing)

    tasks = []
    for fn in filenames[: int(target_n * 1.15)]:
        url = f"http://images.cocodataset.org/{split_name}/{fn}"
        dst = dst_dir / f"{prefix}_{fn}"
        tasks.append((url, dst))

    ok = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(download_one, u, d) for u, d in tasks]
        for fut in as_completed(futs):
            if fut.result():
                ok += 1
                if ok % 1000 == 0:
                    print(f"[{prefix}] {ok}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
            if ok >= target_n:
                break
    # Trim extras beyond target_n if any
    all_files = sorted(dst_dir.glob(f"{prefix}_*.jpg"))
    for extra in all_files[target_n:]:
        extra.unlink(missing_ok=True)
    final_n = len(list(dst_dir.glob(f"{prefix}_*.jpg")))
    print(f"[{prefix}] DONE {final_n} ({time.time()-t0:.1f}s)", flush=True)
    return final_n


def generate_simulacra_image(rng: np.random.Generator, kind: int) -> Image.Image:
    """Generate hard-negative non-human images that trigger pareidolia / simulacra."""
    W = H = 256
    # Diverse backgrounds: solid white, light/dark gray, random color, gradient, subtle noise
    bg_mode = int(rng.integers(0, 5))
    if bg_mode == 0:
        bg = (255, 255, 255)
        img = Image.new("RGB", (W, H), bg)
    elif bg_mode == 1:
        v = int(rng.integers(200, 256))
        img = Image.new("RGB", (W, H), (v, v, v))
    elif bg_mode == 2:
        bg = tuple(int(c) for c in rng.integers(0, 256, size=3))
        img = Image.new("RGB", (W, H), bg)
    elif bg_mode == 3:
        c1 = rng.integers(0, 256, size=3).astype(np.float32)
        c2 = rng.integers(0, 256, size=3).astype(np.float32)
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        arr = (c1 * (1 - t) + c2 * t).clip(0, 255).astype(np.uint8)
        arr = np.broadcast_to(arr, (H, W, 3)).copy()
        img = Image.fromarray(arr)
    else:
        base = rng.integers(140, 250, size=3)
        noise = rng.normal(0, rng.uniform(5, 20), (H, W, 3))
        arr = np.clip(base + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    draw = ImageDraw.Draw(img)

    def rand_fg():
        if rng.random() < 0.55:
            v = int(rng.integers(0, 40))
            return (v, v, v)
        return tuple(int(c) for c in rng.integers(0, 220, size=3))

    if kind == 0:
        # Classic 3-dot inverted triangle (exact simulacra / pareidolia pattern!)
        cx = float(rng.uniform(85, 171))
        cy = float(rng.uniform(85, 171))
        dx = float(rng.uniform(22, 68))
        dy_up = float(rng.uniform(15, 50))
        dy_dn = float(rng.uniform(25, 70))
        r_eye = float(rng.uniform(7, 26))
        r_mouth = float(rng.uniform(7, 28))
        fg = rand_fg()
        # Optional outer circle/box (outlet / smiley / button / clock)
        if rng.random() < 0.35:
            R = max(dx, dy_dn) + r_mouth + float(rng.uniform(12, 35))
            outline = rand_fg()
            if rng.random() < 0.5:
                draw.ellipse([cx - R, cy - R, cx + R, cy + R], outline=outline, width=int(rng.integers(2, 8)))
            else:
                draw.rectangle([cx - R, cy - R, cx + R, cy + R], outline=outline, width=int(rng.integers(2, 8)))
        for px, py, rr in [(cx - dx, cy - dy_up, r_eye), (cx + dx, cy - dy_up, r_eye), (cx, cy + dy_dn, r_mouth)]:
            if rng.random() < 0.8:
                draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=fg)
            else:
                draw.rectangle([px - rr, py - rr, px + rr, py + rr], fill=fg)
    elif kind == 1:
        # Power outlet / geometric face-like icon (2 vertical slots + 1 hole or arc)
        cx, cy = float(rng.uniform(96, 160)), float(rng.uniform(96, 160))
        dx = float(rng.uniform(20, 55))
        dy = float(rng.uniform(18, 48))
        fg = rand_fg()
        w_s, h_s = float(rng.uniform(5, 14)), float(rng.uniform(14, 34))
        draw.rectangle([cx - dx - w_s, cy - dy - h_s, cx - dx + w_s, cy - dy + h_s], fill=fg)
        draw.rectangle([cx + dx - w_s, cy - dy - h_s, cx + dx + w_s, cy - dy + h_s], fill=fg)
        if rng.random() < 0.5:
            rr = float(rng.uniform(8, 22))
            draw.ellipse([cx - rr, cy + dy - rr, cx + rr, cy + dy + rr], fill=fg)
        else:
            mw = float(rng.uniform(18, 55))
            mh = float(rng.uniform(6, 20))
            draw.arc([cx - mw, cy + dy - mh, cx + mw, cy + dy + mh], start=0, end=180, fill=fg, width=int(rng.integers(3, 9)))
    elif kind == 2:
        # Random dots / circles / polygons (2 to 12 shapes)
        for _ in range(int(rng.integers(2, 13))):
            fg = rand_fg()
            x0, y0 = float(rng.uniform(10, 220)), float(rng.uniform(10, 220))
            rw, rh = float(rng.uniform(8, 55)), float(rng.uniform(8, 55))
            sh = int(rng.integers(0, 3))
            if sh == 0:
                draw.ellipse([x0, y0, x0 + rw, y0 + rh], fill=fg)
            elif sh == 1:
                draw.rectangle([x0, y0, x0 + rw, y0 + rh], fill=fg)
            else:
                pts = [(x0, y0), (x0 + rw, y0 + rh * 0.3), (x0 + rw * 0.4, y0 + rh)]
                draw.polygon(pts, fill=fg)
    else:
        # Checkerboard / stripes / concentric rings / abstract lines
        fg = rand_fg()
        sub = int(rng.integers(0, 3))
        if sub == 0:
            step = int(rng.integers(16, 48))
            for y_i in range(0, H, step):
                for x_i in range(0, W, step):
                    if ((x_i // step) + (y_i // step)) % 2 == 0:
                        draw.rectangle([x_i, y_i, x_i + step, y_i + step], fill=fg)
        elif sub == 1:
            cx, cy = W / 2 + float(rng.uniform(-30, 30)), H / 2 + float(rng.uniform(-30, 30))
            for r_i in range(15, 120, int(rng.integers(14, 28))):
                draw.ellipse([cx - r_i, cy - r_i, cx + r_i, cy + r_i], outline=fg, width=int(rng.integers(2, 7)))
        else:
            for _ in range(int(rng.integers(4, 16))):
                p1 = (float(rng.uniform(0, W)), float(rng.uniform(0, H)))
                p2 = (float(rng.uniform(0, W)), float(rng.uniform(0, H)))
                draw.line([p1, p2], fill=rand_fg(), width=int(rng.integers(2, 10)))

    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.5))))
    if rng.random() < 0.30:
        img = img.rotate(float(rng.uniform(-25, 25)), fillcolor=(255, 255, 255))
    return img


def generate_simulacra_set(dst_dir: Path, count: int, seed: int, prefix: str):
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        # 50% classic 3-dot inverted triangle, 20% outlet/icon, 15% random shapes, 15% patterns
        u = rng.random()
        kind = 0 if u < 0.50 else (1 if u < 0.70 else (2 if u < 0.85 else 3))
        im = generate_simulacra_image(rng, kind)
        im.save(dst_dir / f"{prefix}_{i:04d}.jpg", format="JPEG", quality=int(rng.integers(75, 98)))
    print(f"[{prefix}] generated {count} simulacra/hard-negative images", flush=True)


def copy_v5_faces(dst_dir: Path, n_real: int, n_fake: int, seed: int):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with (V5 / "splits/train.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    reals = [r for r in rows if r["label"] == "0"]
    fakes = [r for r in rows if r["label"] == "1"]
    rng = np.random.default_rng(seed)
    sel_r = [reals[i] for i in rng.choice(len(reals), size=min(n_real, len(reals)), replace=False)]
    sel_f = [fakes[i] for i in rng.choice(len(fakes), size=min(n_fake, len(fakes)), replace=False)]
    for tag, sel in (("v5real", sel_r), ("v5fake", sel_f)):
        for i, r in enumerate(sel):
            dst = dst_dir / f"{tag}_{i:04d}.jpg"
            if not dst.exists():
                with Image.open(V5 / r["path"]) as im:
                    im.convert("RGB").save(dst, format="JPEG", quality=92)
    print(f"[v5_faces] copied {len(sel_r)} real + {len(sel_f)} fake faces", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr_ann, va_ann = ensure_annotations(OUT / "_coco_ann")
    tr_h, tr_o = split_coco_ids(tr_ann)
    va_h, va_o = split_coco_ids(va_ann)
    print(f"COCO train2017: human={len(tr_h)}, object={len(tr_o)} | val2017: human={len(va_h)}, object={len(va_o)}", flush=True)

    rng = np.random.default_rng(20261203)
    rng.shuffle(tr_h); rng.shuffle(tr_o); rng.shuffle(va_h); rng.shuffle(va_o)

    # Train split
    download_batch("train2017", tr_h, OUT / "train/human", 4500, "coco_tr_h")
    copy_v5_faces(OUT / "train/human", 2000, 2000, seed=20261203)
    download_batch("train2017", tr_o, OUT / "train/object", 6500, "coco_tr_o")
    generate_simulacra_set(OUT / "train/object", 2000, seed=101, prefix="sim_tr")

    # Val split
    download_batch("val2017", va_h, OUT / "val/human", 1000, "coco_va_h")
    download_batch("val2017", va_o, OUT / "val/object", 1000, "coco_va_o")
    generate_simulacra_set(OUT / "val/object", 100, seed=202, prefix="sim_va")

    # Dedicated simulacra QA set (including exact 3 black dots on white background!)
    sim_qa = OUT / "simulacra_qa"
    generate_simulacra_set(sim_qa, 50, seed=303, prefix="sim_qa")
    # Exact test case 2 replica: 3 solid black circles in inverted triangle on white background
    im_exact = Image.new("RGB", (256, 256), (255, 255, 255))
    d = ImageDraw.Draw(im_exact)
    for cx, cy in [(96, 118), (160, 118), (128, 178)]:
        d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(0, 0, 0))
    im_exact.save(sim_qa / "exact_three_black_dots.png", format="PNG")

    counts = {
        "train_human": len(list((OUT / "train/human").glob("*"))),
        "train_object": len(list((OUT / "train/object").glob("*"))),
        "val_human": len(list((OUT / "val/human").glob("*"))),
        "val_object": len(list((OUT / "val/object").glob("*"))),
        "simulacra_qa": len(list(sim_qa.glob("*"))),
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(counts, indent=2))
    print("STAGE1_DATASET_READY", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
