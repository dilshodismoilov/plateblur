"""Preprocessing + augmentation pipeline (own implementation, only OpenCV/NumPy).
raw images + YOLO labels + split lists  ->  data/processed/{train,val,test}/{images,labels}
 * all splits : letterbox resize to SIZE x SIZE (aspect ratio kept, gray padding), boxes adjusted
 * train only : + N augmented copies (rotation +-10deg with box transform, brightness/contrast, blur, noise)
 * val/test   : NO augmentation
Normalization (/255) is done at load time in the training code, not stored on disk.
Usage: python preprocessing/preprocess.py --size 416 --aug-per-image 2 --examples 6
"""
import argparse, json, random, shutil, sys
from pathlib import Path
import cv2
import numpy as np

PAD = (114, 114, 114)

def read_labels(p):
    rows = []
    for line in Path(p).read_text().splitlines():
        t = line.split()
        if len(t) == 5:
            rows.append((int(float(t[0])), *map(float, t[1:])))
    return rows

def letterbox(img, boxes, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), PAD, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = []
    for c, x, y, bw, bh in boxes:
        out.append((c, (x * nw + px) / size, (y * nh + py) / size, bw * nw / size, bh * nh / size))
    return canvas, out

def rotate(img, boxes, angle):
    S = img.shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=PAD)
    out = []
    for c, x, y, w, h in boxes:
        x1, y1, x2, y2 = (x - w / 2) * S, (y - h / 2) * S, (x + w / 2) * S, (y + h / 2) * S
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ M.T
        nx1, ny1 = pts.min(0); nx2, ny2 = pts.max(0)
        full = (nx2 - nx1) * (ny2 - ny1)
        cx1, cy1, cx2, cy2 = max(nx1, 0), max(ny1, 0), min(nx2, S), min(ny2, S)
        if cx2 - cx1 < 2 or cy2 - cy1 < 2 or (cx2 - cx1) * (cy2 - cy1) < 0.6 * full:
            continue  # box mostly rotated out of the image -> drop
        out.append((c, (cx1 + cx2) / 2 / S, (cy1 + cy2) / 2 / S, (cx2 - cx1) / S, (cy2 - cy1) / S))
    return img, out

def augment(img, boxes, rng):
    if rng.random() < 0.7:
        img, boxes = rotate(img, boxes, rng.uniform(-10, 10))
    if rng.random() < 0.8:  # brightness / contrast
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-30, 30))
    if rng.random() < 0.4:  # blur
        k = rng.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:  # gaussian noise
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(5, 15), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, boxes

def draw(img, boxes, color=(0, 255, 0)):
    img = img.copy(); H, W = img.shape[:2]
    for _, x, y, w, h in boxes:
        cv2.rectangle(img, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), color, 2)
    return img

def write(img, boxes, split_dir, name):
    cv2.imwrite(str(split_dir / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (split_dir / "labels" / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--labels", default="preprocessing/labels")
    ap.add_argument("--splits", default="preprocessing/splits")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--size", type=int, default=416)
    ap.add_argument("--aug-per-image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--examples", type=int, default=6, help="before/after montages for slides")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists(): shutil.rmtree(out)  # processed/ is fully regenerable
    rng = random.Random(a.seed)
    stats, widths = {}, []
    ex_dir = Path("review/preprocess_examples"); ex_dir.mkdir(parents=True, exist_ok=True)
    n_ex = 0

    for split in ["train", "val", "test"]:
        names = [l.strip() for l in (Path(a.splits) / f"{split}.txt").read_text().splitlines() if l.strip()]
        d = out / split
        (d / "images").mkdir(parents=True); (d / "labels").mkdir(parents=True)
        st = dict(source_images=0, negatives=0, boxes=0, aug_images=0, skipped_no_label=0)
        for fn in names:
            lp = Path(a.labels) / (Path(fn).stem + ".txt")
            if not lp.exists():
                print(f"WARNING: no label for {fn}, skipped"); st["skipped_no_label"] += 1; continue
            img = cv2.imread(str(Path(a.images) / fn))
            if img is None:
                print(f"WARNING: unreadable {fn}"); continue
            boxes = read_labels(lp)
            lb, lbb = letterbox(img, boxes, a.size)
            write(lb, lbb, d, Path(fn).stem)
            st["source_images"] += 1; st["boxes"] += len(lbb); st["negatives"] += (not lbb)
            if split == "train":
                widths += [b[3] * a.size for b in lbb]
                variants = []
                for k in range(a.aug_per_image):
                    ai, ab = augment(lb, lbb, rng)
                    write(ai, ab, d, f"{Path(fn).stem}_aug{k}")
                    st["aug_images"] += 1; st["boxes"] += len(ab); variants.append((ai, ab))
                if lbb and n_ex < a.examples and variants:
                    h0 = a.size
                    orig = draw(img, boxes); orig = cv2.resize(orig, (round(img.shape[1] * h0 / img.shape[0]), h0))
                    row = [orig, draw(lb, lbb)] + [draw(i, b) for i, b in variants]
                    cv2.imwrite(str(ex_dir / f"example_{n_ex+1}.jpg"), np.hstack(row)); n_ex += 1
        stats[split] = st

    w = np.array(widths) if widths else np.array([0])
    stats["config"] = dict(size=a.size, aug_per_image=a.aug_per_image, seed=a.seed,
                           plate_width_px_train=dict(min=float(w.min()), mean=float(w.mean()), max=float(w.max())))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "README.txt").write_text(
        f"Processed dataset for PlateBlur\nformat: YOLO txt (class cx cy w h, normalized to the {a.size}x{a.size} letterboxed image), class 0 = plate\n"
        f"image size: {a.size}x{a.size}, letterbox gray(114) padding, JPEG q95\nsplit: 70/15/15 grouped by listing_id, seed 42, lists in preprocessing/splits/\n"
        f"augmentation (train ONLY, offline, {a.aug_per_image} copies/image, names *_augK): rotation +-10deg (p=.7), brightness/contrast (p=.8), gaussian blur (p=.4), noise (p=.3)\n"
        f"val/test: letterbox only. Normalization (/255) is applied at load time.\n"
        f"Empty label file = negative image (no plate).\nSee stats.json for counts.\n")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
