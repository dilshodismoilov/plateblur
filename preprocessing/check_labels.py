"""Label quality control (YOLO txt: class cx cy w h, normalized).
Usage: python preprocessing/check_labels.py --images data/raw --labels data/labels --samples 30
Writes docs/label_report.txt and draws random samples to review/label_check/.
Exit code 1 if there are errors (missing files, bad format, out-of-range values).
"""
import argparse, random, sys
from pathlib import Path
import cv2

EXT = {".jpg", ".jpeg", ".png"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--labels", default="preprocessing/labels")
    ap.add_argument("--out", default="review/label_check")
    ap.add_argument("--report", default="docs/label_report.txt")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    imgs = {p.stem: p for p in sorted(Path(a.images).iterdir()) if p.suffix.lower() in EXT}
    lbls = {p.stem: p for p in sorted(Path(a.labels).glob("*.txt")) if p.name.lower() not in {"classes.txt", "labels.txt"}}

    errors, warnings = [], []
    warned = set()
    n_boxes, boxes_per_img, empty = 0, {}, 0
    parsed = {}
    for stem, ip in imgs.items():
        lp = lbls.get(stem)
        if lp is None:
            errors.append(f"{ip.name}: NO label file")
            continue
        im = cv2.imread(str(ip))
        if im is None:
            errors.append(f"{ip.name}: cannot read image")
            continue
        H, W = im.shape[:2]
        rows = []
        seen = set()
        for ln, line in enumerate(lp.read_text().splitlines(), 1):
            if not line.strip():
                continue
            t = line.split()
            if len(t) != 5:
                errors.append(f"{lp.name}:{ln}: expected 5 values, got {len(t)}")
                continue
            try:
                c = int(float(t[0])); x, y, w, h = map(float, t[1:])
            except ValueError:
                errors.append(f"{lp.name}:{ln}: non-numeric value")
                continue
            if c != 0:
                errors.append(f"{lp.name}:{ln}: class {c} (only class 0 'plate' allowed)")
            if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                errors.append(f"{lp.name}:{ln}: values out of range / zero size")
                continue
            if x - w / 2 < -1e-3 or x + w / 2 > 1 + 1e-3 or y - h / 2 < -1e-3 or y + h / 2 > 1 + 1e-3:
                errors.append(f"{lp.name}:{ln}: box extends outside image")
            if w * W < 20 or h * H < 6:
                warnings.append(f"{lp.name}:{ln}: very small box ({w*W:.0f}x{h*H:.0f}px)"); warned.add(stem)
            if h * H > w * W:  # compare in PIXELS (normalized w/h are relative to different sides)
                warnings.append(f"{lp.name}:{ln}: box taller than wide in pixels ({w*W:.0f}x{h*H:.0f}px, suspicious for a plate)"); warned.add(stem)
            key = (round(x, 4), round(y, 4), round(w, 4), round(h, 4))
            if key in seen:
                warnings.append(f"{lp.name}:{ln}: duplicate box"); warned.add(stem)
            seen.add(key)
            rows.append((x, y, w, h))
        parsed[stem] = rows
        boxes_per_img[stem] = len(rows)
        n_boxes += len(rows)
        if not rows:
            empty += 1
    for stem in lbls:
        if stem not in imgs:
            warnings.append(f"{stem}.txt: label without image (orphan)")

    # visual check
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    labeled = [s for s, r in parsed.items() if r]
    random.Random(a.seed).shuffle(labeled)
    def overlay(stem, dst, color):
        im = cv2.imread(str(imgs[stem])); H, W = im.shape[:2]
        for x, y, w, h in parsed[stem]:
            p1 = (int((x - w / 2) * W), int((y - h / 2) * H)); p2 = (int((x + w / 2) * W), int((y + h / 2) * H))
            cv2.rectangle(im, p1, p2, color, max(2, W // 300))
        sc = 1000 / max(H, W)
        if sc < 1: im = cv2.resize(im, None, fx=sc, fy=sc)
        cv2.imwrite(str(dst / f"{stem}.jpg"), im)
    for stem in labeled[: a.samples]:
        overlay(stem, out, (0, 255, 0))
    wdir = out / "warned"; wdir.mkdir(parents=True, exist_ok=True)
    for stem in sorted(warned):
        if stem in parsed: overlay(stem, wdir, (0, 0, 255))

    dist = {}
    for c in boxes_per_img.values(): dist[c] = dist.get(c, 0) + 1
    lines = [
        f"images: {len(imgs)}", f"label files: {len(lbls)}",
        f"images with >=1 plate: {len(imgs) - empty - sum(1 for s in imgs if s not in parsed)}",
        f"negative images (empty label): {empty}", f"total boxes: {n_boxes}",
        f"boxes-per-image distribution: {dict(sorted(dist.items()))}",
        f"errors: {len(errors)}", f"warnings: {len(warnings)}", "",
        "ERRORS:", *errors, "", "WARNINGS:", *warnings,
    ]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))
    print(f"Images with warnings (red boxes): {out / 'warned'}")
    print(f"\nFull report: {a.report}\nSample overlays (LOOK AT THEM): {out}")
    sys.exit(1 if errors else 0)

if __name__ == "__main__":
    main()