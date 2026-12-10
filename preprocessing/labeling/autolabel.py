"""Classical OpenCV license-plate finder for Uzbek plates (white, ~4.6:1, dark characters).
Usage: py autolabel.py <images_dir> <out_labels_dir> <out_json>
Writes YOLO labels (class 0) and a json with per-image candidates + scores.
"""
import sys, json, glob, os
import cv2
import numpy as np

TARGET_W = 1000


def candidates(img):
    H0, W0 = img.shape[:2]
    s = TARGET_W / max(H0, W0)
    im = cv2.resize(img, (int(W0 * s), int(H0 * s)))
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)

    cands = []
    # Route A: vertical-edge density (characters) closed into blobs
    for kx, ky in ((17, 3), (25, 5), (13, 3)):
        bh = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky * 2 + 1)))
        sx = np.abs(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=3))
        sx = (255 * sx / (sx.max() + 1e-6)).astype(np.uint8)
        _, th = cv2.threshold(cv2.GaussianBlur(sx, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
        th = cv2.erode(th, None, iterations=1)
        th = cv2.dilate(th, None, iterations=2)
        cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if cv2.contourArea(c) > 80:
                cands.append(cv2.minAreaRect(c))
    # Route B: bright low-saturation regions (white plate body)
    for vthr in (150, 175, 200):
        mask = ((hsv[..., 1] < 70) & (hsv[..., 2] > vthr)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if cv2.contourArea(c) > 80:
                cands.append(cv2.minAreaRect(c))

    out = []
    for rr in cands:
        (cx, cy), (rw, rh), ang = rr
        if rw < rh:
            rw, rh, ang = rh, rw, ang + 90
        if ang > 90: ang -= 180
        if abs(ang) > 30 or rw < 30 or rh < 8 or rw > 0.7 * w or rh > 0.25 * h:
            continue
        ar = rw / rh
        if not (2.0 <= ar <= 7.5):
            continue
        rr = ((cx, cy), (rw * 1.06, rh * 1.15), ang)
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_g = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rot_h = cv2.warpAffine(hsv, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        x1, y1 = int(max(0, cx - rr[1][0] / 2)), int(max(0, cy - rr[1][1] / 2))
        x2, y2 = int(min(w, cx + rr[1][0] / 2)), int(min(h, cy + rr[1][1] / 2))
        sc, _ = score(None, rot_g, rot_h, (x1, y1, x2, y2))
        if sc > 0:
            pts = cv2.boxPoints(rr)
            bx1, by1 = pts.min(0); bx2, by2 = pts.max(0)
            box = (max(0, bx1), max(0, by1), min(w, bx2), min(h, by2))
            out.append((sc * (1 - abs(ang) / 90), box))
    # NMS
    out.sort(key=lambda t: -t[0])
    keep = []
    for sc, b in out:
        if all(iou(b, k[1]) < 0.3 and not contained(b, k[1]) for k in keep):
            keep.append((sc, b))
    return [(sc, tuple(v / s for v in b)) for sc, b in keep], (W0, H0)


def contained(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter > 0.7 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0


def score(im, gray, hsv, b):
    x1, y1, x2, y2 = b
    h, w = gray.shape
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0, b
    sat = hsv[y1:y2, x1:x2, 1]
    # plate body: mostly bright, low saturation
    _, bw_ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_frac = (bw_ > 0).mean()
    if not (0.35 <= white_frac <= 0.92):
        return 0, b
    bright = roi[bw_ > 0]
    if bright.size == 0 or bright.mean() < 110:
        return 0, b
    if np.median(sat) > 90:
        return 0, b
    contrast = float(bright.mean() - roi[bw_ == 0].mean()) if (bw_ == 0).any() else 0
    if contrast < 45:
        return 0, b
    # characters: count dark connected components in the middle band
    inv = 255 - bw_
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 8)
    rh = y2 - y1
    chars = 0
    for i in range(1, n):
        cx, cy, cw, ch, ca = st[i]
        if 0.3 * rh <= ch <= 0.95 * rh and cw <= 0.25 * (x2 - x1) and ca > 6 and cw / max(ch, 1) < 1.2:
            chars += 1
    if chars < 4 or chars > 14:
        return 0, b
    # vertical transitions across the middle row
    mid = bw_[rh // 2]
    trans = int(np.count_nonzero(np.diff(mid.astype(np.int16))))
    if trans < 8:
        return 0, b
    ar = (x2 - x1) / max(rh, 1)
    ar_score = np.exp(-((ar - 4.4) / 1.6) ** 2)
    # prefer lower half of the image a bit (plates are on bumpers)
    pos = 0.7 + 0.3 * ((y1 + y2) / 2 / h)
    sc = (min(chars, 9) / 9) * ar_score * (contrast / 255) * pos * min(trans / 16, 1.0)
    return float(sc), b


def main():
    src, out_dir, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        cs, (W, H) = candidates(img)
        res[os.path.basename(f)] = {"W": W, "H": H, "cands": [[round(sc, 4)] + [round(float(v), 1) for v in b] for sc, b in cs[:5]]}
    json.dump(res, open(out_json, "w"))
    print(len(res), "images")


if __name__ == "__main__":
    main()
