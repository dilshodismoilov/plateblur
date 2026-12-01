"""Baseline: classical OpenCV plate finder, no learning.

Idea: a plate is a bright, low-colour rectangle (~4.5:1) with a row of dark characters,
so it has many vertical edges packed close together.
  1. black-hat filter -> dark characters on a bright background stand out
  2. horizontal Sobel -> vertical edges of the characters
  3. Otsu threshold + morphological closing -> characters merge into one blob
  4. contours -> keep blobs with plate-like size and aspect ratio
  5. score each blob by how plate-like it looks (bright body, dark characters)

Usage:  python training/baseline_opencv.py        evaluate on val and test
"""
import cv2
import numpy as np

from common import evaluate, fmt, load_split, nms


def plate_score(gray, hsv, x1, y1, x2, y2):
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white = (bw > 0).mean()
    if not 0.35 <= white <= 0.92:
        return 0.0
    bright, dark = roi[bw > 0], roi[bw == 0]
    contrast = float(bright.mean() - dark.mean()) if dark.size else 0.0
    if bright.mean() < 100 or contrast < 40 or np.median(hsv[y1:y2, x1:x2, 1]) > 90:
        return 0.0
    # characters: dark connected components of character height
    n, _, st, _ = cv2.connectedComponentsWithStats(255 - bw, 8)
    h, w = y2 - y1, x2 - x1
    chars = sum(1 for i in range(1, n) if 0.3 * h <= st[i, 3] <= 0.95 * h and st[i, 2] <= 0.25 * w)
    if not 4 <= chars <= 14:
        return 0.0
    ar = w / max(h, 1)
    return float(min(chars, 9) / 9 * np.exp(-((ar - 4.4) / 1.6) ** 2) * min(contrast / 120, 1))


def find_plates(img):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    dets = []
    for kx, ky in ((13, 3), (19, 4)):
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 2 * ky + 1)))
        sx = np.abs(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=3))
        sx = (255 * sx / (sx.max() + 1e-6)).astype(np.uint8)
        _, th = cv2.threshold(cv2.GaussianBlur(sx, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
        th = cv2.dilate(cv2.erode(th, None), None, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < 14 or h < 5 or w > 0.6 * W or h > 0.2 * H or not 2.0 <= w / h <= 7.5:
                continue
            # pad a little: the blob is the characters, the plate is slightly bigger
            x1, y1 = max(0, int(x - 0.05 * w)), max(0, int(y - 0.12 * h))
            x2, y2 = min(W, int(x + 1.05 * w)), min(H, int(y + 1.12 * h))
            s = plate_score(gray, hsv, x1, y1, x2, y2)
            if s > 0:
                dets.append((s, x1, y1, x2, y2))
    return nms(dets, 0.3)


def predict(img):
    # plates are small at 416 px, so search a 2x upscaled copy (val AP50 0.17 -> 0.27)
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return [(s, x1 / 2, y1 / 2, x2 / 2, y2 / 2) for s, x1, y1, x2, y2 in find_plates(big)]


if __name__ == "__main__":
    for split in ("val", "test"):
        imgs, gts, _ = load_split(split)
        for thr in (0.1, 0.3):
            print(split, f"thr {thr}", fmt(evaluate(predict, imgs, gts, score_thr=thr)))
