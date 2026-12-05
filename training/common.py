"""Shared helpers for Member 3: loading the processed dataset, IoU, NMS and evaluation.

Every model in this folder takes a 416x416 letterboxed BGR image (made by
preprocessing/preprocess.py) and returns a list of (score, x1, y1, x2, y2) in pixels.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
SIZE = 416
PAD = (114, 114, 114)


# ---------------------------------------------------------------- data
def read_boxes(label_path, size=SIZE):
    """YOLO txt (class cx cy w h, normalized) -> array of [x1, y1, x2, y2] in pixels."""
    out = []
    for line in Path(label_path).read_text().splitlines():
        t = line.split()
        if len(t) == 5:
            _, cx, cy, w, h = map(float, t)
            out.append([(cx - w / 2) * size, (cy - h / 2) * size, (cx + w / 2) * size, (cy + h / 2) * size])
    return np.array(out, np.float32).reshape(-1, 4)


def load_split(split, with_aug=True):
    """Return (images uint8 N x 416 x 416 x 3, list of box arrays, names)."""
    d = DATA / split
    paths = sorted((d / "images").glob("*.jpg"))
    if not with_aug:
        paths = [p for p in paths if "_aug" not in p.stem]
    imgs = np.stack([cv2.imread(str(p)) for p in paths])
    boxes = [read_boxes(d / "labels" / (p.stem + ".txt")) for p in paths]
    return imgs, boxes, [p.stem for p in paths]


def letterbox(img, size=SIZE):
    """Same letterbox as preprocessing. Returns the square image, scale and padding."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), PAD, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, px, py


# ---------------------------------------------------------------- geometry
def iou(a, b):
    """IoU between two boxes [x1, y1, x2, y2]."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets, thr=0.4):
    """Non-maximum suppression. dets: list of (score, x1, y1, x2, y2). Keeps the best of overlapping boxes."""
    dets = sorted(dets, key=lambda d: -d[0])
    keep = []
    for d in dets:
        if all(iou(d[1:], k[1:]) < thr for k in keep):
            keep.append(d)
    return keep


# ---------------------------------------------------------------- evaluation
def evaluate(predict_fn, imgs, gts, score_thr=0.5, iou_thr=0.5):
    """Run predict_fn on every image and compute detection metrics.

    AP50       area under the precision-recall curve at IoU 0.5 (all scores)
    P / R / F1 precision, recall, F1 at IoU 0.5 for boxes with score >= score_thr
    mIoU       for every true plate, IoU of the best predicted box (0 if none), averaged
    coverage   share of true plate pixels inside some predicted box (what matters for blurring)
    """
    all_dets = []          # (score, is_true_positive)
    best_ious, cover = [], []
    tp = fp = 0
    n_gt = sum(len(g) for g in gts)
    for img, gt in zip(imgs, gts):
        dets = predict_fn(img)
        # AP: greedy matching over all detections, highest score first
        used = set()
        for d in sorted(dets, key=lambda d: -d[0]):
            ious = [iou(d[1:], g) if j not in used else 0 for j, g in enumerate(gt)]
            j = int(np.argmax(ious)) if len(ious) else -1
            ok = j >= 0 and ious[j] >= iou_thr
            if ok:
                used.add(j)
            all_dets.append((d[0], ok))
        # thresholded metrics
        kept = [d for d in dets if d[0] >= score_thr]
        used = set()
        for d in sorted(kept, key=lambda d: -d[0]):
            ious = [iou(d[1:], g) if j not in used else 0 for j, g in enumerate(gt)]
            j = int(np.argmax(ious)) if len(ious) else -1
            if j >= 0 and ious[j] >= iou_thr:
                used.add(j); tp += 1
            else:
                fp += 1
        mask = np.zeros(img.shape[:2], bool)
        for d in kept:
            x1, y1, x2, y2 = [int(round(v)) for v in d[1:]]
            mask[max(0, y1):y2, max(0, x1):x2] = True
        for g in gt:
            best_ious.append(max([iou(d[1:], g) for d in kept], default=0.0))
            x1, y1, x2, y2 = [int(round(v)) for v in g]
            cover.append(mask[y1:y2, x1:x2].mean() if (x2 > x1 and y2 > y1) else 0.0)

    all_dets.sort(key=lambda t: -t[0])
    hits = np.array([t[1] for t in all_dets], float)
    ctp, cfp = np.cumsum(hits), np.cumsum(1 - hits)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    # all-point interpolated AP (VOC style)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    p = tp / max(tp + fp, 1); r = tp / max(n_gt, 1)
    return dict(AP50=ap, P=p, R=r, F1=2 * p * r / max(p + r, 1e-9),
                mIoU=float(np.mean(best_ious)), coverage=float(np.mean(cover)))


def fmt(m):
    return "  ".join(f"{k} {v:.3f}" for k, v in m.items())


def draw(img, dets, gts=None):
    img = img.copy()
    for g in (gts if gts is not None else []):
        cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 2)
    for d in dets:
        cv2.rectangle(img, (int(d[1]), int(d[2])), (int(d[3]), int(d[4])), (0, 0, 255), 2)
        cv2.putText(img, f"{d[0]:.2f}", (int(d[1]), int(d[2]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return img
