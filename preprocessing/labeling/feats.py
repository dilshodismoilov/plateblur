"""Generate candidate boxes per image and a feature vector per candidate.
Usage: py feats.py  -> writes cands.json + feats.npy (rows aligned with flattened cands)
"""
import cv2, glob, os, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from autolabel import candidates
from charrow import detect
from combo import extend_h, iou

ROOT = 'C:/Users/User/Desktop/inha/AI/project/label_batches'
PW, PH = 96, 24


def hog(p):
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    b = np.minimum(ang.astype(int), 8)
    f = []
    for cy in range(0, PH, 8):
        for cx in range(0, PW, 8):
            m = mag[cy:cy + 8, cx:cx + 8].ravel(); bb = b[cy:cy + 8, cx:cx + 8].ravel()
            h = np.bincount(bb, weights=m, minlength=9)
            f.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(f)


def feat(img, gray, hsv, box):
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 3:
        return None
    p = cv2.resize(gray[y1:y2, x1:x2], (PW, PH)).astype(np.float32)
    p = (p - p.mean()) / (p.std() + 1e-6)
    s = hsv[y1:y2, x1:x2, 1].astype(np.float32); v = hsv[y1:y2, x1:x2, 2].astype(np.float32)
    g = gray[y1:y2, x1:x2]
    _, t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white = (t > 0).mean()
    mid = t[t.shape[0] // 2]
    trans = np.count_nonzero(np.diff(mid.astype(np.int16))) / 20.0
    bw, bh = x2 - x1, y2 - y1
    # context: is the box surrounded by darker / different stuff?
    ex = gray[max(0, y1 - bh):min(H, y2 + bh), max(0, x1 - bw // 4):min(W, x2 + bw // 4)]
    ctx = (g.mean() - ex.mean()) / 50.0
    rowprof = cv2.resize(g, (1, 8)).ravel().astype(np.float32); rowprof = (rowprof - rowprof.mean()) / (rowprof.std() + 1e-6)
    extra = np.array([bw / bh / 5, np.log(bw * bh / (W * H) + 1e-6) / 5, (y1 + y2) / 2 / H, (x1 + x2) / 2 / W,
                      s.mean() / 100, np.median(s) / 100, v.mean() / 255, white, trans, ctx])
    return np.concatenate([hog(p), rowprof, extra]).astype(np.float32)


def work(f):
    img = cv2.imread(f)
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    A, _ = candidates(img)
    C = detect(img)
    boxes = [b for _, b in A[:8]]
    for _, b in C[:12]:
        boxes.append(b); boxes.append(extend_h(img, b))
    uniq = []
    for b in boxes:
        b = tuple(float(v) for v in b)
        if all(iou(b, u) < 0.92 for u in uniq): uniq.append(b)
    out, fs = [], []
    for b in uniq:
        v = feat(img, gray, hsv, b)
        if v is not None: out.append(b); fs.append(v)
    return os.path.relpath(f, ROOT).replace(os.sep, '/'), out, fs


if __name__ == '__main__':
    files = sorted(glob.glob(ROOT + '/member*/*.jpg'))
    cands, F = {}, []
    with ProcessPoolExecutor(6) as ex:
        for k, bs, fs in ex.map(work, files, chunksize=4):
            cands[k] = [list(b) + [len(F) + i] for i, b in enumerate(bs)]
            F.extend(fs)
    json.dump(cands, open('cands.json', 'w'))
    np.save('feats.npy', np.array(F))
    print(len(cands), 'images', len(F), 'candidates')
