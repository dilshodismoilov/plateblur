import cv2
from autolabel import candidates, iou
from charrow import detect

def overlap_frac(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))

def label(img):
    """returns list of (box, source, conf) in original px"""
    A, _ = candidates(img)
    C = detect(img)
    out = []
    used = set()
    for rank, (sa, ab) in enumerate(A[:3]):
        if rank > 0 and sa < 0.12:
            break
        best, bi = None, -1
        for j, (sc, cb) in enumerate(C):
            if j in used: continue
            m = max(iou(ab, cb), overlap_frac(cb, ab) * 0.8)
            if m > 0.3 and (best is None or m * (0.5 + sc) > best[0]):
                best, bi = (m * (0.5 + sc), cb, sc), j
        if best:
            used.add(bi); out.append((best[1], 'both', round(float(sa), 3)))
        elif rank == 0:
            out.append((ab, 'shape', round(float(sa), 3)))
    if not out and C and C[0][0] > 0.6:
        out.append((C[0][1], 'chars', round(float(C[0][0]), 3)))
    # drop overlapping duplicates
    final = []
    for b in out:
        if all(iou(b[0], f[0]) < 0.3 for f in final): final.append(b)
    return final

import numpy as np
def extend_h(img, box):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h = y2 - y1
    if h < 6: return box
    band = g[y1 + h // 5: y2 - h // 5, :]
    inner = g[y1:y2, x1:x2]
    if inner.size == 0: return box
    t = np.percentile(inner, 70) * 0.85
    def bright(x):
        col = band[:, x]
        return (col >= t).mean()
    def walk(x, step, limit):
        miss, last_ok = 0, x
        for k in range(1, limit):
            xx = x + step * k
            if xx < 0 or xx >= W: break
            if bright(xx) >= 0.35: last_ok, miss = xx, 0
            else:
                miss += 1
                if miss > max(2, h // 8): break
        return last_ok
    nx1 = walk(x1, -1, int(2.6 * h))
    nx2 = walk(x2, +1, int(1.2 * h))
    return (float(nx1), box[1], float(nx2), box[3])

def label2(img):
    return [(extend_h(img, b), s, c) for b, s, c in label(img)]
