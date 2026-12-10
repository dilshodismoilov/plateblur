"""Plate finder via rows of character-like MSER blobs."""
import cv2, numpy as np

def char_blobs(gray):
    out = []
    for blk, C in ((25, 12), (41, 15), (15, 8)):
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, C)
        n, lab, st, _ = cv2.connectedComponentsWithStats(th, 8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if h < 10 or h > gray.shape[0] * 0.12: continue
            ar = w / h
            if not (0.15 <= ar <= 1.0): continue
            fill = a / (w * h)
            if not (0.15 <= fill <= 0.9): continue
            out.append((int(x), int(y), int(w), int(h)))
    out = sorted(set(out), key=lambda b: -b[2] * b[3])
    keep = []
    for b in out:
        if any(abs(b[0] - k[0]) < 3 and abs(b[1] - k[1]) < 3 and abs(b[2] - k[2]) < 4 and abs(b[3] - k[3]) < 4 for k in keep): continue
        keep.append(b)
    return keep

def rows(blobs):
    blobs = sorted(blobs, key=lambda b: b[0])
    used = [False] * len(blobs)
    res = []
    for i, a in enumerate(blobs):
        if used[i]: continue
        row = [a]; last = a
        for j in range(i + 1, len(blobs)):
            b = blobs[j]
            if used[j]: continue
            hmean = np.mean([r[3] for r in row])
            gap = b[0] - (last[0] + last[2])
            if gap > 1.4 * hmean: 
                if b[0] - (last[0]+last[2]) > 3 * hmean: break
                continue
            if gap < -0.3 * hmean: continue
            if abs(b[3] - hmean) > 0.35 * hmean: continue
            cy_last = last[1] + last[3] / 2; cy_b = b[1] + b[3] / 2
            if abs(cy_b - cy_last) > 0.45 * hmean: continue
            row.append(b); last = b
        if len(row) >= 5:
            for b in row: used[blobs.index(b)] = True
            res.append(row)
    return res

def plate_box(row, W, H):
    xs = [b[0] for b in row]; xe = [b[0] + b[2] for b in row]
    ys = [b[1] for b in row]; ye = [b[1] + b[3] for b in row]
    ch = float(np.median([b[3] for b in row]))
    x1, x2 = min(xs), max(xe); y1, y2 = np.median(ys), np.median(ye)
    # slope correction: rows on angled plates; use first/last centre y
    cy0 = row[0][1] + row[0][3] / 2; cy1 = row[-1][1] + row[-1][3] / 2
    ytop = min(y1, y1 + (cy1 - cy0) if cy1 < cy0 else y1)
    ybot = max(y2, y2 + (cy1 - cy0) if cy1 > cy0 else y2)
    bx1 = x1 - 0.30 * ch; bx2 = x2 + 0.75 * ch
    by1 = min(ys) - 0.22 * ch; by2 = max(ye) + 0.22 * ch
    return (max(0, bx1), max(0, by1), min(W, bx2), min(H, by2))

def detect(img):
    H0, W0 = img.shape[:2]
    s = 1200 / max(H0, W0)
    im = cv2.resize(img, (int(W0 * s), int(H0 * s)))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    out = []
    for gg in (g, cv2.createCLAHE(2.0, (8, 8)).apply(g)):
        for r in rows(char_blobs(gg)):
            n = len(r)
            ch = np.median([b[3] for b in r])
            width = r[-1][0] + r[-1][2] - r[0][0]
            ratio = width / ch
            if not (3.0 <= ratio <= 9.0): continue
            sc = min(n, 9) / 9 * np.exp(-((ratio - 5.8) / 2.0) ** 2) * (1 if n <= 10 else 0.3)
            b = plate_box(r, im.shape[1], im.shape[0])
            out.append((sc, tuple(v / s for v in b)))
    out.sort(key=lambda t: -t[0])
    keep = []
    for sc, b in out:
        ix = lambda a, c: max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1]))
        if all(ix(b, k[1]) < 0.3 * min((b[2]-b[0])*(b[3]-b[1]), (k[1][2]-k[1][0])*(k[1][3]-k[1][1])) for k in keep):
            keep.append((sc, b))
    return keep
