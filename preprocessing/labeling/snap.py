import cv2, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
from autolabel import candidates
from charrow import detect
from combo import extend_h, iou
from feats import feat
from manual_rough import R
ROOT = 'C:/Users/User/Desktop/inha/AI/project/label_batches/'
M = np.load('clf.npz')
def score(F):
    F = (F - M['mu']) / M['sd']
    return 1 / (1 + np.exp(-(np.maximum(0, F @ M['W1'] + M['b1']) @ M['W2'] + M['b2'])))
def snap_one(img, gray, hsv, rb):
    H, W = gray.shape
    x1, y1, x2, y2 = rb; bw, bh = x2 - x1, y2 - y1
    ex1, ey1 = int(max(0, x1 - bw)), int(max(0, y1 - 1.5 * bh)); ex2, ey2 = int(min(W, x2 + bw)), int(min(H, y2 + 1.5 * bh))
    roi = img[ey1:ey2, ex1:ex2]
    s = 900 / max(roi.shape[:2]); big = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    cs = [b for _, b in candidates(big)[0][:10]]
    for _, b in detect(big)[:12]: cs += [b, extend_h(big, b)]
    best, bp = None, 0
    for b in cs:
        ob = (b[0] / s + ex1, b[1] / s + ey1, b[2] / s + ex1, b[3] / s + ey1)
        cx, cy = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
        if not (x1 - 0.2 * bw <= cx <= x2 + 0.2 * bw and y1 - 0.3 * bh <= cy <= y2 + 0.3 * bh): continue
        if iou(ob, rb) < 0.2: continue
        v = feat(img, gray, hsv, ob)
        if v is None: continue
        p = float(score(v[None])[0])
        if p > bp: bp, best = p, ob
    return (best, bp) if best is not None and bp >= 0.5 else (tuple(rb), 0.0)
def work(a):
    i, k = a
    img = cv2.imread(ROOT + k); H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for (px1, py1, px2, py2) in R[i]:
        rb = (px1 * W / 100, py1 * H / 100, px2 * W / 100, py2 * H / 100)
        b, p = snap_one(img, gray, hsv, rb)
        out.append([float(v) for v in b] + [p] + [float(v) for v in rb])
    return i, out
if __name__ == '__main__':
    keys = json.load(open('zoom_keys.json'))
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for i, o in ex.map(work, [(i, keys[i]) for i in sorted(R)]): res[i] = o
    json.dump(res, open('snap.json', 'w'))
    print(len(res), 'photos;', sum(1 for o in res.values() for b in o if b[4] > 0), 'snapped,', sum(1 for o in res.values() for b in o if b[4] == 0), 'kept rough')
