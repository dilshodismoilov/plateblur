"""Search for small plates: run both finders on 2x zoomed overlapping tiles, score with the trained checker."""
import cv2, json, numpy as np, os
from concurrent.futures import ProcessPoolExecutor
from autolabel import candidates
from charrow import detect
from combo import extend_h, iou
from feats import feat
ROOT = 'C:/Users/User/Desktop/inha/AI/project/label_batches/'
M = np.load('clf.npz')
def score(F):
    F = (F - M['mu']) / M['sd']
    return 1 / (1 + np.exp(-(np.maximum(0, F @ M['W1'] + M['b1']) @ M['W2'] + M['b2'])))
def work(k):
    img = cv2.imread(ROOT + k); H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    boxes = []
    for tx in (0, 0.25, 0.5):
        for ty in (0, 0.25, 0.5):
            x0, y0 = int(tx * W), int(ty * H); x1, y1 = int(x0 + W / 2), int(y0 + H / 2)
            tile = img[y0:y1, x0:x1]
            for _, b in candidates(tile)[0][:6]:
                boxes.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0))
            for _, b in detect(tile)[:8]:
                for bb in (b, extend_h(tile, b)):
                    boxes.append((bb[0] + x0, bb[1] + y0, bb[2] + x0, bb[3] + y0))
    uniq = []
    for b in boxes:
        if all(iou(b, u) < 0.9 for u in uniq): uniq.append(tuple(float(v) for v in b))
    fs, bs = [], []
    for b in uniq:
        v = feat(img, gray, hsv, b)
        if v is not None: fs.append(v); bs.append(b)
    if not fs: return k, []
    p = score(np.array(fs))
    order = np.argsort(-p)
    return k, [(float(p[i]), bs[i]) for i in order[:5]]
if __name__ == '__main__':
    todo = [l.strip() for l in open('C:/Users/User/Desktop/inha/AI/project/labels/_TODO_manual.txt') if l.strip() and not l.startswith('#')]
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for k, c in ex.map(work, todo): out[k] = c
    json.dump(out, open('zoom.json', 'w'))
    import collections
    print(len(out), 'photos; top score >=0.7:', sum(1 for c in out.values() if c and c[0][0] >= 0.7),
          ' >=0.5:', sum(1 for c in out.values() if c and c[0][0] >= 0.5))
