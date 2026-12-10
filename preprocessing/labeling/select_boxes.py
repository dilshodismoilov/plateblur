import json, numpy as np
import train_clf as T
from combo import iou
C = T.C; keys = T.keys
Fn = (T.F - T.mu) / T.sd
P = np.zeros(len(T.F))
gi_of = {k: i for i, k in enumerate(keys)}
for f in range(5):
    m = T.train(T.Xn[T.g % 5 != f], T.y[T.g % 5 != f])
    rows = [c[4] for k in keys if gi_of[k] % 5 == f for c in C[k]]
    P[rows] = T.pred(m, Fn[rows])
sel = {}
for k in keys:
    cs = sorted([(P[c[4]], c[:4]) for c in C[k]], key=lambda t: -t[0])
    keep = []
    for p, b in cs:
        if p < 0.7: break
        if keep and p < 0.9: continue
        if all(iou(b, q) < 0.2 for _, q in keep): keep.append((float(p), b))
    sel[k] = keep
json.dump(sel, open('sel.json', 'w'))
# compare with review
good = T.good; bad_imgs = set(T.badb) - set(good)
same = changed = 0; ch = []
for k in keys:
    nb = [b for _, b in sel[k]]
    gb = good.get(k, [])
    ok = len(nb) == len(gb) and all(max([iou(b, q) for q in gb] or [0]) > 0.75 for b in nb)
    if ok: same += 1
    else: ch.append(k)
print('images matching reviewed-good result:', same, ' need re-check:', len(ch))
print('  of those, images with no box now:', sum(1 for k in ch if not sel[k]))
json.dump(ch, open('recheck.json', 'w'))
