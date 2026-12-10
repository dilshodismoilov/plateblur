import json, numpy as np
from combo import iou
r = json.load(open('all.json')); idx = json.load(open('box_index.json')); bad = set(json.load(open('bad.json')))
C = json.load(open('cands.json')); F = np.load('feats.npy')
good = {}; badb = {}
for i, (k, j) in enumerate(idx):
    (badb if i in bad else good).setdefault(k, []).append(r[k]['boxes'][j][:4])
X, y, g = [], [], []
keys = sorted(C)
for gi, k in enumerate(keys):
    for c in C[k]:
        b, fi = c[:4], c[4]
        gm = max([iou(b, q) for q in good.get(k, [])] or [0])
        bm = max([iou(b, q) for q in badb.get(k, [])] or [0])
        if gm >= 0.75: lab = 1
        elif k in good and gm < 0.3: lab = 0
        elif bm > 0.8 and gm < 0.3: lab = 0
        else: continue
        X.append(F[fi]); y.append(lab); g.append(gi)
X = np.array(X); y = np.array(y); g = np.array(g)
mu, sd = X.mean(0), X.std(0) + 1e-6
Xn = (X - mu) / sd
print('samples', len(y), 'pos', y.sum())

def train(Xt, yt, l2=1e-2, hidden=64, epochs=300, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.05, (Xt.shape[1], hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.05, hidden); b2 = 0.0
    wpos = (len(yt) - yt.sum()) / max(1, yt.sum())
    sw = np.where(yt == 1, wpos, 1.0); sw /= sw.mean()
    for ep in range(epochs):
        h = np.maximum(0, Xt @ W1 + b1)
        z = h @ W2 + b2; p = 1 / (1 + np.exp(-z))
        d = (p - yt) * sw / len(yt)
        gW2 = h.T @ d + l2 * W2; gb2 = d.sum()
        dh = np.outer(d, W2) * (h > 0)
        gW1 = Xt.T @ dh + l2 * W1; gb1 = dh.sum(0)
        W1 -= lr * 20 * gW1; b1 -= lr * 20 * gb1; W2 -= lr * 20 * gW2; b2 -= lr * 20 * gb2
    return W1, b1, W2, b2

def pred(m, Xt):
    W1, b1, W2, b2 = m
    return 1 / (1 + np.exp(-(np.maximum(0, Xt @ W1 + b1) @ W2 + b2)))

if __name__ == '__main__':
    # 5-fold by image
    folds = g % 5
    P = np.zeros(len(y))
    for f in range(5):
        m = train(Xn[folds != f], y[folds != f]); P[folds == f] = pred(m, Xn[folds == f])
    for t in (0.5, 0.7, 0.85):
        tp = ((P >= t) & (y == 1)).sum(); fp = ((P >= t) & (y == 0)).sum(); fn = ((P < t) & (y == 1)).sum()
        print(f't={t} precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f}')
    m = train(Xn, y)
    np.savez('clf.npz', W1=m[0], b1=m[1], W2=m[2], b2=m[3], mu=mu, sd=sd)
