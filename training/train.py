"""Train one of our models on data/processed/train, pick the best epoch on val.

Usage:
  python training/train.py --model grid   --epochs 80
  python training/train.py --model boxreg --epochs 60
Saves models/<name>.pt (best val AP50) and models/<name>_log.csv (loss + val metrics per epoch).
"""
import argparse
import csv
import math
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, SIZE, evaluate, fmt, load_split, nms
from models import BoxRegCNN, GridDetector

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- online augmentation
def augment(img, boxes, rng):
    """Random horizontal flip + zoom/shift. The offline copies from preprocessing already
    cover rotation, brightness, blur and noise; this adds new plate sizes and positions."""
    boxes = boxes.copy()
    if rng.random() < 0.5:
        img = img[:, ::-1]
        boxes[:, [0, 2]] = SIZE - boxes[:, [2, 0]]
    if rng.random() < 0.7:
        s = rng.uniform(0.7, 1.4)
        tx = (1 - s) * SIZE / 2 + rng.uniform(-0.15, 0.15) * SIZE
        ty = (1 - s) * SIZE / 2 + rng.uniform(-0.15, 0.15) * SIZE
        M = np.float32([[s, 0, tx], [0, s, ty]])
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), borderValue=(114, 114, 114))
        nb = boxes * s + np.float32([tx, ty, tx, ty])
        cl = nb.clip(0, SIZE)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        keep = (area(cl) >= 0.5 * area(nb)) & (cl[:, 2] - cl[:, 0] >= 4) & (cl[:, 3] - cl[:, 1] >= 3)
        boxes = cl[keep]
    return np.ascontiguousarray(img), boxes


def to_tensor(imgs):
    x = torch.from_numpy(np.stack(imgs)).to(DEV).permute(0, 3, 1, 2).float() / 255.0
    return x[:, [2, 1, 0]]  # BGR -> RGB


# ---------------------------------------------------------------- losses
def giou(a, b):
    """Generalized IoU for boxes [..., 4] (x1, y1, x2, y2). 1 = perfect, < 0 = far apart."""
    ix = (torch.min(a[..., 2], b[..., 2]) - torch.max(a[..., 0], b[..., 0])).clamp(min=0)
    iy = (torch.min(a[..., 3], b[..., 3]) - torch.max(a[..., 1], b[..., 1])).clamp(min=0)
    inter = ix * iy
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter + 1e-7
    cw = torch.max(a[..., 2], b[..., 2]) - torch.min(a[..., 0], b[..., 0])
    ch = torch.max(a[..., 3], b[..., 3]) - torch.min(a[..., 1], b[..., 1])
    hull = cw * ch + 1e-7
    return inter / union - (hull - union) / hull


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    """BCE that down-weights the thousands of easy background cells."""
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    at = alpha * target + (1 - alpha) * (1 - target)
    return (at * (1 - pt) ** gamma * ce).sum()


def grid_targets(batch_boxes):
    """Which grid cells are responsible for which plate.
    A plate's centre cell is positive, plus neighbouring cells whose centre is inside the plate."""
    G, S = SIZE // GridDetector.STRIDE, GridDetector.STRIDE
    B = len(batch_boxes)
    obj = torch.zeros(B, G, G)
    tgt = torch.zeros(B, G, G, 4)
    for b, boxes in enumerate(batch_boxes):
        # big plates first, so a small plate wins a cell they share
        for x1, y1, x2, y2 in sorted(boxes.tolist(), key=lambda r: -(r[2] - r[0]) * (r[3] - r[1])):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            gx, gy = min(int(cx // S), G - 1), min(int(cy // S), G - 1)
            for j in range(gy - 1, gy + 2):
                for i in range(gx - 1, gx + 2):
                    if not (0 <= i < G and 0 <= j < G):
                        continue
                    centre_in = x1 <= (i + 0.5) * S <= x2 and y1 <= (j + 0.5) * S <= y2
                    if (i == gx and j == gy) or centre_in:
                        obj[b, j, i] = 1
                        tgt[b, j, i] = torch.tensor([x1, y1, x2, y2])
    return obj.to(DEV), tgt.to(DEV)


def loss_grid(out, batch_boxes):
    obj_t, box_t = grid_targets(batch_boxes)
    score_logits = out[:, 0].float()
    _, boxes = GridDetector.decode(out.float())
    pos = obj_t > 0
    n_pos = max(int(pos.sum()), 1)
    l_obj = focal_loss(score_logits, obj_t) / n_pos
    l_box = (1 - giou(boxes[pos], box_t[pos])).mean() if pos.any() else out.sum() * 0
    return l_obj + 2.0 * l_box


def loss_boxreg(out, batch_boxes):
    """Target = the biggest plate in the photo (this model can only output one box)."""
    t, m = [], []
    for boxes in batch_boxes:
        if len(boxes):
            k = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            t.append(boxes[k] / SIZE); m.append(1.0)
        else:
            t.append(np.zeros(4, np.float32)); m.append(0.0)
    t = torch.tensor(np.array(t), device=DEV); m = torch.tensor(m, device=DEV)
    out = out.float()
    pred = torch.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2,
                        out[:, 0] + out[:, 2] / 2, out[:, 1] + out[:, 3] / 2], 1)
    l = (1 - giou(pred, t)) + 5 * (pred - t).abs().sum(1)
    return (l * m).sum() / m.sum().clamp(min=1)


# ---------------------------------------------------------------- prediction
def make_predictor(model, kind, score_min=0.05, nms_thr=0.4):
    """Wrap a model as predict(img416) -> [(score, x1, y1, x2, y2), ...] for common.evaluate."""
    model.eval()

    @torch.no_grad()
    def predict(img):
        out = model(to_tensor([img]))
        if kind == "boxreg":
            cx, cy, w, h = (out[0] * SIZE).tolist()
            return [(1.0, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
        score, boxes = GridDetector.decode(out.float())
        score, boxes = score[0].flatten(), boxes[0].reshape(-1, 4)
        keep = score >= score_min
        score, boxes = score[keep], boxes[keep]
        top = score.argsort(descending=True)[:100]
        dets = [(s, *b) for s, b in zip(score[top].tolist(), boxes[top].clamp(0, SIZE).tolist())]
        return nms(dets, nms_thr)
    return predict


def build(kind, width=16):
    return (GridDetector if kind == "grid" else BoxRegCNN)(width).to(DEV)


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["grid", "boxreg"], default="grid")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=16, help="channels of the first layer")
    ap.add_argument("--no-aug", action="store_true", help="turn off online augmentation (ablation)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    name = a.name or a.model
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    tr_imgs, tr_boxes, _ = load_split("train")
    va_imgs, va_boxes, _ = load_split("val")
    print(f"train {len(tr_imgs)} images, val {len(va_imgs)}, device {DEV}")

    model = build(a.model, a.width)
    print(f"{name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    steps = a.epochs * math.ceil(len(tr_imgs) / a.batch)
    warm = min(2, a.epochs - 1) * math.ceil(len(tr_imgs) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(steps - warm, 1))))
    loss_fn = loss_grid if a.model == "grid" else loss_boxreg

    log = open(ROOT / "models" / f"{name}_log.csv", "w", newline="")
    wr = csv.writer(log); wr.writerow(["epoch", "loss", "AP50", "P", "R", "F1", "mIoU", "coverage", "sec"])
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        order = np.random.permutation(len(tr_imgs)); total = 0.0
        for k in range(0, len(order), a.batch):
            idx = order[k:k + a.batch]
            pairs = [(tr_imgs[i], tr_boxes[i]) if a.no_aug else augment(tr_imgs[i], tr_boxes[i], rng) for i in idx]
            x = to_tensor([p[0] for p in pairs])
            # plain fp32: mixed precision (AMP) made the loss stall at ~2.3 (see docs/experiments.md)
            loss = loss_fn(model(x), [p[1] for p in pairs])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step(); sched.step()
            total += loss.item() * len(idx)
        m = evaluate(make_predictor(model, a.model), va_imgs, va_boxes, score_thr=0.5)
        sec = time.time() - t0
        wr.writerow([ep, round(total / len(order), 4)] + [round(v, 4) for v in m.values()] + [round(sec, 1)]); log.flush()
        flag = ""
        if m["AP50"] > best:
            best = m["AP50"]; flag = "  * saved"
            torch.save(dict(model=a.model, width=a.width, state=model.state_dict(), epoch=ep, val=m),
                       ROOT / "models" / f"{name}.pt")
        print(f"ep {ep:3d}  loss {total / len(order):.4f}  {fmt(m)}  {sec:.0f}s{flag}", flush=True)
    print("best val AP50", round(best, 4))


if __name__ == "__main__":
    main()
