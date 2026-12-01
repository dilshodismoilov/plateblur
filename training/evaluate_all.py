"""Final comparison on the TEST set (used only once, after all choices were made on val).

Usage:  python training/evaluate_all.py grid boxreg ...   (names of models/<name>.pt)
Prints a markdown table and saves example predictions to docs/figures/.
"""
import sys

import cv2
import numpy as np
import torch

import baseline_opencv
from common import ROOT, draw, evaluate, load_split
from train import DEV, build, make_predictor

FIG = ROOT / "docs" / "figures"


def load(name):
    ck = torch.load(ROOT / "models" / f"{name}.pt", map_location=DEV)
    model = build(ck["model"], ck["width"]); model.load_state_dict(ck["state"])
    return make_predictor(model, ck["model"]), ck


def main():
    imgs, gts, names = load_split("test")
    FIG.mkdir(parents=True, exist_ok=True)
    rows = [("OpenCV baseline", "-", baseline_opencv.predict, 0.1)]
    for n in sys.argv[1:]:
        pred, ck = load(n)
        rows.append((n, ck["epoch"], pred, 0.5))
    print(f"test set: {len(imgs)} photos, {sum(len(g) for g in gts)} plates\n")
    print("| model | best epoch | AP50 | precision | recall | F1 | mean IoU | plate coverage |")
    print("|---|---|---|---|---|---|---|---|")
    pick = np.random.default_rng(0).choice(len(imgs), 8, replace=False)
    for label, ep, pred, thr in rows:
        m = evaluate(pred, imgs, gts, score_thr=thr)
        print(f"| {label} | {ep} | " + " | ".join(f"{v:.3f}" for v in m.values()) + " |")
        tiles = [draw(imgs[i], [d for d in pred(imgs[i]) if d[0] >= thr], gts[i]) for i in pick]
        grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        cv2.imwrite(str(FIG / f"test_examples_{label.replace(' ', '_')}.jpg"), cv2.resize(grid, None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    main()
