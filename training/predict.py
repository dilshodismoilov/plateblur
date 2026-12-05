"""The function Member 4's bot calls.

    from training.predict import predict
    boxes = predict(image)   # image: BGR numpy array of any size (cv2.imread)
    # -> [(score, x1, y1, x2, y2), ...] in pixels of the ORIGINAL image

Loads models/best_model.pt once (copy of the best checkpoint picked in docs/experiments.md).
Command line test:  python training/predict.py photo.jpg   -> writes photo_pred.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, letterbox  # noqa: E402
from train import DEV, build, make_predictor  # noqa: E402

MODEL_PATH = ROOT / "models" / "best_model.pt"
_predict416 = None


def _load():
    global _predict416
    ck = torch.load(MODEL_PATH, map_location=DEV)
    model = build(ck["model"], ck["width"])
    model.load_state_dict(ck["state"])
    _predict416 = make_predictor(model, ck["model"])
    _fall_back_if_onednn_unsupported()


def _fall_back_if_onednn_unsupported():
    """oneDNN, torch's fast CPU backend, needs SSE4.1; our VPS's virtual CPU lacks it."""
    blank = np.zeros((416, 416, 3), np.uint8)
    try:
        _predict416(blank)
    except RuntimeError:
        torch.backends.mkldnn.enabled = False


def to_bgr(image):
    """Accept grayscale and BGRA images as well as BGR."""
    if image.ndim == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def predict(image, score_thr=0.5):
    if _predict416 is None:
        _load()
    image = to_bgr(image)
    sq, s, px, py = letterbox(image)
    H, W = image.shape[:2]
    out = []
    for sc, x1, y1, x2, y2 in _predict416(sq):
        if sc < score_thr:
            continue
        # undo the letterbox: remove padding, then scale back to the original size
        x1, x2 = [min(max((v - px) / s, 0), W) for v in (x1, x2)]
        y1, y2 = [min(max((v - py) / s, 0), H) for v in (y1, y2)]
        out.append((round(sc, 3), int(x1), int(y1), int(x2), int(y2)))
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        dets = predict(img)
        print(path, dets)
        for sc, x1, y1, x2, y2 in dets:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(str(Path(path).with_name(Path(path).stem + "_pred.jpg")), img)
