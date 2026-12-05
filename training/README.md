# Models & experiments — Member 3

The baseline is classical OpenCV. We also wrote two CNNs ourselves: a box-regression CNN and a YOLO-style grid detector with NMS. All results are in [docs/experiments.md](../docs/experiments.md).

| File | What it does |
|---|---|
| `common.py` | Loads `data/processed`. Contains IoU, NMS, the letterbox and the evaluation metrics (AP50, P/R/F1, mean IoU, plate coverage). |
| `baseline_opencv.py` | Classical baseline: edges + morphology + contours. |
| `models.py` | `BoxRegCNN` and `GridDetector`, written from scratch. |
| `train.py` | Training loop: online augmentation, losses (focal, GIoU) and best-on-val checkpointing. |
| `evaluate_all.py` | Final comparison on the test set. Also saves example images to `docs/figures/`. |
| `predict.py` | `predict(image) -> [(score, x1, y1, x2, y2)]` in original pixels. This is what the bot uses. |

```powershell
python preprocessing/preprocess.py --size 416 --aug-per-image 2   # Member 2's step, creates data/processed
cd training
python baseline_opencv.py
python train.py --model grid --epochs 80                # -> models/grid.pt
python train.py --model boxreg --epochs 60              # -> models/boxreg.pt
python evaluate_all.py grid boxreg
copy ..\models\grid.pt ..\models\best_model.pt
python predict.py photo.jpg                             # writes photo_pred.jpg
```

For Member 4:

```python
import sys; sys.path.insert(0, "training")
from predict import predict
boxes = predict(cv2.imread("car.jpg"))
```

Enlarge each box by about 10% before blurring, so the whole plate is covered. Only `models/best_model.pt` (6 MB) is in git; the other checkpoints stay local.
