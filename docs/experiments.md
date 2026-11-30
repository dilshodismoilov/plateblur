# Experiments log (Member 3)

**Data:** `data/processed`, made by `preprocessing/preprocess.py`. Photos are letterboxed to 416×416. Train has 521 photos, plus 2 augmented copies of each, 1,563 images in total. Val and test have 112 photos each, with no augmentation. The split is fixed: seed 42, grouped by listing.
**Selection:** every choice was made on **val**. The **test** set was used once, at the end, for the table below.
**Metrics:** a prediction counts as correct when its IoU with the true plate is at least 0.5. Score threshold: 0.5 for the CNNs, 0.1 for the baseline.
- AP50: area under the precision-recall curve.
- P / R / F1: precision, recall and F1.
- mean IoU: for each true plate, the IoU of the best predicted box, averaged over all plates.
- plate coverage: the share of true plate pixels that fall inside some predicted box. This is what matters for blurring.

## Final results on the test set (112 photos, 114 plates)

| # | Approach | Params | Best epoch (val) | AP50 | Precision | Recall | F1 | Mean IoU | Plate coverage | Selected |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | OpenCV baseline (no learning) | – | – | 0.399 | 0.810 | 0.412 | 0.547 | 0.313 | 0.461 | |
| 2 | Box-regression CNN (one box per photo) | 1.56 M | 57 | 0.685 | 0.821 | 0.807 | 0.814 | 0.613 | 0.837 | |
| 3 | **YOLO-style grid detector + NMS** | 1.57 M | 48 | **0.997** | **0.983** | **1.000** | **0.991** | **0.849** | **0.924** | ✅ `models/best_model.pt` |
| 4 | Grid detector, no online augmentation | 1.57 M | 62 | 0.983 | 0.924 | 0.956 | 0.940 | 0.799 | 0.908 | |
| 5 | Grid detector, half width | 0.39 M | 54 | 0.990 | 0.983 | 0.991 | 0.987 | 0.848 | 0.912 | |

Val AP50 at the best epoch, which is how each model's checkpoint was chosen:

| baseline | box-reg | grid | grid, no online aug | grid, half width |
|---|---|---|---|---|
| 0.273 | 0.553 | **0.996** | 0.943 | 0.991 |

![training curves](figures/training_curves.png)

`figures/test_examples_*.jpg` shows 8 test photos per model. Green boxes are the true plates and red boxes are the predictions.

## What each experiment shows

1. **OpenCV baseline** (`training/baseline_opencv.py`): black-hat filter → Sobel → Otsu threshold → morphological closing → contours, then a plate-likeness score.
   - At 416 px plates are only about 64 px wide, so it searches a 2× upscaled copy, which raised val AP50 from 0.17 to 0.27.
   - It fails on dirty or tilted plates and in strong sun. Its recall is only 0.41.
2. **Box-regression CNN:** our own backbone, then global pooling, then 4 numbers (cx, cy, w, h). Loss is GIoU + L1.
   - It finds roughly the right area but not a tight box, so mean IoU is 0.61.
   - It can only output **one** plate per photo, which is not enough for blurring.
3. **YOLO-style grid detector:** the same backbone plus a small feature pyramid, ending in a 52×52 grid (each cell is 8×8 px).
   - Each cell predicts "is a plate centre here?" plus a box, relative to an anchor of 64×16 px.
   - Losses: focal loss for the plate/no-plate score, GIoU for the box. NMS then removes duplicate boxes.
   - It found every one of the 114 test plates, including second cars in the background.
4. **Without online augmentation** (random flip and zoom/shift): the loss goes much lower (0.06 vs 0.36) but val AP50 drops, from 0.996 to 0.943. That is overfitting, so online augmentation helps.
5. **Half width** (4× fewer parameters, 1.6 MB file): nearly the same accuracy. It is a good option if the bot server is slow.

## Problems we hit

- **Mixed precision (AMP) broke training:** with fp16 the grid model's loss stalled at about 2.3 and it made 0 detections in 10 epochs.
  - Our test: 150 steps with AMP ended at a loss of 2.27; in fp32 the same steps ended at 1.10.
  - We switched to plain fp32, which on our GTX 1650 was also faster (20 s vs 41 s per epoch).
- **Plate coverage is 0.92, not 1.0:** predicted boxes are sometimes a few pixels smaller than the plate. The bot should enlarge each box by about 10% before blurring.

## Limitations

- Every photo in the dataset has a plate; there are no negative photos. We have not measured false alarms on photos without cars.
- The test photos come from the same source (OLX) as training, so street or CCTV photos may score lower.
- AP50 is close to 1, so the test set is too easy to separate the grid variants well. Mean IoU and coverage separate them better.

## Setup

GTX 1650 4 GB, PyTorch 2.14 (CUDA 12.6), OpenCV 5.1. AdamW (lr 2e-3, weight decay 5e-4), 2 warm-up epochs then a cosine schedule, batch size 16, seed 42.
Training: grid model 80 epochs ≈ 27 min; box-reg model 60 epochs ≈ 14 min.
Inference: about 24 ms per photo on the GPU, including the letterbox.

## Reuse / AI disclosure

- **Models:** written from scratch in PyTorch, with no pretrained weights.
- **Training code:** written with help from an AI assistant (Claude). We reviewed it and ran it ourselves.
- **Ideas we used:** YOLO grid cells, focal loss (Lin et al. 2017), GIoU (Rezatofighi et al. 2019) and NMS. We used the ideas only, no code was copied.
