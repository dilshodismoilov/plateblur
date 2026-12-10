# Labeling scripts

These are the scripts that made the first plate boxes, archived **exactly as they were run** on 30 November 2026. Claude (an AI assistant) wrote them. No pretrained model and no labeling website was used. Afterwards, every label was reviewed by hand in `view_labels.py`, and 321 of the 745 label files (43%) were corrected.

They are one-off scripts, not a reusable tool. They read photos from `label_batches/member*/` on the labeling laptop (the paths are hard-coded) and pass results between steps through JSON files. Those JSON files are not kept in the repo. The final labels are in `../labels/`.

## Order they ran in

| Step | Script | What it does |
|---|---|---|
| 1 | `autolabel.py` | Classical OpenCV finder: black-hat + Sobel edges + morphology, and bright low-colour regions. Each candidate is scored by plate-likeness (white body, dark characters, ~4.5:1 shape). |
| 2 | `charrow.py` | A second finder: rows of character-shaped dark blobs from an adaptive threshold. |
| 3 | `combo.py` | Merges both finders, and stretches a character row sideways to the full plate width (`extend_h`). |
| 4 | `runall.py` | Runs `combo.label2` on all 745 photos and writes `all.json`. The boxes were then reviewed on contact sheets (`sheet.py`), and each box was marked good or bad. |
| 5 | `feats.py` | Collects up to ~30 candidate boxes per photo, and a feature vector for each: HOG, row profile, colour, shape, position. |
| 6 | `train_clf.py` | Trains a small MLP in NumPy on those features, using the good/bad marks from step 4 as targets. |
| 7 | `select_boxes.py` | With 5-fold cross-validation, scores every candidate and keeps the best box(es) per photo. |
| 8 | `zoom.py` | For photos with no box yet: searches 2× zoomed tiles for small plates. |
| 9 | `manual_rough.py`, `snap.py` | For photos where both finders failed: a rough box read by eye from contact sheets (percent coordinates), then snapped to the nearest candidate that the classifier accepts. Where snapping failed, the rough box was kept. |
| 10 | — | Short one-off commands (not kept) wrote the chosen boxes to `labels/*.txt` in YOLO format. |
| 11 | `view_labels.py` | Our editor for the hand review: step through every photo, then drag, resize, draw or delete boxes. It saves a backup of the original labels on first run. |

## Running the editor

`view_labels.py` is the only script meant to be run again. Put it in a folder that contains `label_batches/member*/*.jpg` and `labels/`, then run:

```
python view_labels.py        # start at photo 1
python view_labels.py 120    # start at photo 120
```

Keys: D / → next, A / ← previous (both save), X / Delete removes the selected box, R undoes all changes on the current photo, Q / Esc saves and quits.
