# PlateBlur

Automatic license plate detection and blurring. AI [SOC4040] team project, Inha University in Tashkent, Fall 2026.

Send a car photo to the Telegram bot and get it back with the license plates blurred.

## Pipeline

```
scraper/ ──> data/raw/ ──> preprocessing/ ──> data/processed/ ──> training/ ──> models/best_model.pt ──> bot/
 Member 1                    Member 2                             Member 3                              Member 4
```

## Repository layout

| Folder | Owner | Contents |
|---|---|---|
| `scraper/` | Member 1 | Web scraper and data cleaning |
| `preprocessing/` | Member 2 | Labeling, augmentation, train/val/test split |
| `training/` | Member 3 | Baseline, own CNN models, experiments |
| `bot/` | Member 4 | Blurring and Telegram bot |
| `data/` | — | Datasets (not in git; shared via Drive) |
| `models/` | — | `best_model.pt`, the final model (in git, 6 MB); other checkpoints stay local |
| `docs/` | — | Experiments log, collection log, report material |

## How to run the demo

The trained model `models/best_model.pt` is already in the repository; it is only loaded, never retrained. No GPU is needed.

1. Install:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Create a bot with [@BotFather](https://t.me/BotFather) in Telegram and copy its token.
3. Copy `.env.example` to `.env` (Windows: `copy .env.example .env`) and set `TELEGRAM_BOT_TOKEN` to that token. Never commit `.env`.
4. Run, from the repository root:
   ```bash
   python bot/main.py
   ```
5. Open the bot in Telegram and send a car photo. It replies with the plates blurred.

## Reused work

Everything not listed here was written by the team: the scraper and cleaning pipeline, preprocessing, both CNNs, training and evaluation code, and the bot. The final model was trained from scratch, with no pretrained weights.

| What | Source | Used for |
|---|---|---|
| PyTorch | pytorch.org | Building and training our own models |
| OpenCV, NumPy | opencv.org, numpy.org | Image processing, the OpenCV baseline, preprocessing, blurring |
| python-telegram-bot, python-dotenv | PyPI | Telegram bot, reading the bot token |
| Requests, Beautiful Soup, Pillow, ImageHash, ONNX Runtime | PyPI | Scraper: downloading, parsing pages, duplicate detection, running the cleaning models |
| YOLOv10n car detector (AGPL-3.0) | [onnx-community/yolov10n](https://huggingface.co/onnx-community/yolov10n) | Data cleaning only: rejecting photos without a car |
| YOLOv11 license-plate detector (AGPL-3.0) | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) | Data cleaning only: rejecting photos without a plate |
| fast-plate-ocr (MIT) | [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | Data cleaning only: rejecting photos with unreadable plates. Plate text is not stored |
| OLX scraper by Adnan Siddiqi (MIT, 2017) | `scraper/ORIGINAL_LICENSE` | Starting point for the scraper; replaced by our own collector |
| YOLO grid detection, focal loss (Lin et al., 2017), GIoU (Rezatofighi et al., 2019), NMS | Research papers | Ideas for our grid detector. No code copied |
| Labeling scripts: OpenCV candidate detectors (`autolabel.py`, `charrow.py`) and a HOG + MLP classifier written from scratch in NumPy | Written with Claude (AI assistant) | Proposing the first plate boxes. No pretrained model or labeling website. All 745 photos were then reviewed by hand in our editor (`view_labels.py`; all scripts in `preprocessing/labeling/`) and 321 labels (43%) corrected |
| Claude (AI assistant) | Anthropic | Help writing the preprocessing scripts (`split.py`, `preprocess.py`, `check_labels.py`), training code, bot code and deployment scripts. The team reviewed and ran all of it |
| OpenAI Codex (AI assistant) | OpenAI | Help writing the scraper and data-cleaning code |
| Visual review of the 745 kept photos | OpenAI Codex | Screening contact sheets of the kept photos (recorded as `assistant_visual_review` in `docs/visual_review.jsonl`) |
