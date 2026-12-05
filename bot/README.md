# Telegram bot — Member 4

Receives a photo, finds the plates with `training/predict.py`, blurs them and sends the photo back.
It loads the saved model and never retrains.

| File | What it does |
|---|---|
| `main.py` | Telegram handlers. Accepts photos and image files; image files are returned as files, without Telegram's compression. |
| `blur.py` | `blur_plates(image, boxes)`: enlarges each box by 10% (predicted boxes are often slightly small), then applies a strong Gaussian blur. |

## Run

1. Check that `models/best_model.pt` is there (it comes with the repository).
2. Copy `.env.example` to `.env` and set `TELEGRAM_BOT_TOKEN` (get one from @BotFather).
3. From the repository root: `python bot/main.py`
