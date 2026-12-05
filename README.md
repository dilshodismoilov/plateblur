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
| `models/` | — | Saved model weights (not in git) |
| `docs/` | — | Experiments log, collection log, report material |

## How to run the demo

Needs `models/best_model.pt` (shared over Drive, not in git) and a Telegram bot token.

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env; then put your bot token in .env
python bot/main.py
```

## Reused work

List every reused dataset, library, code snippet or tool here.

| What | Source | Used for |
|---|---|---|
| | | |
