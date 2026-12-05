"""Telegram bot: send a car photo, get it back with the license plates blurred.

Run from the repository root:  python bot/main.py
Needs TELEGRAM_BOT_TOKEN in .env and models/best_model.pt.
"""
import asyncio
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from blur import blur_plates  # noqa: E402
from predict import predict  # noqa: E402

WELCOME = "Send me a car photo and I will blur its license plates."


def process(image_bytes):
    """Return (JPEG bytes of the blurred photo, number of plates found)."""
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("not an image")
    boxes = [box for _, *box in predict(image)]
    blurred = blur_plates(image, boxes)
    _, jpeg = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return jpeg.tobytes(), len(boxes)


def caption(plate_count):
    if plate_count == 0:
        return "No license plates found."
    if plate_count == 1:
        return "Blurred 1 license plate."
    return f"Blurred {plate_count} license plates."


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    sent_as_file = not message.photo
    telegram_file = await (message.document if sent_as_file else message.photo[-1]).get_file()
    image_bytes = bytes(await telegram_file.download_as_bytearray())

    try:
        result, plate_count = await asyncio.to_thread(process, image_bytes)
    except ValueError:
        await message.reply_text("I could not read that image. Please send a JPEG or PNG photo.")
        return

    if sent_as_file:
        await message.reply_document(result, filename="blurred.jpg", caption=caption(plate_count))
    else:
        await message.reply_photo(result, caption=caption(plate_count))


async def handle_other(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME)


def main():
    load_dotenv(ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or token == "put-your-bot-token-here":
        sys.exit("Set TELEGRAM_BOT_TOKEN in .env (see .env.example).")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo))
    app.add_handler(MessageHandler(filters.ALL, handle_other))
    print("Bot is running. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
