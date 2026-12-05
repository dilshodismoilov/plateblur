"""Telegram bot: send a car photo, get it back with the license plates blurred.

Run from the repository root:  python bot/main.py
Needs TELEGRAM_BOT_TOKEN in .env and models/best_model.pt.
"""
import asyncio
import logging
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
from predict import MODEL_PATH, predict  # noqa: E402

HELP = (
    "Send me a photo of a car and I will send it back with the license plates blurred.\n\n"
    "To keep the full quality, send the photo as a file. The bot does not save your photos."
)
NOT_A_PHOTO = "Please send a photo of a car."
NOT_AN_IMAGE_FILE = "This file is not an image. Please send a photo of a car (JPEG or PNG)."
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # Telegram Bot API download limit

log = logging.getLogger(__name__)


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
    await update.message.reply_text(HELP)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    sent_as_file = not message.photo
    if sent_as_file and (message.document.file_size or 0) > MAX_DOWNLOAD_BYTES:
        await message.reply_text("Image is too large (max 20 MB).")
        return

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


async def handle_non_image_file(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(NOT_AN_IMAGE_FILE)


async def handle_other(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(NOT_A_PHOTO)


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error("Error while handling an update", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text("Something went wrong, please try again.")


def main():
    load_dotenv(ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or token == "put-your-bot-token-here":
        sys.exit("Set TELEGRAM_BOT_TOKEN in .env (see .env.example).")
    if not MODEL_PATH.exists():
        sys.exit(f"Model not found: {MODEL_PATH}. Run git pull to get best_model.pt.")

    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")
    new_messages = filters.UpdateType.MESSAGE
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start, filters=new_messages))
    app.add_handler(MessageHandler(new_messages & (filters.PHOTO | filters.Document.IMAGE), handle_photo))
    app.add_handler(MessageHandler(new_messages & filters.Document.ALL, handle_non_image_file))
    app.add_handler(MessageHandler(new_messages, handle_other))
    app.add_error_handler(handle_error)
    print("Bot is running. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
