"""Checks that run in CI before every deploy. They use the real models/best_model.pt."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BOT_DIR))

import main  # noqa: E402
from blur import blur_plates  # noqa: E402


def encode(image, ext=".jpg"):
    return cv2.imencode(ext, image)[1].tobytes()


def test_model_file_is_in_the_repo():
    assert main.MODEL_PATH.exists()


@pytest.mark.parametrize("shape", [(480, 640, 3), (1, 1000, 3), (300, 300)])
def test_process_returns_a_jpeg(shape):
    image = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    result, plate_count = main.process(encode(image, ".png"))
    assert cv2.imdecode(np.frombuffer(result, np.uint8), cv2.IMREAD_COLOR) is not None
    assert plate_count >= 0


def test_process_rejects_non_images():
    with pytest.raises(ValueError):
        main.process(b"not an image")


def test_blur_changes_only_the_box():
    image = np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    blurred = blur_plates(image, [(50, 80, 150, 110)])
    assert not np.array_equal(blurred[80:110, 50:150], image[80:110, 50:150])
    assert np.array_equal(blurred[:60], image[:60])
    assert np.array_equal(blurred[130:], image[130:])


def test_missing_token_stops_the_bot(monkeypatch):
    monkeypatch.setattr(main, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        main.main()
