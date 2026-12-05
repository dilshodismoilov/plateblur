"""Blur license plates in an image, given boxes from training/predict.py."""
import cv2

MIN_KERNEL = 15


def enlarge(box, width, height, margin=0.1):
    """Grow a box by `margin` of its size on each side, clipped to the image."""
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * margin
    dy = (y2 - y1) * margin
    return (
        max(int(x1 - dx), 0),
        max(int(y1 - dy), 0),
        min(int(x2 + dx), width),
        min(int(y2 + dy), height),
    )


def blur_plates(image, boxes, margin=0.1):
    """Return a copy of a BGR image with every box blurred beyond reading."""
    result = image.copy()
    height, width = image.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = enlarge(box, width, height, margin)
        if x2 <= x1 or y2 <= y1:
            continue
        kernel = max(MIN_KERNEL, max(x2 - x1, y2 - y1) // 2 | 1)
        region = result[y1:y2, x1:x2]
        result[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel, kernel), 0)
    return result
