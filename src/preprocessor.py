"""Image preprocessing for OCR: binarization and deskew."""
from __future__ import annotations

import cv2
import numpy as np


def preprocess(image: np.ndarray) -> np.ndarray:
    """Light preprocessing for Tesseract LSTM engine.

    Heavy binarization destroys text on coloured book spines.
    The LSTM engine (OEM 1) works best with grayscale input.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Light CLAHE to improve contrast on dark spines
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def deskew(image: np.ndarray) -> np.ndarray:
    """Correct small rotations using minAreaRect on contours."""
    coords = np.column_stack(np.where(image < 128))
    if len(coords) < 50:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return image

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
