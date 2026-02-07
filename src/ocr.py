"""OCR text extraction using Tesseract.

Fallback OCR engine for bookshelf photos.  For better results on rotated
spines and colored backgrounds, prefer ``ocr_easyocr`` instead.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from src.models import BoundingBox, RawTextExtraction
from src.preprocessor import preprocess


def _is_plausible_text(text: str) -> bool:
    """Reject OCR output that is clearly not a book title or author."""
    cleaned = text.strip()
    if len(cleaned) < 4:
        return False

    words = cleaned.split()

    # Must contain at least one word with 4+ alphabetic chars
    if not any(len(re.sub(r"[^a-zA-Z]", "", w)) >= 4 for w in words):
        return False

    # At least 70% of non-space chars must be letters
    non_space = cleaned.replace(" ", "")
    alpha_ratio = sum(c.isalpha() for c in non_space) / len(non_space)
    if alpha_ratio < 0.70:
        return False

    # Multi-word: average word length must be >= 2.5
    if len(words) > 1:
        avg_len = sum(len(w) for w in words) / len(words)
        if avg_len < 2.5:
            return False

    # 3+ words: reject if majority are 1-2 char fragments
    if len(words) >= 3:
        short_count = sum(1 for w in words if len(w) <= 2)
        if short_count / len(words) > 0.5:
            return False

    return True


def _run_tesseract(image, psm: int) -> list[dict]:
    """Run Tesseract with a specific page segmentation mode and return word-level data."""
    config = f"--psm {psm} --oem 1"
    data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        conf = float(data["conf"][i])
        # Tesseract returns -1 when confidence is indeterminate
        if conf < 0:
            conf = 0.0
        words.append(
            {
                "text": text,
                "conf": conf,
                "x": data["left"][i],
                "y": data["top"][i],
                "w": data["width"][i],
                "h": data["height"][i],
            }
        )
    return words


def _cluster_into_lines(words: list[dict], y_tolerance: int = 30) -> list[list[dict]]:
    """Group words into horizontal lines based on vertical proximity."""
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (w["y"], w["x"]))
    lines: list[list[dict]] = [[sorted_words[0]]]

    for word in sorted_words[1:]:
        last_line = lines[-1]
        avg_y = sum(w["y"] for w in last_line) / len(last_line)
        if abs(word["y"] - avg_y) <= y_tolerance:
            last_line.append(word)
        else:
            lines.append([word])

    # Sort words within each line left-to-right
    for line in lines:
        line.sort(key=lambda w: w["x"])

    return lines


def _ocr_single_orientation(
    image: np.ndarray,
    min_confidence: float,
) -> list[dict]:
    """Run Tesseract on a single orientation and return filtered, deduplicated words."""
    processed = preprocess(image)

    all_words: list[dict] = []
    for psm in (6, 11):
        all_words.extend(_run_tesseract(processed, psm))

    # Deduplicate words at same location
    seen: set[tuple[str, int, int]] = set()
    unique: list[dict] = []
    for w in all_words:
        key = (w["text"].lower(), w["x"] // 20, w["y"] // 20)
        if key not in seen:
            seen.add(key)
            unique.append(w)

    return [w for w in unique if w["conf"] >= min_confidence]


def _avg_confidence(words: list[dict]) -> float:
    if not words:
        return 0.0
    return sum(w["conf"] for w in words) / len(words)


def extract_text(
    image_path: str | Path,
    frame_index: int = 0,
    min_confidence: float = 40.0,
) -> list[RawTextExtraction]:
    """Extract text from a frame image using Tesseract.

    Tries four rotations (0, 90, 180, 270) since book spines can be
    vertical.  Keeps the orientation that yields the highest average
    Tesseract confidence, then merges any extra words found in other
    orientations.
    """
    raw = cv2.imread(str(image_path))
    if raw is None or raw.size == 0:
        return []

    # Try all four orientations, pick the best, merge extras
    rotations = {
        0: raw,
        90: cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE),
        180: cv2.rotate(raw, cv2.ROTATE_180),
        270: cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }

    results_by_rot: dict[int, list[dict]] = {}
    for deg, img in rotations.items():
        results_by_rot[deg] = _ocr_single_orientation(img, min_confidence)

    # Pick the orientation with the most substantial words (4+ alpha chars, 70%+ conf)
    def _good_word_count(words: list[dict]) -> int:
        return sum(
            1 for w in words
            if w["conf"] >= 70 and len(re.sub(r"[^a-zA-Z]", "", w["text"])) >= 4
        )

    best_deg = max(results_by_rot, key=lambda d: _good_word_count(results_by_rot[d]))
    primary_words = results_by_rot[best_deg]

    # Merge high-confidence substantial words from other orientations
    primary_texts = {w["text"].lower() for w in primary_words}
    for deg, words in results_by_rot.items():
        if deg == best_deg:
            continue
        for w in words:
            if (w["conf"] >= 70
                and len(re.sub(r"[^a-zA-Z]", "", w["text"])) >= 4
                and w["text"].lower() not in primary_texts):
                primary_words.append(w)
                primary_texts.add(w["text"].lower())

    # Filter to substantial alphabetic words only (4+ alpha chars, 70%+ conf)
    good_words = [
        w for w in primary_words
        if w["conf"] >= 70 and len(re.sub(r"[^a-zA-Z]", "", w["text"])) >= 4
    ]

    if not good_words:
        return []

    # Return one extraction per frame with all good words.
    # The LLM will identify multiple books from this word bag.
    text = " ".join(w["text"] for w in good_words)
    avg_conf = sum(w["conf"] for w in good_words) / len(good_words)

    return [
        RawTextExtraction(
            text=text,
            confidence=round(avg_conf, 2),
            bounding_box=None,
            frame_index=frame_index,
        )
    ]
