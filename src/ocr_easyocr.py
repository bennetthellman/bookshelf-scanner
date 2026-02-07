"""OCR using EasyOCR for book spine text extraction.

Preferred over Tesseract for bookshelf photos due to better handling of
rotated text, decorative fonts, and colored backgrounds.  Uses CLAHE
preprocessing in LAB color space for improved contrast on shadowed spines,
and SymSpell post-processing for OCR error correction.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.models import RawTextExtraction

# Lazy-load reader and spell checker
_reader = None
_spell = None

def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _reader


def _get_spell():
    global _spell
    if _spell is None:
        from symspellpy import SymSpell
        import importlib.resources
        _spell = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
        dict_path = str(importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt")
        _spell.load_dictionary(dict_path, term_index=0, count_index=1)
        # Add known author surnames
        for name in [
            "sapolsky", "dawkins", "kahneman", "harari", "tegmark", "strogatz",
            "ellenberg", "cialdini", "gladwell", "thaler", "pinker", "hofstadter",
            "taleb", "duhigg", "mukherjee", "rovelli", "suleyman", "gleick",
            "pressfield", "shaara", "darack", "shetterly", "tolkien",
        ]:
            _spell.create_dictionary_entry(name, 100)
    return _spell


def _clean_ocr_text(text: str) -> str:
    """Clean OCR text with spell correction and noise removal."""
    import re
    from symspellpy import Verbosity

    spell = _get_spell()
    words = text.split()
    cleaned = []

    for word in words:
        # Remove trailing punctuation
        stripped = word.rstrip('.,;:!?')

        # Skip standalone numbers (OCR artifacts)
        if stripped.isdigit():
            continue

        # Skip single characters except "A" and "I"
        if len(stripped) == 1 and stripped not in ("A", "I"):
            continue

        # Apply spell correction to words with 5+ chars (distance=1 to avoid bad corrections)
        if len(stripped) >= 5:
            suggestions = spell.lookup(stripped.lower(), Verbosity.CLOSEST, max_edit_distance=1)
            if suggestions and suggestions[0].distance > 0:
                corrected = suggestions[0].term
                # Preserve original capitalization pattern
                if stripped.isupper():
                    corrected = corrected.upper()
                elif stripped[0].isupper():
                    corrected = corrected.capitalize()
                # Restore trailing punctuation
                if word != stripped:
                    corrected += word[len(stripped):]
                cleaned.append(corrected)
            else:
                cleaned.append(word)
        else:
            cleaned.append(word)

    return " ".join(cleaned)


def _preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to improve OCR on book spines.

    CLAHE (Contrast Limited Adaptive Histogram Equalization) improves
    readability in shadows, glare, and uneven lighting typical of
    bookshelf photos.
    """
    if len(image.shape) == 3:
        # Convert to LAB color space, apply CLAHE to L channel
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(l_channel)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)


def _ocr_image(image: np.ndarray, min_confidence: float = 0.3) -> list[tuple[str, float]]:
    """Run EasyOCR on an image, return list of (text, confidence).

    Uses adaptive confidence filtering:
    - Short words (2-3 chars) need higher confidence (often noise)
    - Medium words (4-7 chars) use default confidence
    - Long words (8+ chars) can use lower confidence (rarely false)
    """
    reader = _get_reader()
    results = reader.readtext(image)
    filtered = []

    for _, text, conf in results:
        text = text.strip()
        text_len = len(text)

        if text_len < 2:
            continue

        # Adaptive confidence based on word length
        if text_len <= 3:
            # Short words need higher confidence
            required_conf = max(min_confidence, 0.5)
        elif text_len <= 7:
            # Medium words use default
            required_conf = min_confidence
        else:
            # Long words can use lower confidence
            required_conf = min(min_confidence, 0.2)

        if conf >= required_conf:
            filtered.append((text, conf))

    return filtered


def extract_text_easyocr(
    image_path: str | Path,
    frame_index: int = 0,
    min_confidence: float = 0.3,
) -> list[RawTextExtraction]:
    """Extract text from a book region using EasyOCR.

    For tall images (vertical spines), tries multiple rotations
    and picks the one with the best results.

    min_confidence is accepted on a 0-100 scale (Tesseract compat)
    and normalised to 0-1 for EasyOCR.
    """
    # Normalise: pipeline passes 0-100, EasyOCR uses 0-1
    if min_confidence > 1.0:
        min_confidence = min_confidence / 100.0

    raw = cv2.imread(str(image_path))
    if raw is None or raw.size == 0:
        return []

    # Apply CLAHE preprocessing for better contrast
    enhanced = _preprocess_for_ocr(raw)

    h, w = raw.shape[:2]
    aspect = h / w if w > 0 else 0

    if aspect > 1.5:
        # Vertical spine — try rotations (including 180° for inverted text)
        orientations = {
            "original": enhanced,
            "cw": cv2.rotate(enhanced, cv2.ROTATE_90_CLOCKWISE),
            "ccw": cv2.rotate(enhanced, cv2.ROTATE_90_COUNTERCLOCKWISE),
            "180": cv2.rotate(enhanced, cv2.ROTATE_180),
        }

        best_texts = []
        best_score = 0

        for label, img in orientations.items():
            texts = _ocr_image(img, min_confidence)
            # Score: sum of (text_length * confidence) for each detection
            score = sum(len(t) * c for t, c in texts)
            if score > best_score:
                best_score = score
                best_texts = texts
    else:
        # Horizontal or square — use as-is (with CLAHE)
        best_texts = _ocr_image(enhanced, min_confidence)

    if not best_texts:
        return []

    # Join all text fragments
    all_text = " ".join(t for t, _ in best_texts)
    all_text = _clean_ocr_text(all_text)
    avg_conf = sum(c for _, c in best_texts) / len(best_texts) * 100  # scale to 0-100

    return [
        RawTextExtraction(
            text=all_text,
            confidence=round(avg_conf, 2),
            bounding_box=None,
            frame_index=frame_index,
        )
    ]
