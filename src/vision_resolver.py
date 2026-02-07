"""Identify books by sending photos directly to a local vision LLM via Ollama."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import ollama

from src.models import Book, ConfidenceLevel, DetectionSource


VISION_PROMPT = """\
You are looking at a section of a bookshelf. List every book you can identify \
from the spines visible in this image.

For each book, provide:
- title: the full book title
- author: the author name(s) if readable
- confidence: "high" if clearly readable, "medium" if partially readable, "low" if guessing

Return ONLY a JSON array, no other text:
[{"title": "...", "author": "...", "confidence": "high"}]

Important rules:
- Only include books whose titles you can actually READ in the image
- Do not hallucinate or guess books that are not visible
- It's OK to return an empty array [] if no book spines are readable
- Include partial titles if you can read part of the spine
"""


def _grid_tile(
    image: np.ndarray,
    cols: int = 3,
    rows: int = 2,
    overlap_frac: float = 0.1,
) -> list[np.ndarray]:
    """Split image into a grid of tiles with overlap.

    Grid-based tiling gives vision models better aspect ratios than
    vertical strips (which are very tall and narrow).
    """
    h, w = image.shape[:2]
    tile_w = w // cols
    tile_h = h // rows
    overlap_x = int(tile_w * overlap_frac)
    overlap_y = int(tile_h * overlap_frac)

    tiles: list[np.ndarray] = []
    for row in range(rows):
        for col in range(cols):
            x0 = max(0, col * tile_w - overlap_x)
            y0 = max(0, row * tile_h - overlap_y)
            x1 = min(w, (col + 1) * tile_w + overlap_x)
            y1 = min(h, (row + 1) * tile_h + overlap_y)
            tiles.append(image[y0:y1, x0:x1])
    return tiles


def _encode_image(image: np.ndarray) -> str:
    """Encode a cv2 image to base64 JPEG string for Ollama."""
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _extract_json_array(text: str) -> list[dict]:
    """Extract a JSON array from LLM output text."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return []


def resolve_with_vision(
    photo_paths: list[str],
    model: str = "llava",
    host: str = "http://localhost:11434",
    grid_cols: int = 4,
    grid_rows: int = 3,
) -> list[Book]:
    """Identify books by sending photo tiles to a vision LLM.

    Splits each photo into a grid of tiles (default 3x2 = 6 tiles)
    to give the vision model a zoomed-in view of each shelf section.
    Grid tiles have better aspect ratios than vertical OCR strips.
    """
    from src.photo_extractor import _convert_heic

    client = ollama.Client(host=host)
    books: list[Book] = []
    seen_titles: set[str] = set()

    for photo_path in photo_paths:
        actual_path = _convert_heic(photo_path)
        image = cv2.imread(actual_path)
        if image is None:
            continue

        tiles = _grid_tile(image, cols=grid_cols, rows=grid_rows)

        for tile_idx, tile in enumerate(tiles):
            img_b64 = _encode_image(tile)

            try:
                response = client.chat(
                    model=model,
                    messages=[{
                        "role": "user",
                        "content": VISION_PROMPT,
                        "images": [img_b64],
                    }],
                    options={"temperature": 0.1, "num_predict": 4096},
                )
            except Exception:
                continue

            try:
                raw_text = response["message"]["content"] or ""
            except (KeyError, TypeError, AttributeError):
                continue

            results = _extract_json_array(raw_text)

            for item in results:
                title = item.get("title", "").strip()
                if not title:
                    continue

                title_lower = re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()
                if title_lower in seen_titles:
                    continue
                seen_titles.add(title_lower)

                conf_str = item.get("confidence", "medium")
                if conf_str not in ("high", "medium", "low"):
                    conf_str = "medium"

                books.append(Book(
                    title=title,
                    author=item.get("author"),
                    confidence=ConfidenceLevel(conf_str),
                    raw_texts=[f"vision:{Path(photo_path).name}:tile{tile_idx}"],
                    detected_in_frames=[tile_idx],
                    resolution_reasoning=f"Vision model identified from {Path(photo_path).name}",
                    detection_source=DetectionSource.PER_FRAME,
                ))

    return books
