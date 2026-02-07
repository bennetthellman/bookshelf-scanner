"""Detect books in bookshelf photos using YOLOv11.

Uses a pre-trained YOLOv11 model to find book bounding boxes.  Supports
single-pass and multi-scale (tiled) inference for high-resolution images
where narrow spines would otherwise be missed at the default imgsz.
"""
from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

from src.models import BoundingBox

# Lazy-load model (expensive to init)
_model: YOLO | None = None

def _get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO("yolo11x.pt")
    return _model


def _image_quality_metrics(image: np.ndarray) -> dict:
    """Compute image quality metrics for adaptive confidence thresholding."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "megapixels": (image.shape[0] * image.shape[1]) / 1_000_000,
    }


def _adaptive_confidence(metrics: dict) -> float:
    """Calculate YOLO confidence threshold based on image quality.

    Conservative adjustments — book spines in bookshelves often get
    low YOLO confidence because they're narrow and partially occluded.
    """
    conf = 0.15  # baseline

    if metrics["sharpness"] > 200:
        conf += 0.03
    elif metrics["sharpness"] < 30:
        conf -= 0.03

    if metrics["contrast"] > 50:
        conf += 0.01
    elif metrics["contrast"] < 20:
        conf -= 0.02

    if metrics["megapixels"] > 8:
        conf += 0.01
    elif metrics["megapixels"] < 2:
        conf -= 0.02

    return max(0.10, min(0.25, conf))


def _extract_bboxes(results) -> list[BoundingBox]:
    """Extract BoundingBox objects from YOLO results."""
    boxes = results[0].boxes
    bboxes = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        bboxes.append(BoundingBox(
            x=int(x1), y=int(y1),
            width=int(x2 - x1), height=int(y2 - y1),
        ))
    return bboxes


def _compute_tiles(
    h: int, w: int,
    min_tile_px: int = 1500,
    overlap_frac: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Compute overlapping tile regions for multi-scale detection.

    Returns list of (y1, y2, x1, x2) coordinate tuples.
    Only generates tiles for images large enough to benefit from tiling.
    """
    n_cols = max(1, round(w / min_tile_px))
    n_rows = max(1, round(h / min_tile_px))

    if n_cols <= 1 and n_rows <= 1:
        return []

    tile_w = w / n_cols
    tile_h = h / n_rows
    overlap_x = int(tile_w * overlap_frac)
    overlap_y = int(tile_h * overlap_frac)

    tiles = []
    for row in range(n_rows):
        for col in range(n_cols):
            x1 = max(0, int(col * tile_w) - overlap_x)
            y1 = max(0, int(row * tile_h) - overlap_y)
            x2 = min(w, int((col + 1) * tile_w) + overlap_x)
            y2 = min(h, int((row + 1) * tile_h) + overlap_y)
            tiles.append((y1, y2, x1, x2))

    return tiles


def _refine_nms(bboxes: list[BoundingBox], iou_threshold: float = 0.3) -> list[BoundingBox]:
    """Extra non-maximum suppression to remove duplicate detections."""
    if len(bboxes) <= 1:
        return bboxes

    def _iou(a: BoundingBox, b: BoundingBox) -> float:
        x1 = max(a.x, b.x)
        y1 = max(a.y, b.y)
        x2 = min(a.x + a.width, b.x + b.width)
        y2 = min(a.y + a.height, b.y + b.height)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = a.width * a.height
        area_b = b.width * b.height
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0

    keep = []
    removed = set()
    for i, a in enumerate(bboxes):
        if i in removed:
            continue
        keep.append(a)
        for j in range(i + 1, len(bboxes)):
            if j not in removed and _iou(a, bboxes[j]) > iou_threshold:
                # Keep larger box
                area_a = a.width * a.height
                area_j = bboxes[j].width * bboxes[j].height
                if area_j > area_a:
                    keep[-1] = bboxes[j]
                removed.add(j)
    return keep


def detect_books(
    image: np.ndarray,
    confidence: float | None = None,
) -> list[BoundingBox]:
    """Detect book bounding boxes using YOLOv11.

    Returns BoundingBox objects for each detected book.
    Handles both vertical spines and horizontal stacked books.
    """
    model = _get_model()

    if confidence is None:
        confidence = 0.15

    results = model(image, conf=confidence, classes=[73], verbose=False)
    return _refine_nms(_extract_bboxes(results))


def detect_books_multiscale(
    image: np.ndarray,
    confidence: float = 0.05,
    imgsz: int = 1280,
    tile_size: int = 1500,
    tile_overlap: float = 0.25,
) -> list[BoundingBox]:
    """Multi-scale book detection combining full-image and tiled inference.

    For high-resolution images (>4MP), runs YOLO on overlapping tiles
    in addition to the full image. This catches narrow book spines
    that YOLO misses when the full image is downsampled to imgsz pixels.

    Args:
        image: BGR image array
        confidence: YOLO confidence threshold (lower catches more spines)
        imgsz: YOLO inference resolution (higher = more detail, slower)
        tile_size: Target tile dimension in pixels
        tile_overlap: Fractional overlap between adjacent tiles
    """
    model = _get_model()
    h, w = image.shape[:2]
    megapixels = (h * w) / 1_000_000
    all_bboxes: list[BoundingBox] = []

    # Pass 1: Full image at high resolution (catches obvious/large books)
    results = model(image, conf=confidence, classes=[73], imgsz=imgsz, verbose=False)
    all_bboxes.extend(_extract_bboxes(results))

    # Pass 2: Tiled inference for high-res images (catches narrow spines)
    if megapixels > 4:
        tiles = _compute_tiles(h, w, min_tile_px=tile_size, overlap_frac=tile_overlap)
        for (y1, y2, x1, x2) in tiles:
            tile = image[y1:y2, x1:x2]
            th, tw = tile.shape[:2]
            if th < 300 or tw < 300:
                continue

            results = model(tile, conf=confidence, classes=[73], imgsz=imgsz, verbose=False)
            for bbox in _extract_bboxes(results):
                # Map tile coordinates back to full-image coordinates
                all_bboxes.append(BoundingBox(
                    x=bbox.x + x1,
                    y=bbox.y + y1,
                    width=bbox.width,
                    height=bbox.height,
                ))

    # Filter tiny detections (noise)
    min_dim = 20
    all_bboxes = [b for b in all_bboxes if b.width >= min_dim and b.height >= min_dim]

    return _refine_nms(all_bboxes, iou_threshold=0.3)
