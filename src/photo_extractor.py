"""Extract and tile high-resolution photos for OCR processing."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.models import Frame


def _convert_heic(photo_path: str) -> str:
    """Convert HEIC to JPEG using macOS sips (pre-installed) or pillow-heif."""
    path = Path(photo_path)

    if path.suffix.lower() not in {".heic", ".heif"}:
        img = cv2.imread(str(photo_path))
        if img is not None:
            return photo_path

    path_hash = hashlib.md5(str(path.resolve()).encode()).hexdigest()[:8]
    converted = path.parent / f"{path.stem}_{path_hash}.converted.jpg"
    if converted.exists():
        return str(converted)

    # macOS native sips
    if shutil.which("sips"):
        try:
            subprocess.run(
                ["sips", "-s", "format", "jpeg", str(photo_path), "--out", str(converted)],
                check=True,
                capture_output=True,
            )
            return str(converted)
        except subprocess.CalledProcessError:
            pass

    # Fallback: pillow-heif
    try:
        from PIL import Image
        import pillow_heif
        pillow_heif.register_heif_opener()
        img = Image.open(photo_path)
        img.convert("RGB").save(str(converted), "JPEG", quality=95)
        return str(converted)
    except ImportError:
        raise RuntimeError(
            f"Cannot convert HEIC file '{photo_path}'.\n"
            "On macOS, ensure 'sips' is available (pre-installed).\n"
            "Or install pillow-heif: pip install pillow-heif"
        )


def _tile_image(
    image: np.ndarray,
    tile_width: int = 800,
    overlap: int = 100,
) -> list[tuple[np.ndarray, int]]:
    """Divide an image into overlapping vertical strips.

    Returns list of (tile_image, x_offset) tuples.
    """
    h, w = image.shape[:2]
    if w <= tile_width:
        return [(image, 0)]

    tiles: list[tuple[np.ndarray, int]] = []
    stride = tile_width - overlap
    x = 0
    while x < w:
        x_end = min(x + tile_width, w)
        tiles.append((image[:, x:x_end], x))
        if x_end >= w:
            break
        x += stride
    return tiles


def extract_photos(
    photo_paths: list[str],
    output_dir: str | Path,
    tile_width: int = 800,
    overlap: int = 100,
) -> list[Frame]:
    """Extract tiles from high-resolution photos for OCR.

    Each tile gets a unique frame_index so the existing per-frame
    co-occurrence validation works.  Photos are separated by index
    gaps of 100 to prevent cross-photo contamination.

    Returns Frame objects compatible with the rest of the pipeline.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[Frame] = []

    for photo_idx, photo_path in enumerate(photo_paths):
        actual_path = _convert_heic(photo_path)

        image = cv2.imread(actual_path)
        if image is None or image.size == 0:
            raise ValueError(f"Cannot load image: {photo_path}")

        tiles = _tile_image(image, tile_width, overlap)
        photo_name = Path(photo_path).stem
        base_index = photo_idx * 100

        for tile_idx, (tile_img, x_offset) in enumerate(tiles):
            tile_path = output_dir / f"{photo_name}_tile_{tile_idx:03d}.jpg"
            if not cv2.imwrite(str(tile_path), tile_img):
                raise IOError(f"Failed to write tile to {tile_path}")

            all_frames.append(
                Frame(
                    index=base_index + tile_idx,
                    timestamp=float(tile_idx),
                    path=str(tile_path),
                    quality_score=100.0,
                    blur_metric=0.0,
                )
            )

    return all_frames


def extract_yolo_regions(
    photo_paths: list[str],
    output_dir: str | Path,
) -> list[Frame]:
    """Extract book regions from photos using YOLOv11 detection.

    Uses a YOLO model trained on COCO (class 73 = book) to find books,
    then crops each detection with padding.  Handles both vertical spines
    and horizontal stacked books.

    Returns Frame objects compatible with the rest of the pipeline.
    """
    from src.yolo_detector import detect_books_multiscale

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[Frame] = []

    for photo_idx, photo_path in enumerate(photo_paths):
        actual_path = _convert_heic(photo_path)

        image = cv2.imread(actual_path)
        if image is None or image.size == 0:
            raise ValueError(f"Cannot load image: {photo_path}")

        bboxes = detect_books_multiscale(image)
        photo_name = Path(photo_path).stem
        base_index = photo_idx * 1000
        h, w = image.shape[:2]

        for box_idx, bbox in enumerate(bboxes):
            # Add 15% padding for better OCR context around narrow spines
            pad_x = int(bbox.width * 0.15)
            pad_y = int(bbox.height * 0.15)

            x1 = max(0, bbox.x - pad_x)
            y1 = max(0, bbox.y - pad_y)
            x2 = min(w, bbox.x + bbox.width + pad_x)
            y2 = min(h, bbox.y + bbox.height + pad_y)

            crop = image[y1:y2, x1:x2]
            crop_path = output_dir / f"{photo_name}_yolo_{box_idx:03d}.jpg"
            if not cv2.imwrite(str(crop_path), crop):
                raise IOError(f"Failed to write crop to {crop_path}")

            all_frames.append(
                Frame(
                    index=base_index + box_idx,
                    timestamp=float(box_idx),
                    path=str(crop_path),
                    quality_score=100.0,
                    blur_metric=0.0,
                )
            )

    return all_frames


def extract_spine_regions(
    photo_paths: list[str],
    output_dir: str | Path,
) -> list[Frame]:
    """Extract spine regions from high-resolution photos for OCR.

    Uses spine detection to identify individual book spines, then crops
    each spine with padding. Photos are separated by index gaps of 1000
    to accommodate 100+ spines per photo.

    Returns Frame objects compatible with the rest of the pipeline.
    """
    from src.spine_detector import detect_spines

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[Frame] = []

    for photo_idx, photo_path in enumerate(photo_paths):
        actual_path = _convert_heic(photo_path)

        image = cv2.imread(actual_path)
        if image is None or image.size == 0:
            raise ValueError(f"Cannot load image: {photo_path}")

        # Detect spines in the image
        bboxes = detect_spines(image)
        photo_name = Path(photo_path).stem
        base_index = photo_idx * 1000

        h, w = image.shape[:2]

        for spine_idx, bbox in enumerate(bboxes):
            # BoundingBox has .x, .y, .width, .height
            # Add 8% padding on each side
            width = bbox.width
            height = bbox.height
            pad_x = int(width * 0.08)
            pad_y = int(height * 0.08)

            # Clamp to image bounds
            x1_padded = max(0, bbox.x - pad_x)
            y1_padded = max(0, bbox.y - pad_y)
            x2_padded = min(w, bbox.x + width + pad_x)
            y2_padded = min(h, bbox.y + height + pad_y)

            # Crop the spine region
            spine_crop = image[y1_padded:y2_padded, x1_padded:x2_padded]

            # Save the cropped spine
            spine_path = output_dir / f"{photo_name}_spine_{spine_idx:03d}.jpg"
            if not cv2.imwrite(str(spine_path), spine_crop):
                raise IOError(f"Failed to write spine to {spine_path}")

            all_frames.append(
                Frame(
                    index=base_index + spine_idx,
                    timestamp=float(spine_idx),
                    path=str(spine_path),
                    quality_score=100.0,
                    blur_metric=0.0,
                )
            )

    return all_frames
