"""Extract high-quality frames from bookshelf videos.

Handles iPhone HEVC/MOV files (auto-converts via ffmpeg), samples frames at
a configurable interval, and filters by quality score (blur + brightness).
Deduplicates near-identical frames using histogram similarity.
"""
from __future__ import annotations

import hashlib
import subprocess
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.models import Frame


def compute_blur(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return float(np.mean(gray))


def assess_quality(image: np.ndarray, blur_threshold: float = 100.0) -> float:
    blur = compute_blur(image)
    brightness = compute_brightness(image)

    # Blur component: 0-50 points.  Higher Laplacian variance = sharper.
    blur_score = min(blur / (blur_threshold * 5), 1.0) * 50

    # Brightness component: 0-50 points.  Ideal ~128; penalise extremes.
    brightness_score = (1 - abs(brightness - 128) / 128) * 50

    return blur_score + brightness_score


def _frame_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity approximation using histogram correlation."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if len(a.shape) == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if len(b.shape) == 3 else b
    ha = cv2.calcHist([ga], [0], None, [64], [0, 256])
    hb = cv2.calcHist([gb], [0], None, [64], [0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))


def _convert_hevc_if_needed(video_path: str) -> str:
    """Convert iPhone HEVC/MOV to H.264 MP4 if OpenCV can't open it.

    iPhones record in HEVC (H.265) inside .MOV containers.  OpenCV on macOS
    can usually decode these natively, but if it fails we fall back to ffmpeg
    for a local re-encode.
    """
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        ret, _ = cap.read()
        cap.release()
        if ret:
            return video_path  # OpenCV can handle it directly
    else:
        cap.release()

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            f"Cannot open '{video_path}'. Install ffmpeg to enable HEVC conversion:\n"
            "  brew install ffmpeg"
        )

    # Use a hash of the source path to avoid collisions between different
    # source files that share the same stem (e.g. video.mov and video.mp4).
    path_hash = hashlib.md5(str(Path(video_path).resolve()).encode()).hexdigest()[:8]
    converted = Path(video_path).parent / f"{Path(video_path).stem}_{path_hash}.converted.mp4"
    if converted.exists():
        return str(converted)

    try:
        subprocess.run(
            [
                "ffmpeg", "-i", video_path,
                "-c:v", "libx264",     # re-encode to H.264
                "-preset", "fast",
                "-crf", "18",          # visually lossless
                "-an",                 # drop audio, we don't need it
                "-y",                  # overwrite without asking
                str(converted),
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ffmpeg failed to convert '{video_path}'.\n"
            f"stderr: {e.stderr.decode(errors='replace')}"
        ) from e

    return str(converted)


def extract_frames(
    video_path: str,
    output_dir: str | Path,
    interval: float = 0.5,
    quality_threshold: float = 70.0,
    blur_threshold: float = 100.0,
    similarity_threshold: float = 0.90,
) -> list[Frame]:
    """Sample frames from a video, filtering by quality and deduplicating."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Handle iPhone HEVC / MOV files
    actual_path = _convert_hevc_if_needed(video_path)

    cap = cv2.VideoCapture(actual_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_step = max(1, int(fps * interval))

        frames: list[Frame] = []
        prev_image: np.ndarray | None = None
        idx = 0

        while True:
            ret, image = cap.read()
            if not ret:
                break

            if idx % frame_step == 0:
                quality = assess_quality(image, blur_threshold)

                if quality >= quality_threshold:
                    # Skip near-duplicates (compared against last *kept* frame)
                    if prev_image is not None and _frame_similarity(image, prev_image) > similarity_threshold:
                        idx += 1
                        continue

                    timestamp = idx / fps
                    frame_path = output_dir / f"frame_{idx:06d}.jpg"
                    if not cv2.imwrite(str(frame_path), image):
                        raise IOError(f"Failed to write frame to {frame_path}")

                    frames.append(
                        Frame(
                            index=idx,
                            timestamp=round(timestamp, 3),
                            path=str(frame_path),
                            quality_score=round(quality, 2),
                            blur_metric=round(compute_blur(image), 2),
                        )
                    )
                    prev_image = image.copy()

            idx += 1
    finally:
        cap.release()

    return frames
