"""Detect bookshelf layout from photos to infer number of shelf compartments.

Analyzes bookshelf images to count distinct compartments/shelf spaces using
morphological line detection and projection analysis.  The detected count
suggests how many book categories to use when organizing a physical bookshelf.

Algorithm
---------
1. Load image, correct EXIF orientation, ensure landscape.
2. Preprocess: grayscale, blur, Canny edges + adaptive threshold (combined).
3. Extract long horizontal / vertical structures via morphological open with
   directional kernels.
4. Project structures onto the y-axis (horizontal lines) and x-axis (vertical
   lines) to obtain 1-D strength signals.
5. Peak-find on each projection — each peak corresponds to a shelf divider.
6. Grid cells between adjacent divider peaks = shelf compartments.

Supports cube/Kallax shelves (rows x columns) and standard bookshelves
(horizontal shelves only).  Handles multiple photos with overlap estimation.

Usage
-----
    python -m src.shelf_detector photo1.jpg photo2.jpg
    python -m src.shelf_detector --debug shelf.jpg
    python -m src.shelf_detector --json --overlap 0.2 left.jpg right.jpg

Requirements: opencv-python, numpy, Pillow (optional, for EXIF orientation)

License: MIT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

try:
    from PIL import Image, ExifTags

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class ShelfLayout(NamedTuple):
    """Detected shelf grid for a single image."""

    total_spaces: int
    rows: int
    cols: int
    h_dividers: list[int]  # y-coordinates
    v_dividers: list[int]  # x-coordinates
    compartments: list[tuple[int, int, int, int]]  # (x, y, w, h) each
    image_size: tuple[int, int]  # (width, height)


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_image(path: str | Path) -> np.ndarray:
    """Load an image with EXIF orientation correction.

    Uses Pillow when available (handles EXIF rotation tags).  Falls back to
    plain ``cv2.imread`` otherwise.
    """
    path = Path(path)

    if _HAS_PIL:
        pil_img = Image.open(path)
        try:
            exif = pil_img._getexif()
            if exif:
                for tag, val in exif.items():
                    if ExifTags.TAGS.get(tag) == "Orientation":
                        rot = {3: 180, 6: 270, 8: 90}.get(val)
                        if rot:
                            pil_img = pil_img.rotate(rot, expand=True)
                        break
        except (AttributeError, KeyError):
            pass
        arr = np.array(pil_img)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------

def _smooth(signal: np.ndarray, kernel_size: int) -> np.ndarray:
    """1-D box-filter smoothing."""
    k = max(3, kernel_size)
    return np.convolve(signal.astype(np.float64), np.ones(k) / k, mode="same")


def _find_peaks(
    signal: np.ndarray,
    min_gap: int,
    threshold_ratio: float = 0.25,
) -> list[int]:
    """Return positions of local maxima in *signal*.

    Peaks must exceed ``threshold_ratio * max(signal)`` and be separated by
    at least ``min_gap`` samples.  When two peaks are closer than *min_gap*
    the stronger one is kept.
    """
    smoothed = _smooth(signal, min_gap // 3)
    peak_val = smoothed.max()
    if peak_val == 0:
        return []

    threshold = peak_val * threshold_ratio

    candidates: list[tuple[int, float]] = []
    for i in range(1, len(smoothed) - 1):
        if (
            smoothed[i] >= threshold
            and smoothed[i] >= smoothed[i - 1]
            and smoothed[i] >= smoothed[i + 1]
        ):
            candidates.append((i, float(smoothed[i])))

    if not candidates:
        return []

    merged = [candidates[0]]
    for pos, strength in candidates[1:]:
        if pos - merged[-1][0] < min_gap:
            if strength > merged[-1][1]:
                merged[-1] = (pos, strength)
        else:
            merged.append((pos, strength))

    return [p for p, _ in merged]


def _filter_shelf_peaks(
    peaks: list[int],
    projection: np.ndarray,
    min_gap: int,
    anchor_ratio: float = 0.7,
    margin_ratio: float = 0.15,
) -> list[int]:
    """Keep only peaks within the shelf region.

    Uses peak strength to identify the shelf:
    1. Rank peaks by projection strength.
    2. The top *anchor_ratio* (70 %) strongest peaks anchor the shelf extent.
    3. Only peaks within that extent ± *margin_ratio* (15 %) survive.

    This removes false positives from walls, floors, TV stands, and other
    features outside the actual bookshelf.
    """
    if len(peaks) <= 3:
        return peaks

    smoothed = _smooth(projection, max(3, min_gap // 3))
    strengths = [float(smoothed[min(p, len(smoothed) - 1)]) for p in peaks]

    # Top N strongest peaks define the shelf region.
    # Require at least 4 anchors — with ≤ 4 peaks they're likely all real.
    n_anchors = max(4, int(len(peaks) * anchor_ratio))
    if n_anchors >= len(peaks):
        return peaks  # all peaks are anchors → nothing to filter
    ranked = sorted(range(len(peaks)), key=lambda i: -strengths[i])
    anchor_positions = sorted(peaks[i] for i in ranked[:n_anchors])

    span = anchor_positions[-1] - anchor_positions[0]
    margin = int(span * margin_ratio)
    lo = anchor_positions[0] - margin
    hi = anchor_positions[-1] + margin

    return [p for p in peaks if lo <= p <= hi]


def _morph_extract(
    binary: np.ndarray,
    close_len: int,
    open_len: int,
    *,
    horizontal: bool,
) -> np.ndarray:
    """Morphological pipeline: close gaps → open to keep long structures.

    Parameters
    ----------
    binary : 2-D uint8 array
        Binary image (white features on black background).
    close_len : int
        Closing kernel length — bridges gaps up to this size.
    open_len : int
        Opening kernel length — removes features shorter than this.
    horizontal : bool
        True for horizontal structures, False for vertical.
    """
    if horizontal:
        close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (close_len, 1))
        open_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (open_len, 1))
        dilate_k = np.ones((7, 1), np.uint8)
    else:
        close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, close_len))
        open_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, open_len))
        dilate_k = np.ones((1, 7), np.uint8)

    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)
    return cv2.dilate(opened, dilate_k)


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def detect_shelf_layout(
    image_path: str | Path,
    *,
    debug: bool = False,
    debug_dir: str | Path | None = None,
) -> ShelfLayout:
    """Detect shelf compartments in a bookshelf photo.

    Uses a multi-strategy approach to handle different shelf types:

    - **Edge pipeline**: Canny edges → morphological filtering.
      Works for any shelf colour.
    - **Dark-frame pipeline**: Low-value + low-saturation pixel mask →
      morphological filtering.  Targeted at dark shelf frames (Kallax etc.).

    Both pipelines use large closing kernels (25 % of image dimension) to
    bridge gaps where books cover dividers, and long opening kernels (33 %
    of image dimension) so only structures spanning a significant portion
    of the shelf survive — filtering out book spines and edges.

    Parameters
    ----------
    image_path : path
        Bookshelf photo (JPG, PNG, BMP, TIFF).
    debug : bool
        Save annotated debug images (grid overlay, morphological
        structures, projection plots).
    debug_dir : path, optional
        Directory for debug output.  Defaults to ``<image_dir>/debug/``.

    Returns
    -------
    ShelfLayout
        Named tuple with grid dimensions, divider positions,
        compartment bounding boxes, and image size.
    """
    path = Path(image_path)
    img = load_image(path)

    # Bookshelf photos are landscape — auto-rotate portrait images
    h, w = img.shape[:2]
    if h > w * 1.3:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = img.shape[:2]

    # Down-scale large images for speed (detection maps back to original res)
    MAX_DIM = 2000
    scale = min(1.0, MAX_DIM / max(h, w))
    if scale < 1.0:
        proc = cv2.resize(img, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
    else:
        proc = img
    ph, pw = proc.shape[:2]

    # ---- Preprocessing ------------------------------------------------
    gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)

    # --- Pipeline A: Edge-based (works for any shelf colour) -----------
    edges = cv2.Canny(blurred, 50, 150)

    # --- Pipeline B: Dark-frame detection (Kallax / dark wood) ---------
    # Dark pixels with low saturation → likely shelf frame, not book covers.
    # Use a tight percentile to avoid flooding from dark shelf interiors.
    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    dark_val = max(40, int(np.percentile(v_channel, 12)))
    dark_mask = (
        (v_channel < dark_val) & (s_channel < 60)
    ).astype(np.uint8) * 255

    # --- Kernel sizes --------------------------------------------------
    # Closing bridges gaps where books cover the dividers (up to ~25 %)
    h_close_len = max(60, pw // 4)
    v_close_len = max(60, ph // 5)
    # Opening keeps only features spanning a significant fraction:
    # horizontal dividers span shelf width, vertical span shelf height
    h_open_len = max(100, pw // 3)
    v_open_len = max(100, ph // 4)

    # ---- Extract horizontal structures --------------------------------
    # Dual pipeline: edges (any colour shelf) + dark mask (dark shelves)
    h_edge = _morph_extract(edges, h_close_len, h_open_len, horizontal=True)
    h_dark = _morph_extract(dark_mask, h_close_len, h_open_len, horizontal=True)
    h_struct = cv2.bitwise_or(h_edge, h_dark)

    # ---- Extract vertical structures ----------------------------------
    # Edges only: dark_mask floods vertical detection because the dark shelf
    # interior merges with the frame, creating giant blocks instead of lines.
    v_struct = _morph_extract(edges, v_close_len, v_open_len, horizontal=False)

    # ---- Project onto axes & find peaks -------------------------------
    h_proj = np.sum(h_struct, axis=1).astype(np.float64)
    v_proj = np.sum(v_struct, axis=0).astype(np.float64)

    # Compartments are typically 20–35 % of the shelf dimension;
    # min gap of 15 % prevents detecting two edges of one divider
    min_hg = max(30, int(ph * 0.15))
    min_vg = max(30, int(pw * 0.15))

    h_peaks = _find_peaks(h_proj, min_gap=min_hg, threshold_ratio=0.30)
    v_peaks = _find_peaks(v_proj, min_gap=min_vg, threshold_ratio=0.30)

    # Filter to shelf region: strongest peaks define the shelf extent,
    # removing wall/floor/TV false positives outside the bookshelf
    h_peaks = _filter_shelf_peaks(h_peaks, h_proj, min_hg)
    v_peaks = _filter_shelf_peaks(v_peaks, v_proj, min_vg)

    # Map peaks back to original resolution
    if scale < 1.0:
        h_peaks = [round(p / scale) for p in h_peaks]
        v_peaks = [round(p / scale) for p in v_peaks]

    # ---- Build grid ---------------------------------------------------
    n_rows = max(1, len(h_peaks) - 1)
    n_cols = max(1, len(v_peaks) - 1)

    compartments: list[tuple[int, int, int, int]] = []
    min_ch, min_cw = h * 0.05, w * 0.05
    for i in range(len(h_peaks) - 1):
        for j in range(len(v_peaks) - 1):
            y1, y2 = h_peaks[i], h_peaks[i + 1]
            x1, x2 = v_peaks[j], v_peaks[j + 1]
            ch, cw = y2 - y1, x2 - x1
            if ch > min_ch and cw > min_cw:
                compartments.append((x1, y1, cw, ch))

    total = len(compartments) if compartments else n_rows * n_cols

    layout = ShelfLayout(
        total_spaces=total,
        rows=n_rows,
        cols=n_cols,
        h_dividers=h_peaks,
        v_dividers=v_peaks,
        compartments=compartments,
        image_size=(w, h),
    )

    if debug:
        ddir = Path(debug_dir) if debug_dir else path.parent / "debug"
        _save_debug(img, layout, h_struct, v_struct, h_proj, v_proj,
                    ddir, path.stem, scale)

    return layout


# ---------------------------------------------------------------------------
# Debug visualisation
# ---------------------------------------------------------------------------

def _save_debug(
    img: np.ndarray,
    layout: ShelfLayout,
    h_struct: np.ndarray,
    v_struct: np.ndarray,
    h_proj: np.ndarray,
    v_proj: np.ndarray,
    out_dir: Path,
    stem: str,
    scale: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Grid overlay on original image --
    vis = img.copy()
    for y in layout.h_dividers:
        cv2.line(vis, (0, y), (vis.shape[1], y), (0, 0, 255), 3)
    for x in layout.v_dividers:
        cv2.line(vis, (x, 0), (x, vis.shape[0]), (255, 0, 0), 3)
    for x, y, cw, ch in layout.compartments:
        cv2.rectangle(vis, (x + 4, y + 4), (x + cw - 4, y + ch - 4),
                      (0, 255, 0), 2)
    label = f"{layout.rows}r x {layout.cols}c = {layout.total_spaces}"
    cv2.putText(vis, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imwrite(str(out_dir / f"{stem}_grid.jpg"), vis)

    # -- Raw morphological structure images --
    cv2.imwrite(str(out_dir / f"{stem}_h_struct.jpg"), h_struct)
    cv2.imwrite(str(out_dir / f"{stem}_v_struct.jpg"), v_struct)

    # -- Projection plots --
    def _proj_image(proj, length, horizontal):
        if horizontal:
            canvas = np.zeros((length, 300), dtype=np.uint8)
            if proj.max() > 0:
                norm = (proj / proj.max() * 280).astype(int)
                for i, val in enumerate(norm):
                    y = min(int(i / scale), length - 1) if scale < 1.0 else i
                    if 0 <= y < length and val > 0:
                        cv2.line(canvas, (0, y), (int(val), y), 255, 1)
        else:
            canvas = np.zeros((300, length), dtype=np.uint8)
            if proj.max() > 0:
                norm = (proj / proj.max() * 280).astype(int)
                for i, val in enumerate(norm):
                    x = min(int(i / scale), length - 1) if scale < 1.0 else i
                    if 0 <= x < length and val > 0:
                        cv2.line(canvas, (x, 299), (x, 299 - int(val)), 255, 1)
        return canvas

    hp = _proj_image(h_proj, img.shape[0], horizontal=True)
    vp = _proj_image(v_proj, img.shape[1], horizontal=False)
    cv2.imwrite(str(out_dir / f"{stem}_h_proj.jpg"), hp)
    cv2.imwrite(str(out_dir / f"{stem}_v_proj.jpg"), vp)

    print(f"  Debug images saved to {out_dir}/")


# ---------------------------------------------------------------------------
# Multi-image analysis
# ---------------------------------------------------------------------------

def _layout_to_dict(layout: ShelfLayout) -> dict:
    """Convert a ShelfLayout to a JSON-serialisable dict."""
    return {
        "total_spaces": int(layout.total_spaces),
        "rows": int(layout.rows),
        "cols": int(layout.cols),
        "h_dividers": [int(x) for x in layout.h_dividers],
        "v_dividers": [int(x) for x in layout.v_dividers],
        "compartments": [list(c) for c in layout.compartments],
        "image_size": list(layout.image_size),
    }


def analyze_bookshelf(
    image_paths: list[str | Path],
    *,
    overlap: float = 0.15,
    debug: bool = False,
    debug_dir: str | Path | None = None,
) -> dict:
    """Analyse bookshelf photo(s) and suggest a category count.

    Parameters
    ----------
    image_paths : list of paths
        One or more bookshelf photos.
    overlap : float
        Expected overlap fraction between adjacent photos (0.0 – 0.5).
        Set to 0.0 if photos show completely separate shelves.
    debug : bool
        Save annotated debug images for each photo.
    debug_dir : path, optional
        Debug output directory.

    Returns
    -------
    dict
        ``total_spaces`` — estimated unique compartments across all photos.
        ``per_image`` — list of per-image ShelfLayout dicts.
        ``suggested_categories`` — recommended number of book categories.
    """
    layouts: list[ShelfLayout] = []
    for p in image_paths:
        p = Path(p)
        print(f"Analyzing {p.name} ...")
        sl = detect_shelf_layout(p, debug=debug, debug_dir=debug_dir)
        layouts.append(sl)
        print(f"  {sl.rows} rows x {sl.cols} cols "
              f"= {sl.total_spaces} compartments")

    if len(layouts) == 1:
        total = layouts[0].total_spaces
    else:
        raw = sum(sl.total_spaces for sl in layouts)
        factor = 1.0 - overlap * (len(layouts) - 1) / len(layouts)
        total = max(1, round(raw * factor))
        print(f"\n  Raw sum {raw}, overlap-adjusted -> {total}")

    return {
        "total_spaces": total,
        "per_image": [_layout_to_dict(sl) for sl in layouts],
        "suggested_categories": total,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Detect bookshelf layout to suggest number of categories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  %(prog)s shelf.jpg
  %(prog)s --debug photo1.jpg photo2.jpg
  %(prog)s --json --overlap 0.0 left.jpg right.jpg
""",
    )
    ap.add_argument("images", nargs="+", help="Bookshelf photo(s)")
    ap.add_argument("--debug", action="store_true",
                    help="Save debug visualisations")
    ap.add_argument("--debug-dir", default=None,
                    help="Directory for debug images")
    ap.add_argument("--overlap", type=float, default=0.15,
                    help="Overlap fraction between photos (default: 0.15)")
    ap.add_argument("--json", action="store_true",
                    help="Print result as JSON")
    args = ap.parse_args()

    for p in args.images:
        if not Path(p).exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    result = analyze_bookshelf(
        args.images,
        overlap=args.overlap,
        debug=args.debug,
        debug_dir=args.debug_dir,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\nSuggested number of categories: "
              f"{result['suggested_categories']}")


if __name__ == "__main__":
    main()
