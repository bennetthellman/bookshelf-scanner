"""Detect individual book spine bounding boxes from bookshelf photos using OpenCV."""
from __future__ import annotations

import cv2
import numpy as np

from src.models import BoundingBox

# Processing resolution — downscale large images to this for speed/consistency
_WORK_HEIGHT = 2000


def _cluster_positions(positions: list[float], tolerance: float = 15) -> list[int]:
    """Cluster nearby positions and return median of each cluster."""
    if not positions:
        return []

    positions_sorted = sorted(positions)
    clusters: list[list[float]] = [[positions_sorted[0]]]

    for pos in positions_sorted[1:]:
        if pos - clusters[-1][-1] < tolerance:
            clusters[-1].append(pos)
        else:
            clusters.append([pos])

    return [int(np.median(c)) for c in clusters]


def _detect_shelves(gray: np.ndarray) -> list[int]:
    """Detect horizontal shelf boundaries using row-wise intensity profile.

    Shelf dividers appear as dark horizontal bands in the image.
    """
    h, w = gray.shape[:2]

    # Use horizontal Sobel to emphasize horizontal edges
    sobel_h = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    sobel_abs = np.abs(sobel_h)

    # Sum along rows — shelf edges produce strong horizontal peaks
    row_energy = np.mean(sobel_abs, axis=1)

    # Smooth to merge nearby peaks (shelf top + bottom edge)
    kernel = max(11, h // 50)
    if kernel % 2 == 0:
        kernel += 1
    row_smooth = cv2.GaussianBlur(row_energy.reshape(-1, 1), (1, kernel), 0).flatten()

    threshold = np.percentile(row_smooth, 75)
    min_distance = h // 20

    peaks: list[int] = []
    for i in range(1, len(row_smooth) - 1):
        if row_smooth[i] >= threshold and row_smooth[i] >= row_smooth[i - 1] and row_smooth[i] >= row_smooth[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)

    # Also detect dark horizontal bands (shelf dividers)
    # Shelf dividers are darker than surrounding book spines
    row_mean = np.mean(gray, axis=1)
    row_mean_smooth = cv2.GaussianBlur(row_mean.reshape(-1, 1), (1, kernel), 0).flatten()

    # Find local minima (dark bands) in intensity
    dark_threshold = np.percentile(row_mean_smooth, 30)
    for i in range(1, len(row_mean_smooth) - 1):
        if row_mean_smooth[i] <= dark_threshold:
            if row_mean_smooth[i] <= row_mean_smooth[i - 1] and row_mean_smooth[i] <= row_mean_smooth[i + 1]:
                if not peaks or min(abs(i - p) for p in peaks) >= min_distance // 2:
                    peaks.append(i)

    # Also try Hough for strong horizontal lines
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    edges_h = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_h)

    min_length = int(w * 0.2)
    lines = cv2.HoughLinesP(edges_h, 1, np.pi / 180, 100, minLineLength=min_length, maxLineGap=80)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 15 or angle > 165:
                peaks.append(int((y1 + y2) / 2))

    return _cluster_positions([float(p) for p in peaks], tolerance=min_distance)


def _detect_spines_in_row(
    row_image: np.ndarray,
    row_y_offset: int,
    row_height: int,
    min_width: int = 10,
    max_width: int = 120,
) -> list[BoundingBox]:
    """Detect spine boundaries within a single shelf row.

    Uses color gradient analysis along x-axis — the most reliable
    signal for tightly packed book spines.
    """
    h, w = row_image.shape[:2]
    if w < 30 or h < 30:
        return []

    gray = cv2.cvtColor(row_image, cv2.COLOR_BGR2GRAY) if len(row_image.shape) == 3 else row_image

    # --- Method 1: Color gradient in multiple color spaces ---
    boundaries: list[float] = []

    # Intensity gradient
    blurred = cv2.GaussianBlur(gray, (1, max(3, h // 4) | 1), 0)
    col_means = np.mean(blurred, axis=0).astype(np.float64)
    # Smooth column profile
    k = max(3, w // 150)
    if k % 2 == 0:
        k += 1
    col_smooth = cv2.GaussianBlur(col_means.reshape(1, -1), (k, 1), 0).flatten()
    grad_intensity = np.abs(np.diff(col_smooth))

    # Color gradient (using HSV hue channel for color-based boundaries)
    if len(row_image.shape) == 3:
        hsv = cv2.cvtColor(row_image, cv2.COLOR_BGR2HSV)
        hue_means = np.mean(hsv[:, :, 0].astype(np.float64), axis=0)
        sat_means = np.mean(hsv[:, :, 1].astype(np.float64), axis=0)
        hue_smooth = cv2.GaussianBlur(hue_means.reshape(1, -1), (k, 1), 0).flatten()
        sat_smooth = cv2.GaussianBlur(sat_means.reshape(1, -1), (k, 1), 0).flatten()
        grad_hue = np.abs(np.diff(hue_smooth))
        grad_sat = np.abs(np.diff(sat_smooth))

        # Normalize each gradient to [0, 1] and combine
        def _norm(arr: np.ndarray) -> np.ndarray:
            mx = arr.max()
            return arr / mx if mx > 0 else arr

        combined_grad = _norm(grad_intensity) + 0.5 * _norm(grad_hue) + 0.3 * _norm(grad_sat)
    else:
        combined_grad = grad_intensity

    # Find peaks in combined gradient
    threshold = max(np.percentile(combined_grad, 80), combined_grad.mean() + combined_grad.std())
    min_dist = max(8, w // 80)

    for i in range(1, len(combined_grad) - 1):
        if combined_grad[i] >= threshold:
            if combined_grad[i] >= combined_grad[i - 1] and combined_grad[i] >= combined_grad[i + 1]:
                if not boundaries or (i - boundaries[-1]) >= min_dist:
                    boundaries.append(float(i))

    # --- Method 2: Vertical edge Hough lines within this row ---
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, h // 8)))
    edges_v = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_v)

    min_length = int(h * 0.3)
    lines = cv2.HoughLinesP(edges_v, 1, np.pi / 180, 40, minLineLength=min_length, maxLineGap=30)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if 75 <= angle <= 105:
                boundaries.append((x1 + x2) / 2.0)

    # Cluster all detected boundaries
    all_x = _cluster_positions(boundaries, tolerance=min_dist)

    # Ensure edges are included
    if not all_x or all_x[0] > min_width * 2:
        all_x.insert(0, 0)
    if not all_x or all_x[-1] < w - min_width * 2:
        all_x.append(w)

    # Create bounding boxes from adjacent boundaries
    bboxes: list[BoundingBox] = []
    for i in range(len(all_x) - 1):
        bw = all_x[i + 1] - all_x[i]
        if min_width <= bw <= max_width:
            bboxes.append(BoundingBox(
                x=all_x[i],
                y=row_y_offset,
                width=bw,
                height=row_height,
            ))

    return bboxes


def _crop_to_bookshelf(image: np.ndarray, gray: np.ndarray) -> tuple[int, int]:
    """Detect left/right boundaries of bookshelf using vertical edge density.

    Returns (x_left, x_right) crop boundaries.
    """
    h, w = gray.shape[:2]

    # Detect vertical edges
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, h // 20)))
    edges_v = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_v)

    # Compute column-wise edge density
    col_density = np.sum(edges_v, axis=0) / h

    # Smooth the density profile
    k = max(21, w // 100)
    if k % 2 == 0:
        k += 1
    col_smooth = cv2.GaussianBlur(col_density.reshape(1, -1), (k, 1), 0).flatten()

    # Find high-density region (bookshelf)
    threshold = np.percentile(col_smooth, 60)

    # Find leftmost and rightmost points above threshold
    above_thresh = col_smooth > threshold
    if not np.any(above_thresh):
        return 0, w

    left_idx = np.argmax(above_thresh)
    right_idx = len(above_thresh) - 1 - np.argmax(above_thresh[::-1])

    # Add small margins
    margin = w // 40
    left_idx = max(0, left_idx - margin)
    right_idx = min(w, right_idx + margin)

    return left_idx, right_idx


def detect_spines(
    image: np.ndarray,
    min_spine_width: int = 10,
    max_spine_width: int = 120,
) -> list[BoundingBox]:
    """Detect book spine bounding boxes from a bookshelf image.

    Pipeline:
    1. Downscale to working resolution
    2. Crop to bookshelf region
    3. Detect horizontal shelf boundaries
    4. For each shelf row, detect vertical spine boundaries
    5. Filter boxes by minimum row height, aspect ratio, and edge content
    6. Scale coordinates back to original resolution
    """
    orig_h, orig_w = image.shape[:2]

    # Downscale for consistent processing
    scale = _WORK_HEIGHT / orig_h
    work = cv2.resize(image, None, fx=scale, fy=scale)
    wh, ww = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    scaled_min_w = max(5, int(min_spine_width * scale))
    scaled_max_w = int(max_spine_width * scale)

    # Crop to bookshelf region to exclude walls/furniture
    x_left, x_right = _crop_to_bookshelf(work, gray)
    work_cropped = work[:, x_left:x_right]
    gray_cropped = gray[:, x_left:x_right]
    ww_cropped = x_right - x_left

    # Detect shelf rows
    shelf_ys = _detect_shelves(gray_cropped)

    # Build row ranges with minimum height filter
    # 7% filters horizontal stacked books (~5%) while keeping real shelves (8%+)
    min_row_height = int(wh * 0.07)
    if not shelf_ys:
        rows = [(0, wh)]
    else:
        rows = []
        prev = 0
        for sy in shelf_ys:
            row_height = sy - prev
            if row_height > wh * 0.05:  # still need some minimum
                rows.append((prev, sy))
            prev = sy
        if wh - prev > wh * 0.05:
            rows.append((prev, wh))

    # Detect spines in each row
    all_bboxes: list[BoundingBox] = []
    for y_top, y_bot in rows:
        row_h = y_bot - y_top

        # Skip rows that are too short (horizontal book stacks, not spines)
        if row_h < min_row_height:
            continue

        row_img = work_cropped[y_top:y_bot, :]

        row_bboxes = _detect_spines_in_row(
            row_img,
            row_y_offset=y_top,
            row_height=row_h,
            min_width=scaled_min_w,
            max_width=scaled_max_w,
        )

        # Filter by aspect ratio and edge content
        for bbox in row_bboxes:
            aspect = bbox.height / bbox.width if bbox.width > 0 else 0

            # Cap aspect ratio — 20 allows narrow spines in shorter shelf rows
            if not (1.5 <= aspect <= 20.0):
                continue

            # Verify box has sufficient edge content (not blank wall)
            box_region = gray_cropped[bbox.y:bbox.y + bbox.height, bbox.x:bbox.x + bbox.width]
            if box_region.size == 0:
                continue

            edges = cv2.Canny(box_region, 30, 100)
            edge_density = np.sum(edges > 0) / edges.size
            if edge_density < 0.03:  # less than 3% edge pixels
                continue

            # Adjust x coordinate for cropped region
            bbox_adjusted = BoundingBox(
                x=bbox.x + x_left,
                y=bbox.y,
                width=bbox.width,
                height=bbox.height,
            )
            all_bboxes.append(bbox_adjusted)

    # Scale back to original image coordinates
    inv_scale = 1.0 / scale
    result: list[BoundingBox] = []
    for bbox in all_bboxes:
        result.append(BoundingBox(
            x=int(bbox.x * inv_scale),
            y=int(bbox.y * inv_scale),
            width=int(bbox.width * inv_scale),
            height=int(bbox.height * inv_scale),
        ))

    return result


def visualize_spines(
    image: np.ndarray,
    bboxes: list[BoundingBox],
    output_path: str,
    line_thickness: int = 3,
) -> str:
    """Draw bounding boxes on image and save for inspection."""
    vis = image.copy()
    colors = [
        (0, 255, 0),    # green
        (255, 0, 0),    # blue
        (0, 0, 255),    # red
        (255, 255, 0),  # cyan
        (0, 255, 255),  # yellow
        (255, 0, 255),  # magenta
    ]

    for i, bbox in enumerate(bboxes):
        color = colors[i % len(colors)]
        cv2.rectangle(
            vis,
            (bbox.x, bbox.y),
            (bbox.x + bbox.width, bbox.y + bbox.height),
            color,
            line_thickness,
        )
        # Label with index
        label_scale = max(0.5, min(2.0, bbox.height / 500))
        cv2.putText(
            vis,
            str(i),
            (bbox.x + 5, bbox.y + int(30 * label_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_scale,
            color,
            2,
        )

    cv2.imwrite(output_path, vis)
    return output_path
