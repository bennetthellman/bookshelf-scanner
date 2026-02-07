"""Debug spine detection: save intermediate results to understand what OpenCV sees."""
import cv2
import numpy as np
from pathlib import Path
from src.photo_extractor import _convert_heic

output_dir = Path("data/spine_debug")
output_dir.mkdir(parents=True, exist_ok=True)

photo = "IMG_0152.HEIC"
actual_path = _convert_heic(photo)
image = cv2.imread(actual_path)
h, w = image.shape[:2]
print(f"Image size: {w}x{h}")

# Work on a downscaled version for speed
scale = 2000 / max(w, h)
small = cv2.resize(image, None, fx=scale, fy=scale)
sh, sw = small.shape[:2]
print(f"Scaled size: {sw}x{sh}")

gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

# 1. Save grayscale
cv2.imwrite(str(output_dir / "debug_01_gray.jpg"), gray)

# 2. Bilateral filter
bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
cv2.imwrite(str(output_dir / "debug_02_bilateral.jpg"), bilateral)

# 3. CLAHE
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
enhanced = clahe.apply(bilateral)
cv2.imwrite(str(output_dir / "debug_03_clahe.jpg"), enhanced)

# 4. Canny edges - try multiple thresholds
for low, high in [(30, 100), (50, 150), (20, 80)]:
    edges = cv2.Canny(enhanced, low, high, apertureSize=3)
    cv2.imwrite(str(output_dir / f"debug_04_canny_{low}_{high}.jpg"), edges)
    print(f"  Canny({low},{high}): {np.sum(edges > 0)} edge pixels ({np.sum(edges > 0) / edges.size * 100:.1f}%)")

# 5. Vertical morphological closing
edges = cv2.Canny(enhanced, 30, 100, apertureSize=3)
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
edges_v = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_v)
cv2.imwrite(str(output_dir / "debug_05_vert_morph.jpg"), edges_v)

# 6. Hough lines - try several thresholds
for min_frac in [0.10, 0.15, 0.20, 0.25]:
    for thresh in [50, 100, 150]:
        min_len = int(sh * min_frac)
        lines = cv2.HoughLinesP(
            edges_v,
            rho=1,
            theta=np.pi / 180,
            threshold=thresh,
            minLineLength=min_len,
            maxLineGap=75,
        )
        n_lines = len(lines) if lines is not None else 0

        # Count vertical lines
        n_vert = 0
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                if 75 <= angle <= 105:
                    n_vert += 1

        print(f"  Hough(thresh={thresh}, minLen={min_len} [{min_frac:.0%}]): {n_lines} lines, {n_vert} vertical")

# 7. Draw the best set of lines
min_len = int(sh * 0.15)
lines = cv2.HoughLinesP(edges_v, 1, np.pi / 180, 80, minLineLength=min_len, maxLineGap=75)
vis_lines = small.copy()
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 75 <= angle <= 105:
            cv2.line(vis_lines, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            cv2.line(vis_lines, (x1, y1), (x2, y2), (0, 0, 255), 1)
cv2.imwrite(str(output_dir / "debug_06_hough_lines.jpg"), vis_lines)

# 8. Color gradient analysis
col_means = np.mean(gray, axis=0).astype(np.float64)
gradient = np.abs(np.diff(col_means))
print(f"\n  Color gradient stats: min={gradient.min():.1f} max={gradient.max():.1f} mean={gradient.mean():.1f} p90={np.percentile(gradient, 90):.1f} p95={np.percentile(gradient, 95):.1f}")

# Draw color boundaries on image
threshold = np.percentile(gradient, 95)
vis_color = small.copy()
min_dist = max(20, sw // 100)
peaks = []
for i in range(len(gradient)):
    if gradient[i] >= threshold:
        if not peaks or (i - peaks[-1]) >= min_dist:
            peaks.append(i)

print(f"  Color boundary peaks (p95 threshold={threshold:.1f}): {len(peaks)} boundaries")
for p in peaks:
    cv2.line(vis_color, (p, 0), (p, sh), (0, 255, 255), 2)
cv2.imwrite(str(output_dir / "debug_07_color_boundaries.jpg"), vis_color)

# 9. Combined visualization
vis_combined = small.copy()
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 75 <= angle <= 105:
            cv2.line(vis_combined, (x1, y1), (x2, y2), (0, 255, 0), 2)
for p in peaks:
    cv2.line(vis_combined, (p, 0), (p, sh), (0, 255, 255), 2)
cv2.imwrite(str(output_dir / "debug_08_combined.jpg"), vis_combined)

print(f"\nAll debug images saved to {output_dir}/")
