"""Quick test: detect book spines and save visualization images."""
import cv2
import numpy as np
from pathlib import Path
from src.photo_extractor import _convert_heic
from src.spine_detector import detect_spines, visualize_spines, _detect_shelves
from src.models import BoundingBox

output_dir = Path("data/spine_debug")
output_dir.mkdir(parents=True, exist_ok=True)

photos = ["IMG_0152.HEIC", "IMG_0153.HEIC"]

for photo in photos:
    print(f"\n{'='*60}")
    print(f"Processing {photo}...")

    actual_path = _convert_heic(photo)
    image = cv2.imread(actual_path)
    if image is None:
        print(f"  ERROR: Could not load {actual_path}")
        continue

    h, w = image.shape[:2]
    print(f"  Image size: {w}x{h}")

    # Get shelf information
    scale = 2000 / h
    work = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    shelf_ys = _detect_shelves(gray)

    if not shelf_ys:
        rows = [(0, work.shape[0])]
    else:
        rows = []
        prev = 0
        for sy in shelf_ys:
            if sy - prev > work.shape[0] * 0.05:
                rows.append((prev, sy))
            prev = sy
        if work.shape[0] - prev > work.shape[0] * 0.05:
            rows.append((prev, work.shape[0]))

    print(f"  Shelf rows detected: {len(rows)}")
    for i, (y_top, y_bot) in enumerate(rows):
        row_h = y_bot - y_top
        orig_y_top = int(y_top / scale)
        orig_y_bot = int(y_bot / scale)
        orig_h = int(row_h / scale)
        pct = (row_h / work.shape[0]) * 100
        print(f"    Row {i+1}: y={orig_y_top:4d}-{orig_y_bot:4d}, height={orig_h:4d}px ({pct:.1f}%)")

    bboxes = detect_spines(image)
    print(f"  Detected {len(bboxes)} spine regions")

    for i, bbox in enumerate(bboxes):
        aspect = bbox.height / bbox.width if bbox.width > 0 else 0
        print(f"    [{i:2d}] x={bbox.x:4d}  w={bbox.width:3d}  y={bbox.y:4d}  h={bbox.height:4d}  aspect={aspect:.1f}")

    # Save full-res visualization
    stem = Path(photo).stem
    vis_path = str(output_dir / f"{stem}_spines_v2.jpg")
    visualize_spines(image, bboxes, vis_path, line_thickness=4)
    print(f"  Saved: {vis_path}")

    # Save smaller version for quick viewing
    scale = 1500 / max(w, h)
    small = cv2.resize(image, None, fx=scale, fy=scale)
    small_bboxes = [
        BoundingBox(
            x=int(b.x * scale), y=int(b.y * scale),
            width=int(b.width * scale), height=int(b.height * scale),
        )
        for b in bboxes
    ]
    small_path = str(output_dir / f"{stem}_spines_v2_small.jpg")
    visualize_spines(small, small_bboxes, small_path, line_thickness=2)
    print(f"  Saved: {small_path}")

print("\nDone!")
