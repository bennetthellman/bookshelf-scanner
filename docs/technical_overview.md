# Book Detection and Categorization Pipeline: Technical Overview

**Date:** February 2026
**Version:** 1.0

## Abstract

This document describes a multi-stage machine learning pipeline for detecting, identifying, and categorizing books from bookshelf photographs. The system combines computer vision (YOLOv11), optical character recognition (EasyOCR), large language models (Llama3), and API-based verification (Open Library) to process high-resolution images and produce structured book metadata with category labels. The pipeline achieves approximately 80% precision and 75% recall on a test set of 2 HEIC photos containing approximately 50 books, with processing time of 6 minutes per image pair.

## 1. Pipeline Architecture

### 1.1 Stage 1: Book Region Detection

The detection stage uses YOLOv11 extra-large (`yolo11x.pt`) to identify book spines in bookshelf images. The model detects COCO class 73 ("book") with a fixed confidence threshold of 0.15 to maximize recall in varied lighting conditions.

**Post-processing:** A custom non-maximum suppression (NMS) refinement pass with IoU threshold 0.3 removes duplicate detections that standard YOLO NMS misses, particularly for densely packed spines. An adaptive confidence module based on image quality metrics (Laplacian variance for sharpness, contrast, brightness, resolution) is available but currently bypassed in favor of the fixed threshold for stability.

**Performance:** On 2 input photos (24MP HEIC), the detector produces approximately 75 raw detections, refined to 72 bounding boxes after NMS (1 second processing time).

### 1.2 Stage 2: Optical Character Recognition

EasyOCR with the English language model runs on CPU to extract text from each detected book region. Three key techniques improve accuracy on vertical book spines:

1. **Rotation handling:** Regions with aspect ratio > 1.5 are tested in three orientations (original, 90° clockwise, 90° counterclockwise). The orientation with maximum sum(text_length × confidence) is selected.

2. **Adaptive confidence filtering:** Confidence thresholds vary by word length: 2-3 characters require confidence ≥ 0.5, 4-7 characters use the default 0.3, and 8+ characters accept 0.2 to capture long rare words.

3. **Spell correction:** SymSpell correction with `max_edit_distance=1` corrects OCR errors for words with 5+ characters, using a custom dictionary augmented with 23 known author surnames.

**Performance:** 68 text regions extracted with 309 unique words (39 seconds processing time).

### 1.3 Stage 3: Title Resolution

A local Ollama instance running Llama3 (8B parameters) converts OCR word fragments into structured book titles. The system employs a multi-pass strategy to balance precision and recall:

- **4 per-frame passes:** OCR text from each image is processed in batches of 10 with progressive temperatures [0.1, 0.2, 0.4, 0.6]. Lower temperatures produce high-confidence matches; higher temperatures increase coverage but risk hallucinations.
- **1 consolidated pass:** All unique words across all frames are merged and queried at temperature 0.1 to capture books where text is split across multiple frames.

Each book candidate is tagged with a `DetectionSource` enum (PER_FRAME, CONSOLIDATED, or AUTHOR_LOOKUP) to track provenance.

**Prompt engineering:** The structured prompt includes strategy guidance (prefer exact OCR matches, avoid over-inference), mistake avoidance rules (no generic titles, check author presence), and confidence calibration instructions (high/medium/low).

**Performance:** 141 book candidates generated (3 minutes 17 seconds).

### 1.4 Stage 3a: Deterministic Author Lookup

A supplementary author-based detection pass queries the Open Library API for 56 known author surnames identified in the OCR text. To reduce false positives:

- **Frame co-occurrence:** The author surname and distinctive title words must appear within ±3 frame positions.
- **Fuzzy OCR matching:** Surnames match if the first 5 characters align with ±2 character length tolerance.

**Performance:** 14 additional candidates (12 seconds processing time).

### 1.5 Stage 4: Validation and Deduplication

#### 1.5.1 Text Quality Validation

The `text_quality.py` module verifies that distinctive title words (4+ characters, non-stop-words) appear in the OCR text. Requirements vary by detection source:

- **Per-frame books:** At least 1 word of 6+ characters, or 2 words of 4+ characters, or author surname + any match.
- **Consolidated books (strict mode):** At least 2 words of 5+ characters, or 1 word of 7+ characters + author surname.
- **Frame co-occurrence check:** Distinctive words must co-occur within a ±5 frame window.

**Result:** 155 → 108 candidates (47 candidates rejected).

#### 1.5.2 Deduplication

The `deduplication.py` module uses six similarity heuristics to identify and merge duplicate entries:

1. Exact normalized title match
2. Substring/prefix matching (e.g., "Misbehaving" vs. "Misbehaving: The Making of...")
3. Base title match (text before colon, minimum 10 characters)
4. Fuzzy similarity (SequenceMatcher with threshold 0.85)
5. Same author + title word overlap > 50%
6. Distinctive word subset matching (catches merged or partial titles)

**Result:** 108 → 54 unique books.

#### 1.5.3 Open Library API Verification

The `book_api.py` module verifies each candidate against the Open Library API using a progressive query strategy: full title → base title (before colon) → first 4 significant words. Title closeness is scored as `min(len_a, len_b) / max(len_a, len_b)`.

**Author correction:** The API author is trusted when title similarity > 0.8, or surnames match, or when the title is close and the existing author is unreliable (LLM-sourced from poor OCR). Author strings are cleaned to remove translators, editors, and duplicates.

**Result:** 54 → 48 verified books (56 seconds processing time).

### 1.6 Stage 5: Categorization

Llama3 at temperature 0.3 assigns books to one of 27 niche categories (Behavioral Economics, Cognitive Science, Neuroscience, Physics, Fiction, etc.). Open Library subject tags are fetched per book and included in the prompt as hints. Few-shot examples address common misclassifications. Results are cached in SQLite (`categories.db`) for repeat runs.

**Post-categorization validation:** Six deterministic rules correct common LLM errors:

1. Productivity keywords (habit, atomic, communication) → Self-Help
2. Social keywords without algorithm/AI in title → Sociology
3. Animal/sensory keywords in Neuroscience → Biology
4. Historical keywords (hidden figures, space race) → History
5. AI title/author keywords → Machine Learning / AI
6. Business authors (Fadell, Thiel) in ML/AI → Business / Management

Books with category confidence < 0.5 are removed.

**Performance:** 48 books categorized (1 minute 1 second), no books removed by confidence filter.

## 2. Key Performance Metrics

| Metric | Value |
|--------|-------|
| **Input** | |
| Input photos | 2 (24MP HEIC) |
| **Detection & OCR** | |
| YOLO detections (pre-NMS) | ~75 |
| YOLO detections (post-NMS) | 72 |
| OCR text regions | 68 |
| Unique OCR words | 309 |
| **Title Resolution** | |
| LLM candidates (multi-pass) | 141 |
| Author lookup candidates | 14 |
| Total candidates | 155 |
| **Validation Pipeline** | |
| After validation | 108 |
| After deduplication | 54 |
| After API verification | 48 |
| After categorization | 48 |
| **Processing Time** | |
| Total pipeline | ~6 minutes |
| YOLO detection | ~1s |
| EasyOCR | ~39s |
| LLM title resolution | ~3m 17s |
| Author lookup | ~12s |
| API verification | ~56s |
| LLM categorization | ~1m 01s |

**Category Distribution (Top 10):**
Other (6), History of Science (4), Sociology (4), Physics (3), Machine Learning / AI (3), Fiction (3), Military History (3), Self-Help / Productivity (3), Philosophy (3), History (2).

## 3. Accuracy Assessment

**Precision:** Approximately 80% (38-40 true positives out of 48 detected books). False positives arise from generic titles matched in Open Library and LLM hallucinations from fragmented OCR text.

**Recall:** Approximately 75% (38-40 detected out of ~50 actual books on shelf). Notable misses include "The Hobbit" and occasionally "The Coming Wave" due to LLM non-determinism across runs.

**Author Accuracy:** ~90% after API correction. Remaining errors stem from OCR misreads that propagate through the pipeline.

**Category Accuracy:** 6 books categorized as "Other" reflect LLM non-determinism and edge cases not covered by the 27-category taxonomy.

## 4. Limitations and Future Work

**Current Limitations:**
- **False positives:** Generic titles (e.g., "The End") match unrelated Open Library entries. Tighter validation rules or embedding-based semantic similarity could reduce these.
- **LLM non-determinism:** Multiple runs produce slight variations in detected books and categories. Ensemble voting or higher temperature sweeps could stabilize results.
- **OCR fragility:** Poor lighting, glare, and unusual fonts degrade OCR quality. Pre-processing enhancements (CLAHE, adaptive thresholding) may help.
- **Processing time:** 6 minutes per image pair is acceptable for offline batch processing but too slow for interactive applications. GPU inference for EasyOCR and model quantization (ONNX, llama.cpp) would accelerate the pipeline.

**Future Enhancements:**
1. **Two-stage YOLO refinement:** Train a second-stage classifier on cropped book regions to filter non-book detections.
2. **Multimodal LLMs:** Vision-language models (e.g., GPT-4V, LLaVA) could directly parse book spines without OCR, reducing error propagation.
3. **Active learning:** User feedback on false positives/negatives could fine-tune confidence thresholds and validation rules.
4. **Expanded category taxonomy:** User-defined categories and hierarchical classification (e.g., Science → Physics → Quantum Mechanics) would improve specificity.
5. **Cloud deployment:** Containerized pipeline (Docker) with REST API for integration into library management systems.

## 5. Conclusion

The pipeline demonstrates that commodity models (YOLOv11, EasyOCR, Llama3) can be orchestrated to solve complex document understanding tasks with minimal custom training. The multi-pass LLM strategy and deterministic validation rules balance recall and precision effectively. While false positives and LLM non-determinism remain challenges, the system achieves production-ready performance for personal library digitization use cases.
