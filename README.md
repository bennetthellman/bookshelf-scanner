# Bookshelf Scanner

A fully local ML pipeline that detects, identifies, and categorizes books from bookshelf photos or video. Combines YOLOv11 object detection, EasyOCR text extraction, Llama3 title resolution, and Open Library API verification — no cloud APIs or GPU required.

## How It Works

```
Photo/Video  -->  YOLOv11 book detection  -->  EasyOCR text extraction
     -->  Llama3 title resolution  -->  Open Library verification
     -->  LLM categorization  -->  Structured JSON output
```

**Stage 1 — Detection:** YOLOv11 identifies book spines with multi-scale tiling for high-resolution images (24MP HEIC). Custom NMS refinement handles densely packed shelves.

**Stage 2 — OCR:** EasyOCR extracts text from each detected region. Automatic rotation handling tests three orientations for vertical spines. Adaptive confidence filtering and spell correction improve accuracy.

**Stage 3 — Title Resolution:** A local Llama3 model (via Ollama) converts OCR word fragments into structured book titles using a multi-pass strategy with progressive temperatures. A supplementary author-lookup pass queries Open Library for known authors found in the OCR text.

**Stage 4 — Validation:** Text quality checks verify title words appear in the OCR output. Source-aware strictness (per-frame vs. consolidated detections) reduces false positives. Six deduplication heuristics merge duplicate entries.

**Stage 5 — Categorization:** Books are assigned to one of 28 niche categories (Behavioral Economics, Cognitive Science, Physics, Literary Fiction, etc.) using LLM inference with Open Library subject hints. Deterministic post-processing rules correct common misclassifications.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) (local LLM inference)
- [Tesseract](https://github.com/tesseract-ocr/tesseract) (OCR, optional if using vision mode)
- ffmpeg (optional, for iPhone HEVC video)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/bookshelf-scanner.git
cd bookshelf-scanner

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Install additional dependencies for photo scanning
pip install easyocr ultralytics

# Check prerequisites and pull the LLM model
python -m src setup --model llama3
```

## Usage

### Scan bookshelf photos (recommended)

```bash
# YOLO detection + EasyOCR (best accuracy)
python -m src scan photo.HEIC --yolo --model llama3

# Vision LLM reads spines directly (no OCR needed)
python -m src scan photo.HEIC --vision-model llava --model llama3

# OpenCV spine detection + OCR
python -m src scan photo.HEIC --spine-detection --model llama3
```

### Process bookshelf video

```bash
python -m src process bookshelf.MOV --model llama3
```

### Additional commands

```bash
# Detect shelf layout and suggest category count
python -m src shelves photo.jpg

# Fetch book abstracts from 3 APIs (Open Library, Google Books, Wikipedia)
python -m src abstracts

# Categorize books using abstracts + LLM
python -m src cluster --model llama3

# Cross-reference a reading list against shelf detections
python -m src crosscheck

# List all available categories
python -m src categories

# Check prerequisites
python -m src setup
```

### Cross-referencing a reading list

The `crosscheck` command fuzzy-matches a personal reading list against shelf detections to identify which books are on the shelf, which were only read, and which are shelf-only. To use it:

1. Copy the example file: `cp data/reading_list.example.json data/reading_list.json`
2. Edit `data/reading_list.json` with your books (title, year, month, audiobook flag)
3. Optionally create `data/reading_list_categories.json` for category/author overrides (see `data/reading_list_categories.example.json`)
4. Run: `python -m src crosscheck`

### Generating reports and charts

```bash
python scripts/generate_report.py
```

Produces a markdown table and matplotlib diagrams (category bar chart, donut chart, source overlap Venn) in `data/output/`.

## Configuration

Copy `.env.example` to `.env` to override defaults:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `mistral` | Ollama model for title resolution |
| `FRAME_EXTRACTION_INTERVAL` | `0.5` | Seconds between video frames |
| `FRAME_QUALITY_THRESHOLD` | `70` | Minimum frame quality (0-100) |
| `BLUR_THRESHOLD` | `100.0` | Laplacian variance threshold |

## Project Structure

```
src/
  cli.py              # Click CLI with 8 commands
  pipeline.py          # Main orchestration (video + photo pipelines)
  yolo_detector.py     # YOLOv11 multi-scale tiled detection
  ocr_easyocr.py       # EasyOCR with rotation + spell correction
  title_resolver.py    # Multi-pass LLM title resolution
  author_lookup.py     # Deterministic author-based Open Library lookup
  text_quality.py      # Source-aware validation (per-frame vs consolidated)
  deduplication.py     # 6-heuristic deduplication
  book_api.py          # Open Library API verification
  categorizer.py       # LLM categorization + deterministic rules
  cluster_books.py     # Batched Ollama clustering (28 categories)
  crosscheck.py        # Fuzzy reading-list vs shelf matching
  shelf_detector.py    # CV-based shelf compartment detection
  fetch_abstracts.py   # 3-API abstract fetching
  config.py            # Pydantic settings with env overrides
  models.py            # Shared data models
  output.py            # JSON/CSV/Markdown exporters
scripts/
  generate_report.py   # Markdown table + matplotlib diagrams
  finalize_pipeline.py # End-to-end pipeline finalization
docs/
  technical_overview.md # Detailed architecture documentation
```

## Performance

Tested on 2 HEIC photos (24MP, ~180 books across 2 bookshelves):

| Stage | Result | Time |
|-------|--------|------|
| YOLO detection | 72 book regions | ~1s |
| EasyOCR | 309 unique words | ~39s |
| LLM title resolution | 155 candidates | ~3m 17s |
| Validation + dedup | 54 unique books | — |
| API verification | 48 verified | ~56s |
| Categorization | 48 categorized | ~1m 1s |
| **Total** | **48 books, 28 categories** | **~6 min** |

Precision: ~80% | Recall: ~75% | All processing runs locally on CPU.

## License

MIT License. See [LICENSE](LICENSE) for details.
