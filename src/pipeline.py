"""Main orchestration pipeline: frames/photos -> OCR -> LLM -> categories.

``BookCategorizationPipeline`` ties together all processing stages — frame
extraction, OCR, title resolution, author lookup, validation, deduplication,
API verification, and categorization — into a single ``process()`` or
``process_photos()`` call with Rich progress output.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from src.author_lookup import lookup_books_by_authors
from src.book_api import validate_books_exist
from src.categorizer import categorize_books
from src.config import Settings
from src.deduplication import deduplicate
from src.models import BookCategory, ProcessingResult
from src.ocr import extract_text
from src.ocr_easyocr import extract_text_easyocr
from src.text_quality import validate_resolution
from src.title_resolver import resolve_titles
from src.photo_extractor import extract_photos, extract_spine_regions, extract_yolo_regions
from src.video_extractor import extract_frames


class BookCategorizationPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.console = Console()

    def process(
        self,
        video_path: str,
        output_format: str = "json",
        save_frames: bool = False,
    ) -> ProcessingResult:
        settings = self.settings
        settings.ensure_dirs()

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console,
        )

        with progress:
            # --- Stage 1: Extract frames ---
            task = progress.add_task("Extracting frames...", total=None)
            frames = extract_frames(
                video_path=video_path,
                output_dir=settings.frames_dir,
                interval=settings.frame_extraction_interval,
                quality_threshold=settings.frame_quality_threshold,
                blur_threshold=settings.blur_threshold,
            )
            progress.update(task, completed=100, total=100)
            self.console.print(f"  Extracted {len(frames)} high-quality frames")

            if not frames:
                self.console.print("[red]No usable frames found in video.[/red]")
                return self._empty_result(video_path)

            # --- Stage 2: OCR ---
            task = progress.add_task("Running OCR...", total=len(frames))
            all_extractions = []
            for frame in frames:
                exts = extract_text(
                    frame.path,
                    frame_index=frame.index,
                    min_confidence=settings.ocr_min_confidence,
                )
                all_extractions.extend(exts)
                progress.advance(task)
            self.console.print(f"  Extracted {len(all_extractions)} text regions")

            if not all_extractions:
                self.console.print("[red]OCR found no readable text.[/red]")
                return self._empty_result(video_path)

            # Build consolidated OCR word set for author lookup
            all_ocr_words: set[str] = set()
            for ext in all_extractions:
                all_ocr_words.update(ext.text.split())
            self.console.print(f"  {len(all_ocr_words)} unique OCR words across all frames")

            # --- Stage 3: Title resolution (local LLM via Ollama) ---
            task = progress.add_task("Resolving titles (Ollama)...", total=None)
            books = resolve_titles(
                all_extractions,
                model=settings.ollama_model,
                host=settings.ollama_host,
                num_passes=settings.llm_num_passes,
            )
            progress.update(task, completed=100, total=100)
            self.console.print(f"  LLM resolved {len(books)} book candidates")

            # --- Stage 3a: Deterministic author-based lookup ---
            task = progress.add_task("Author-based lookup (Open Library)...", total=None)
            author_books = lookup_books_by_authors(all_extractions, delay=0.3)
            progress.update(task, completed=100, total=100)
            self.console.print(f"  Author lookup found {len(author_books)} additional candidates")

            # Merge all candidates
            books.extend(author_books)
            self.console.print(f"  {len(books)} total candidates before validation")

            if not books:
                self.console.print("[red]Could not resolve any book titles.[/red]")
                return self._empty_result(video_path)

            # --- Stage 3b: Validate resolutions (catch hallucinations) ---
            books = validate_resolution(books, extractions=all_extractions)
            self.console.print(f"  {len(books)} books after validation")

            if not books:
                self.console.print("[red]No valid books after validation.[/red]")
                return self._empty_result(video_path)

            # --- Stage 4: Deduplication ---
            task = progress.add_task("Deduplicating...", total=None)
            books = deduplicate(books)
            progress.update(task, completed=100, total=100)
            self.console.print(f"  {len(books)} unique books after deduplication")

            if not books:
                self.console.print("[red]No books remaining after deduplication.[/red]")
                return self._empty_result(video_path)

            # --- Stage 4b: Verify books exist via Open Library API ---
            task = progress.add_task("Verifying books (Open Library)...", total=len(books))
            books = validate_books_exist(books, delay=0.3)
            progress.update(task, completed=100, total=100)
            self.console.print(f"  {len(books)} verified as real published books")

            if not books:
                self.console.print("[red]No verified books found.[/red]")
                return self._empty_result(video_path)

            # --- Stage 5: Categorisation (local LLM via Ollama) ---
            task = progress.add_task("Categorising books (Ollama)...", total=None)
            categorized = categorize_books(
                books,
                model=settings.ollama_model,
                host=settings.ollama_host,
                cache_path=settings.cache_dir / "categories.db",
            )
            progress.update(task, completed=100, total=100)
            self.console.print(f"  Categorised {len(categorized)} books")

            # --- Stage 6: Final confidence filter ---
            categorized = [c for c in categorized if c.confidence >= 0.5]
            self.console.print(f"  {len(categorized)} books above confidence threshold")

        # Build result
        category_summary = self._summarise(categorized)
        result = ProcessingResult(
            metadata={
                "video_path": video_path,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "total_books": len(categorized),
                "frames_processed": len(frames),
                "ollama_model": settings.ollama_model,
            },
            books=categorized,
            category_summary=category_summary,
        )

        # Print summary
        self.console.print()
        self.console.rule("Results")
        self.console.print(f"Total books found: [bold]{len(categorized)}[/bold]")
        for cat, count in sorted(category_summary.items(), key=lambda x: -x[1]):
            self.console.print(f"  {cat}: {count}")

        # Cleanup frames unless user wants them
        if not save_frames:
            for f in frames:
                Path(f.path).unlink(missing_ok=True)

        return result

    def process_photos(
        self,
        photo_paths: list[str],
        output_format: str = "json",
        save_tiles: bool = False,
        vision_model: str | None = None,
        spine_detection: bool = False,
        yolo_detection: bool = False,
    ) -> ProcessingResult:
        """Process bookshelf photos and categorise the books found.

        When vision_model is set, photos are sent directly to a vision LLM
        (e.g. llava, moondream, llama3.2-vision) which reads book spines
        from the image — no OCR needed.  Otherwise falls back to the
        Tesseract OCR + text LLM pipeline.
        """
        settings = self.settings
        settings.ensure_dirs()

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console,
        )

        source_label = ", ".join(photo_paths)
        tiles_count = 0

        with progress:
            if vision_model:
                # ===== VISION PATH: send photos directly to vision LLM =====
                from src.vision_resolver import resolve_with_vision

                task = progress.add_task(f"Reading books ({vision_model})...", total=None)
                books = resolve_with_vision(
                    photo_paths,
                    model=vision_model,
                    host=settings.ollama_host,
                )
                progress.update(task, completed=100, total=100)
                self.console.print(f"  Vision model identified {len(books)} book candidates")

                if not books:
                    self.console.print("[red]Vision model found no books.[/red]")
                    return self._empty_result(source_label)

                # Skip OCR-based validation — vision books are already validated
                # by the model reading actual text from the image
            else:
                # ===== OCR PATH =====
                # --- Stage 1: Extract regions ---
                if yolo_detection:
                    task = progress.add_task("Detecting books (YOLO)...", total=None)
                    frames = extract_yolo_regions(
                        photo_paths=photo_paths,
                        output_dir=settings.frames_dir,
                    )
                    progress.update(task, completed=100, total=100)
                    self.console.print(f"  YOLO detected {len(frames)} book regions from {len(photo_paths)} photo(s)")
                elif spine_detection:
                    task = progress.add_task("Detecting spines...", total=None)
                    frames = extract_spine_regions(
                        photo_paths=photo_paths,
                        output_dir=settings.frames_dir,
                    )
                    progress.update(task, completed=100, total=100)
                    self.console.print(f"  Detected {len(frames)} spine regions from {len(photo_paths)} photo(s)")
                else:
                    task = progress.add_task("Tiling photos...", total=None)
                    frames = extract_photos(
                        photo_paths=photo_paths,
                        output_dir=settings.frames_dir,
                    )
                    progress.update(task, completed=100, total=100)
                    self.console.print(f"  Extracted {len(frames)} tiles from {len(photo_paths)} photo(s)")
                tiles_count = len(frames)

                if not frames:
                    self.console.print("[red]No tiles extracted from photos.[/red]")
                    return self._empty_result(source_label)

                # --- Stage 2: OCR (always EasyOCR for photos — better rotation handling) ---
                ocr_fn = extract_text_easyocr
                ocr_label = "EasyOCR"
                task = progress.add_task(f"Running OCR ({ocr_label})...", total=len(frames))
                all_extractions = []
                for frame in frames:
                    exts = ocr_fn(
                        frame.path,
                        frame_index=frame.index,
                        min_confidence=settings.ocr_min_confidence,
                    )
                    all_extractions.extend(exts)
                    progress.advance(task)
                self.console.print(f"  Extracted {len(all_extractions)} text regions")

                if not all_extractions:
                    self.console.print("[red]OCR found no readable text.[/red]")
                    return self._empty_result(source_label)

                all_ocr_words: set[str] = set()
                for ext in all_extractions:
                    all_ocr_words.update(ext.text.split())
                self.console.print(f"  {len(all_ocr_words)} unique OCR words across all tiles")

                # --- Stage 3: Title resolution (local LLM via Ollama) ---
                photo_passes = max(settings.llm_num_passes, 4)
                task = progress.add_task("Resolving titles (Ollama)...", total=None)
                books = resolve_titles(
                    all_extractions,
                    model=settings.ollama_model,
                    host=settings.ollama_host,
                    num_passes=photo_passes,
                )
                progress.update(task, completed=100, total=100)
                self.console.print(f"  LLM resolved {len(books)} book candidates")

                # --- Stage 3a: Deterministic author-based lookup ---
                task = progress.add_task("Author-based lookup (Open Library)...", total=None)
                author_books = lookup_books_by_authors(all_extractions, delay=0.3)
                progress.update(task, completed=100, total=100)
                self.console.print(f"  Author lookup found {len(author_books)} additional candidates")

                books.extend(author_books)
                self.console.print(f"  {len(books)} total candidates before validation")

                if not books:
                    self.console.print("[red]Could not resolve any book titles.[/red]")
                    return self._empty_result(source_label)

                # --- Stage 3b: Validate resolutions ---
                books = validate_resolution(books, extractions=all_extractions)
                self.console.print(f"  {len(books)} books after validation")

                # Cleanup tiles
                if not save_tiles:
                    for f in frames:
                        Path(f.path).unlink(missing_ok=True)

            if not books:
                self.console.print("[red]No valid books after validation.[/red]")
                return self._empty_result(source_label)

            # --- Stage 4: Deduplication ---
            task = progress.add_task("Deduplicating...", total=None)
            books = deduplicate(books)
            progress.update(task, completed=100, total=100)
            self.console.print(f"  {len(books)} unique books after deduplication")

            if not books:
                self.console.print("[red]No books remaining after deduplication.[/red]")
                return self._empty_result(source_label)

            # --- Stage 4b: Verify books exist via Open Library API ---
            task = progress.add_task("Verifying books (Open Library)...", total=len(books))
            books = validate_books_exist(books, delay=0.3)
            progress.update(task, completed=100, total=100)
            self.console.print(f"  {len(books)} verified as real published books")

            if not books:
                self.console.print("[red]No verified books found.[/red]")
                return self._empty_result(source_label)

            # --- Stage 5: Categorisation (local LLM via Ollama) ---
            task = progress.add_task("Categorising books (Ollama)...", total=None)
            categorized = categorize_books(
                books,
                model=settings.ollama_model,
                host=settings.ollama_host,
                cache_path=settings.cache_dir / "categories.db",
            )
            progress.update(task, completed=100, total=100)
            self.console.print(f"  Categorised {len(categorized)} books")

            # --- Stage 6: Final confidence filter ---
            categorized = [c for c in categorized if c.confidence >= 0.5]
            self.console.print(f"  {len(categorized)} books above confidence threshold")

        # Build result
        category_summary = self._summarise(categorized)
        result = ProcessingResult(
            metadata={
                "photo_paths": photo_paths,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "total_books": len(categorized),
                "tiles_processed": tiles_count,
                "ollama_model": vision_model or settings.ollama_model,
            },
            books=categorized,
            category_summary=category_summary,
        )

        self.console.print()
        self.console.rule("Results")
        self.console.print(f"Total books found: [bold]{len(categorized)}[/bold]")
        for cat, count in sorted(category_summary.items(), key=lambda x: -x[1]):
            self.console.print(f"  {cat}: {count}")

        return result

    def _summarise(self, cats: list[BookCategory]) -> dict[str, int]:
        summary: dict[str, int] = {}
        for c in cats:
            summary[c.primary_category] = summary.get(c.primary_category, 0) + 1
        return dict(sorted(summary.items(), key=lambda x: -x[1]))

    def _empty_result(self, video_path: str) -> ProcessingResult:
        return ProcessingResult(
            metadata={
                "video_path": video_path,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "total_books": 0,
                "frames_processed": 0,
            },
            books=[],
            category_summary={},
        )
