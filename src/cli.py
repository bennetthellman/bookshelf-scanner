from __future__ import annotations

import subprocess
import shutil
from pathlib import Path

import click
from rich.console import Console

from src.config import Settings
from src.output import export_csv, export_json, export_markdown
from src.pipeline import BookCategorizationPipeline

console = Console()


@click.group()
def cli() -> None:
    """Book Categorizer — extract and categorise books from bookshelf videos or photos.

    100 % local and free.  Uses Tesseract for OCR and Ollama for LLM inference.
    """


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_path", type=click.Path(), default=None, help="Output file path.")
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["json", "csv", "markdown"], case_sensitive=False),
    default="json",
    help="Output format (default: json).",
)
@click.option("--model", type=str, default=None, help="Ollama model to use (default: mistral).")
@click.option("--interval", type=float, default=None, help="Seconds between sampled frames (default: 0.5).")
@click.option("--quality", type=float, default=None, help="Frame quality threshold 0-100 (default: 70).")
@click.option("--save-frames", is_flag=True, default=False, help="Keep extracted frames in data/frames/.")
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output.")
def process(
    video_path: str,
    output_path: str | None,
    fmt: str,
    model: str | None,
    interval: float | None,
    quality: float | None,
    save_frames: bool,
    verbose: bool,
) -> None:
    """Process a bookshelf VIDEO and categorise the books found."""
    settings = Settings()

    if model is not None:
        settings.ollama_model = model
    if interval is not None:
        settings.frame_extraction_interval = interval
    if quality is not None:
        settings.frame_quality_threshold = quality

    # Verify Ollama is reachable
    try:
        import ollama
    except ImportError:
        console.print("[red]Error:[/red] ollama package not installed.  Run: pip install ollama")
        raise SystemExit(1)

    try:
        client = ollama.Client(host=settings.ollama_host)
        client.list()
    except (ConnectionError, OSError) as e:
        console.print(
            f"[red]Error:[/red] Cannot connect to Ollama at {settings.ollama_host}: {e}\n"
            "Make sure it is running:\n"
            "  brew install ollama\n"
            "  ollama serve          # in a separate terminal\n"
            f"  ollama pull {settings.ollama_model}"
        )
        raise SystemExit(1)

    # Verify model is available
    try:
        client.show(settings.ollama_model)
    except ollama.ResponseError:
        console.print(
            f"[red]Error:[/red] Model '{settings.ollama_model}' not found. Pull it first:\n"
            f"  ollama pull {settings.ollama_model}"
        )
        raise SystemExit(1)

    console.print(f"Using Ollama model: [bold]{settings.ollama_model}[/bold]\n")

    pipeline = BookCategorizationPipeline(settings)
    result = pipeline.process(video_path, output_format=fmt, save_frames=save_frames)

    # Determine output path
    if output_path is None:
        settings.ensure_dirs()
        ext = {"json": ".json", "csv": ".csv", "markdown": ".md"}[fmt]
        stem = Path(video_path).stem
        output_path = str(settings.output_dir / f"{stem}_results{ext}")

    # Export
    exporters = {"json": export_json, "csv": export_csv, "markdown": export_markdown}
    exporters[fmt](result, output_path)
    console.print(f"\nResults saved to [bold]{output_path}[/bold]")


@cli.command()
@click.argument("photo_paths", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("-o", "--output", "output_path", type=click.Path(), default=None, help="Output file path.")
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["json", "csv", "markdown"], case_sensitive=False),
    default="json",
    help="Output format (default: json).",
)
@click.option("--model", type=str, default=None, help="Ollama text model for categorisation (default: mistral).")
@click.option("--vision-model", type=str, default=None, help="Ollama vision model (e.g. llava, moondream, llama3.2-vision). Reads spines directly from photos.")
@click.option("--save-tiles", is_flag=True, default=False, help="Keep extracted tiles in data/frames/.")
@click.option("--spine-detection", is_flag=True, default=False, help="Use OpenCV spine detection for per-book OCR.")
@click.option("--yolo", "yolo_detection", is_flag=True, default=False, help="Use YOLOv11 book detection + EasyOCR (best accuracy).")
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output.")
def scan(
    photo_paths: tuple[str, ...],
    output_path: str | None,
    fmt: str,
    model: str | None,
    vision_model: str | None,
    save_tiles: bool,
    spine_detection: bool,
    yolo_detection: bool,
    verbose: bool,
) -> None:
    """Process bookshelf PHOTOS (HEIC, JPEG, PNG) and categorise the books found.

    By default uses Tesseract OCR + text LLM.  Pass --vision-model to use a
    vision LLM that reads book spines directly from the photos (more accurate,
    no OCR needed).

    Examples:

      python -m src scan photo.HEIC --model llama3

      python -m src scan photo.HEIC --spine-detection --model llama3

      python -m src scan photo.HEIC --yolo --model llama3

      python -m src scan photo.HEIC --vision-model llava --model llama3
    """
    if not photo_paths:
        console.print("[red]Error:[/red] At least one photo path required.")
        raise SystemExit(1)

    settings = Settings()
    if model is not None:
        settings.ollama_model = model

    # Verify Ollama is reachable
    try:
        import ollama
    except ImportError:
        console.print("[red]Error:[/red] ollama package not installed.  Run: pip install ollama")
        raise SystemExit(1)

    try:
        client = ollama.Client(host=settings.ollama_host)
        client.list()
    except (ConnectionError, OSError) as e:
        console.print(
            f"[red]Error:[/red] Cannot connect to Ollama at {settings.ollama_host}: {e}\n"
            "Make sure it is running:\n"
            "  brew install ollama\n"
            "  ollama serve          # in a separate terminal\n"
            f"  ollama pull {settings.ollama_model}"
        )
        raise SystemExit(1)

    try:
        client.show(settings.ollama_model)
    except ollama.ResponseError:
        console.print(
            f"[red]Error:[/red] Model '{settings.ollama_model}' not found. Pull it first:\n"
            f"  ollama pull {settings.ollama_model}"
        )
        raise SystemExit(1)

    if vision_model:
        try:
            client.show(vision_model)
        except ollama.ResponseError:
            console.print(
                f"[red]Error:[/red] Vision model '{vision_model}' not found. Pull it first:\n"
                f"  ollama pull {vision_model}"
            )
            raise SystemExit(1)
        console.print(f"Using vision model: [bold]{vision_model}[/bold]")
        console.print(f"Using text model: [bold]{settings.ollama_model}[/bold] (for categorisation)")
    else:
        console.print(f"Using Ollama model: [bold]{settings.ollama_model}[/bold]")
    console.print(f"Processing {len(photo_paths)} photo(s)...\n")

    pipeline = BookCategorizationPipeline(settings)
    result = pipeline.process_photos(
        list(photo_paths), output_format=fmt, save_tiles=save_tiles,
        vision_model=vision_model, spine_detection=spine_detection,
        yolo_detection=yolo_detection,
    )

    if output_path is None:
        settings.ensure_dirs()
        ext = {"json": ".json", "csv": ".csv", "markdown": ".md"}[fmt]
        stem = Path(photo_paths[0]).stem
        output_path = str(settings.output_dir / f"{stem}_results{ext}")

    exporters = {"json": export_json, "csv": export_csv, "markdown": export_markdown}
    exporters[fmt](result, output_path)
    console.print(f"\nResults saved to [bold]{output_path}[/bold]")


@cli.command()
@click.argument("photo_paths", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("--overlap", type=float, default=0.15, help="Overlap fraction between photos (default: 0.15).")
@click.option("--debug", is_flag=True, default=False, help="Save debug visualisations.")
@click.option("--debug-dir", type=click.Path(), default=None, help="Directory for debug images.")
@click.option("--json-output", "as_json", is_flag=True, default=False, help="Print result as JSON.")
def shelves(
    photo_paths: tuple[str, ...],
    overlap: float,
    debug: bool,
    debug_dir: str | None,
    as_json: bool,
) -> None:
    """Detect bookshelf layout from PHOTOS to suggest number of categories.

    Analyzes bookshelf images to count distinct compartments/shelf spaces.

    Examples:

      python -m src shelves shelf.jpg

      python -m src shelves --debug photo1.jpg photo2.jpg

      python -m src shelves --json-output --overlap 0.0 left.jpg right.jpg
    """
    from src.shelf_detector import analyze_bookshelf

    result = analyze_bookshelf(
        list(photo_paths),
        overlap=overlap,
        debug=debug,
        debug_dir=debug_dir,
    )

    if as_json:
        import json
        console.print(json.dumps(result, indent=2))
    else:
        console.print(f"\nSuggested number of categories: [bold]{result['suggested_categories']}[/bold]")


@cli.command()
@click.option("-i", "--input", "input_path", type=click.Path(exists=True),
              default="data/output/book_titles.txt", help="Pipe-delimited book titles file.")
@click.option("-o", "--output", "output_path", type=click.Path(),
              default="data/output/book_abstracts.json", help="JSON output path.")
def abstracts(input_path: str, output_path: str) -> None:
    """Fetch book abstracts from Open Library, Google Books, and Wikipedia.

    Reads a pipe-delimited book_titles.txt and fetches descriptions using a
    3-source fallback chain.

    Examples:

      python -m src abstracts

      python -m src abstracts -i my_books.txt -o my_abstracts.json
    """
    import json
    from src.fetch_abstracts import _parse_book_titles, fetch_abstracts

    input_p = Path(input_path)
    output_p = Path(output_path)

    books = _parse_book_titles(input_p)
    console.print(f"Loaded {len(books)} books from {input_p}\n")

    results = fetch_abstracts(books)

    output_p.parent.mkdir(parents=True, exist_ok=True)
    output_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    console.print(f"\nSaved to [bold]{output_p}[/bold]")


@cli.command()
@click.option("-i", "--input", "input_path", type=click.Path(exists=True),
              default="data/output/book_abstracts.json", help="Book abstracts JSON file.")
@click.option("-o", "--output", "output_path", type=click.Path(),
              default="data/output/clustered_books.json", help="Clustered output JSON path.")
@click.option("--model", type=str, default="llama3", help="Ollama model (default: llama3).")
@click.option("--host", type=str, default=None, help="Ollama host URL.")
def cluster(input_path: str, output_path: str, model: str, host: str | None) -> None:
    """Cluster books into categories using abstracts + Ollama LLM.

    Reads book_abstracts.json and assigns specific topic categories using
    a local LLM.

    Examples:

      python -m src cluster

      python -m src cluster --model llama3 -o data/output/clustered_v3.json
    """
    import json
    from collections import Counter
    from src.cluster_books import cluster_books, _consolidate_categories, _deterministic_merge

    input_p = Path(input_path)
    output_p = Path(output_path)

    books = json.loads(input_p.read_text())
    console.print(f"Loaded {len(books)} books with abstracts\n")

    console.print(f"Clustering with Ollama ([bold]{model}[/bold])...")
    results = cluster_books(books, model=model, host=host)
    results = _consolidate_categories(results)
    results = _deterministic_merge(results)

    cats = Counter(r["new_category"] for r in results)
    console.print(f"\nFound [bold]{len(cats)}[/bold] categories across {len(results)} books:\n")
    for cat, count in cats.most_common():
        console.print(f"  {cat}: {count}")

    output_p.parent.mkdir(parents=True, exist_ok=True)
    output_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    console.print(f"\nSaved to [bold]{output_p}[/bold]")


@cli.command()
@click.option("-i", "--input", "input_path", type=click.Path(exists=True),
              default="data/output/clustered_books_v2.json", help="Clustered books JSON from the pipeline.")
@click.option("-o", "--output", "output_path", type=click.Path(),
              default="data/output/final_book_list.json", help="Output path for the combined final list.")
@click.option("--threshold", type=float, default=0.70, help="Fuzzy match threshold 0-1 (default: 0.70).")
@click.option("--json-output", "as_json", is_flag=True, default=False, help="Print raw JSON instead of formatted report.")
def crosscheck(input_path: str, output_path: str, threshold: float, as_json: bool) -> None:
    """Cross-reference a reading list against shelf detections.

    Fuzzy-matches the reading list (from data/reading_list.json) against the
    clustered shelf books to produce a final combined list with provenance.

    Examples:

      python -m src crosscheck

      python -m src crosscheck -i data/output/clustered_books.json

      python -m src crosscheck --json-output --threshold 0.75
    """
    import json
    from src.crosscheck import run_crosscheck, format_report

    result = run_crosscheck(input_path, output_path=output_path, threshold=threshold)

    if as_json:
        output = {
            "summary": {
                "reading_list_count": len(result["confirmed"]) + len(result["reading_only"]),
                "shelf_detection_count": result["shelf_count"],
                "confirmed_matches": len(result["confirmed"]),
                "reading_only": len(result["reading_only"]),
                "shelf_only": len(result["shelf_only"]),
                "combined_unique": len(result["final_list"]),
            },
            "confirmed": result["confirmed"],
            "reading_only": result["reading_only"],
            "shelf_only": result["shelf_only"],
        }
        console.print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        report = format_report(result, shelf_count=result["shelf_count"])
        # Escape square brackets so Rich doesn't interpret flags as markup
        console.print(report.replace("[", "\\["))
        console.print(f"\nSaved {len(result['final_list'])} books to [bold]{output_path}[/bold]")


@cli.command()
def categories() -> None:
    """List all available niche categories."""
    from src.categorizer import CATEGORIES

    console.print("[bold]Available categories:[/bold]\n")
    for cat in CATEGORIES:
        console.print(f"  - {cat}")


@cli.command()
@click.option("--model", type=str, default="mistral", help="Ollama model to pull (default: mistral).")
def setup(model: str) -> None:
    """Install prerequisites and pull the Ollama model.

    Checks for Tesseract, Ollama, and ffmpeg, then pulls the chosen model.
    """
    ok = True

    # Tesseract
    if shutil.which("tesseract"):
        console.print("[green]Tesseract[/green] ... found")
    else:
        console.print("[red]Tesseract[/red] ... NOT found.  Install with:  brew install tesseract")
        ok = False

    # ffmpeg (optional but recommended for iPhone HEVC)
    if shutil.which("ffmpeg"):
        console.print("[green]ffmpeg[/green]    ... found")
    else:
        console.print("[yellow]ffmpeg[/yellow]    ... not found (optional, needed for iPhone HEVC).  brew install ffmpeg")

    # Ollama
    if shutil.which("ollama"):
        console.print("[green]Ollama[/green]    ... found")
    else:
        console.print("[red]Ollama[/red]    ... NOT found.  Install with:  brew install ollama")
        ok = False

    if not ok:
        console.print("\n[red]Please install the missing tools above, then re-run setup.[/red]")
        raise SystemExit(1)

    # Pull model
    console.print(f"\nPulling Ollama model [bold]{model}[/bold] ...")
    subprocess.run(["ollama", "pull", model], check=True)
    console.print(f"\n[green]Setup complete.[/green]  Run:  python -m src process <video>")
