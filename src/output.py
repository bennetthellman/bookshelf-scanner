"""Export pipeline results to JSON, CSV, or Markdown."""
from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

from src.models import ProcessingResult


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def export_json(result: ProcessingResult, path: str | Path) -> None:
    """Write results as pretty-printed JSON."""
    _ensure_parent(path).write_text(result.model_dump_json(indent=2))


def export_csv(result: ProcessingResult, path: str | Path) -> None:
    """Write results as a CSV with one row per book."""
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Title", "Author", "Primary Category", "Secondary Categories", "Confidence", "Reasoning"])
    for book in result.books:
        writer.writerow(
            [
                book.title,
                book.author or "",
                book.primary_category,
                "; ".join(book.secondary_categories),
                f"{book.confidence:.2f}",
                book.reasoning,
            ]
        )
    _ensure_parent(path).write_text(buf.getvalue())


def export_markdown(result: ProcessingResult, path: str | Path) -> None:
    """Write results as a Markdown report grouped by category."""
    lines: list[str] = []
    meta = result.metadata
    lines.append("# Book Categorization Report\n")
    lines.append(f"**Video**: {meta.get('video_path', 'N/A')}  ")
    lines.append(f"**Date**: {meta.get('processed_at', 'N/A')}  ")
    lines.append(f"**Books found**: {meta.get('total_books', len(result.books))}\n")

    # Group books by primary category
    by_category: dict[str, list] = {}
    for book in result.books:
        by_category.setdefault(book.primary_category, []).append(book)

    lines.append("## Books by Category\n")
    for category in sorted(by_category, key=lambda c: -len(by_category[c])):
        books = by_category[category]
        lines.append(f"### {category} ({len(books)} book{'s' if len(books) != 1 else ''})\n")
        for b in sorted(books, key=lambda x: x.title):
            author_str = f" — {b.author}" if b.author else ""
            lines.append(f"- *{b.title}*{author_str}")
        lines.append("")

    # Category summary table
    lines.append("## Summary\n")
    lines.append("| Category | Count |")
    lines.append("|----------|-------|")
    for cat, count in sorted(result.category_summary.items(), key=lambda x: -x[1]):
        lines.append(f"| {cat} | {count} |")
    lines.append("")

    _ensure_parent(path).write_text("\n".join(lines))
