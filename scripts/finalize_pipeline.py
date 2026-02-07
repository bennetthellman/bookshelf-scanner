"""End-to-end pipeline finalization: crosscheck + categorize all books + final output."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crosscheck import run_crosscheck, format_report
from src.cluster_books import _TITLE_OVERRIDES, _KEYWORD_MAP


def _categorize_by_title(title: str) -> str | None:
    """Try to categorize a book using title overrides and keyword map."""
    lower = title.lower()

    # Check title overrides (exact match on normalized title)
    if lower in _TITLE_OVERRIDES:
        return _TITLE_OVERRIDES[lower]

    # Check without subtitle
    base = lower.split(":")[0].strip()
    if base in _TITLE_OVERRIDES:
        return _TITLE_OVERRIDES[base]

    # Check keyword map
    for keywords, category in _KEYWORD_MAP:
        for kw in keywords:
            if kw in lower:
                return category

    return None


# Load reading-list category overrides from external JSON
_CATEGORIES_PATH = Path("data/reading_list_categories.json")
if _CATEGORIES_PATH.exists():
    _raw = json.loads(_CATEGORIES_PATH.read_text())
    _READING_LIST_OVERRIDES: dict[str, tuple[str, str]] = {k: tuple(v) for k, v in _raw.items()}
else:
    _READING_LIST_OVERRIDES = {}


def categorize_uncategorized(books: list[dict]) -> list[dict]:
    """Add categories to books that don't have one."""
    result = []
    for book in books:
        b = dict(book)
        if not b.get("category"):
            lower = b["title"].lower()
            if lower in _READING_LIST_OVERRIDES:
                cat, author = _READING_LIST_OVERRIDES[lower]
                b["category"] = cat
                if not b.get("author"):
                    b["author"] = author
            else:
                cat = _categorize_by_title(b["title"])
                if cat:
                    b["category"] = cat
        result.append(b)
    return result


def main():
    shelf_path = Path("data/output/clustered_books_v2.json")
    output_path = Path("data/output/final_book_list.json")

    if not shelf_path.exists():
        print(f"Error: {shelf_path} not found.")
        return

    print("=" * 70)
    print("  END-TO-END PIPELINE FINALIZATION")
    print("=" * 70)

    # Step 1: Crosscheck
    print("\n[1/4] Running crosscheck...")
    result = run_crosscheck(shelf_path, threshold=0.70)
    print(f"  Confirmed: {len(result['confirmed'])}")
    print(f"  Reading-only: {len(result['reading_only'])}")
    print(f"  Shelf-only: {len(result['shelf_only'])}")

    # Step 2: Build combined list
    print("\n[2/4] Building combined book list...")
    final_list = result["final_list"]
    print(f"  Total: {len(final_list)} unique books")

    # Step 3: Categorize uncategorized books
    print("\n[3/4] Categorizing uncategorized books...")
    uncategorized_before = sum(1 for b in final_list if not b.get("category"))
    print(f"  Uncategorized before: {uncategorized_before}")
    final_list = categorize_uncategorized(final_list)
    uncategorized_after = sum(1 for b in final_list if not b.get("category"))
    print(f"  Uncategorized after: {uncategorized_after}")
    if uncategorized_after > 0:
        for b in final_list:
            if not b.get("category"):
                print(f"    Still uncategorized: {b['title']}")

    # Step 4: Save output
    print("\n[4/4] Saving final output...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_list, indent=2, ensure_ascii=False))
    print(f"  Saved {len(final_list)} books to {output_path}")

    # Print final report by category
    print(f"\n{'=' * 70}")
    print(f"  FINAL BOOK LIST BY CATEGORY — {len(final_list)} books")
    print(f"{'=' * 70}")

    by_cat: dict[str, list[dict]] = {}
    for b in final_list:
        cat = b.get("category") or "Uncategorized"
        by_cat.setdefault(cat, []).append(b)

    for cat in sorted(by_cat, key=lambda c: (-len(by_cat[c]), c)):
        books = by_cat[cat]
        print(f"\n  {cat} ({len(books)})")
        print(f"  {'─' * (len(cat) + len(str(len(books))) + 3)}")
        for b in sorted(books, key=lambda x: x["title"]):
            author = f" — {b['author']}" if b.get("author") else ""
            flags = []
            if b.get("on_shelf") and b.get("on_reading_list"):
                flags.append("shelf+read")
            elif b.get("on_shelf"):
                flags.append("shelf")
            elif b.get("on_reading_list"):
                flags.append("read")
            if b.get("audiobook"):
                flags.append("audio")
            if b.get("year_read"):
                flags.append(str(b["year_read"]))
            flag_str = f"  [{', '.join(flags)}]" if flags else ""
            print(f"    {b['title']}{author}{flag_str}")

    # Summary
    cats = Counter(b.get("category", "Uncategorized") for b in final_list)
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY — {len(cats)} categories, {len(final_list)} books")
    print(f"{'=' * 70}")
    print(f"\n  {'Category':<35s} {'Count':>5s}")
    print(f"  {'─' * 41}")
    for cat, count in cats.most_common():
        print(f"  {cat:<35s} {count:>5d}")
    shelf_count = sum(1 for b in final_list if b.get("on_shelf"))
    read_count = sum(1 for b in final_list if b.get("on_reading_list"))
    both_count = sum(1 for b in final_list if b.get("on_shelf") and b.get("on_reading_list"))
    audio_count = sum(1 for b in final_list if b.get("audiobook"))
    print(f"\n  On shelf:          {shelf_count}")
    print(f"  On reading list:   {read_count}")
    print(f"  Both:              {both_count}")
    print(f"  Audiobooks:        {audio_count}")
    print(f"  Total unique:      {len(final_list)}")


if __name__ == "__main__":
    main()
