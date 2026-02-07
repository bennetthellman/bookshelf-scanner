"""Cross-reference a personal reading list against bookshelf photo detections.

Uses fuzzy title matching (normalized SequenceMatcher + containment checks) to
produce three groups:
  - confirmed  — books on both the reading list AND the shelf
  - reading_only — books on the reading list but NOT detected on the shelf
  - shelf_only — books detected on the shelf but NOT on the reading list

The final combined list merges all three into a single deduplicated set with
provenance metadata (audiobook flag, shelf category, etc.).

Reading list and category data are loaded from JSON files in data/:
  - data/reading_list.json          — your personal reading list
  - data/reading_list_categories.json — category/author overrides for reading-list books

See data/reading_list.example.json for the expected format.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path


# ---------------------------------------------------------------------------
# Reading list — loaded from external JSON (keeps personal data out of source)
# ---------------------------------------------------------------------------

_READING_LIST_PATH = Path("data/reading_list.json")
_CATEGORIES_PATH = Path("data/reading_list_categories.json")


def _load_reading_list() -> list[dict]:
    """Load reading list from data/reading_list.json."""
    if not _READING_LIST_PATH.exists():
        print(f"  Warning: {_READING_LIST_PATH} not found — crosscheck will use shelf data only.")
        return []
    return json.loads(_READING_LIST_PATH.read_text())


READING_LIST: list[dict] = _load_reading_list()


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

def _normalize(title: str) -> str:
    """Lowercase, strip articles/subtitles/punctuation for matching."""
    t = title.lower()
    t = t.split(":")[0].strip()
    for art in ("the ", "a ", "an "):
        if t.startswith(art):
            t = t[len(art):]
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return t.strip()


def _match_score(a: str, b: str) -> float:
    """Return similarity score between two titles (0-1)."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    # One contains the other — but only if the shorter string is at least
    # 50% the length of the longer (avoids "body" matching "everybody lies")
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if shorter in longer and len(shorter) / len(longer) >= 0.50:
        return 0.95
    # Check if first significant words match (handles "Chaos" vs "Chaos: Making a New Science")
    wa = na.split()
    wb = nb.split()
    if wa and wb and wa[0] == wb[0] and len(wa[0]) >= 4:
        if len(wa) == 1 or len(wb) == 1:
            return 0.90
    return SequenceMatcher(None, na, nb).ratio()


# ---------------------------------------------------------------------------
# Cross-reference logic
# ---------------------------------------------------------------------------

def crosscheck(
    reading_list: list[dict],
    shelf_books: list[dict],
    threshold: float = 0.70,
) -> dict:
    """Match reading list against shelf detections.

    Returns a dict with:
      confirmed  — books on both lists (with merged info)
      reading_only — books only on reading list
      shelf_only — books only detected on shelf
    """
    confirmed: list[dict] = []

    # Pass 1: find best matches
    matches: list[tuple[int, int, float]] = []
    shelf_remaining = list(range(len(shelf_books)))
    for ri, rbook in enumerate(reading_list):
        best_si = -1
        best_score = 0.0
        for si in shelf_remaining:
            sbook = shelf_books[si]
            score = _match_score(rbook["title"], sbook["title"])
            if score > best_score:
                best_score = score
                best_si = si
        if best_score >= threshold and best_si >= 0:
            matches.append((ri, best_si, best_score))

    # Sort by score descending, then greedily assign (each shelf book matched once)
    matches.sort(key=lambda x: -x[2])
    matched_r: set[int] = set()
    matched_s: set[int] = set()

    for ri, si, score in matches:
        if ri in matched_r or si in matched_s:
            continue
        rbook = reading_list[ri]
        sbook = shelf_books[si]
        confirmed.append({
            "title": sbook["title"],
            "reading_list_title": rbook["title"],
            "author": sbook.get("author", ""),
            "category": sbook.get("new_category", ""),
            "year_read": rbook["year"],
            "month_read": rbook["month"],
            "audiobook": rbook["audiobook"],
            "match_score": round(score, 2),
            "source": "both",
        })
        matched_r.add(ri)
        matched_s.add(si)

    reading_only: list[dict] = []
    for ri in range(len(reading_list)):
        if ri not in matched_r:
            rbook = reading_list[ri]
            reading_only.append({
                "title": rbook["title"],
                "year_read": rbook["year"],
                "month_read": rbook["month"],
                "audiobook": rbook["audiobook"],
                "source": "reading_list_only",
            })

    shelf_only: list[dict] = []
    for si in range(len(shelf_books)):
        if si not in matched_s:
            sbook = shelf_books[si]
            shelf_only.append({
                "title": sbook["title"],
                "author": sbook.get("author", ""),
                "category": sbook.get("new_category", ""),
                "source": "shelf_only",
            })

    return {
        "confirmed": confirmed,
        "reading_only": reading_only,
        "shelf_only": shelf_only,
    }


# ---------------------------------------------------------------------------
# Categorization for reading-list-only books
# ---------------------------------------------------------------------------

def _load_reading_list_categories() -> dict[str, tuple[str, str]]:
    """Load category overrides from data/reading_list_categories.json.

    Expected format: {"title (lowercase)": ["Category", "Author"], ...}
    """
    if not _CATEGORIES_PATH.exists():
        return {}
    raw = json.loads(_CATEGORIES_PATH.read_text())
    return {k: tuple(v) for k, v in raw.items()}


_READING_LIST_CATEGORIES: dict[str, tuple[str, str]] = _load_reading_list_categories()


def _categorize_reading_book(title: str) -> tuple[str, str]:
    """Return (category, author) for a reading-list book, or ("", "") if unknown."""
    lower = title.lower()
    if lower in _READING_LIST_CATEGORIES:
        return _READING_LIST_CATEGORIES[lower]
    return ("", "")


def build_final_list(result: dict) -> list[dict]:
    """Flatten crosscheck result into a single combined book list with categories."""
    all_books: list[dict] = []
    for b in result["confirmed"]:
        all_books.append({
            "title": b["title"],
            "author": b.get("author", ""),
            "category": b.get("category", ""),
            "year_read": b["year_read"],
            "month_read": b["month_read"],
            "audiobook": b["audiobook"],
            "on_shelf": True,
            "on_reading_list": True,
        })
    for b in result["reading_only"]:
        cat, author = _categorize_reading_book(b["title"])
        all_books.append({
            "title": b["title"],
            "author": author,
            "category": cat,
            "year_read": b["year_read"],
            "month_read": b["month_read"],
            "audiobook": b["audiobook"],
            "on_shelf": False,
            "on_reading_list": True,
        })
    for b in result["shelf_only"]:
        all_books.append({
            "title": b["title"],
            "author": b.get("author", ""),
            "category": b.get("category", ""),
            "year_read": None,
            "month_read": None,
            "audiobook": False,
            "on_shelf": True,
            "on_reading_list": False,
        })

    # Merge duplicates (e.g. "Chaos" read in 2023 and re-read in 2025)
    seen: dict[str, int] = {}
    merged: list[dict] = []
    for b in all_books:
        key = _normalize(b["title"])
        if key in seen:
            existing = merged[seen[key]]
            existing["on_shelf"] = existing["on_shelf"] or b.get("on_shelf", False)
            existing["on_reading_list"] = existing["on_reading_list"] or b.get("on_reading_list", False)
            existing["audiobook"] = existing["audiobook"] or b.get("audiobook", False)
            if not existing.get("author") and b.get("author"):
                existing["author"] = b["author"]
            if not existing.get("category") and b.get("category"):
                existing["category"] = b["category"]
            # Keep the earlier year_read
            if b.get("year_read") and (not existing.get("year_read") or b["year_read"] < existing["year_read"]):
                existing["year_read"] = b["year_read"]
                existing["month_read"] = b["month_read"]
        else:
            seen[key] = len(merged)
            merged.append(b)

    return merged


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


def format_report(result: dict, shelf_count: int) -> str:
    """Build a formatted text report from crosscheck results, grouped by category."""
    from collections import Counter

    final_list = result.get("final_list", build_final_list(result))
    confirmed = result["confirmed"]
    reading_only = result["reading_only"]
    shelf_only = result["shelf_only"]
    total = len(final_list)

    lines: list[str] = []
    lines.append("=" * 70)
    lines.append("  BOOK CROSS-REFERENCE REPORT")
    lines.append("=" * 70)
    lines.append(f"\n  Reading list entries:  {len(READING_LIST)}")
    lines.append(f"  Shelf detections:     {shelf_count}")
    lines.append(f"  Confirmed matches:    {len(confirmed)}")
    lines.append(f"  Reading list only:    {len(reading_only)}")
    lines.append(f"  Shelf only:           {len(shelf_only)}")
    lines.append(f"  Combined unique:      {total}")

    # --- By category ---
    lines.append(f"\n{'=' * 70}")
    lines.append(f"  ALL BOOKS BY CATEGORY — {total} books")
    lines.append(f"{'=' * 70}")

    by_cat: dict[str, list[dict]] = {}
    for b in final_list:
        cat = b.get("category") or "Uncategorized"
        by_cat.setdefault(cat, []).append(b)

    for cat in sorted(by_cat, key=lambda c: (-len(by_cat[c]), c)):
        books = by_cat[cat]
        lines.append(f"\n  {cat} ({len(books)})")
        lines.append(f"  {'─' * (len(cat) + len(str(len(books))) + 3)}")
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
            lines.append(f"    {b['title']}{author}{flag_str}")

    # --- Summary table ---
    cats = Counter(b.get("category", "Uncategorized") for b in final_list)
    lines.append(f"\n{'=' * 70}")
    lines.append(f"  SUMMARY — {len(cats)} categories, {total} books")
    lines.append(f"{'=' * 70}")
    lines.append(f"\n  {'Category':<35s} {'Count':>5s}")
    lines.append(f"  {'─' * 41}")
    for cat, count in cats.most_common():
        lines.append(f"  {cat:<35s} {count:>5d}")

    shelf_n = sum(1 for b in final_list if b.get("on_shelf"))
    read_n = sum(1 for b in final_list if b.get("on_reading_list"))
    both_n = sum(1 for b in final_list if b.get("on_shelf") and b.get("on_reading_list"))
    audio_n = sum(1 for b in final_list if b.get("audiobook"))
    lines.append(f"\n  On shelf:          {shelf_n}")
    lines.append(f"  On reading list:   {read_n}")
    lines.append(f"  Both:              {both_n}")
    lines.append(f"  Audiobooks:        {audio_n}")
    lines.append(f"  Total unique:      {total}")

    return "\n".join(lines)


def run_crosscheck(
    shelf_path: str | Path,
    output_path: str | Path | None = None,
    threshold: float = 0.70,
) -> dict:
    """Load shelf books, run crosscheck, optionally save JSON. Returns the result dict."""
    shelf_path = Path(shelf_path)
    shelf_books = json.loads(shelf_path.read_text())

    result = crosscheck(READING_LIST, shelf_books, threshold=threshold)
    final_list = build_final_list(result)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(final_list, indent=2, ensure_ascii=False))

    return {
        **result,
        "final_list": final_list,
        "shelf_count": len(shelf_books),
    }
