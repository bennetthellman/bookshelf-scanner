"""Fetch book abstracts/descriptions from free APIs.

Uses a 3-source fallback chain:
  1. Open Library Search API (description + first_sentence fields)
  2. Google Books API (volumeInfo.description, no key needed)
  3. Wikipedia REST API (page summary extract)

Usage:
    python -m src.fetch_abstracts                         # uses default book_titles.txt
    python -m src.fetch_abstracts --input path/to/books.txt
    python -m src.fetch_abstracts --output path/to/out.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests
import difflib
from langdetect import detect as _detect_lang

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": "ml-books-pipeline/1.0 (book-abstract-fetcher)",
})

DELAY = 0.4  # seconds between API calls (be polite)


def _validate_author_match(expected_author: str | None, returned_authors: list[str]) -> bool:
    """Check if expected author's surname appears in returned author list."""
    if not expected_author or expected_author.lower() in ("(no specific author)", "unknown", ""):
        return True  # Can't validate, accept
    expected_last = expected_author.split()[-1].lower()
    if len(expected_last) < 3:
        return True  # Too short to validate reliably
    for author in returned_authors:
        if expected_last in author.lower():
            return True
    return False


def _validate_title_similarity(expected_title: str, returned_title: str, threshold: float = 0.5) -> bool:
    """Check if returned title is similar enough to expected title."""
    def normalize(s: str) -> str:
        s = s.lower().split(":")[0].split("(")[0].strip()
        return "".join(c for c in s if c.isalnum() or c.isspace())
    exp_norm = normalize(expected_title)
    ret_norm = normalize(returned_title)
    if not exp_norm or not ret_norm:
        return True
    # Also check if one contains the other
    if exp_norm in ret_norm or ret_norm in exp_norm:
        return True
    return difflib.SequenceMatcher(None, exp_norm, ret_norm).ratio() >= threshold


def _is_non_english(text: str) -> bool:
    """Return True if text is not English."""
    try:
        return _detect_lang(text[:500]) != "en"
    except Exception:
        return False


# Patterns that indicate OCR noise tacked onto real titles
_NOISE_SUFFIXES = re.compile(
    r"\s*\d+-copy\b.*$"          # "8-Copy Counter Display"
    r"|\s*\d+\s*books?\s+collection.*$"  # "4 Books Collection Set"
    r"|\s*counter\s+display.*$",
    re.IGNORECASE,
)


def _clean_title_variants(title: str) -> list[str]:
    """Generate cleaned title variants to try when the raw title fails.

    Handles OCR artifacts like swapped word order, noise suffixes,
    and multi-book collection titles.
    """
    variants: list[str] = []

    # Strip noise suffixes (e.g. "8-Copy Counter Display")
    stripped = _NOISE_SUFFIXES.sub("", title).strip()
    if stripped and stripped != title:
        variants.append(stripped)

    # For comma-separated multi-book titles, try the first title
    if "," in title:
        first = title.split(",")[0].strip()
        if len(first) > 5:
            variants.append(first)

    # Try swapping words around colon (e.g. "Facts and Fallacies: Economic"
    # → "Economic Facts and Fallacies")
    if ":" in title:
        before, after = title.split(":", 1)
        swapped = f"{after.strip()} {before.strip()}"
        if swapped != title:
            variants.append(swapped)

    # Try replacing "An" with "The" at start (common OCR swap)
    if title.lower().startswith("an "):
        variants.append("The " + title[3:])

    return variants


# ---------------------------------------------------------------------------
# Source 1: Open Library
# ---------------------------------------------------------------------------

def _fetch_open_library(title: str, author: str | None) -> str | None:
    """Query Open Library search API for a book description."""
    params: dict[str, str] = {
        "title": title.split(":")[0].strip(),
        "fields": "key,title,author_name,description,first_sentence",
        "limit": "5",
    }
    try:
        resp = _SESSION.get(
            "https://openlibrary.org/search.json",
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    for doc in data.get("docs", []):
        # Validate title similarity
        returned_title = doc.get("title", "")
        if not _validate_title_similarity(title, returned_title):
            continue

        # Validate author match
        returned_authors = doc.get("author_name", [])
        if not _validate_author_match(author, returned_authors):
            continue

        # Prefer description field
        desc = doc.get("description")
        if desc:
            if isinstance(desc, list):
                desc = desc[0]
            if isinstance(desc, str) and len(desc) > 30:
                if _is_non_english(desc):
                    continue
                return desc.strip()

        # Fall back to first_sentence
        first = doc.get("first_sentence")
        if first:
            if isinstance(first, list):
                first = first[0]
            if isinstance(first, str) and len(first) > 20:
                if _is_non_english(first):
                    continue
                return first.strip()

    # Try Works API for the top result (richer descriptions) — only if validated
    if data.get("docs"):
        doc = data["docs"][0]
        if (_validate_title_similarity(title, doc.get("title", "")) and
                _validate_author_match(author, doc.get("author_name", []))):
            work_key = doc.get("key")
            if work_key:
                result = _fetch_open_library_work(work_key)
                if result and not _is_non_english(result):
                    return result

    return None


def _fetch_open_library_work(work_key: str) -> str | None:
    """Fetch description from Open Library Works API."""
    try:
        resp = _SESSION.get(
            f"https://openlibrary.org{work_key}.json",
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    desc = data.get("description")
    if not desc:
        return None

    # description can be a string or {"type": "/type/text", "value": "..."}
    if isinstance(desc, dict):
        desc = desc.get("value", "")
    if isinstance(desc, str) and len(desc) > 30:
        return desc.strip()
    return None


# ---------------------------------------------------------------------------
# Source 2: Google Books
# ---------------------------------------------------------------------------

def _fetch_google_books(title: str, author: str | None) -> str | None:
    """Query Google Books API for a book description (no API key needed)."""
    q_parts = [f'intitle:"{title.split(":")[0].strip()}"']
    if author and author.lower() not in ("(no specific author)", ""):
        first_author = author.split(",")[0].split(" and ")[0].strip()
        if len(first_author) > 2:
            q_parts.append(f'inauthor:"{first_author}"')

    try:
        resp = _SESSION.get(
            "https://www.googleapis.com/books/v1/volumes",
            params={"q": "+".join(q_parts), "maxResults": "5", "langRestrict": "en"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    for item in data.get("items", []):
        vol_info = item.get("volumeInfo", {})

        # Validate title
        returned_title = vol_info.get("title", "")
        if not _validate_title_similarity(title, returned_title):
            continue

        # Validate author
        returned_authors = vol_info.get("authors", [])
        if not _validate_author_match(author, returned_authors):
            continue

        desc = vol_info.get("description")
        if desc and len(desc) > 30:
            clean = re.sub(r"<[^>]+>", "", desc).strip()
            if _is_non_english(clean):
                continue
            return clean

    return None


# ---------------------------------------------------------------------------
# Source 3: Wikipedia
# ---------------------------------------------------------------------------

def _fetch_wikipedia(title: str, author: str | None) -> str | None:
    """Try to get a summary from Wikipedia's REST API."""
    base = title.split(":")[0].strip()
    candidates = [
        base.replace(" ", "_"),
        f"{base.replace(' ', '_')}_(book)",
        f"{base.replace(' ', '_')}_(novel)",
    ]
    # If author provided, try author-specific disambiguation
    if author and author.lower() not in ("(no specific author)", ""):
        author_last = author.split()[-1].strip()
        if len(author_last) > 2:
            candidates.insert(1, f"{base.replace(' ', '_')}_({author_last}_book)")

    for page_title in candidates:
        try:
            resp = _SESSION.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_title}",
                timeout=10,
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError):
            continue

        if data.get("type") == "disambiguation":
            continue

        extract = data.get("extract", "")
        if extract and len(extract) > 50:
            if _is_non_english(extract):
                continue
            return extract.strip()

    return None


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def _parse_book_titles(path: Path) -> list[dict]:
    """Parse pipe-delimited book_titles.txt into list of dicts."""
    books = []
    for line in path.read_text().strip().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2:
            books.append({
                "title": parts[0],
                "author": parts[1] if len(parts) > 1 else None,
                "category": parts[2] if len(parts) > 2 else None,
            })
    return books


def fetch_abstracts(
    books: list[dict],
    verbose: bool = True,
) -> list[dict]:
    """Fetch abstracts for a list of books using 3-source fallback."""
    results = []
    total = len(books)

    for i, book in enumerate(books):
        title = book["title"]
        author = book.get("author")

        if verbose:
            print(f"[{i+1}/{total}] {title}...", end=" ", flush=True)

        abstract = None
        source = None

        # Source 1: Open Library
        abstract = _fetch_open_library(title, author)
        if abstract:
            source = "open_library"
        else:
            time.sleep(DELAY)

        # Source 2: Google Books
        if not abstract:
            abstract = _fetch_google_books(title, author)
            if abstract:
                source = "google_books"
            else:
                time.sleep(DELAY)

        # Source 3: Wikipedia
        if not abstract:
            abstract = _fetch_wikipedia(title, author)
            if abstract:
                source = "wikipedia"

        # Source 4: Retry all sources with cleaned title variants
        if not abstract:
            for variant in _clean_title_variants(title):
                for try_author in [author, None]:
                    time.sleep(DELAY)
                    abstract = _fetch_open_library(variant, try_author)
                    if abstract:
                        source = f"open_library (cleaned: {variant})"
                        break
                    time.sleep(DELAY)
                    abstract = _fetch_google_books(variant, try_author)
                    if abstract:
                        source = f"google_books (cleaned: {variant})"
                        break
                    abstract = _fetch_wikipedia(variant, try_author)
                    if abstract:
                        source = f"wikipedia (cleaned: {variant})"
                        break
                if abstract:
                    break

        if verbose:
            status = f"[{source}] {len(abstract)} chars" if abstract else "NO ABSTRACT"
            print(status)

        results.append({
            "title": title,
            "author": author,
            "category": book.get("category"),
            "abstract": abstract,
            "abstract_source": source,
        })

        time.sleep(DELAY)

    found = sum(1 for r in results if r["abstract"])
    if verbose:
        print(f"\nDone: {found}/{total} books have abstracts ({found/total*100:.0f}%)")

    return results


def main():
    parser = argparse.ArgumentParser(description="Fetch book abstracts from free APIs")
    parser.add_argument(
        "--input", "-i",
        default="data/output/book_titles.txt",
        help="Path to pipe-delimited book titles file",
    )
    parser.add_argument(
        "--output", "-o",
        default="data/output/book_abstracts.json",
        help="Path to write JSON output",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: {input_path} not found")
        return

    books = _parse_book_titles(input_path)
    print(f"Loaded {len(books)} books from {input_path}\n")

    results = fetch_abstracts(books)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
