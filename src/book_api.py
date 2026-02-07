"""Validate detected books against the Open Library API.

Queries Open Library to confirm that LLM-resolved titles correspond to real
published books.  Uses fuzzy title matching and author verification to filter
out hallucinated titles while preserving legitimate detections.
"""
from __future__ import annotations

import time

import requests

from src.models import Book


def _title_closeness(query: str, doc_title: str) -> float:
    """Score how closely a doc title matches the query. Higher = better."""
    q, d = query.lower(), doc_title.lower()
    if q == d:
        return 1.0
    # Prefer shorter doc titles that still contain the query (closer to exact)
    return min(len(q), len(d)) / max(len(q), len(d))


def _query_open_library(title: str, author: str | None = None) -> dict | None:
    """Query Open Library search API. Returns best matching result or None."""
    try:
        resp = requests.get(
            "https://openlibrary.org/search.json",
            params={"title": title, "limit": 5},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    if not data.get("docs"):
        return None

    # Collect title-matching results with closeness scores
    query_lower = title.lower()
    title_matches = []
    for doc in data["docs"]:
        doc_title = doc.get("title", "").lower()
        if query_lower in doc_title or doc_title in query_lower:
            title_matches.append(doc)

    if not title_matches:
        return None

    # Sort by title closeness (prefer exact or near-exact matches)
    title_matches.sort(
        key=lambda d: _title_closeness(query_lower, d.get("title", "")),
        reverse=True,
    )

    # If we have an author hint, prefer results where the author matches
    if author:
        author_lower = author.lower()
        for doc in title_matches:
            doc_authors = doc.get("author_name", [])
            for da in doc_authors:
                if da.lower() in author_lower or author_lower in da.lower():
                    return doc

    return title_matches[0]


def _search_book(title: str, author: str | None) -> dict | None:
    """Try progressively simpler queries to find a book."""
    # Try 1: full title
    result = _query_open_library(title, author)
    if result:
        return result

    # Try 2: title without subtitle (before colon)
    base_title = title.split(":")[0].strip()
    if base_title != title:
        result = _query_open_library(base_title, author)
        if result:
            return result

    # Try 3: just the first few significant words
    words = [w for w in base_title.split() if len(w) >= 3]
    if len(words) >= 2:
        short = " ".join(words[:4])
        if short != base_title:
            result = _query_open_library(short, author)
            if result:
                return result

    return None


def _clean_author(author: str) -> str:
    """Remove translators, narrators, editors from the author field.

    Keeps only the primary author. Handles cases like:
    - "Richard Dawkins, Lalla Ward Richard Dawkins" → "Richard Dawkins"
    - "Nassim Nicholas Taleb, Genís Sánchez Barberán" → "Nassim Nicholas Taleb"
    - "Mark Twain, John D. Seelye" → "Mark Twain"
    - "Alfred Lansing, Elena Grau" → "Alfred Lansing"
    """
    if not author:
        return author

    parts = [p.strip() for p in author.split(",")]
    if len(parts) <= 1:
        return author

    # Remove exact duplicates (case-insensitive)
    unique = []
    seen = set()
    for part in parts:
        norm = part.lower().strip()
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(part)

    if len(unique) == 1:
        return unique[0]

    # Check if second part is a substring/duplicate of first (e.g., "Richard Dawkins, Lalla Ward Richard Dawkins")
    first_words = set(unique[0].lower().split())
    for other in unique[1:]:
        other_words = set(other.lower().split())
        # If first author's words are a subset of or overlap heavily with another entry, just keep first
        overlap = first_words & other_words
        if len(overlap) >= len(first_words) * 0.5:
            return unique[0]

    # Default: keep only the first author (primary author)
    return unique[0]


def validate_books_exist(books: list[Book], delay: float = 0.3) -> list[Book]:
    """Keep only books that exist in Open Library.

    Also corrects the author from the API when available.
    """
    validated = []
    for book in books:
        result = _search_book(book.title, book.author)

        if result is None:
            continue

        api_authors = result.get("author_name")
        if api_authors:
            # Use only the primary author from API
            primary_api_author = api_authors[0]

            if not book.author:
                book.author = primary_api_author
            else:
                api_title = result.get("title", "").lower()
                book_lower = book.title.lower()

                # Check if existing author surname matches API author
                existing_surname = book.author.split()[-1].lower() if book.author.split() else ""
                api_surname = primary_api_author.split()[-1].lower() if primary_api_author.split() else ""

                title_close = (
                    _title_closeness(book_lower, api_title) > 0.6
                    or api_title in book_lower
                    or book_lower in api_title
                )

                surnames_match = existing_surname == api_surname and len(existing_surname) >= 3

                # Only update author if:
                # 1. Title is a very close match (>0.8) — trust the API author, OR
                # 2. Surnames match (same person, better formatted), OR
                # 3. Title is a close match AND existing author looks unreliable (single word)
                existing_name_words = [w for w in book.author.split() if len(w) >= 2]
                author_looks_reliable = len(existing_name_words) >= 2
                title_very_close = _title_closeness(book_lower, api_title) > 0.8

                if title_very_close:
                    book.author = primary_api_author
                elif surnames_match:
                    book.author = primary_api_author
                elif title_close and not author_looks_reliable:
                    book.author = primary_api_author

        # Always clean the author field
        book.author = _clean_author(book.author)

        validated.append(book)
        time.sleep(delay)

    return validated
