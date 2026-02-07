"""Deduplicate resolved book titles using multiple similarity heuristics.

Handles common OCR/LLM duplicates: subtitle variants, subtitle-only matches,
edition suffixes, base-title containment, and subset-based merges.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from src.models import Book, ConfidenceLevel

_CONFIDENCE_RANK = {ConfidenceLevel.HIGH: 3, ConfidenceLevel.MEDIUM: 2, ConfidenceLevel.LOW: 1}

_STOP_WORDS = frozenset({
    "the", "of", "and", "for", "with", "from", "that", "this", "into",
    "about", "their", "your", "what", "when", "where", "which", "will",
    "how", "why", "who", "but", "not", "they", "them", "than", "then",
    "some", "other", "every", "each", "more", "most", "over", "under",
})


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def _merge(books: list[Book]) -> Book:
    """Merge a group of duplicate Book detections into one."""
    best = max(books, key=lambda b: _CONFIDENCE_RANK.get(b.confidence, 0))
    all_frames: list[int] = []
    all_raw: list[str] = []
    for b in books:
        all_frames.extend(b.detected_in_frames)
        all_raw.extend(b.raw_texts)
    return Book(
        title=best.title,
        author=best.author,
        confidence=best.confidence,
        raw_texts=list(dict.fromkeys(all_raw)),  # dedupe preserving order
        detected_in_frames=sorted(set(all_frames)),
        resolution_reasoning=best.resolution_reasoning,
    )


def deduplicate(books: list[Book], similarity_threshold: float = 0.85) -> list[Book]:
    """Merge duplicate book detections.

    Two books are considered duplicates when:
    - Normalised titles match exactly, OR
    - Title similarity > threshold, OR
    - Same author AND title word overlap > 50 %
    """
    if not books:
        return []

    groups: list[list[Book]] = []

    for book in books:
        merged = False
        norm = _normalize(book.title)
        for group in groups:
            rep = group[0]
            rep_norm = _normalize(rep.title)

            # Exact normalised match
            if norm == rep_norm:
                group.append(book)
                merged = True
                break

            # One title is a prefix/substring of the other (e.g. "Misbehaving" vs "Misbehaving: The Making of...")
            if norm in rep_norm or rep_norm in norm:
                group.append(book)
                merged = True
                break

            # Same base title before colon/subtitle (e.g. "Moonwalking with Einstein: ..." variants)
            book_base = _normalize(book.title.split(":")[0])
            rep_base = _normalize(rep.title.split(":")[0])
            if len(book_base) >= 6 and book_base == rep_base:
                group.append(book)
                merged = True
                break

            # Fuzzy title match
            if _similarity(book.title, rep.title) >= similarity_threshold:
                group.append(book)
                merged = True
                break

            # Same author + title word overlap
            if book.author and rep.author and _normalize(book.author) == _normalize(rep.author):
                words_a = set(norm.split())
                words_b = set(rep_norm.split())
                if words_a and words_b:
                    overlap = len(words_a & words_b) / max(len(words_a), len(words_b))
                    if overlap > 0.5:
                        group.append(book)
                        merged = True
                        break

            # One title's distinctive words are a subset of the other's
            # Catches merged titles like "Joy of X & Infinite Powers..." vs "Infinite Powers"
            dist_a = {w for w in norm.split() if len(w) >= 5 and w not in _STOP_WORDS}
            dist_b = {w for w in rep_norm.split() if len(w) >= 5 and w not in _STOP_WORDS}
            if dist_a and dist_b and len(dist_a) >= 2 and len(dist_b) >= 2:
                if dist_a.issubset(dist_b) or dist_b.issubset(dist_a):
                    group.append(book)
                    merged = True
                    break

        if not merged:
            groups.append([book])

    return [_merge(g) for g in groups]
