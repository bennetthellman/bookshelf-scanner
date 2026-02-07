"""Validate LLM-resolved books against OCR text evidence.

Checks that distinctive title/author words actually appear in the raw OCR
output, with stricter per-frame co-occurrence validation for books found
only in the consolidated (all-frames-merged) LLM pass.
"""
from __future__ import annotations

import re
from collections import defaultdict

from src.models import Book, ConfidenceLevel, DetectionSource, RawTextExtraction


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


_STOP_WORDS = frozenset({
    "the", "of", "and", "for", "with", "from", "that", "this", "into",
    "about", "their", "your", "what", "when", "where", "which", "will",
    "how", "why", "who", "being", "been", "have", "has", "had", "does",
    "did", "but", "not", "they", "them", "than", "then", "some", "other",
    "every", "each", "more", "most", "over", "under", "between", "through",
    "after", "before", "during", "without", "within", "along", "toward",
    "upon", "against", "across", "beyond",
})


def _has_anchor_words(
    ocr_text: str,
    title: str,
    author: str | None = None,
    min_word_len: int = 4,
    strict: bool = False,
) -> bool:
    """Check that distinctive title words appear in the OCR text.

    When strict=False (per-frame books):
    - One distinctive word of 6+ chars matching, OR
    - Two or more distinctive words of 4+ chars matching, OR
    - Short titles (1-2 distinctive words): one match of 5+ chars, OR
    - Author surname (5+ chars) in OCR + any title word match

    When strict=True (consolidated-pass books):
    - Two distinctive words of 5+ chars each, OR
    - One word of 7+ chars + author surname in OCR

    Uses exact substring matching (case-insensitive).
    """
    ocr_lower = ocr_text.lower()
    title_words = _normalize(title).split()

    distinctive = [tw for tw in title_words if len(tw) >= min_word_len and tw not in _STOP_WORDS]
    matches = [tw for tw in distinctive if tw in ocr_lower]

    if strict:
        # Stricter rules for consolidated-pass books
        long_matches = [m for m in matches if len(m) >= 5]
        if len(long_matches) >= 2:
            return True
        if any(len(m) >= 7 for m in matches) and author:
            author_words = _normalize(author).split()
            if any(len(aw) >= 5 and aw not in _STOP_WORDS and aw in ocr_lower for aw in author_words):
                return True
        return False

    # Author name in OCR + any title word match is a strong signal
    if author and matches:
        author_words = _normalize(author).split()
        if any(len(aw) >= 5 and aw not in _STOP_WORDS and aw in ocr_lower for aw in author_words):
            return True

    if not matches:
        return False

    # Short titles (1-2 distinctive words): one match of 5+ chars suffices
    if len(distinctive) <= 2 and any(len(m) >= 5 for m in matches):
        return True

    # One long distinctive word (6+ chars) is sufficient
    if any(len(m) >= 6 for m in matches):
        return True

    # Otherwise need 2+ shorter matches
    return len(matches) >= 2


def _has_frame_cooccurrence(
    title: str,
    author: str | None,
    frame_words: dict[int, set[str]],
    window: int = 5,
) -> bool:
    """Check if distinctive title words co-occur in nearby frames.

    For consolidated-pass books, ensures the LLM didn't combine words
    from unrelated books. Requires:
    - 2+ distinctive title words in same/nearby frames, OR
    - 1 distinctive word (6+ chars) + author surname in nearby frames
    """
    title_words = _normalize(title).split()
    distinctive = [tw for tw in title_words if len(tw) >= 4 and tw not in _STOP_WORDS]
    if not distinctive:
        return False

    sorted_frames = sorted(frame_words.keys())
    if not sorted_frames:
        return False
    frame_to_pos = {fi: pos for pos, fi in enumerate(sorted_frames)}

    # For each frame, check if distinctive words co-occur nearby
    for frame_idx in sorted_frames:
        words_lower = {w.lower() for w in frame_words[frame_idx]}
        matches_in_frame = [dw for dw in distinctive if dw in words_lower]

        if not matches_in_frame:
            continue

        # Collect words from nearby frames (±window positions)
        pos = frame_to_pos[frame_idx]
        lo = max(0, pos - window)
        hi = min(len(sorted_frames) - 1, pos + window)
        nearby_words: set[str] = set()
        for p in range(lo, hi + 1):
            nearby_words.update(w.lower() for w in frame_words[sorted_frames[p]])

        nearby_matches = [dw for dw in distinctive if dw in nearby_words]

        # 2+ distinctive title words co-occur in this frame neighborhood
        if len(nearby_matches) >= 2:
            return True

        # 1 long distinctive word + author surname nearby
        if any(len(m) >= 6 for m in nearby_matches) and author:
            author_words = _normalize(author).split()
            if any(
                len(aw) >= 5 and aw not in _STOP_WORDS and aw in nearby_words
                for aw in author_words
            ):
                return True

    return False


def validate_resolution(
    books: list[Book],
    extractions: list[RawTextExtraction] | None = None,
) -> list[Book]:
    """Filter out books whose resolved title has no anchor word in the OCR text.

    A book passes validation only if at least one significant word (4+ chars)
    from the resolved title appears as an exact substring in the raw OCR text.
    This catches LLM hallucinations while allowing partial OCR matches.

    For consolidated-pass books, additionally requires per-frame co-occurrence
    to prevent false positives from cross-book word mixing.
    """
    # Build per-frame word sets for co-occurrence checking
    frame_words: dict[int, set[str]] = defaultdict(set)
    if extractions:
        for ext in extractions:
            frame_words[ext.frame_index].update(ext.text.split())

    validated = []
    for book in books:
        if not book.raw_texts:
            validated.append(book)
            continue

        # Standard anchor word validation (strict for consolidated-pass books)
        is_consolidated = book.detection_source == DetectionSource.CONSOLIDATED
        if not any(
            _has_anchor_words(raw, book.title, book.author, strict=is_consolidated)
            for raw in book.raw_texts
        ):
            continue

        # Additional co-occurrence check for consolidated-pass books
        if is_consolidated and frame_words:
            if not _has_frame_cooccurrence(book.title, book.author, frame_words, window=5):
                continue

        validated.append(book)

    return validated
