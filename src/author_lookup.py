"""Deterministic author-based book lookup using Open Library API."""
from __future__ import annotations

import re
import time
from collections import defaultdict

import requests

from src.models import Book, ConfidenceLevel, DetectionSource, RawTextExtraction

# Known popular non-fiction author surnames → full names.
KNOWN_AUTHORS: dict[str, str] = {
    "sapolsky": "Robert Sapolsky",
    "dawkins": "Richard Dawkins",
    "sagan": "Carl Sagan",
    "tegmark": "Max Tegmark",
    "strogatz": "Steven Strogatz",
    "ellenberg": "Jordan Ellenberg",
    "bryson": "Bill Bryson",
    "tyson": "Neil deGrasse Tyson",
    "harari": "Yuval Noah Harari",
    "kahneman": "Daniel Kahneman",
    "thaler": "Richard Thaler",
    "cialdini": "Robert Cialdini",
    "gladwell": "Malcolm Gladwell",
    "pinker": "Steven Pinker",
    "greene": "Brian Greene",
    "hofstadter": "Douglas Hofstadter",
    "silver": "Nate Silver",
    "deutsch": "David Deutsch",
    "grant": "Adam Grant",
    "taleb": "Nassim Nicholas Taleb",
    "levitt": "Steven Levitt",
    "ariely": "Dan Ariely",
    "foer": "Joshua Foer",
    "kauffman": "Stuart Kauffman",
    "penrose": "Roger Penrose",
    "diamond": "Jared Diamond",
    "shermer": "Michael Shermer",
    "ridley": "Matt Ridley",
    "sunstein": "Cass Sunstein",
    "lewis": "Michael Lewis",
    "duhigg": "Charles Duhigg",
    "haidt": "Jonathan Haidt",
    "mukherjee": "Siddhartha Mukherjee",
    "rovelli": "Carlo Rovelli",
    "feynman": "Richard Feynman",
    "hawking": "Stephen Hawking",
    "wolfram": "Stephen Wolfram",
    "epstein": "David Epstein",
    "newport": "Cal Newport",
    "cowen": "Tyler Cowen",
    "gleick": "James Gleick",
    "norman": "Don Norman",
    "pressfield": "Steven Pressfield",
    "shaara": "Michael Shaara",
    "darack": "Ed Darack",
    "shetterly": "Margot Lee Shetterly",
    "tolkien": "J.R.R. Tolkien",
    "bloom": "Howard Bloom",
    "suleyman": "Mustafa Suleyman",
    "twain": "Mark Twain",
    "fick": "Nathaniel Fick",
    "collins": "Jim Collins",
    "aral": "Sinan Aral",
    "mcmaster": "H.R. McMaster",
    "brusatte": "Steve Brusatte",
    "schwarzman": "Stephen Schwarzman",
    "weir": "Andy Weir",
    "parker": "Matt Parker",
    "grann": "David Grann",
    "clarke": "Arthur C. Clarke",
    "berman": "Eli Berman",
    "sowell": "Thomas Sowell",
    "greene": "Robert Greene",
    "clear": "James Clear",
}

# Words too common to serve as distinctive title evidence.
_STOP_WORDS = frozenset({
    "the", "of", "and", "for", "with", "from", "that", "this", "into",
    "about", "their", "your", "what", "when", "where", "which", "will",
    "how", "why", "who", "being", "been", "have", "has", "had", "does",
    "did", "but", "not", "they", "them", "than", "then", "some", "other",
    "every", "each", "more", "most", "over", "under", "between", "through",
    "after", "before", "during", "without", "within", "along", "toward",
    "upon", "against", "across", "beyond",
    # Common subtitle/filler words
    "brief", "history", "making", "new", "world", "story", "power",
    "best", "worst", "people", "things", "everything", "nothing",
    # Words too generic in science/nonfiction context
    "brain", "mind", "gene", "genes",
    # Words shared across many science book titles (cause cross-book matching)
    "universe", "science", "theory", "time", "life", "human", "nature",
})


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _get_title_distinctive_words(
    title: str, author_name: str, min_word_len: int = 4,
) -> list[str]:
    """Return distinctive title words, excluding author name parts and stop words."""
    title_words = _normalize(title).split()
    author_parts = set(_normalize(author_name).split())
    return [
        w for w in title_words
        if len(w) >= min_word_len and w not in _STOP_WORDS and w not in author_parts
    ]


def _has_frame_cooccurrence(
    surname: str,
    distinctive_words: list[str],
    frame_words: dict[int, set[str]],
    window: int = 5,
) -> list[str]:
    """Check if author surname and title words co-occur in nearby frames.

    Uses positional windowing: ±window positions in sorted frame order,
    not absolute index difference (frame indices can be sparse).

    Returns the list of matching title words found near author frames,
    or empty list if no co-occurrence found.
    """
    sorted_frames = sorted(frame_words.keys())
    frame_to_pos = {fi: pos for pos, fi in enumerate(sorted_frames)}

    # Find frames containing the author surname
    author_frames = [fi for fi, words in frame_words.items() if surname in words]
    if not author_frames:
        # Also check OCR variants (1-char difference at end)
        for fi, words in frame_words.items():
            for w in words:
                if len(w) >= 5 and len(surname) >= 5:
                    if w[:5] == surname[:5] and abs(len(w) - len(surname)) <= 2:
                        author_frames.append(fi)
                        break
    if not author_frames:
        return []

    # Collect words from frames near the author (±window positions)
    nearby_words: set[str] = set()
    for af in author_frames:
        af_pos = frame_to_pos[af]
        lo = max(0, af_pos - window)
        hi = min(len(sorted_frames) - 1, af_pos + window)
        for pos in range(lo, hi + 1):
            nearby_words.update(frame_words[sorted_frames[pos]])

    return [w for w in distinctive_words if w in nearby_words]


def _is_good_match(matches: list[str], distinctive: list[str]) -> bool:
    """Check if the matching words constitute a strong enough signal."""
    if not matches:
        return False
    # Two or more distinctive word matches — strong signal
    if len(matches) >= 2:
        return True
    # One long word (6+ chars) is sufficient when co-occurrence is verified
    if any(len(m) >= 6 for m in matches):
        return True
    # Short title (1-2 distinctive words): one 5+ char match
    if len(distinctive) <= 2 and any(len(m) >= 5 for m in matches):
        return True
    return False


def lookup_books_by_authors(
    extractions: list[RawTextExtraction],
    delay: float = 0.3,
) -> list[Book]:
    """Find books by detecting author names in OCR and querying Open Library.

    Uses per-frame co-occurrence: author surname and distinctive title words
    must appear in the same frame (or within ±3 frames) to count as a match.
    """
    # Build per-frame word sets
    frame_words: dict[int, set[str]] = defaultdict(set)
    all_ocr_lower: set[str] = set()
    for ext in extractions:
        words = {w.lower() for w in ext.text.split()}
        frame_words[ext.frame_index].update(words)
        all_ocr_lower.update(words)

    consolidated_text = " ".join(sorted(all_ocr_lower))

    # Find author surnames present in OCR words
    detected_authors: list[tuple[str, str]] = []
    for surname, full_name in KNOWN_AUTHORS.items():
        if surname in all_ocr_lower:
            detected_authors.append((surname, full_name))
        else:
            for ocr_word in all_ocr_lower:
                if len(ocr_word) >= 5 and len(surname) >= 5:
                    if ocr_word[:5] == surname[:5] and abs(len(ocr_word) - len(surname)) <= 2:
                        detected_authors.append((surname, full_name))
                        break

    if not detected_authors:
        return []

    books: list[Book] = []
    seen_titles: set[str] = set()

    for surname, full_name in detected_authors:
        try:
            resp = requests.get(
                "https://openlibrary.org/search.json",
                params={"author": surname, "limit": 10},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError):
            time.sleep(delay)
            continue

        for doc in data.get("docs", []):
            title = doc.get("title", "")
            if not title:
                continue

            # Verify the returned author matches our expected author (not just surname)
            api_authors = doc.get("author_name", [])
            if api_authors:
                expected_parts = set(full_name.lower().split())
                if not any(
                    len(expected_parts & set(a.lower().replace(",", "").split())) >= 2
                    for a in api_authors
                ):
                    continue

            title_norm = _normalize(title)
            if title_norm in seen_titles:
                continue

            # Get distinctive words, excluding author name parts from title
            distinctive = _get_title_distinctive_words(title, full_name)
            if not distinctive:
                continue

            # Require per-frame co-occurrence of author + title words
            matches = _has_frame_cooccurrence(
                surname, distinctive, frame_words, window=3,
            )

            if _is_good_match(matches, distinctive):
                seen_titles.add(title_norm)
                author_str = ", ".join(api_authors[:2]) if api_authors else full_name

                books.append(
                    Book(
                        title=title,
                        author=author_str,
                        confidence=ConfidenceLevel.MEDIUM,
                        raw_texts=[consolidated_text],
                        detected_in_frames=[-1],
                        resolution_reasoning=f"Author '{surname}' in OCR; title words {matches} (co-occur)",
                        detection_source=DetectionSource.AUTHOR_LOOKUP,
                    )
                )

        time.sleep(delay)

    return books
