from __future__ import annotations

import json
import re

import ollama

from src.models import Book, ConfidenceLevel, DetectionSource, RawTextExtraction

RESOLVE_PROMPT = """\
You are a book identification expert. Below are groups of words extracted via OCR \
from photos of a bookshelf. Each group contains words visible in one photo and may \
include fragments from MULTIPLE book spines. Words may be partial or have OCR errors.

Identify every **real, published book** you can recognise from the words. \
These are from a popular non-fiction collection (economics, psychology, history, \
science, philosophy, behavioral science, military, fiction, etc.).

STRATEGY — follow this approach:
1. First scan for AUTHOR SURNAMES (e.g. Sagan, Dawkins, Kahneman, Gladwell, Harari, \
Thaler, Cialdini, Bryson, Tyson, Greene, Strogatz, Tegmark, Hofstadter, Sapolsky, \
Grant, Silver, Deutsch, Ellenberg, Taleb, Gleick, Duhigg, Pressfield, Collins, \
Aral, McMaster, Shaara, Darack, Shetterly, Tolkien, Bloom, Suleyman, Twain, Fick). \
Author names are strong anchors.
2. Then look for DISTINCTIVE TITLE WORDS near those author names (e.g. "selfish" + \
"gene" = The Selfish Gene by Dawkins, "cosmos" + "sagan" = Cosmos by Carl Sagan).
3. Also look for multi-word title fragments even without author names (e.g. \
"moonwalking" = Moonwalking with Einstein, "misbehaving" = Misbehaving by Thaler).

AVOID THESE MISTAKES:
- Do NOT combine words from different book spines into one title. \
For example, "GENE UNIVERSE BRAIN" are from three different books, \
not one book called "Gene Universe Brain".
- Do NOT return books from only common words like "THE", "OF", "AND", "PROJECT", "THEORY".
- Do NOT guess generic titles without an author anchor. "Quantum Mechanics" could be \
dozens of books — skip it unless you see a specific author.
- Do NOT invent subtitles. Use the exact published title or just the main title.
- Do NOT return single-word titles (e.g., "Supremacy", "Feudalism", "Endurance") unless \
you see the FULL published title or the author surname is clearly visible nearby.
- If you see a truncated word (e.g., "feudal" from "Technofeudalism"), use the CORRECT \
full title, not a shortened version.

CONFIDENCE CALIBRATION:
- "high": Author surname + 2+ distinctive title words, OR full title clearly visible
- "medium": Author surname + 1 distinctive title word, OR 2+ distinctive title words
- "low": Only use if 80%+ sure. A single word alone is NOT enough for even "low" confidence.

RULES:
- Only return books you are CONFIDENT actually exist as published works.
- The book title or author name MUST have clear evidence in the OCR words.
- Do NOT combine words from different books into one invented title.
- Return each book ONCE even if words appear in multiple groups.
- Prefer skipping a book over guessing wrong.
- Use the EXACT real published title. Do NOT invent or modify subtitles.

Word groups (one per line, prefixed with group index):
{snippets}

Return ONLY a JSON array (no markdown fences). Each element:
{{"group": 0, "title": "Full Book Title", "author": "Author Name", \
"confidence": "high", "matching_words": "SELFISH, GENE, DAWKINS"}}

confidence must be "high", "medium", or "low"."""


def _extract_json_array(text: str) -> list[dict]:
    """Best-effort extraction of a JSON array from LLM output."""
    # Strip markdown fences
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # Try direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: find first [ ... ] block
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return []


def _parse_llm_results(
    results: list[dict],
    batch: list[RawTextExtraction],
    books: list[Book],
    fallback_text: str | None = None,
    detection_source: DetectionSource = DetectionSource.PER_FRAME,
) -> None:
    """Parse LLM JSON results into Book objects, appending to books list."""
    for item in results:
        title = item.get("title", "")
        if not title:
            continue

        # Clean up likely-invented subtitles
        if ":" in title:
            base, subtitle = title.split(":", 1)
            subtitle = subtitle.strip()
            generic_subs = [
                "a guide", "a novel", "a story", "a book", "a history",
                "an introduction", "the story of", "a memoir", "how to",
            ]
            # Remove generic/invented subtitles
            if any(subtitle.lower().startswith(g) for g in generic_subs):
                title = base.strip()
            # Remove suspiciously long subtitles (>80 chars likely contaminated)
            elif len(subtitle) > 80:
                title = base.strip()

        conf_str = item.get("confidence", "low")
        if conf_str not in ("high", "medium", "low"):
            conf_str = "low"

        # Determine source text for this book
        if fallback_text is not None:
            # Consolidated pass — no per-frame mapping
            source_text = fallback_text
            frame_idx = -1
        else:
            # Per-frame pass — map to specific extraction
            idx = item.get("group", item.get("index", -1))
            if not isinstance(idx, int) or idx < 0 or idx >= len(batch):
                continue
            source_text = batch[idx].text
            frame_idx = batch[idx].frame_index

        books.append(
            Book(
                title=title,
                author=item.get("author"),
                confidence=ConfidenceLevel(conf_str),
                raw_texts=[source_text],
                detected_in_frames=[frame_idx],
                resolution_reasoning=item.get("matching_words", item.get("reasoning")),
                detection_source=detection_source,
            )
        )


def resolve_titles(
    extractions: list[RawTextExtraction],
    model: str = "mistral",
    host: str = "http://localhost:11434",
    batch_size: int = 10,
    num_passes: int = 2,
) -> list[Book]:
    """Resolve raw OCR text into identified books using a local Ollama model.

    Runs multiple passes with varying temperatures to overcome LLM non-determinism,
    plus one consolidated pass with all unique words across all frames.
    """
    if not extractions:
        return []

    client = ollama.Client(host=host)
    books: list[Book] = []
    # Progressive temperature: low for safe matches, higher for harder cases
    if num_passes == 1:
        temperatures = [0.2]
    elif num_passes == 2:
        temperatures = [0.1, 0.4]
    elif num_passes == 3:
        temperatures = [0.1, 0.3, 0.6]
    elif num_passes == 4:
        temperatures = [0.1, 0.2, 0.4, 0.6]
    else:
        temperatures = [0.1, 0.2, 0.3, 0.5, 0.6][:num_passes]

    # --- Per-frame passes with varying temperatures ---
    for temp in temperatures:
        for start in range(0, len(extractions), batch_size):
            batch = extractions[start : start + batch_size]
            snippets = "\n".join(f"[{i}] {ext.text}" for i, ext in enumerate(batch))

            try:
                response = client.chat(
                    model=model,
                    messages=[{"role": "user", "content": RESOLVE_PROMPT.format(snippets=snippets)}],
                    options={"temperature": temp, "num_predict": 4096},
                )
            except Exception:
                continue

            try:
                raw_text = response["message"]["content"] or ""
            except (KeyError, TypeError, AttributeError):
                raw_text = ""
            if not raw_text:
                continue

            _parse_llm_results(_extract_json_array(raw_text), batch, books)

    # --- Consolidated pass: spatially-clustered word groups ---
    # Instead of alphabetically sorting all words (which destroys spatial context),
    # group words from nearby frames together to preserve bookshelf locality.
    sorted_exts = sorted(extractions, key=lambda e: e.frame_index)
    cluster_size = max(5, len(sorted_exts) // 4)  # ~4 spatial clusters
    clusters: list[str] = []
    for i in range(0, len(sorted_exts), cluster_size):
        cluster_exts = sorted_exts[i : i + cluster_size]
        cluster_words: set[str] = set()
        for ext in cluster_exts:
            cluster_words.update(ext.text.split())
        if len(cluster_words) > 5:
            clusters.append(" ".join(sorted(cluster_words)))

    if clusters:
        consolidated_snippets = "\n".join(f"[{i}] {c}" for i, c in enumerate(clusters))
        consolidated_text = " ".join(clusters)

        try:
            response = client.chat(
                model=model,
                messages=[{"role": "user", "content": RESOLVE_PROMPT.format(snippets=consolidated_snippets)}],
                options={"temperature": 0.1, "num_predict": 4096},
            )
            try:
                raw_text = response["message"]["content"] or ""
            except (KeyError, TypeError, AttributeError):
                raw_text = ""
            if raw_text:
                _parse_llm_results(
                    _extract_json_array(raw_text), [], books,
                    fallback_text=consolidated_text,
                    detection_source=DetectionSource.CONSOLIDATED,
                )
        except Exception:
            pass

    return books
