"""Categorize detected books using a local Ollama LLM.

Sends book titles (with optional Open Library subject hints) to Ollama in
batches and maps the LLM's free-text categories to a fixed set of canonical
categories.  Includes 20 deterministic post-categorization rules to correct
common LLM mistakes (e.g. fiction authors classified as "Other").
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import ollama

from src.models import Book, BookCategory

CATEGORIES = [
    "Behavioral Economics",
    "Cognitive Science",
    "Neuroscience",
    "Geopolitics",
    "Military History",
    "Anthropology",
    "Statistics",
    "Philosophy",
    "Political Theory",
    "Machine Learning / AI",
    "Evolutionary Biology",
    "Game Theory",
    "Decision Science",
    "Systems Thinking",
    "Physics",
    "Mathematics",
    "Psychology",
    "Linguistics",
    "Economics",
    "History of Science",
    "Sociology",
    "Biography / Memoir",
    "Computer Science",
    "Biology",
    "History",
    "Business / Management",
    "Self-Help / Productivity",
    "Fiction",
    "Other",
]

CATEGORIZE_PROMPT = """\
You are a librarian specialising in niche academic categorisation. \
Categorise each book below into the most specific topic area possible.

CRITICAL: NEVER use "Other" if ANY category could plausibly fit. \
Every well-known book belongs in a real category. "Other" is ONLY for \
extremely obscure or unclassifiable works.

CATEGORIZATION RULES:
- "Biography / Memoir" — first-person accounts, leadership memoirs, life stories (Obama, Krakauer, Isaacson bios)
- "Self-Help / Productivity" — practical advice books (habits, communication, mindset, personal development)
- "Behavioral Economics" — academic research on decision-making and biases (Kahneman, Ariely, Thaler)
- "Machine Learning / AI" — ONLY books specifically about AI/ML technology
- "Sociology" — books about society, social networks, culture, human behavior at scale
- "Cognitive Science" — design thinking, memory, human cognition (Norman, Foer)
- "Psychology" — academic psychology, motivation, personality
- "Geopolitics" — international relations, great power competition, geographic strategy
- "Mathematics" — math humor, mathematical thinking, number theory (Parker, Ellenberg, Strogatz)
- "Philosophy" — Enlightenment, reason, progress, big ideas (Pinker's Enlightenment Now, Thoreau, Paine)
- "Political Theory" — political philosophy, governance, social justice (Sowell, Tocqueville, Hayek)
- "Business / Management" — entrepreneurship, company building, product development (Fadell, Collins, Stone)

EXAMPLES:
- "Atomic Habits by James Clear" → "Self-Help / Productivity"
- "The Hype Machine by Sinan Aral" → "Sociology"
- "An Immense World by Ed Yong" → "Biology"
- "Behave by Robert Sapolsky" → "Neuroscience"
- "Chaos: Making a New Science by James Gleick" → "Physics"
- "Tom Sawyer by Mark Twain" → "Fiction"
- "2001: A Space Odyssey by Arthur C. Clarke" → "Fiction"
- "Into the Wild by Jon Krakauer" → "Biography / Memoir" (NOT Other)
- "A Promised Land by Barack Obama" → "Biography / Memoir" (NOT Other)
- "The Design of Everyday Things by Don Norman" → "Cognitive Science" (NOT Other)
- "Humble Pi by Matt Parker" → "Mathematics" (math humor, NOT Physics)
- "Enlightenment Now by Steven Pinker" → "Philosophy" (NOT Economics)
- "Chip War by Chris Miller" → "Geopolitics" (NOT Military History)
- "Leadership by Henry Kissinger" → "Geopolitics" (NOT Other)
- "Build by Tony Fadell" → "Business / Management" (NOT Computer Science)
- "The Catalyst by Jonah Berger" → "Psychology" (NOT Other)
- "21 Lessons for the 21st Century by Yuval Noah Harari" → "Sociology" (NOT History of Science)

Books (one per line, prefixed with index):
{book_list}

Available categories:
{categories}

Return ONLY a JSON array (no markdown fences, no explanation). Each element:
{{"index": 0, "primary_category": "Category", "secondary_categories": ["Cat2"], "confidence": 0.9, "reasoning": "..."}}

Prefer niche categories over broad ones. NEVER use "Other" for well-known books."""


def _validate_category(title: str, author: str | None, primary: str, secondary: list[str]) -> tuple[str, list[str]]:
    """Apply deterministic post-categorization validation rules."""
    title_lower = title.lower()
    author_lower = (author or "").lower()

    # Behavioral Economics authors who should stay in that category
    behavioral_econ_authors = ["kahneman", "ariely", "thaler", "cialdini"]
    is_behavioral_econ_author = any(a in author_lower for a in behavioral_econ_authors)

    # Rule 1: Productivity keywords misclassified as Behavioral Economics/Philosophy/Psychology/Other
    productivity_keywords = ["habit", "atomic", "power", "laws of power", "supercommunicator", "communicat"]
    has_productivity_keyword = any(kw in title_lower for kw in productivity_keywords)
    wrong_productivity_category = primary in ["Behavioral Economics", "Philosophy", "Psychology", "Other"]

    if has_productivity_keyword and wrong_productivity_category and not is_behavioral_econ_author:
        primary = "Self-Help / Productivity"

    # Rule 2: Social media keywords misclassified as Machine Learning / AI
    social_keywords = ["social", "hype", "network", "media", "viral"]
    has_social_keyword = any(kw in title_lower for kw in social_keywords)
    ai_exception_keywords = ["algorithm", "artificial intelligence", "machine learning"]
    has_ai_exception = any(kw in title_lower for kw in ai_exception_keywords)

    if has_social_keyword and primary == "Machine Learning / AI" and not has_ai_exception:
        primary = "Sociology"

    # Rule 3: Animal/sensory keywords misclassified as Neuroscience
    animal_keywords = ["animal", "immense world", "sensory"]
    has_animal_keyword = any(kw in title_lower for kw in animal_keywords)
    brain_keywords = ["brain", "human"]
    has_brain_keyword = any(kw in title_lower for kw in brain_keywords)

    if has_animal_keyword and primary == "Neuroscience" and not has_brain_keyword:
        primary = "Biology"

    # Rule 4: Historical books misclassified as Biology/Science
    historical_keywords = ["hidden figures", "space race", "civil rights"]
    has_historical_keyword = any(kw in title_lower for kw in historical_keywords)
    wrong_history_category = primary in ["Biology", "Neuroscience", "Physics", "History of Science"]

    if has_historical_keyword and wrong_history_category:
        primary = "History"

    # Rule 5: AI/technology books misclassified as Sociology/Philosophy/History
    ai_title_keywords = ["coming wave", "superintelligence", "deep learning", "artificial intelligence", "life 3.0"]
    ai_authors = ["suleyman", "bostrom", "tegmark"]
    has_ai_title = any(kw in title_lower for kw in ai_title_keywords)
    has_ai_author = any(a in author_lower for a in ai_authors)
    wrong_ai_category = primary in ["Sociology", "Philosophy", "History"]

    if (has_ai_title or has_ai_author) and wrong_ai_category:
        primary = "Machine Learning / AI"

    # Rule 6: Business/product books misclassified as Machine Learning / AI
    business_authors = ["fadell", "thiel", "ries", "blank"]
    has_business_author = any(a in author_lower for a in business_authors)

    if has_business_author and primary == "Machine Learning / AI":
        primary = "Business / Management"

    # Rule 7: Classic fiction authors miscategorized as Other
    fiction_authors = ["twain", "tolkien", "weir", "pressfield", "clarke", "asimov", "bradbury", "verne"]
    has_fiction_author = any(a in author_lower for a in fiction_authors)
    fiction_keywords = ["novel", "odyssey", "sawyer", "hobbit", "rings", "martian", "gates of fire"]
    has_fiction_keyword = any(kw in title_lower for kw in fiction_keywords)

    if (has_fiction_author or has_fiction_keyword) and primary == "Other":
        primary = "Fiction"

    # Rule 8: Paleontology/dinosaur books miscategorized as Other
    paleo_keywords = ["dinosaur", "fossil", "paleontol", "extinct"]
    has_paleo_keyword = any(kw in title_lower for kw in paleo_keywords)

    if has_paleo_keyword and primary in ["Other", "History"]:
        primary = "Biology"

    # Rule 9: Chaos/complexity theory miscategorized as Other
    chaos_keywords = ["chaos", "complexity", "emergence", "fractal"]
    has_chaos_keyword = any(kw in title_lower for kw in chaos_keywords)
    chaos_authors = ["gleick", "mitchell", "kauffman", "wolfram"]
    has_chaos_author = any(a in author_lower for a in chaos_authors)

    if (has_chaos_keyword or has_chaos_author) and primary == "Other":
        primary = "Physics"

    # Rule 10: Political theory/sociology authors miscategorized as Other
    political_authors = ["sowell", "fukuyama", "huntington"]
    has_political_author = any(a in author_lower for a in political_authors)

    if has_political_author and primary == "Other":
        primary = "Political Theory"

    # Rule 11: Biography/memoir keywords or authors in Other
    memoir_keywords = ["promised land", "into the wild", "unforgiving minute", "steve jobs",
                       "leonardo da vinci", "elon musk", "life of", "red notice"]
    memoir_authors = ["obama", "krakauer", "isaacson", "mullaney", "browder"]
    has_memoir_keyword = any(kw in title_lower for kw in memoir_keywords)
    has_memoir_author = any(a in author_lower for a in memoir_authors)

    if (has_memoir_keyword or has_memoir_author) and primary == "Other":
        primary = "Biography / Memoir"

    # Rule 12: Design/UX/cognition books in Other → Cognitive Science
    design_keywords = ["design of everyday", "don't make me think", "design thinking"]
    design_authors = ["norman", "krug"]
    has_design_keyword = any(kw in title_lower for kw in design_keywords)
    has_design_author = any(a in author_lower for a in design_authors)

    if (has_design_keyword or has_design_author) and primary == "Other":
        primary = "Cognitive Science"

    # Rule 13: Leadership/strategy books in Other → correct category
    leadership_keywords = ["leadership", "grand strategy"]
    has_leadership_keyword = any(kw in title_lower for kw in leadership_keywords)
    kissinger_like = "kissinger" in title_lower or "kissinger" in author_lower

    if has_leadership_keyword and primary == "Other":
        if kissinger_like:
            primary = "Geopolitics"
        else:
            primary = "Business / Management"

    # Rule 14: Humble Pi / math humor → Mathematics (not Physics)
    math_humor_keywords = ["humble pi", "comedy of errors"]
    math_humor_authors = ["parker"]
    has_math_humor = any(kw in title_lower for kw in math_humor_keywords)
    has_math_author = any(a in author_lower for a in math_humor_authors) and "math" not in title_lower

    if has_math_humor and primary in ["Physics", "Other", "Statistics"]:
        primary = "Mathematics"

    # Rule 15: Enlightenment/progress → Philosophy (not Economics)
    enlightenment_keywords = ["enlightenment now", "better angels"]
    has_enlightenment = any(kw in title_lower for kw in enlightenment_keywords)

    if has_enlightenment and primary in ["Economics", "Other", "Sociology"]:
        primary = "Philosophy"

    # Rule 16: Chip/semiconductor/geopolitics → Geopolitics (not Military History)
    geopol_keywords = ["chip war", "prisoners of geography", "gates of europe"]
    geopol_authors = ["marshall", "plokhy"]
    has_geopol_keyword = any(kw in title_lower for kw in geopol_keywords)
    has_geopol_author = any(a in author_lower for a in geopol_authors)

    if (has_geopol_keyword or has_geopol_author) and primary == "Military History":
        primary = "Geopolitics"

    # Rule 17: Fadell/product builders → Business (not Computer Science)
    builder_authors = ["fadell", "thiel", "ries", "blank", "stone"]
    has_builder_author = any(a in author_lower for a in builder_authors)

    if has_builder_author and primary in ["Computer Science", "Other"]:
        primary = "Business / Management"

    # Rule 18: Harari's 21 Lessons → Sociology (not History of Science)
    if "21 lessons" in title_lower and primary == "History of Science":
        primary = "Sociology"

    # Rule 19: Catalyst/persuasion psychology → Psychology (not Other)
    psych_keywords = ["catalyst", "influence", "persuasion", "hidden potential"]
    psych_authors = ["berger", "cialdini", "grant"]
    has_psych_keyword = any(kw in title_lower for kw in psych_keywords)
    has_psych_author = any(a in author_lower for a in psych_authors)

    if has_psych_keyword and has_psych_author and primary == "Other":
        primary = "Psychology"

    # Rule 20: Anthropocene/environment essays → Sociology (not Other)
    env_keywords = ["anthropocene", "climate", "environment"]
    has_env_keyword = any(kw in title_lower for kw in env_keywords)

    if has_env_keyword and primary == "Other":
        primary = "Sociology"

    return primary, secondary


def _extract_json_array(text: str) -> list[dict]:
    """Best-effort extraction of a JSON array from LLM output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return []


class CategoryCache:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS categories (
                    title TEXT,
                    author TEXT,
                    primary_category TEXT,
                    secondary_categories TEXT,
                    confidence REAL,
                    reasoning TEXT,
                    PRIMARY KEY (title, author)
                )"""
            )

    def get(self, title: str, author: str) -> BookCategory | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT primary_category, secondary_categories, confidence, reasoning "
                "FROM categories WHERE title = ? AND author = ?",
                (title, author or ""),
            ).fetchone()
        if not row:
            return None
        return BookCategory(
            title=title,
            author=author,
            primary_category=row[0],
            secondary_categories=json.loads(row[1]),
            confidence=row[2],
            reasoning=row[3],
        )

    def put(self, cat: BookCategory) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO categories VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cat.title,
                    cat.author or "",
                    cat.primary_category,
                    json.dumps(cat.secondary_categories),
                    cat.confidence,
                    cat.reasoning,
                ),
            )


def _fetch_subjects(title: str, author: str | None) -> list[str]:
    """Fetch subject tags from Open Library for categorization context."""
    import requests
    try:
        params = {"title": title, "limit": 1}
        if author:
            params["author"] = author
        resp = requests.get("https://openlibrary.org/search.json", params=params, timeout=5)
        resp.raise_for_status()
        docs = resp.json().get("docs", [])
        if docs:
            return docs[0].get("subject", [])[:5]
    except Exception:
        pass
    return []


def _format_book_entry(index: int, title: str, author: str | None) -> str:
    """Format a book as a numbered entry with optional subject hints."""
    entry = f"[{index}] {title}"
    if author:
        entry += f" by {author}"
    subjects = _fetch_subjects(title, author)
    if subjects:
        entry += f" [Known subjects: {', '.join(subjects[:3])}]"
    return entry


def categorize_books(
    books: list[Book],
    model: str = "mistral",
    host: str = "http://localhost:11434",
    cache_path: str | Path | None = None,
    batch_size: int = 20,
) -> list[BookCategory]:
    if not books:
        return []

    cache = CategoryCache(cache_path) if cache_path else None
    client = ollama.Client(host=host)

    results: list[BookCategory] = []
    uncached: list[tuple[int, Book]] = []

    for i, book in enumerate(books):
        if cache:
            cached = cache.get(book.title, book.author or "")
            if cached:
                results.append(cached)
                continue
        uncached.append((i, book))

    for start in range(0, len(uncached), batch_size):
        batch = uncached[start : start + batch_size]
        book_list_items = [
            _format_book_entry(j, b.title, b.author)
            for j, (_, b) in enumerate(batch)
        ]
        book_list = "\n".join(book_list_items)
        categories_str = "\n".join(f"- {c}" for c in CATEGORIES)

        try:
            response = client.chat(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": CATEGORIZE_PROMPT.format(
                            book_list=book_list, categories=categories_str
                        ),
                    }
                ],
                options={"temperature": 0.3, "num_predict": 4096},
            )
        except Exception:
            raw_text = ""
            response = None

        if response is not None:
            try:
                raw_text = response["message"]["content"] or ""
            except (KeyError, TypeError, AttributeError):
                raw_text = ""
        items = _extract_json_array(raw_text) if raw_text else []

        matched: set[int] = set()
        for item in items:
            idx = item.get("index", -1)
            if not isinstance(idx, int) or idx < 0 or idx >= len(batch):
                continue
            _, book = batch[idx]
            matched.add(idx)

            primary = item.get("primary_category", "Other")
            if primary not in CATEGORIES:
                primary = "Other"

            sec = item.get("secondary_categories", [])
            if not isinstance(sec, list):
                sec = []
            secondary = [s for s in sec[:2] if s in CATEGORIES]

            conf = item.get("confidence", 0.5)
            try:
                conf = max(0.0, min(1.0, float(conf)))
            except (TypeError, ValueError):
                conf = 0.5

            # Apply post-categorization validation
            primary, secondary = _validate_category(book.title, book.author, primary, secondary)

            cat = BookCategory(
                title=book.title,
                author=book.author,
                primary_category=primary,
                secondary_categories=secondary,
                confidence=conf,
                reasoning=item.get("reasoning", ""),
            )
            results.append(cat)
            if cache:
                cache.put(cat)

        # Books the LLM missed in this batch get a fallback "Other" category
        # so they still appear in the output rather than being silently dropped.
        for idx, (_, book) in enumerate(batch):
            if idx not in matched:
                cat = BookCategory(
                    title=book.title,
                    author=book.author,
                    primary_category="Other",
                    secondary_categories=[],
                    confidence=0.0,
                    reasoning="LLM did not return a categorisation for this book",
                )
                results.append(cat)

    # --- Re-categorization pass for "Other" books ---
    # Give the LLM a second chance with a stricter prompt
    other_books = [(i, r) for i, r in enumerate(results) if r.primary_category == "Other"]
    if other_books and client:
        non_other_cats = [c for c in CATEGORIES if c != "Other"]
        cats_str = "\n".join(f"- {c}" for c in non_other_cats)
        book_lines = [
            _format_book_entry(j, r.title, r.author)
            for j, (_, r) in enumerate(other_books)
        ]

        recat_prompt = (
            "You are a librarian. Each book below was previously categorised as 'Other' "
            "but MUST be assigned to one of the categories below. 'Other' is NOT an option.\n\n"
            "Pick the BEST fitting category even if the fit is imperfect.\n\n"
            f"Books:\n{chr(10).join(book_lines)}\n\n"
            f"Categories:\n{cats_str}\n\n"
            "Return ONLY a JSON array. Each element:\n"
            '{{"index": 0, "primary_category": "Category", "confidence": 0.7, "reasoning": "..."}}'
        )

        try:
            resp = client.chat(
                model=model,
                messages=[{"role": "user", "content": recat_prompt}],
                options={"temperature": 0.3, "num_predict": 4096},
            )
            raw = resp["message"]["content"] or ""
        except Exception:
            raw = ""

        if raw:
            items = _extract_json_array(raw)
            for item in items:
                idx = item.get("index", -1)
                if not isinstance(idx, int) or idx < 0 or idx >= len(other_books):
                    continue
                new_cat = item.get("primary_category", "")
                if new_cat and new_cat in non_other_cats:
                    orig_idx, orig_result = other_books[idx]
                    conf = item.get("confidence", 0.6)
                    try:
                        conf = max(0.0, min(1.0, float(conf)))
                    except (TypeError, ValueError):
                        conf = 0.6
                    # Apply rules to the re-categorized result too
                    new_cat, _ = _validate_category(
                        orig_result.title, orig_result.author, new_cat, []
                    )
                    results[orig_idx] = BookCategory(
                        title=orig_result.title,
                        author=orig_result.author,
                        primary_category=new_cat,
                        secondary_categories=orig_result.secondary_categories,
                        confidence=conf,
                        reasoning=item.get("reasoning", orig_result.reasoning),
                    )
                    if cache:
                        cache.put(results[orig_idx])

    return results
