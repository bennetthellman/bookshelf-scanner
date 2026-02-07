"""Cluster books into specific categories using abstracts + Ollama.

Reads book_abstracts.json, sends title+author+abstract to a local LLM
in batches, and assigns granular topic categories.

Usage:
    python -m src.cluster_books
    python -m src.cluster_books --model llama3 --output data/output/clustered_books.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import ollama

BATCH_SIZE = 8  # books per LLM call

CLUSTER_PROMPT = """\
You are an expert librarian and subject classifier. For each book below, \
assign the MOST SPECIFIC category that accurately describes its subject matter.

Use categories like these (but you are NOT limited to this list — invent more specific ones when appropriate):
- Behavioral Economics
- Cognitive Science
- Military Historical Fiction
- Artificial Intelligence
- Evolutionary Biology
- String Theory / Theoretical Physics
- Thermodynamics / Chaos Theory
- Stoic Philosophy
- Political Philosophy
- Venture Capital / Entrepreneurship
- Personal Finance / Productivity
- Geopolitical Strategy
- Presidential Biography
- American Literary Fiction
- Fantasy Epic
- Probability / Statistics
- Science Communication
- Social Psychology
- Memoir / Adventure Narrative
- Decision Science
- History of Civilization
- Constitutional History
- Neuroscience / Free Will

RULES:
1. Be as specific as possible. "Physics" is too broad — say "String Theory" or "Quantum Gravity" or "Chaos Theory".
2. "Fiction" is too broad — say "Fantasy Epic", "Science Fiction", "American Literary Fiction", "Military Historical Fiction", etc.
3. "Philosophy" is too broad — say "Stoic Philosophy", "Enlightenment Philosophy", "Political Philosophy", etc.
4. "Biography" is too broad — say "Presidential Biography", "Tech Mogul Biography", "Military Memoir", etc.
5. Use the ABSTRACT to determine the real subject, not just the title.
6. Each book gets exactly ONE primary category (the most specific fit).
7. Categories should be 2-4 words.

Books (index, title, author, abstract snippet):
{book_list}

Return ONLY a JSON array. Each element:
{{"index": 0, "category": "Specific Category", "reasoning": "one sentence"}}
"""


def _extract_json_array(text: str) -> list[dict]:
    """Best-effort JSON array extraction from LLM output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # Try direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Find the array in the text
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Try fixing common issues (trailing commas)
    cleaned = re.sub(r",\s*([\]}])", r"\1", text)
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return []


def _truncate_abstract(abstract: str | None, max_chars: int = 300) -> str:
    """Truncate abstract to fit in LLM context without losing key info."""
    if not abstract:
        return "(no abstract available)"
    if len(abstract) <= max_chars:
        return abstract
    # Cut at sentence boundary near the limit
    truncated = abstract[:max_chars]
    last_period = truncated.rfind(".")
    if last_period > max_chars * 0.5:
        return truncated[: last_period + 1]
    return truncated + "..."


def cluster_books(
    books: list[dict],
    model: str = "llama3",
    host: str | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Assign specific categories to books using their abstracts."""
    client_kwargs = {}
    if host:
        client_kwargs["host"] = host
    client = ollama.Client(**client_kwargs)

    results = [None] * len(books)
    max_retries = 2

    # Process in batches
    for batch_start in range(0, len(books), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(books))
        batch = books[batch_start:batch_end]
        batch_num = batch_start // BATCH_SIZE + 1

        for attempt in range(max_retries + 1):
            if verbose:
                retry_label = f" (retry {attempt})" if attempt > 0 else ""
                print(f"  Batch {batch_num}: books {batch_start+1}-{batch_end}{retry_label}...", end=" ", flush=True)

            # Build book list for prompt
            book_lines = []
            for j, book in enumerate(batch):
                abstract_snippet = _truncate_abstract(book.get("abstract"), max_chars=300)
                line = f"[{j}] \"{book['title']}\" by {book.get('author', 'Unknown')}\n    Abstract: {abstract_snippet}"
                book_lines.append(line)

            prompt = CLUSTER_PROMPT.format(book_list="\n".join(book_lines))

            try:
                resp = client.chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.2 + attempt * 0.1, "num_predict": 4096},
                )
                raw = resp.get("message", {}).get("content", "") if isinstance(resp, dict) else ""
                if not raw:
                    raw = resp["message"]["content"] or ""
            except Exception as e:
                if verbose:
                    print(f"ERROR: {e}")
                continue

            items = _extract_json_array(raw)

            # Detect 1-indexed responses: if indices start at 1 and none at 0, shift down
            if items:
                indices = [it.get("index", -1) for it in items if isinstance(it.get("index"), int)]
                if indices and min(indices) == 1 and 0 not in indices:
                    for it in items:
                        if isinstance(it.get("index"), int):
                            it["index"] -= 1

            # Build lookup map of LLM responses by index
            llm_by_idx = {}
            for item in items:
                idx = item.get("index", -1)
                if isinstance(idx, int) and 0 <= idx < len(batch):
                    llm_by_idx[idx] = item

            matched = 0
            for batch_idx in range(len(batch)):
                llm_item = llm_by_idx.get(batch_idx)
                if not llm_item:
                    continue
                global_idx = batch_start + batch_idx
                results[global_idx] = {
                    "title": batch[batch_idx]["title"],
                    "author": batch[batch_idx].get("author"),
                    "old_category": batch[batch_idx].get("category"),
                    "new_category": llm_item.get("category", "Unknown"),
                    "reasoning": llm_item.get("reasoning", ""),
                    "abstract": batch[batch_idx].get("abstract"),
                    "abstract_source": batch[batch_idx].get("abstract_source"),
                }
                matched += 1

            if verbose:
                print(f"{matched}/{len(batch)} categorized")

            # If we got at least half, move on
            if matched >= len(batch) // 2:
                break

    # Fill any gaps (LLM missed some)
    for i, book in enumerate(books):
        if results[i] is None:
            results[i] = {
                "title": book["title"],
                "author": book.get("author"),
                "old_category": book.get("category"),
                "new_category": book.get("category", "Unknown"),
                "reasoning": "LLM did not return a category; kept original",
                "abstract": book.get("abstract"),
                "abstract_source": book.get("abstract_source"),
            }

    return results



CANONICAL_CATEGORIES = [
    # Science & Technical
    "Evolutionary Biology",
    "Neuroscience",
    "Physics",
    "Popular Science",
    "Data Science / Statistics",
    "Artificial Intelligence",
    # Cognitive & Behavioral
    "Behavioral Economics",
    "Cognitive Science",
    "Psychology",
    "Communication",
    # Philosophy
    "Philosophy",
    "Stoic Philosophy",
    "Political Philosophy",
    # Economics & Business
    "Economics",
    "Business / Entrepreneurship",
    "Leadership",
    # Geopolitics & History
    "Geopolitical Strategy",
    "Military History",
    "History",
    # Biography & Memoir
    "Biography",
    "Memoir / Adventure",
    "Military Memoir",
    # Self-Help & Development
    "Self-Help / Productivity",
    # Sociology
    "Sociology",
    # Fiction
    "Fantasy",
    "Science Fiction",
    "Literary Fiction",
    "Military Historical Fiction",
]

_KEYWORD_MAP: list[tuple[list[str], str]] = [
    # Most specific categories FIRST
    (["communication strat", "supercommunicator", "win friends", "conversational intel"], "Communication"),
    (["leadership", "leaders eat", "leading teams", "principle-centered"], "Leadership"),
    (["memoir", "adventure narr", "glass castle", "promised land", "into wild",
      "long road"], "Memoir / Adventure"),
    (["military mem", "platoon leader", "one bullet", "battalion leader"], "Military Memoir"),
    # Fiction buckets (check before non-fiction)
    (["fantasy", "tolkien", "hobbit", "ring", "fairy tale", "high fantasy",
      "epic fantasy", "rapunzel"], "Fantasy"),
    (["science fiction", "sci-fi", "dystopi", "space odyssey", "cyberpunk",
      "martian chronicle"], "Science Fiction"),
    (["military hist fic", "war fiction", "civil war fic", "wwii fic",
      "historical war novel"], "Military Historical Fiction"),
    (["literary fic", "literary analy", "modernist", "american lit", "social realism",
      "fable", "moral story", "colonial fic", "romance", "mystery", "thriller",
      "fiction", "children"], "Literary Fiction"),
    # Non-fiction: most specific first
    (["behavioral econ", "decision sci", "nudge", "choice architect", "heuristic",
      "bias", "risk manage", "randomness"], "Behavioral Economics"),
    (["evolution", "darwini", "selfish gene", "natural selection"], "Evolutionary Biology"),
    (["neuro", "brain", "free will", "determined", "behavioral bio"], "Neuroscience"),
    (["string theory", "quantum", "chaos theory", "thermodynamic", "relativity",
      "cosmolog", "time percep", "complex system", "theoretical phys"], "Physics"),
    (["popular sci", "science commun", "science writing", "science history",
      "systems think", "global system", "futurism", "future of"], "Popular Science"),
    (["data sci", "statistic", "probability", "data analy", "big data",
      "predictive analy"], "Data Science / Statistics"),
    (["artificial intellig", "machine learn", "ai ", "robot", "ethics of ai",
      "future of tech"], "Artificial Intelligence"),
    (["cognitive sci", "design think", "design theory", "human-computer",
      "hci", "ux design"], "Cognitive Science"),
    (["stoic", "practicing stoic", "seneca", "marcus aurelius", "meditations"], "Stoic Philosophy"),
    (["political phil", "constitutional", "conservat", "liberal theor",
      "politic theory"], "Political Philosophy"),
    (["psycholog", "social psych", "personality", "persuas", "influence",
      "motivation", "mindful", "coaching"], "Psychology"),
    (["philosoph", "ethics", "enlightenment", "reason", "moral sent",
      "epistemolog", "metaphys", "happiness", "atheist", "transcendental"], "Philosophy"),
    (["economic hist", "financial hist", "financial crisis"], "Economics"),
    (["econom", "deficit", "fiscal", "monetary", "financial"], "Economics"),
    # Business AFTER more specific categories
    (["business", "entrepreneur", "venture", "management", "startup", "company",
      "innovat", "product develop"], "Business / Entrepreneurship"),
    (["geopolit", "grand strat", "international rel", "diplomac",
      "foreign poli", "prisoners geography"], "Geopolitical Strategy"),
    (["military hist", "military oper", "combat", "world war"], "Military History"),
    (["biograph", "autobiography", "life of", "life story", "presidential",
      "tech mogul", "portrait"], "Biography"),
    (["histor", "civilization", "american hist", "african american",
      "ukrainian", "irish", "women's stud", "migration"], "History"),
    (["self-help", "personal dev", "productivity", "habit", "mindset",
      "personal fin", "motivat"], "Self-Help / Productivity"),
    (["sociolog", "social", "environment", "education", "culture",
      "cultural crit"], "Sociology"),
]

_TITLE_OVERRIDES: dict[str, str] = {
    # Tolkien / Fantasy
    "the lord of the rings": "Fantasy",
    "the fellowship of the ring": "Fantasy",
    "the two towers": "Fantasy",
    "the return of the king": "Fantasy",
    "the hobbit": "Fantasy",
    "the golden braid": "Fantasy",
    # Science Fiction
    "2001: a space odyssey": "Science Fiction",
    "the martian": "Science Fiction",
    # Physics
    "the elegant universe": "Physics",
    "chaos": "Physics",
    "the order of time": "Physics",
    "quantum gravity (cambridge monographs on mathematical physics)": "Physics",
    "seven brief lessons on physics 8-copy counter display": "Popular Science",
    # Biography & Memoir
    "into the wild": "Memoir / Adventure",
    "the glass castle": "Memoir / Adventure",
    "long road home": "Memoir / Adventure",
    "elon musk": "Biography",
    "elon musk: tesla, spacex, and the quest for a fantastic future": "Biography",
    "steve jobs": "Biography",
    "leonardo da vinci": "Biography",
    "innovators": "Biography",
    "what it takes": "Biography",
    "soldier": "Military Memoir",
    "soldier: the life and times of joshua chamberlain": "Military Memoir",
    # Business
    "good to great": "Business / Entrepreneurship",
    "your next five moves": "Business / Entrepreneurship",
    "business adventures": "Business / Entrepreneurship",
    "everything store: jeff bezos and the age of amazon": "Business / Entrepreneurship",
    # Philosophy
    "enlightenment now": "Philosophy",
    "the republic": "Philosophy",
    "the practicing stoic": "Stoic Philosophy",
    "walden and civil disobedience": "Philosophy",
    "antifragile: things that gain from disorder": "Philosophy",
    "skin in the game": "Philosophy",
    "the god delusion": "Philosophy",
    "the age of reason": "Philosophy",
    "the theory of moral sentiments": "Philosophy",
    "the conquest of happiness": "Philosophy",
    "search for meaning": "Philosophy",
    "how to die: meditations on living to the end and leaving a legacy by seneca": "Stoic Philosophy",
    "beginning: infinity explanations that transform": "Philosophy",
    "eternal life: a population, a family tree, and the meaning of the human experience": "Philosophy",
    # Psychology
    "think again": "Psychology",
    "the catalyst": "Psychology",
    "hidden potential": "Psychology",
    "influence: the psychology of persuasion": "Psychology",
    "how to know a person": "Psychology",
    "determined": "Psychology",
    "strengthsfinder": "Psychology",
    "the laws of human nature": "Psychology",
    "surrounded by idiots": "Self-Help / Productivity",
    # Communication & Leadership
    "supercommunicators": "Communication",
    "supercommunicators: the unseen patterns in everyday life": "Communication",
    "how to win friends and influence people": "Communication",
    "leaders eat last": "Leadership",
    "leadership: kissinger": "Geopolitical Strategy",
    "on grand strategy": "Geopolitical Strategy",
    # History
    "hidden figures": "History",
    "a little history of the united states": "History",
    "the gates of europe": "History",
    "the hundred years' war": "History",
    "how the irish saved civilization": "History",
    "swerve: hidden": "History",
    # Military
    "band of brothers": "Military History",
    "one bullet away": "Military Memoir",
    "platoon leader": "Military Memoir",
    # Sociology
    "homo deus": "Sociology",
    "sapiens: a brief history of humankind": "Sociology",
    "21 lessons for the 21st century": "Sociology",
    "outliers": "Sociology",
    "algorithms of oppression": "Sociology",
    "the social conquest of earth": "Evolutionary Biology",
    # Cognitive Science
    "algorithms to live by: the computer science of human decisions": "Cognitive Science",
    "the design of everyday things": "Cognitive Science",
    "moonwalking with einstein": "Cognitive Science",
    "the mindful athlete": "Psychology",
    # Data Science
    "everybody lies: big data, new data, and what the internet can tell us about who we really are": "Data Science / Statistics",
    # Self-Help
    "the energy bus": "Self-Help / Productivity",
    "atomic habits: an easy & proven way to build good habits & break bad ones": "Self-Help / Productivity",
    "atomic habits, i will teach you to be rich, mindset, the one thing 4 books collection set": "Self-Help / Productivity",
    # Popular Science
    "physics of the future: how science will shape human destiny and our daily lives by the year 2100": "Popular Science",
    "cosmos": "Popular Science",
    # Red Notice
    "red notice": "Memoir / Adventure",
    # Behavioral Econ
    "the big short": "Behavioral Economics",
    "fooled by randomness: the hidden role of chance in life and the markets": "Behavioral Economics",
    "the signal and the noise: why so many predictions fail—but some don't": "Data Science / Statistics",
    "the drunkard's walk: how randomness rules life": "Data Science / Statistics",
    # Books with missing or wrong abstracts — override by title
    "the gates of fire": "Military Historical Fiction",
    "the seventh sense: the power of quiet perfection in a noisy world": "Geopolitical Strategy",
    # Additional fixes from v2 evaluation
    "victory": "Literary Fiction",
    "the last full measure": "Military Historical Fiction",
    "a little history of economics": "Economics",
    "tuesdays with morrie": "Memoir / Adventure",
    "an anthropocene reviewed": "Sociology",
    "the world in motion": "Sociology",
    "the last man standing": "Literary Fiction",
    "the alchemist": "Literary Fiction",
    "a promised land": "Biography",
    "the steel wave": "Military Historical Fiction",
    "the frozen hours": "Military Historical Fiction",
    "facts and fallacies: economic": "Economics",
    "the adventures of tom sawyer": "Literary Fiction",
    "the grapes of wrath": "Literary Fiction",
    "of mice and men": "Literary Fiction",
    "ulysses": "Literary Fiction",
    "the skin game": "Literary Fiction",
    "democracy in america": "Political Philosophy",
    "black rednecks and white liberals: race and politics in the porchless north": "Political Philosophy",
    "the road to serfdom": "Political Philosophy",
}


def _map_to_canonical(raw_category: str) -> str:
    """Map a raw LLM category to the nearest canonical category using keywords."""
    raw_lower = raw_category.lower()

    # Exact match first
    for canon in CANONICAL_CATEGORIES:
        if raw_lower == canon.lower():
            return canon

    # Keyword matching
    for keywords, canon in _KEYWORD_MAP:
        if any(kw in raw_lower for kw in keywords):
            return canon

    # Fallback: return as-is (will be caught by auto-absorb later)
    return raw_category


def _consolidate_categories(results: list[dict], verbose: bool = True) -> list[dict]:
    """Map all raw LLM categories to canonical categories deterministically."""
    if verbose:
        raw_count = len(set(r["new_category"] for r in results))
        print(f"\nMapping {raw_count} raw categories to canonical set...")

    for r in results:
        r["raw_llm_category"] = r["new_category"]
        # Check title overrides first
        title_lower = r.get("title", "").lower()
        override = _TITLE_OVERRIDES.get(title_lower)
        if override:
            r["new_category"] = override
        else:
            r["new_category"] = _map_to_canonical(r["new_category"])

    # Auto-absorb: any category not in CANONICAL_CATEGORIES and with < 2 books
    # gets mapped to the nearest canonical based on the book's old_category
    cat_counts = Counter(r["new_category"] for r in results)
    canonical_set = set(CANONICAL_CATEGORIES)

    # Fallback mapping from old pipeline categories to canonical
    _old_to_canonical = {
        "Behavioral Economics": "Behavioral Economics",
        "Evolutionary Biology": "Evolutionary Biology",
        "Neuroscience": "Neuroscience",
        "Physics": "Physics",
        "Statistics": "Data Science / Statistics",
        "Machine Learning / AI": "Artificial Intelligence",
        "Cognitive Science": "Cognitive Science",
        "Psychology": "Psychology",
        "Philosophy": "Philosophy",
        "Political Theory": "Political Philosophy",
        "Economics": "Economics",
        "Geopolitics": "Geopolitical Strategy",
        "Military History": "Military History",
        "History": "History",
        "History of Science": "Popular Science",
        "Biography / Memoir": "Biography",
        "Business / Management": "Business / Entrepreneurship",
        "Self-Help / Productivity": "Self-Help / Productivity",
        "Sociology": "Sociology",
        "Fiction": "Literary Fiction",
        "Fantasy / Science Fiction": "Fantasy",
        "Mathematics": "Data Science / Statistics",
    }

    for r in results:
        cat = r["new_category"]
        if cat not in canonical_set and cat_counts[cat] < 2:
            # Map using old category as hint
            old = r.get("old_category", "")
            fallback = _old_to_canonical.get(old, "Popular Science")
            r["new_category"] = fallback

    if verbose:
        final_cats = Counter(r["new_category"] for r in results)
        print(f"  Mapped to {len(final_cats)} canonical categories")

    return results


def _deterministic_merge(results: list[dict]) -> list[dict]:
    """Merge obviously-overlapping categories deterministically."""
    merges = {
        # Philosophy variants → Philosophy (unless Stoic or Political)
        "Philosophy of Science": "Philosophy",
        "Philosophy of Religion": "Philosophy",
        "Philosophy of Environment": "Philosophy",
        "Philosophy of Politics": "Political Philosophy",
        "Philosophy of Life": "Philosophy",
        "Philosophy of Happiness": "Philosophy",
        "Atheist Philosophy": "Philosophy",
        "Deist Philosophy": "Philosophy",
        "Enlightenment Philosophy": "Philosophy",
        "Ethics Philosophy": "Philosophy",
        # Business variants
        "Entrepreneurship": "Business / Entrepreneurship",
        "Business and Management": "Business / Entrepreneurship",
        "Leadership and Management": "Business / Entrepreneurship",
        "Innovation and Entrepreneurship": "Business / Entrepreneurship",
        "History of Business": "Business / Entrepreneurship",
        "Business Strategy": "Business / Entrepreneurship",
        "Venture Capital / Entrepreneurship": "Business / Entrepreneurship",
        "Personal Finance": "Business / Entrepreneurship",
        "Personal Finance / Productivity": "Self-Help / Productivity",
        # Data & stats
        "Data Science": "Data Science / Statistics",
        "Statistics": "Data Science / Statistics",
        "Probability / Statistics": "Data Science / Statistics",
        "Data Science / Big Data": "Data Science / Statistics",
        "Data Science / Statistics": "Data Science / Statistics",
        "Risk Management": "Behavioral Economics",
        "Risk Management / Statistics": "Data Science / Statistics",
        "Risk Management / Resilience": "Behavioral Economics",
        "Philosophy of Risk Management": "Behavioral Economics",
        "Decision Science": "Behavioral Economics",
        "Strategy and Decision Making": "Behavioral Economics",
        # Fiction
        "Science Fiction and Fantasy": "Fantasy",
        "Fantasy / Science Fiction": "Fantasy",
        "Fantasy Epic": "Fantasy",
        "Fantasy Adventure / High Fantasy": "Fantasy",
        "Fairy Tale Fantasy": "Fantasy",
        "Science Fiction": "Science Fiction",
        "Dystopian Fiction": "Science Fiction",
        "Historical Fiction": "Military Historical Fiction",
        "Children's Literature": "Literary Fiction",
        "Fable / Moral Storytelling": "Literary Fiction",
        "Social Realism / Literary Fiction": "Literary Fiction",
        "Mystery and Thriller": "Literary Fiction",
        "American Literary Fiction": "Literary Fiction",
        "Colonial Fiction": "Literary Fiction",
        # Science
        "Science Communication": "Popular Science",
        "Science Communication / Physics For Non-Experts": "Popular Science",
        "Science Communication / Popular Physics": "Popular Science",
        "Science and Technology Studies": "Popular Science",
        "History of Science": "Popular Science",
        "Technology and Society": "Artificial Intelligence",
        "AI and Machine Learning": "Artificial Intelligence",
        # Bio
        "Biology": "Evolutionary Biology",
        "Behavioral Biology": "Neuroscience",
        # Memoir variants
        "Memoir / Adventure Narrative": "Memoir / Adventure",
        "Memoir / Military Memoir": "Military Memoir",
        "Memoir / Venture Capital Biography": "Biography",
        "Military Memoir": "Military Memoir",
        # Geo/political
        "International Relations": "Geopolitical Strategy",
        "Political Science": "Political Philosophy",
        "Constitutional History": "Political Philosophy",
        # Self-help
        "Self-Help and Personal Development": "Self-Help / Productivity",
        "Personal Development": "Self-Help / Productivity",
        "Self-Help / Motivation": "Self-Help / Productivity",
        "Workplace Communication Guide": "Communication",
        "Personal Development / Habit Formation": "Self-Help / Productivity",
        # Other merges
        "Complexity Science": "Physics",
        "Systems Thinking": "Popular Science",
        "Systems Theory": "Popular Science",
        "Cognitive Science / Neuroscience": "Cognitive Science",
        "Cognitive Science / Optimism": "Cognitive Science",
        "Environmental Studies": "Sociology",
        "Environmental Science": "Sociology",
        "Education": "Sociology",
        "Education Policy": "Sociology",
        "Literary Theory": "Literary Fiction",
        "Migration Studies / Women's Studies": "Sociology",
        "Human-Computer Interaction": "Cognitive Science",
        "African American Studies": "History",
        "African American Historical Nonfiction": "History",
        "American History": "History",
        "Ukrainian History": "History",
        "World War II Military History": "Military Historical Fiction",
        "Ethics of AI": "Artificial Intelligence",
        "Ethics": "Philosophy",
        "Women's Studies": "Sociology",
        "Fiction": "Literary Fiction",
        "Communication Science": "Communication",
        "Influence / Persuasion": "Psychology",
        "Social Psychology": "Psychology",
        "Personality Psychology": "Psychology",
        "Strategy and Policy": "Geopolitical Strategy",
        "Grand Strategy": "Geopolitical Strategy",
        "Conservative Social Commentary": "Political Philosophy",
        "Financial History": "Economic History",
        "Financial Crisis History": "Economic History",
        "Economic Theory": "Economics",
        "Cosmology / Time Perception": "Physics",
        "Global Systems Theory": "Popular Science",
        "Science Communication / Physics For Non-Experts": "Popular Science",
        "Thriller / Mystery": "Literary Fiction",
        "Tech Entrepreneur Biography": "Biography",
        "Renaissance Biographical Sketch": "Biography",
        "Presidential Biography": "Biography",
        "Innovation Biography": "Biography",
    }

    for r in results:
        cat = r["new_category"]
        if cat in merges:
            r["new_category"] = merges[cat]

    return results


def main():
    parser = argparse.ArgumentParser(description="Cluster books using abstracts + Ollama")
    parser.add_argument("--input", "-i", default="data/output/book_abstracts.json")
    parser.add_argument("--output", "-o", default="data/output/clustered_books.json")
    parser.add_argument("--model", "-m", default="llama3")
    parser.add_argument("--host", default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    books = json.loads(input_path.read_text())
    print(f"Loaded {len(books)} books with abstracts\n")

    print("Clustering with Ollama ({})...".format(args.model))
    results = cluster_books(books, model=args.model, host=args.host)
    results = _consolidate_categories(results)
    results = _deterministic_merge(results)

    # Summary
    cats = Counter(r["new_category"] for r in results)
    print(f"\n{'='*60}")
    print(f"Found {len(cats)} specific categories across {len(results)} books:\n")
    for cat, count in cats.most_common():
        print(f"  {cat}: {count}")

    # Show what changed
    changed = sum(1 for r in results if r["old_category"] != r["new_category"])
    print(f"\n{changed}/{len(results)} books got a more specific category")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
