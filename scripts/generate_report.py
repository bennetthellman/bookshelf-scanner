"""Generate a pretty markdown table and matplotlib diagrams from the final book list."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("data/output/final_book_list.json")
OUT_DIR = Path("data/output")


def load_books() -> list[dict]:
    return json.loads(DATA.read_text())


# ---------------------------------------------------------------------------
# 1. Markdown table
# ---------------------------------------------------------------------------

def generate_markdown(books: list[dict]) -> str:
    lines: list[str] = []
    lines.append(f"# Book Collection — {len(books)} Books\n")

    # Stats banner
    shelf = sum(1 for b in books if b.get("on_shelf"))
    read = sum(1 for b in books if b.get("on_reading_list"))
    both = sum(1 for b in books if b.get("on_shelf") and b.get("on_reading_list"))
    audio = sum(1 for b in books if b.get("audiobook"))
    lines.append(f"> **{len(books)}** unique books | **{shelf}** on shelf | **{read}** on reading list | **{both}** on both | **{audio}** audiobooks\n")

    # Group by category
    by_cat: dict[str, list[dict]] = {}
    for b in books:
        cat = b.get("category") or "Uncategorized"
        by_cat.setdefault(cat, []).append(b)

    # Summary table
    lines.append("## Category Summary\n")
    lines.append("| # | Category | Books | Shelf | Read | Audio |")
    lines.append("|--:|----------|------:|------:|-----:|------:|")
    for i, (cat, count) in enumerate(sorted(
        ((c, len(bs)) for c, bs in by_cat.items()),
        key=lambda x: -x[1]
    ), 1):
        bs = by_cat[cat]
        s = sum(1 for b in bs if b.get("on_shelf"))
        r = sum(1 for b in bs if b.get("on_reading_list"))
        a = sum(1 for b in bs if b.get("audiobook"))
        lines.append(f"| {i} | {cat} | {count} | {s} | {r} | {a} |")
    lines.append("")

    # Full table per category
    lines.append("## All Books by Category\n")
    for cat in sorted(by_cat, key=lambda c: (-len(by_cat[c]), c)):
        bs = by_cat[cat]
        lines.append(f"### {cat} ({len(bs)})\n")
        lines.append("| Title | Author | Source |")
        lines.append("|-------|--------|--------|")
        for b in sorted(bs, key=lambda x: x["title"]):
            author = b.get("author", "")
            # Source flags
            flags = []
            if b.get("on_shelf") and b.get("on_reading_list"):
                flags.append("shelf + read")
            elif b.get("on_shelf"):
                flags.append("shelf")
            elif b.get("on_reading_list"):
                flags.append("read")
            if b.get("audiobook"):
                flags.append("audio")
            source = ", ".join(flags)
            lines.append(f"| {b['title']} | {author} | {source} |")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Diagrams
# ---------------------------------------------------------------------------

# Color palette — group related categories
_CAT_COLORS = {
    "Literary Fiction": "#6A4C93",
    "Psychology": "#1982C4",
    "History": "#FF595E",
    "Philosophy": "#8AC926",
    "Sociology": "#FFCA3A",
    "Popular Science": "#FF924C",
    "Business / Entrepreneurship": "#1B9AAA",
    "Behavioral Economics": "#E36397",
    "Biography": "#C44536",
    "Memoir / Adventure": "#F4845F",
    "Geopolitical Strategy": "#3D5A80",
    "Economics": "#98C1D9",
    "Fantasy": "#7B2D8E",
    "Physics": "#06D6A0",
    "Self-Help / Productivity": "#EE6C4D",
    "Artificial Intelligence": "#118AB2",
    "Data Science / Statistics": "#073B4C",
    "Cognitive Science": "#84A59D",
    "Leadership": "#457B9D",
    "Political Philosophy": "#E63946",
    "Military Historical Fiction": "#A8DADC",
    "Communication": "#F1FAEE",
    "Military History": "#2A9D8F",
    "Military Memoir": "#264653",
    "Stoic Philosophy": "#B5838D",
    "Evolutionary Biology": "#6D6875",
    "Science Fiction": "#E5989B",
    "Neuroscience": "#FFB4A2",
}


def _get_color(cat: str) -> str:
    return _CAT_COLORS.get(cat, "#AAAAAA")


def fig_category_bar(books: list[dict]) -> None:
    """Horizontal bar chart of books per category, color-coded by source."""
    cats = Counter(b.get("category", "?") for b in books)
    ordered = cats.most_common()
    labels = [c for c, _ in ordered]
    counts = [n for _, n in ordered]

    # Split counts by source
    shelf_only = []
    both_src = []
    read_only = []
    for cat in labels:
        bs = [b for b in books if b.get("category") == cat]
        bo = sum(1 for b in bs if b.get("on_shelf") and b.get("on_reading_list"))
        so = sum(1 for b in bs if b.get("on_shelf") and not b.get("on_reading_list"))
        ro = sum(1 for b in bs if not b.get("on_shelf") and b.get("on_reading_list"))
        both_src.append(bo)
        shelf_only.append(so)
        read_only.append(ro)

    fig, ax = plt.subplots(figsize=(12, 10))
    y = np.arange(len(labels))

    ax.barh(y, shelf_only, color="#3D5A80", label="Shelf only")
    ax.barh(y, both_src, left=shelf_only, color="#1982C4", label="Shelf + Read")
    ax.barh(y, read_only,
            left=[s + b for s, b in zip(shelf_only, both_src)],
            color="#FF924C", label="Read only")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Books", fontsize=11)
    ax.set_title(f"Book Collection by Category ({len(books)} books)", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="lower right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Count labels
    for i, total in enumerate(counts):
        ax.text(total + 0.3, i, str(total), va="center", fontsize=9, color="#333")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "category_chart.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved category_chart.png")


def fig_treemap(books: list[dict]) -> None:
    """Treemap-style visualization using nested rectangles."""
    cats = Counter(b.get("category", "?") for b in books)
    ordered = cats.most_common()

    # Use squarify if available, otherwise manual grid
    try:
        import squarify
        has_squarify = True
    except ImportError:
        has_squarify = False

    if has_squarify:
        labels_raw = [c for c, _ in ordered]
        sizes = [n for _, n in ordered]
        colors = [_get_color(c) for c in labels_raw]
        labels = [f"{c}\n({n})" for c, n in ordered]

        fig, ax = plt.subplots(figsize=(16, 10))
        squarify.plot(sizes=sizes, label=labels, color=colors, alpha=0.85,
                      ax=ax, text_kwargs={"fontsize": 8, "fontweight": "bold", "color": "white"})
        ax.set_title(f"Book Collection Treemap — {sum(sizes)} Books across {len(sizes)} Categories",
                      fontsize=14, fontweight="bold", pad=15)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "treemap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved treemap.png")
    else:
        print("  squarify not installed, skipping treemap (pip install squarify)")



def fig_venn(books: list[dict]) -> None:
    """Source overlap diagram (shelf vs reading list)."""
    shelf_only = sum(1 for b in books if b.get("on_shelf") and not b.get("on_reading_list"))
    both = sum(1 for b in books if b.get("on_shelf") and b.get("on_reading_list"))
    read_only = sum(1 for b in books if not b.get("on_shelf") and b.get("on_reading_list"))

    fig, ax = plt.subplots(figsize=(8, 5))

    # Draw two overlapping circles
    circle1 = plt.Circle((0.35, 0.5), 0.3, color="#1982C4", alpha=0.4)
    circle2 = plt.Circle((0.65, 0.5), 0.3, color="#FF924C", alpha=0.4)
    ax.add_patch(circle1)
    ax.add_patch(circle2)

    # Labels
    ax.text(0.22, 0.5, f"{shelf_only}\nShelf\nOnly", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#1B4965")
    ax.text(0.5, 0.5, f"{both}\nBoth", ha="center", va="center",
            fontsize=16, fontweight="bold", color="#333")
    ax.text(0.78, 0.5, f"{read_only}\nRead\nOnly", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#8B4000")

    # Circle labels
    shelf_total = shelf_only + both
    read_total = read_only + both
    ax.text(0.35, 0.88, f"On Shelf ({shelf_total})", ha="center", fontsize=12,
            fontweight="bold", color="#1982C4")
    ax.text(0.65, 0.88, f"Reading List ({read_total})", ha="center", fontsize=12,
            fontweight="bold", color="#FF924C")

    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    total = shelf_only + both + read_only
    ax.set_title(f"Book Source Overlap — {total} Total", fontsize=14, fontweight="bold", pad=15)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "source_venn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved source_venn.png")


def fig_category_donut(books: list[dict]) -> None:
    """Donut chart of top categories with grouped 'Other'."""
    cats = Counter(b.get("category", "?") for b in books)
    # Top 12 + other
    top = cats.most_common(12)
    other_count = sum(c for _, c in cats.most_common()[12:])
    other_cats = len(cats) - len(top)
    labels = [c for c, _ in top] + [f"Other ({other_cats} cats)"]
    sizes = [n for _, n in top] + [other_count]
    colors = [_get_color(c) for c, _ in top] + ["#CCCCCC"]

    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors, autopct=lambda p: f"{p:.0f}%",
        startangle=90, pctdistance=0.8,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        textprops={"fontsize": 9},
    )
    for t in autotexts:
        t.set_fontsize(8)
        t.set_color("white")
        t.set_fontweight("bold")

    # Legend
    legend_labels = [f"{l} ({s})" for l, s in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(1, 0.5),
              fontsize=9, frameon=False)

    ax.set_title("Book Collection by Category", fontsize=14, fontweight="bold", y=1.02)

    # Center text
    ax.text(0, 0, f"{len(books)}\nbooks", ha="center", va="center",
            fontsize=20, fontweight="bold", color="#333")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "category_donut.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved category_donut.png")


def main():
    books = load_books()
    print(f"Loaded {len(books)} books\n")

    # Markdown
    print("[1/4] Generating markdown table...")
    md = generate_markdown(books)
    md_path = OUT_DIR / "book_collection.md"
    md_path.write_text(md)
    print(f"  Saved {md_path}")

    # Diagrams
    print("[2/4] Category bar chart...")
    fig_category_bar(books)

    print("[3/4] Source overlap Venn...")
    fig_venn(books)

    print("[4/4] Category donut chart...")
    fig_category_donut(books)

    # Try treemap as bonus
    fig_treemap(books)

    print(f"\nDone! All outputs in {OUT_DIR}/")


if __name__ == "__main__":
    main()
