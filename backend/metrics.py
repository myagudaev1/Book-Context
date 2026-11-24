"""reports/metrics.md: one row per analysed book in the cache, plus totals.

Built from the cached book.json files of the current prompt versions only, so
a re-run picks up every book uploaded since. No model calls, no book text.
"""

from collections import Counter
from pathlib import Path

from backend.config import prompts_hash
from backend.schemas import Book

MODES = ("scene", "summary", "description", "reflection")
STAGES = ("ingesting", "profiling", "extracting", "merging", "storylines", "trailer")


def load_books(cache_dir: Path) -> list[Book]:
    books = []
    for path in sorted(cache_dir.glob(f"*_{prompts_hash()}.json")):
        try:
            books.append(Book.model_validate_json(path.read_text(encoding="utf-8")))
        except ValueError:
            continue  # an older schema: not shown in the picker either
    return sorted(books, key=lambda b: b.meta.title.lower())


def metrics_markdown(books: list[Book]) -> str:
    lines = ["# Metrics", ""]
    if not books:
        return "\n".join([*lines, "No analysed books in the cache.", ""])
    lines += [
        f"{len(books)} analysed book(s) in the cache. Segments exclude synthetic frames; "
        "the mode shares are of those segments. Quote match is the share of evidence "
        "quotes found in the segment's own text. Prompt versions "
        f"{', '.join(f'{k} {v}' for k, v in sorted(books[0].versions.prompt_versions.items()))}.",
        "",
        "## Content",
        "",
        "| Book | Profile | Words | Chapters | Segments | Nested | Frames | "
        + " | ".join(m.capitalize() for m in MODES)
        + " | Storylines | Characters | Warnings | Quote match |",
        "|---|---|" + "---:|" * (9 + len(MODES)),
    ]
    all_modes: Counter = Counter()
    totals = Counter()
    quotes_found = 0.0
    for book in books:
        real = [s for s in book.segments if not s.synthetic]
        modes = Counter(s.narrative_mode for s in real)
        all_modes.update(modes)
        row = {
            "words": book.meta.word_count,
            "chapters": len(book.meta.chapters),
            "segments": len(real),
            "nested": book.stats.nested_segments,
            "frames": len(book.segments) - len(real),
            "storylines": len(book.storylines),
            "characters": len(book.characters),
            "warnings": len(book.warnings),
        }
        totals.update(row)
        quotes_found += book.stats.quote_match_rate * len(real)
        lines.append(
            f"| {book.meta.title} | {book.profile.profile} | {row['words']:,} | {row['chapters']} "
            f"| {row['segments']} | {row['nested']} | {row['frames']} | "
            + " | ".join(_share(modes[m], len(real)) for m in MODES)
            + f" | {row['storylines']} | {row['characters']} | {row['warnings']} "
            f"| {book.stats.quote_match_rate:.0%} |"
        )
    lines.append(
        f"| **Total** | | **{totals['words']:,}** | **{totals['chapters']}** | **{totals['segments']}** "
        f"| **{totals['nested']}** | **{totals['frames']}** | "
        + " | ".join(f"**{_share(all_modes[m], totals['segments'])}**" for m in MODES)
        + f" | **{totals['storylines']}** | **{totals['characters']}** | **{totals['warnings']}** "
        f"| **{_share(quotes_found, totals['segments'])}** |"
    )

    lines += [
        "",
        "## Cost and time",
        "",
        "Seconds per stage are wall-clock time of the run that produced the cached result.",
        "",
        "| Book | Tokens in | Tokens out | Cost (USD) | "
        + " | ".join(s.capitalize() for s in STAGES)
        + " | Total (s) |",
        "|---|" + "---:|" * (4 + len(STAGES)),
    ]
    seconds = Counter()
    for book in books:
        stats = book.stats
        seconds.update(stats.seconds_by_stage)
        lines.append(
            f"| {book.meta.title} | {stats.tokens_in:,} | {stats.tokens_out:,} | ${stats.cost_usd:.4f} | "
            + " | ".join(_seconds(stats.seconds_by_stage.get(s)) for s in STAGES)
            + f" | {sum(stats.seconds_by_stage.values()):.0f} |"
        )
    tokens_in = sum(b.stats.tokens_in for b in books)
    tokens_out = sum(b.stats.tokens_out for b in books)
    cost = sum(b.stats.cost_usd for b in books)
    lines.append(
        f"| **Total** | **{tokens_in:,}** | **{tokens_out:,}** | **${cost:.4f}** | "
        + " | ".join(f"**{_seconds(seconds.get(s))}**" for s in STAGES)
        + f" | **{sum(seconds.values()):.0f}** |"
    )
    words = totals["words"]
    per_100k = cost / words * 100_000 if words else 0.0
    lines += [
        "",
        f"**Average cost per 100k words: ${per_100k:.2f}** "
        f"(total cost ${cost:.2f} over {words:,} words).",
        "",
    ]
    return "\n".join(lines)


def _share(part: float, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "—"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}"
