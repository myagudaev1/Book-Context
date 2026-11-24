"""Chunking (spec section 3.4).

Chunks of about `chunk_tokens`, cut only between paragraphs. The one exception:
a paragraph too long for a single chunk is cut at sentence boundaries, and its ID
is recorded in `split_paragraphs` of every chunk that holds a piece of it.

Each chunk carries read-only context from the previous chunk: its last 2 to 3
paragraphs (`carry_over`). The summary of the last open segment is filled in
during extraction (Phase 2). Body plus context never exceed `chunk_tokens`.
"""

from dataclasses import dataclass

from backend.config import load_config
from backend.pipeline.sentences import render_range
from backend.pipeline.tokens import count_tokens
from backend.schemas import CarryOver, Chunk, NumberedBook

CARRY_PARAGRAPHS = 3
CARRY_SHARE = 8  # context may use up to 1/8 of chunk_tokens


@dataclass
class _Unit:
    """A whole paragraph, or a run of sentences of a paragraph that had to be split."""

    paragraph: int  # index into NumberedBook.paragraphs
    first: int  # sentence slice [first, last)
    last: int
    tokens: int
    split: bool = False
    oversize: bool = False


def make_chunks(book: NumberedBook, chunk_tokens: int | None = None) -> list[Chunk]:
    limit = chunk_tokens or load_config().chunk_tokens
    carry_budget = limit // CARRY_SHARE
    body_budget = limit - carry_budget
    costs = _token_costs(book)

    groups: list[list[_Unit]] = []
    used = 0
    for unit in _units(costs, body_budget):
        if not groups or used + unit.tokens > body_budget:
            groups.append([])
            used = 0
        groups[-1].append(unit)
        used += unit.tokens

    width = max(2, len(str(len(groups))))
    chunks = []
    for index, units in enumerate(groups, start=1):
        first, last = units[0], units[-1]
        chunks.append(
            Chunk(
                index=index,
                id=f"c{index:0{width}d}",
                start=book.paragraphs[first.paragraph].sentences[first.first].id,
                end=book.paragraphs[last.paragraph].sentences[last.last - 1].id,
                first_paragraph=first.paragraph,
                last_paragraph=last.paragraph,
                tokens=sum(unit.tokens for unit in units),
                split_paragraphs=[book.paragraphs[unit.paragraph].id for unit in units if unit.split],
                oversize=any(unit.oversize for unit in units),
                carry_over=_carry_over(book, costs, first, carry_budget) if index > 1 else CarryOver(),
            )
        )
    return chunks


def chunk_text(book: NumberedBook, chunk: Chunk) -> tuple[str, str]:
    """(read-only context, chunk body) as shown to the model."""
    carry = chunk.carry_over
    context = render_range(book, carry.start, carry.end) if carry.start and carry.end else ""
    return context, render_range(book, chunk.start, chunk.end)


def _token_costs(book: NumberedBook) -> list[tuple[int, list[int]]]:
    """Per paragraph: (marker cost, cost of each rendered sentence line).

    Costs are counted per line and summed, which slightly overestimates the
    rendered text, so a chunk is never bigger than its recorded size.
    """
    costs = []
    for paragraph in book.paragraphs:
        marker = count_tokens(paragraph.marker + "\n") if paragraph.marker else 0
        lines = [count_tokens(f"[{sentence.id}] {sentence.text}\n") for sentence in paragraph.sentences]
        costs.append((marker + 1, lines))  # +1 for the blank line between paragraphs
    return costs


def _units(costs: list[tuple[int, list[int]]], budget: int) -> list[_Unit]:
    units = []
    for index, (marker, lines) in enumerate(costs):
        if marker + sum(lines) <= budget:
            units.append(_Unit(index, 0, len(lines), marker + sum(lines)))
            continue
        # The paragraph does not fit in one chunk: cut it at sentence boundaries.
        first, used = 0, marker
        for position, cost in enumerate(lines):
            if position > first and used + cost > budget:
                units.append(_Unit(index, first, position, used, split=True, oversize=used > budget))
                first, used = position, 0
            used += cost
        units.append(_Unit(index, first, len(lines), used, split=first > 0, oversize=used > budget))
    return units


def _carry_over(book: NumberedBook, costs: list[tuple[int, list[int]]], first: _Unit, budget: int) -> CarryOver:
    """The last paragraphs before the chunk, newest first, as far as the budget allows."""
    ranges: list[tuple[int, int, int]] = []  # paragraph index, sentence slice [a, b)
    if first.first > 0:  # the chunk starts inside a split paragraph: its earlier part comes first
        ranges.append((first.paragraph, 0, first.first))
    for index in range(first.paragraph - 1, -1, -1):
        if len(ranges) == CARRY_PARAGRAPHS:
            break
        ranges.append((index, 0, len(costs[index][1])))

    start: str | None = None
    used, count = 0, 0
    for index, a, b in ranges:
        marker, lines = costs[index]
        while a < b and used + marker + sum(lines[a:b]) > budget:
            a += 1  # too long: keep only the paragraph's last sentences
        if a == b:
            break
        used += marker + sum(lines[a:b])
        start = book.paragraphs[index].sentences[a].id
        count += 1
        if a > 0:
            break  # context must stay one continuous stretch
    if start is None:
        return CarryOver()
    previous = book.paragraphs[first.paragraph].sentences[first.first - 1] if first.first > 0 else None
    end = previous.id if previous else book.paragraphs[first.paragraph - 1].sentences[-1].id
    return CarryOver(start=start, end=end, paragraph_count=count, tokens=used)
