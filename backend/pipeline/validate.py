"""Validation and cross-chunk joining of extracted segments (spec section 3.6).

Pydantic (schema) validation and the one retry happen inside llm.call. This
module runs the code checks on what came back:
- sentence IDs exist, start <= end, segment inside its chunk (clamped if not)
- children inside parents, max depth 3, no cycles; siblings do not overlap
- evidence quote found in the segment's text (fuzzy); if not, lower confidence
- segments with `continues_previous` join the previous chunk's last open
  segment when characters and location mostly match

Broken pieces are repaired when cheap (clamp, detach, trim) and dropped
otherwise; drops are counted, never fatal.
"""

import re

from rapidfuzz import fuzz

from backend.schemas import (
    BookExtraction,
    Chunk,
    ChunkExtraction,
    ExtractedSegment,
    MAX_SEGMENT_DEPTH,
    NumberedBook,
    Segment,
)

QUOTE_PENALTY = 0.3  # confidence lost when the evidence quote is not found
QUOTE_MATCH = 85  # rapidfuzz partial_ratio score needed to accept the quote
CHARACTER_OVERLAP = 0.5  # share of shared names needed to join across chunks


class Index:
    """Sentence IDs in reading order: position lookup, range text, word offsets."""

    def __init__(self, book: NumberedBook) -> None:
        self.sentences = [s for p in book.paragraphs for s in p.sentences]
        self.position = {s.id: i for i, s in enumerate(self.sentences)}
        self.words_before = [0]
        for sentence in self.sentences:
            self.words_before.append(self.words_before[-1] + len(sentence.text.split()))
        self.total_words = self.words_before[-1] or 1

    def id_at(self, position: int) -> str:
        return self.sentences[position].id

    def text(self, start: int, end: int) -> str:
        return " ".join(s.text for s in self.sentences[start : end + 1])

    def span(self, start: int, end: int) -> tuple[float, float]:
        """(position_start, position_end): word offsets in the book, 0 to 1."""
        return (
            round(self.words_before[start] / self.total_words, 6),
            round(self.words_before[end + 1] / self.total_words, 6),
        )


def validate_and_join(
    book: NumberedBook, chunks: list[Chunk], extractions: dict[str, ChunkExtraction | None]
) -> BookExtraction:
    """Run all code checks per chunk, then join segments across chunk borders."""
    index = Index(book)
    segments: list[Segment] = []
    failed: list[str] = []
    dropped = 0
    for chunk in chunks:
        extraction = extractions.get(chunk.id)
        if extraction is None:
            failed.append(chunk.id)
            continue
        kept, lost = validate_chunk(index, chunk, extraction)
        _join_boundary(index, segments, kept)
        segments.extend(kept)
        dropped += lost
    found = sum(1 for s in segments if s.quote_found)
    return BookExtraction(
        segments=segments,
        failed_chunks=failed,
        dropped_segments=dropped,
        quote_match_rate=round(found / len(segments), 3) if segments else 1.0,
    )


# ---------- per-chunk checks ----------


def validate_chunk(
    index: Index, chunk: Chunk, extraction: ChunkExtraction
) -> tuple[list[Segment], int]:
    """Returns the chunk's valid segments with canonical IDs, plus the drop count."""
    total = len(extraction.segments)
    low, high = index.position[chunk.start], index.position[chunk.end]

    rows: list[dict] = []  # raw segment + resolved positions, keyed by the model's local id
    seen: set[str] = set()
    for raw in extraction.segments:
        start, end = index.position.get(raw.start), index.position.get(raw.end)
        if start is None or end is None or start > end or raw.local_id in seen:
            continue
        if end < low or start > high:
            continue  # entirely outside the chunk
        seen.add(raw.local_id)
        rows.append({"raw": raw, "start": max(start, low), "end": min(end, high)})

    by_local = {row["raw"].local_id: row for row in rows}
    for row in rows:
        row["parent"] = _direct_parent(row, by_local)
    # Nested deeper than the spec allows, or cyclic: drop (descendants go with it,
    # because their chains are deeper still).
    rows = [row for row in rows if not _too_deep_or_cyclic(row)]
    _trim_sibling_overlaps(rows)
    kept = [row for row in rows if row["start"] <= row["end"]]
    alive = {id(row) for row in kept}
    for row in kept:  # a dropped parent passes its children to the nearest kept ancestor
        while row["parent"] is not None and id(row["parent"]) not in alive:
            row["parent"] = row["parent"]["parent"]
    rows = kept

    rows.sort(key=lambda row: (row["start"], -row["end"]))
    ids = {row["raw"].local_id: f"{chunk.id}-{n:02d}" for n, row in enumerate(rows, start=1)}
    segments = [_build(index, chunk, row, ids) for row in rows]
    return segments, total - len(segments)


def _direct_parent(row: dict, by_local: dict[str, dict]) -> dict | None:
    """The row's parent, or None if it is missing or the child escapes its bounds."""
    raw: ExtractedSegment = row["raw"]
    parent = by_local.get(raw.parent_local_id) if raw.parent_local_id else None
    if parent is None or parent is row:
        return None
    if not (parent["start"] <= row["start"] and row["end"] <= parent["end"]):
        return None  # child escapes its parent: detach
    return parent


def _too_deep_or_cyclic(row: dict) -> bool:
    """Run after every row's parent link is set. Depth capping also bounds cycles."""
    depth, walker = 1, row
    while walker["parent"] is not None:
        walker = walker["parent"]
        depth += 1
        if walker is row or depth > MAX_SEGMENT_DEPTH:
            return True
    return False


def _trim_sibling_overlaps(rows: list[dict]) -> None:
    """Same-parent segments must not overlap: the later one is trimmed, maybe to nothing."""
    groups: dict[int, list[dict]] = {}
    for row in rows:
        groups.setdefault(id(row["parent"]) if row["parent"] else 0, []).append(row)
    for group in groups.values():
        group.sort(key=lambda row: (row["start"], -row["end"]))
        reach = -1
        for row in group:
            if row["start"] <= reach:
                row["start"] = reach + 1
            reach = max(reach, row["end"])


def _build(index: Index, chunk: Chunk, row: dict, ids: dict[str, str]) -> Segment:
    raw: ExtractedSegment = row["raw"]
    found = _quote_found(raw.evidence_quote, index.text(row["start"], row["end"]))
    position_start, position_end = index.span(row["start"], row["end"])
    return Segment(
        id=ids[raw.local_id],
        chunk_id=chunk.id,
        start=index.id_at(row["start"]),
        end=index.id_at(row["end"]),
        position_start=position_start,
        position_end=position_end,
        parent_id=ids[row["parent"]["raw"].local_id] if row["parent"] else None,
        narrative_mode=raw.narrative_mode,
        kind=raw.kind,
        time_frame=raw.time_frame,
        location=raw.location,
        title=raw.title,
        summary=raw.summary,
        characters=raw.characters,
        emotional_level=raw.emotional_level,
        reader_feeling=raw.reader_feeling,
        evidence_quote=raw.evidence_quote,
        storyline_hint=raw.storyline_hint,
        confidence=raw.confidence if found else round(max(0.0, raw.confidence - QUOTE_PENALTY), 2),
        quote_found=found,
        continues_previous=raw.continues_previous and row["parent"] is None,
        joined_from=[],
    )


# ---------- evidence quote ----------


def _quote_found(quote: str, text: str) -> bool:
    """Fuzzy: the quote appears somewhere in the segment text, small slips allowed."""
    quote, text = _normalize(quote), _normalize(text)
    if not quote:
        return False
    return quote in text or fuzz.partial_ratio(quote, text) >= QUOTE_MATCH


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


# ---------- joining across chunk borders ----------


def _join_boundary(index: Index, done: list[Segment], incoming: list[Segment]) -> None:
    """Merge the new chunk's continuation segment into the last open segment so far.

    `done` holds the validated segments of earlier chunks, `incoming` the next
    chunk's; both are changed in place. The join only happens when the two
    segments are adjacent (so a failed chunk in between blocks it) and their
    characters and location mostly match.
    """
    head = next((s for s in incoming if s.parent_id is None), None)
    if head is None or not head.continues_previous or not done:
        return
    previous = max(
        (s for s in done if s.parent_id is None), key=lambda s: index.position[s.end], default=None
    )
    if previous is None or index.position[head.start] != index.position[previous.end] + 1:
        return
    if not mostly_match(previous, head):
        return
    merged = join_continuation(previous, head)
    done[done.index(previous)] = merged
    incoming.remove(head)
    for segment in incoming:
        if segment.parent_id == head.id:
            segment.parent_id = merged.id


def join_continuation(previous: Segment, continuation: Segment) -> Segment:
    """One merged segment spanning the chunk border. Keeps the earlier segment's
    identity; the more intense half provides the emotional level."""
    stronger = max(
        (previous, continuation), key=lambda s: s.emotional_level.intensity
    ).emotional_level
    known = {_normalize(c.name) for c in previous.characters}
    new = [c for c in continuation.characters if _normalize(c.name) not in known]
    return previous.model_copy(
        update={
            "end": continuation.end,
            "position_end": continuation.position_end,
            "characters": [*previous.characters, *new],
            "emotional_level": stronger,
            "confidence": round(min(previous.confidence, continuation.confidence), 2),
            "quote_found": previous.quote_found or continuation.quote_found,
            "joined_from": [*previous.joined_from, continuation.id],
        }
    )


def mostly_match(a: Segment, b: Segment) -> bool:
    """Characters and location similar enough to be the same ongoing context."""
    names_a, names_b = _names(a), _names(b)
    if names_a and names_b:
        overlap = len(names_a & names_b) / min(len(names_a), len(names_b))
        if overlap < CHARACTER_OVERLAP:
            return False
    if a.location and b.location:
        la, lb = _normalize(a.location), _normalize(b.location)
        return la in lb or lb in la
    return True


def _names(segment: Segment) -> set[str]:
    return {
        _normalize(c.name)
        for c in segment.characters
        if c.presence == "on_scene" and _normalize(c.name) not in ("", "narrator")
    }
