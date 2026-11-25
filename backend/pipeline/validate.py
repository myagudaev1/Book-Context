"""Validation and cross-chunk joining of extracted segments (spec section 3.6).

Pydantic (schema) validation and the one retry happen inside llm.call. This
module runs the code checks on what came back:
- sentence IDs exist, start <= end, segment inside its chunk (clamped if not)
- children inside parents, max depth 3, no cycles; siblings do not overlap
- evidence quote found in the segment's text (fuzzy); if not, lower confidence
- segments with `continues_previous` join the previous chunk's last open
  segment when characters and location mostly match
- adjacent small top-level siblings with the same context are merged (the
  safety net against over-splitting)
- consecutive top-level segments with the same narrator at narrative_level >= 1
  become children of one synthetic frame segment, so a story told across many
  chunks (Victor's tale in Frankenstein) comes out as one nested frame

Broken pieces are repaired when cheap (clamp, detach, trim) and dropped
otherwise; drops are counted, never fatal.
"""

import re
from typing import Callable, TypeVar

from rapidfuzz import fuzz

from backend.schemas import (
    BookExtraction,
    Chunk,
    ChunkExtraction,
    ExtractedSegment,
    MAX_SEGMENT_DEPTH,
    NumberedBook,
    Segment,
    SegmentCharacter,
)

QUOTE_PENALTY = 0.3  # confidence lost when the evidence quote is not found
QUOTE_MATCH = 85  # rapidfuzz partial_ratio score needed to accept the quote
CHARACTER_OVERLAP = 0.5  # share of shared names needed to join across chunks
MERGE_MAX_WORDS = 120  # adjacent same-context siblings merge when one is smaller

S = TypeVar("S", bound=Segment)  # Segment or BookSegment: frame helpers keep the type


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
    book: NumberedBook,
    chunks: list[Chunk],
    extractions: dict[str, ChunkExtraction | None],
    frames: bool = True,
) -> BookExtraction:
    """Run all code checks per chunk, then join segments across chunk borders.
    `frames=False` (expository books) skips narrative frame building: an
    argument book has no stories told inside stories, and the extractor's
    narrative levels there only mark the author's voice versus a foreword."""
    index = Index(book)
    segments, failed, dropped = validate_chunks(index, chunks, extractions)
    return finish_extraction(index, segments, failed, dropped, frames)


def validate_chunks(
    index: Index, chunks: list[Chunk], extractions: dict[str, ChunkExtraction | None]
) -> tuple[list[Segment], list[str], int]:
    """First half: per-chunk checks and the joins across chunk borders.
    Returns (segments, failed chunk ids, dropped count). With engine
    gemini_hybrid the label stage runs between this and `finish_extraction`."""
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
    return segments, failed, dropped


def finish_extraction(
    index: Index, segments: list[Segment], failed: list[str], dropped: int, frames: bool = True
) -> BookExtraction:
    """Second half: merge over-split siblings, build narrative frames, count quotes."""
    segments = merge_small_siblings(index, segments)
    if frames:
        segments = build_frames(segments)
    real = [s for s in segments if not s.synthetic]
    found = sum(1 for s in real if s.quote_found)
    return BookExtraction(
        segments=segments,
        failed_chunks=failed,
        dropped_segments=dropped,
        quote_match_rate=round(found / len(real), 3) if real else 1.0,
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
        narrator=raw.narrator,
        narrative_level=raw.narrative_level,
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
    if _normalize(a.narrator) != _normalize(b.narrator) or a.narrative_level != b.narrative_level:
        return False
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


# ---------- safety net: merge over-split siblings ----------


def merge_small_siblings(index: Index, segments: list[Segment]) -> list[Segment]:
    """Merge adjacent top-level siblings that clearly show one ongoing context:
    same location, same on_scene characters, same narrator and kind, no time
    jump — when either of the two is under MERGE_MAX_WORDS words."""
    result: list[Segment] = []
    alias: dict[str, str] = {}  # absorbed segment id -> surviving id
    last_top: int | None = None  # index into result of the last top-level segment
    for segment in segments:
        if segment.parent_id is not None:
            result.append(segment)
            continue
        if last_top is not None and _mergeable(index, result[last_top], segment):
            merged = join_continuation(result[last_top], segment)
            alias[segment.id] = merged.id
            result[last_top] = merged
            continue
        result.append(segment)
        last_top = len(result) - 1
    if alias:
        result = [
            s.model_copy(update={"parent_id": alias[s.parent_id]}) if s.parent_id in alias else s
            for s in result
        ]
    return result


def _mergeable(index: Index, a: Segment, b: Segment) -> bool:
    if index.position[b.start] != index.position[a.end] + 1:
        return False  # not adjacent (a failed chunk or a reordered piece between them)
    if _normalize(a.narrator) != _normalize(b.narrator) or a.narrative_level != b.narrative_level:
        return False
    if a.kind != b.kind or a.time_frame != b.time_frame:
        return False
    if _normalize(a.location or "") != _normalize(b.location or ""):
        return False
    if _names(a) != _names(b):
        return False
    return _word_count(index, a) < MERGE_MAX_WORDS or _word_count(index, b) < MERGE_MAX_WORDS


def _word_count(index: Index, segment: Segment) -> int:
    start, end = index.position[segment.start], index.position[segment.end]
    return index.words_before[end + 1] - index.words_before[start]


# ---------- narrative frames ----------

GENERIC_NARRATORS = {"narrator", "the narrator", "omniscient", "unknown", "unnamed"}
NAME_STOPWORDS = {"the", "a", "mr", "mrs", "miss", "dr", "sir", "lady", "lord", "old", "young"}
MAX_FRAME_LEVEL = 2


def build_frames(segments: list[Segment]) -> list[Segment]:
    """Group consecutive top-level segments told by the same teller at
    narrative_level >= 1 under one synthetic frame segment, so a story told
    across many chunks comes out as one nested frame: Walton's letters contain
    Victor's tale contain the creature's.

    A frame opened by a letter has kind `letter` and holds only the letter: it
    closes at the first non-letter segment and never absorbs what follows.
    Every other frame has kind `story_within_story`.

    The extractor labels one teller inconsistently across parallel chunks
    ("Victor", "Frankenstein", "Victor Frankenstein", "Narrator"), and
    sometimes flips the level, so the grouping leans on code-side repairs:
    narrator names are alias-clustered book-wide by shared name tokens, a
    generic "Narrator" continues the innermost open story frame (never a
    letter frame), a level-0 segment whose narrator matches an open frame is
    absorbed into it, and a new teller starting while a frame is open nests
    inside that frame. A level-0 segment by an unrelated narrator closes every
    open frame. Frames left with a single child are collapsed at the end."""
    cluster = _narrator_clusters(segments)
    out: list[Segment | dict] = []
    stack: list[dict] = []  # open frames, outermost first
    count = 0

    def attach(frame: dict, segment: Segment) -> None:
        if not _is_generic(segment.narrator) and len(segment.narrator) > len(frame["display"]):
            frame["display"] = segment.narrator  # prefer the fullest name seen
        child = segment.model_copy(
            update={"parent_id": frame["id"], "narrative_level": frame["level"]}
        )
        frame["children"].append(child)
        out.append(child)

    for segment in segments:
        if segment.parent_id is not None:
            out.append(segment)
            continue
        if segment.kind != "letter":
            while stack and stack[-1]["kind"] == "letter":
                stack.pop()  # the letter has ended
        name = _normalize(segment.narrator)
        if _is_generic(segment.narrator):
            story = next((f for f in reversed(stack) if f["kind"] == "story_within_story"), None)
            if story is not None:  # an unnamed teller continues the story being told
                del stack[stack.index(story) + 1 :]
                attach(story, segment)
            else:
                stack.clear()
                out.append(segment)
            continue
        home = next((f for f in reversed(stack) if cluster.get(name) == f["cluster"]), None)
        if home is not None:  # same teller, whatever the labelled level says
            del stack[stack.index(home) + 1 :]
            attach(home, segment)
            continue
        if segment.narrative_level == 0:
            stack.clear()
            out.append(segment)
            continue
        # A new teller begins while another story may be open: nest inside it.
        count += 1
        level = min(stack[-1]["level"] + 1, MAX_FRAME_LEVEL) if stack else min(
            max(segment.narrative_level, 1), MAX_FRAME_LEVEL
        )
        frame = {
            "id": f"f{count:02d}",
            "cluster": cluster.get(name),
            "display": segment.narrator,
            "kind": "letter" if segment.kind == "letter" else "story_within_story",
            "level": level,
            "parent_id": stack[-1]["id"] if stack else None,
            "children": [],
        }
        out.append(frame)
        stack.append(frame)
        attach(frame, segment)
    built = [_frame_segment(item) if isinstance(item, dict) else item for item in out]
    return _collapse_single_child_frames(built)


def fold_frames(segments: list[S], teller: Callable[[S], str | None]) -> list[S]:
    """Fold every frame into its parent frame when both are told by the same
    character, as decided by `teller` (frame -> merged character id). Name
    clustering in `build_frames` cannot see that "the dæmon" and "the
    creature" are one teller; the character merge can. Folded frames hand
    their children to the parent; levels are recomputed from the new nesting,
    and single-child frames are collapsed again."""
    while True:
        by_id = {s.id: s for s in segments}
        fold = next(
            (
                f for f in segments
                if f.synthetic and f.parent_id in by_id and by_id[f.parent_id].synthetic
                and teller(f) is not None and teller(f) == teller(by_id[f.parent_id])
            ),
            None,
        )
        if fold is None:
            break
        segments = [
            s.model_copy(update={"parent_id": fold.parent_id}) if s.parent_id == fold.id else s
            for s in segments
            if s.id != fold.id
        ]
    return _collapse_single_child_frames(_frame_levels(segments))


def _frame_levels(segments: list[S]) -> list[S]:
    """A frame's level is its depth among frames (1, 2, capped); segments
    directly inside a frame take the frame's level."""
    by_id = {s.id: s for s in segments}
    level: dict[str, int] = {}

    def frame_level(frame: Segment) -> int:
        if frame.id not in level:
            parent = by_id.get(frame.parent_id) if frame.parent_id else None
            above = frame_level(parent) if parent is not None and parent.synthetic else 0
            level[frame.id] = min(above + 1, MAX_FRAME_LEVEL)
        return level[frame.id]

    out = []
    for s in segments:
        parent = by_id.get(s.parent_id) if s.parent_id else None
        if s.synthetic:
            s = s.model_copy(update={"narrative_level": frame_level(s)})
        elif parent is not None and parent.synthetic:
            s = s.model_copy(update={"narrative_level": frame_level(parent)})
        out.append(s)
    return out


def _collapse_single_child_frames(segments: list[S]) -> list[S]:
    """Drop synthetic frames with exactly one direct child (a segment or a
    sub-frame); the child takes the frame's place. Remaining frames are
    renumbered f01, f02, ... in reading order."""
    while True:
        frames = {s.id: s for s in segments if s.synthetic}
        direct: dict[str, list[str]] = {fid: [] for fid in frames}
        for s in segments:
            if s.parent_id in direct:
                direct[s.parent_id].append(s.id)
        single = {fid: frames[fid].parent_id for fid, kids in direct.items() if len(kids) == 1}
        if not single:
            break
        segments = [
            s.model_copy(update={"parent_id": single[s.parent_id]}) if s.parent_id in single else s
            for s in segments
            if s.id not in single
        ]
    renumber = {
        s.id: f"f{n:02d}" for n, s in enumerate((s for s in segments if s.synthetic), start=1)
    }
    return recompute_frame_bounds([
        s.model_copy(
            update={
                "id": renumber.get(s.id, s.id),
                "parent_id": renumber.get(s.parent_id, s.parent_id),
            }
        )
        for s in segments
    ])


def drop_too_deep(segments: list[S]) -> tuple[list[S], list[str]]:
    """Remove real segments nested deeper than MAX_SEGMENT_DEPTH once frames
    are counted, with everything inside them. Returns the kept segments and
    the ids removed.

    The per-chunk check caps nesting at 3 before frames exist. Frames then add
    up to two levels on top (a tale inside a tale), so a flashback inside a
    scene inside the creature's tale inside Victor's tale is 4 deep. Its text
    stays covered by its parent, so dropping it loses detail, not coverage;
    moving it up instead would make it overlap the parent it came from."""
    by_id = {s.id: s for s in segments}

    def depth(s: S) -> int:
        level, walker, seen = 1, s, {s.id}
        while walker.parent_id in by_id and walker.parent_id not in seen:
            walker = by_id[walker.parent_id]
            seen.add(walker.id)
            level += 1
        return level

    dropped = {s.id for s in segments if not s.synthetic and depth(s) > MAX_SEGMENT_DEPTH}
    while True:  # whatever sits inside a dropped segment goes with it
        inside = {s.id for s in segments if s.parent_id in dropped and s.id not in dropped}
        if not inside:
            break
        dropped |= inside
    if not dropped:
        return segments, []
    return [s for s in segments if s.id not in dropped], sorted(dropped)


def recompute_frame_bounds(segments: list[S]) -> list[S]:
    """Set every synthetic frame's start, end, position_start and
    position_end to the span of its children, innermost frames first. A frame
    is only a container, so after any folding or merging that moves children
    between frames, its stored bounds can be stale. Frames without children
    are left as they are."""
    by_id = {s.id: s for s in segments}
    children: dict[str, list[str]] = {}
    for s in segments:
        if s.parent_id in by_id:
            children.setdefault(s.parent_id, []).append(s.id)
    done: set[str] = set()

    def fix(frame_id: str, path: frozenset[str] = frozenset()) -> S:
        frame = by_id[frame_id]
        if frame_id in done or frame_id in path or not children.get(frame_id):
            return frame
        kids = []
        for kid_id in children[frame_id]:
            kid = by_id[kid_id]
            kids.append(fix(kid_id, path | {frame_id}) if kid.synthetic else kid)
        first = min(kids, key=lambda s: (s.position_start, s.position_end))
        last = max(kids, key=lambda s: (s.position_end, s.position_start))
        frame = frame.model_copy(
            update={
                "start": first.start,
                "end": last.end,
                "position_start": first.position_start,
                "position_end": last.position_end,
                "chunk_id": first.chunk_id,
            }
        )
        by_id[frame_id] = frame
        done.add(frame_id)
        return frame

    for s in segments:
        if s.synthetic:
            fix(s.id)
    return [by_id[s.id] for s in segments]


def _is_generic(narrator: str) -> bool:
    return _normalize(narrator) in GENERIC_NARRATORS


def _name_tokens(name: str) -> set[str]:
    return {t for t in _normalize(name).split() if t not in NAME_STOPWORDS}


def _narrator_clusters(segments: list[Segment]) -> dict[str, int]:
    """Map each non-generic narrator name to an alias-cluster id. Names sharing
    a token are one teller; "Victor Frankenstein" bridges "Victor" and
    "Frankenstein"."""
    names = [
        _normalize(s.narrator) for s in segments if s.narrator and not _is_generic(s.narrator)
    ]
    names = list(dict.fromkeys(names))
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tokens = [_name_tokens(name) or {name} for name in names]
    by_token: dict[str, int] = {}
    for i, token_set in enumerate(tokens):
        for token in token_set:
            if token in by_token:
                parent[find(i)] = find(by_token[token])
            else:
                by_token[token] = i
    return {name: find(i) for i, name in enumerate(names)}


def _frame_segment(frame: dict) -> Segment:
    children: list[Segment] = frame["children"]
    strongest = max(children, key=lambda s: s.emotional_level.intensity)
    return Segment(
        id=frame["id"],
        chunk_id=children[0].chunk_id,
        start=children[0].start,
        end=children[-1].end,
        position_start=children[0].position_start,
        position_end=children[-1].position_end,
        parent_id=frame["parent_id"],
        narrative_mode="scene",
        kind=frame["kind"],
        time_frame="past",
        narrator=frame["display"],
        narrative_level=frame["level"],
        synthetic=True,
        location=None,
        title=f"{frame['display']}'s " + ("letter" if frame["kind"] == "letter" else "tale"),
        summary=f"A continuous stretch of the book narrated by {frame['display']}.",
        characters=[
            SegmentCharacter(name=frame["display"], type="narrator", presence="on_scene", role="main")
        ],
        emotional_level=strongest.emotional_level,
        reader_feeling=strongest.reader_feeling,
        evidence_quote="",
        confidence=round(min(c.confidence for c in children), 2),
    )
