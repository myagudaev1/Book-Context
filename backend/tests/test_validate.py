"""Code checks of section 3.6: IDs, nesting, overlaps, quotes, chunk joining."""

from backend.pipeline.chunk import make_chunks
from backend.pipeline.sentences import number_sentences
from backend.pipeline.validate import Index, mostly_match, validate_and_join, validate_chunk
from backend.schemas import (
    ChunkExtraction,
    EmotionalLevel,
    ExtractedSegment,
    ReaderFeeling,
    Section,
    SegmentCharacter,
)

# A book with 12 one-sentence paragraphs: IDs P0001.S1 .. P0012.S1.
BOOK = number_sentences(
    [Section(title="Chapter 1", paragraphs=[f"Sentence number {n} of the story." for n in range(1, 13)])]
)
CHUNK = make_chunks(BOOK, chunk_tokens=100_000)[0]  # everything in one chunk


def seg(local_id: str, start: int, end: int, **kwargs) -> ExtractedSegment:
    defaults = dict(
        narrative_mode="scene",
        kind="scene",
        time_frame="present",
        title=f"Segment {local_id}",
        summary="Something happens.",
        emotional_level=EmotionalLevel(intensity=5, valence=0, dominant_emotion="curiosity"),
        reader_feeling=ReaderFeeling(primary="curiosity", why="It moves along."),
        evidence_quote=f"Sentence number {start} of the story.",
        confidence=0.9,
    )
    defaults.update(kwargs)
    return ExtractedSegment(
        local_id=local_id, start=f"P{start:04d}.S1", end=f"P{end:04d}.S1", **defaults
    )


def validate(*segments: ExtractedSegment):
    return validate_chunk(Index(BOOK), CHUNK, ChunkExtraction(segments=list(segments)))


def on_scene(*names: str) -> list[SegmentCharacter]:
    return [SegmentCharacter(name=name, presence="on_scene") for name in names]


def test_canonical_ids_and_order():
    kept, dropped = validate(seg("b", 7, 12), seg("a", 1, 6))
    assert dropped == 0
    assert [(s.id, s.start, s.end) for s in kept] == [
        ("c01-01", "P0001.S1", "P0006.S1"),
        ("c01-02", "P0007.S1", "P0012.S1"),
    ]


def test_unknown_ids_and_reversed_ranges_are_dropped():
    kept, dropped = validate(seg("a", 1, 6), seg("bad", 99, 99), seg("rev", 9, 7))
    assert [s.id for s in kept] == ["c01-01"]
    assert dropped == 2


def test_segment_spilling_out_of_the_chunk_is_clamped():
    book = number_sentences(
        [Section(title=None, paragraphs=[f"Word {n}." for n in range(1, 13)])], chapters=False
    )
    chunks = make_chunks(book, chunk_tokens=120)
    assert len(chunks) > 1
    second = chunks[1]
    extraction = ChunkExtraction(segments=[seg("a", 1, 12)])  # covers the whole book
    kept, _ = validate_chunk(Index(book), second, extraction)
    assert kept[0].start == second.start and kept[0].end == second.end


def test_nesting_child_inside_parent_is_kept():
    kept, _ = validate(seg("p", 1, 10), seg("c", 3, 5, parent_local_id="p", kind="flashback"))
    child = next(s for s in kept if s.kind == "flashback")
    parent = next(s for s in kept if s.kind == "scene")
    assert child.parent_id == parent.id


def test_child_escaping_its_parent_is_detached():
    kept, _ = validate(seg("p", 1, 5), seg("c", 3, 9, parent_local_id="p"))
    assert all(s.parent_id is None for s in kept)


def test_nesting_deeper_than_three_is_dropped():
    kept, dropped = validate(
        seg("a", 1, 12),
        seg("b", 2, 11, parent_local_id="a"),
        seg("c", 3, 10, parent_local_id="b"),
        seg("d", 4, 9, parent_local_id="c"),
    )
    assert {s.title for s in kept} == {"Segment a", "Segment b", "Segment c"}
    assert dropped == 1
    by_id = {s.id: s for s in kept}
    for segment in kept:  # everything kept stays within the depth limit
        depth, walker = 1, segment
        while walker.parent_id:
            walker = by_id[walker.parent_id]
            depth += 1
        assert depth <= 3


def test_overlapping_siblings_are_trimmed():
    kept, dropped = validate(seg("a", 1, 6), seg("b", 5, 12))
    assert dropped == 0
    assert [(s.start, s.end) for s in kept] == [("P0001.S1", "P0006.S1"), ("P0007.S1", "P0012.S1")]


def test_sibling_swallowed_by_overlap_is_dropped():
    kept, dropped = validate(seg("a", 1, 10), seg("b", 3, 8))
    assert [s.id for s in kept] == ["c01-01"]
    assert dropped == 1


def test_missing_evidence_quote_lowers_confidence():
    good, _ = validate(seg("a", 1, 6))
    bad, _ = validate(seg("a", 1, 6, evidence_quote="Words that never appear anywhere at all."))
    assert good[0].quote_found and good[0].confidence == 0.9
    assert not bad[0].quote_found and bad[0].confidence == 0.6


def test_quote_match_is_fuzzy():
    kept, _ = validate(seg("a", 1, 6, evidence_quote='"Sentence number 2... of the story"'))
    assert kept[0].quote_found


def test_mostly_match_rules():
    a, _ = validate(seg("x", 1, 6, characters=on_scene("Anna", "Boris"), location="the kitchen"))
    b, _ = validate(seg("x", 7, 12, characters=on_scene("Anna", "Boris"), location="kitchen"))
    c, _ = validate(seg("x", 7, 12, characters=on_scene("Vera", "Gleb"), location="the kitchen"))
    assert mostly_match(a[0], b[0])
    assert not mostly_match(a[0], c[0])


def make_two_chunk_book(paragraphs: int = 12):
    book = number_sentences(
        [Section(title=None, paragraphs=[f"Word {n}." for n in range(1, paragraphs + 1)])],
        chapters=False,
    )
    chunks = make_chunks(book, chunk_tokens=120)
    assert len(chunks) >= 2
    return book, chunks


def two_chunk_extractions(book, chunks, continues: bool, characters_b=None):
    index = Index(book)
    first_start = int(chunks[0].start[1:5])
    first_end = int(chunks[0].end[1:5])
    second_start = int(chunks[1].start[1:5])
    second_end = int(chunks[1].end[1:5])
    a = seg("a", first_start, first_end, characters=on_scene("Anna"),
            evidence_quote=f"Word {first_start}.")
    b = seg("b", second_start, second_end, continues_previous=continues,
            characters=characters_b if characters_b is not None else on_scene("Anna"),
            evidence_quote=f"Word {second_start}.",
            emotional_level=EmotionalLevel(intensity=8, valence=-2, dominant_emotion="fear"))
    return index, {chunks[0].id: ChunkExtraction(segments=[a]), chunks[1].id: ChunkExtraction(segments=[b])}


def test_continuation_joins_across_chunks():
    book, chunks = make_two_chunk_book()
    _, extractions = two_chunk_extractions(book, chunks[:2], continues=True)
    extractions.update({c.id: ChunkExtraction(segments=[]) for c in chunks[2:]})
    result = validate_and_join(book, chunks, extractions)
    joined = result.segments[0]
    assert joined.start == chunks[0].start and joined.end == chunks[1].end
    assert joined.joined_from  # remembers the merged piece
    assert joined.emotional_level.intensity == 8  # the more intense half wins


def test_continuation_without_matching_characters_stays_separate():
    book, chunks = make_two_chunk_book()
    _, extractions = two_chunk_extractions(
        book, chunks[:2], continues=True, characters_b=on_scene("Zoya")
    )
    extractions.update({c.id: ChunkExtraction(segments=[]) for c in chunks[2:]})
    result = validate_and_join(book, chunks, extractions)
    tops = [s for s in result.segments if s.parent_id is None]
    assert len(tops) == 2
    assert tops[1].continues_previous  # left marked, not silently merged


def test_failed_chunk_blocks_the_join_and_is_reported():
    book, chunks = make_two_chunk_book(paragraphs=30)
    assert len(chunks) >= 3
    _, extractions = two_chunk_extractions(book, [chunks[0], chunks[2]], continues=True)
    extractions[chunks[1].id] = None  # the middle chunk failed
    for chunk in chunks[3:]:
        extractions[chunk.id] = ChunkExtraction(segments=[])
    result = validate_and_join(book, chunks, extractions)
    assert result.failed_chunks == [chunks[1].id]
    tops = [s for s in result.segments if s.parent_id is None]
    assert len(tops) == 2  # not joined across the gap
