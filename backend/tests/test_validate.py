"""Code checks of section 3.6: IDs, nesting, overlaps, quotes, chunk joining,
the small-sibling merge safety net, and narrative frame building."""

import pytest

from backend.pipeline import chunk as chunk_module
from backend.pipeline.chunk import make_chunks
from backend.pipeline.sentences import number_sentences
from backend.pipeline.validate import (
    Index,
    build_frames,
    fold_frames,
    merge_small_siblings,
    mostly_match,
    validate_and_join,
    validate_chunk,
)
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

CHUNK_LIMIT = 40  # small enough that the short test books split into several chunks


def fake_count_tokens(text: str) -> int:
    """Deterministic stand-in for tiktoken: one token per word, at least one.
    Keeps chunk boundaries identical on machines without the vocabulary file."""
    return max(1, len(text.split()))


@pytest.fixture(autouse=True)
def offline_tokens(monkeypatch):
    monkeypatch.setattr(chunk_module, "count_tokens", fake_count_tokens)


def whole_book_chunk():
    return make_chunks(BOOK, chunk_tokens=100_000)[0]  # everything in one chunk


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
    return validate_chunk(Index(BOOK), whole_book_chunk(), ChunkExtraction(segments=list(segments)))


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
    chunks = make_chunks(book, chunk_tokens=CHUNK_LIMIT)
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
    chunks = make_chunks(book, chunk_tokens=CHUNK_LIMIT)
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


def test_small_adjacent_same_context_siblings_merge():
    kept, _ = validate(
        seg("a", 1, 3, characters=on_scene("Anna"), location="the kitchen"),
        seg("b", 4, 6, characters=on_scene("Anna"), location="the kitchen"),
        seg("c", 7, 12, characters=on_scene("Anna"), location="the garden"),
    )
    merged = merge_small_siblings(Index(BOOK), kept)
    assert [(s.start, s.end) for s in merged] == [
        ("P0001.S1", "P0006.S1"),
        ("P0007.S1", "P0012.S1"),  # different location: not merged
    ]
    assert merged[0].joined_from  # remembers the absorbed sibling


def test_merge_requires_same_context():
    index = Index(BOOK)
    kitchen = dict(characters=on_scene("Anna"), location="the kitchen")
    jump, _ = validate(
        seg("a", 1, 3, **kitchen),
        seg("b", 4, 6, time_frame="past", kind="flashback", **kitchen),
    )
    assert len(merge_small_siblings(index, jump)) == 2  # time jump
    people, _ = validate(
        seg("a", 1, 3, **kitchen),
        seg("b", 4, 6, characters=on_scene("Zoya"), location="the kitchen"),
    )
    assert len(merge_small_siblings(index, people)) == 2  # different people on scene
    teller, _ = validate(
        seg("a", 1, 3, **kitchen),
        seg("b", 4, 6, narrator="Victor", narrative_level=1, **kitchen),
    )
    assert len(merge_small_siblings(index, teller)) == 2  # different narrator


def test_two_large_siblings_stay_separate():
    book = number_sentences(
        [Section(title=None, paragraphs=["big " * 130 + "stone.", "big " * 130 + "stone."])],
        chapters=False,
    )
    chunk = make_chunks(book, chunk_tokens=100_000)[0]
    extraction = ChunkExtraction(
        segments=[seg("a", 1, 1, evidence_quote="big big"), seg("b", 2, 2, evidence_quote="big big")]
    )
    kept, _ = validate_chunk(Index(book), chunk, extraction)
    assert len(merge_small_siblings(Index(book), kept)) == 2  # both over the word limit


def test_merge_reparents_the_absorbed_siblings_children():
    kept, _ = validate(
        seg("a", 1, 4),
        seg("b", 5, 12),
        seg("c", 6, 7, parent_local_id="b", kind="flashback", time_frame="past"),
    )
    merged = merge_small_siblings(Index(BOOK), kept)
    tops = [s for s in merged if s.parent_id is None]
    assert len(tops) == 1
    child = next(s for s in merged if s.kind == "flashback")
    assert child.parent_id == tops[0].id


def test_frames_group_consecutive_told_story_segments():
    kept, _ = validate(
        seg("w1", 1, 2, narrator="Walton", characters=on_scene("Walton")),
        seg("v1", 3, 3, narrator="Victor", narrative_level=1, characters=on_scene("Victor")),
        seg("v2", 4, 5, narrator="Victor", narrative_level=1, characters=on_scene("Elizabeth")),
        seg("m1", 6, 7, narrator="the creature", narrative_level=2, characters=on_scene("the creature")),
        seg("m2", 8, 8, narrator="the creature", narrative_level=2, characters=on_scene("Felix")),
        seg("v3", 9, 10, narrator="Victor", narrative_level=1, characters=on_scene("Henry")),
        seg("w2", 11, 12, narrator="Walton", characters=on_scene("Margaret")),
    )
    framed = build_frames(kept)
    frames = [s for s in framed if s.synthetic]
    assert [(f.id, f.narrator, f.narrative_level) for f in frames] == [
        ("f01", "Victor", 1),
        ("f02", "the creature", 2),
    ]
    outer, inner = frames
    assert inner.parent_id == outer.id
    by_title = {s.title: s for s in framed}
    assert by_title["Segment v1"].parent_id == outer.id
    assert by_title["Segment m1"].parent_id == inner.id
    assert by_title["Segment v3"].parent_id == outer.id  # the outer tale resumes
    assert by_title["Segment w1"].parent_id is None and by_title["Segment w2"].parent_id is None
    assert (outer.start, outer.end) == ("P0003.S1", "P0010.S1")
    assert outer.kind == "story_within_story" and outer.time_frame == "past"


def test_frames_survive_narrator_label_drift():
    """Alias labels, a generic "Narrator", and a mislabelled level-0 stretch all
    stay inside the one open frame; only an unrelated level-0 narrator closes it."""
    kept, _ = validate(
        seg("w1", 1, 2, narrator="Robert Walton", characters=on_scene("Walton")),
        seg("v1", 3, 4, narrator="Victor", narrative_level=1, characters=on_scene("A")),
        seg("v2", 5, 6, narrator="Victor Frankenstein", narrative_level=1, characters=on_scene("B")),
        seg("v3", 7, 8, narrator="Frankenstein", narrative_level=0, characters=on_scene("C")),
        seg("v4", 9, 10, narrator="Narrator", narrative_level=1, characters=on_scene("D")),
        seg("w2", 11, 12, narrator="Walton", characters=on_scene("E")),
    )
    framed = build_frames(kept)
    frames = [s for s in framed if s.synthetic]
    assert len(frames) == 1
    frame = frames[0]
    assert frame.narrator == "Victor Frankenstein"  # the fullest alias wins
    by_title = {s.title: s for s in framed}
    for title in ("Segment v1", "Segment v2", "Segment v3", "Segment v4"):
        assert by_title[title].parent_id == frame.id
        assert by_title[title].narrative_level == 1  # repaired to the frame's level
    assert by_title["Segment w2"].parent_id is None


def test_level_zero_closes_open_frames():
    kept, _ = validate(
        seg("v1", 1, 2, narrator="Victor", narrative_level=1, characters=on_scene("A")),
        seg("v2", 3, 4, narrator="Victor", narrative_level=1, characters=on_scene("B")),
        seg("w", 5, 8, narrator="Walton", characters=on_scene("C")),
        seg("v3", 9, 10, narrator="Victor", narrative_level=1, characters=on_scene("D")),
        seg("v4", 11, 12, narrator="Victor", narrative_level=1, characters=on_scene("E")),
    )
    frames = [s for s in build_frames(kept) if s.synthetic]
    assert len(frames) == 2  # the level-0 interruption splits the tale in two


def test_letter_frame_closes_at_the_end_of_the_letter():
    """A letter frame holds only the letter: the closing scene after it, even
    when labelled "Narrator" at level 1, is not absorbed."""
    kept, _ = validate(
        seg("s", 1, 4, narrator="Watson", characters=on_scene("Watson", "Holmes")),
        seg("l1", 5, 6, kind="letter", narrator="Irene Adler", narrative_level=1,
            characters=on_scene("Irene Adler")),
        seg("l2", 7, 8, kind="letter", narrator="Irene Adler", narrative_level=1,
            characters=on_scene("Irene Adler", "Godfrey")),
        seg("e1", 9, 10, narrator="Narrator", narrative_level=1, characters=on_scene("Holmes", "King")),
        seg("e2", 11, 12, narrator="Narrator", narrative_level=1, characters=on_scene("Watson")),
    )
    framed = build_frames(kept)
    frames = [s for s in framed if s.synthetic]
    assert len(frames) == 1
    letter = frames[0]
    assert letter.kind == "letter" and letter.title == "Irene Adler's letter"
    assert (letter.start, letter.end) == ("P0005.S1", "P0008.S1")
    by_title = {s.title: s for s in framed}
    assert by_title["Segment l2"].parent_id == letter.id
    assert by_title["Segment e1"].parent_id is None  # the ending is not absorbed
    assert by_title["Segment e2"].parent_id is None


def test_generic_narrator_continues_a_story_frame_beneath_a_closed_letter():
    kept, _ = validate(
        seg("v1", 1, 2, narrator="Victor", narrative_level=1, characters=on_scene("Victor")),
        seg("l1", 3, 4, kind="letter", narrator="Elizabeth", narrative_level=2,
            characters=on_scene("Elizabeth")),
        seg("l2", 5, 6, kind="letter", narrator="Elizabeth", narrative_level=2,
            characters=on_scene("Elizabeth")),
        seg("n", 7, 8, narrator="Narrator", narrative_level=1, characters=on_scene("Victor")),
        seg("w", 9, 12, narrator="Walton", characters=on_scene("Walton")),
    )
    framed = build_frames(kept)
    story, letter = [s for s in framed if s.synthetic]
    assert story.kind == "story_within_story" and letter.kind == "letter"
    assert letter.parent_id == story.id
    by_title = {s.title: s for s in framed}
    assert by_title["Segment n"].parent_id == story.id  # back in Victor's tale, not the letter


def test_single_child_frames_are_collapsed():
    kept, _ = validate(
        seg("s1", 1, 4, narrator="Watson", characters=on_scene("Watson")),
        seg("h", 5, 8, kind="story_within_story", narrator="Holmes", narrative_level=1,
            characters=on_scene("Holmes")),
        seg("s2", 9, 12, narrator="Watson", characters=on_scene("Watson")),
    )
    framed = build_frames(kept)
    assert not any(s.synthetic for s in framed)
    told = next(s for s in framed if s.title == "Segment h")
    assert told.parent_id is None and told.narrative_level == 1 and told.narrator == "Holmes"


def test_collapsing_reparents_to_the_grandparent_and_renumbers():
    """A level-2 frame with one child collapses; its child joins the outer frame,
    and the surviving frames are renumbered without gaps."""
    kept, _ = validate(
        seg("x1", 1, 2, narrator="Xena", narrative_level=1, characters=on_scene("Xena")),
        seg("x2", 3, 4, narrator="Xena", narrative_level=1, characters=on_scene("Xena")),
        seg("w", 5, 6, narrator="Walton", characters=on_scene("Walton")),
        seg("v1", 7, 8, narrator="Victor", narrative_level=1, characters=on_scene("Victor")),
        seg("m", 9, 10, narrator="the creature", narrative_level=2, characters=on_scene("Felix")),
        seg("v2", 11, 12, narrator="Victor", narrative_level=1, characters=on_scene("Victor")),
    )
    framed = build_frames(kept)
    frames = [s for s in framed if s.synthetic]
    assert [f.id for f in frames] == ["f01", "f02"]
    victor = frames[1]
    by_title = {s.title: s for s in framed}
    assert by_title["Segment m"].parent_id == victor.id
    assert {s.parent_id for s in framed if s.parent_id} <= {f.id for f in frames}


def test_synthetic_frames_do_not_affect_the_quote_match_rate():
    book, chunks = make_two_chunk_book()
    _, extractions = two_chunk_extractions(book, chunks[:2], continues=False)
    for n, extraction in enumerate(extractions.values()):
        for raw in extraction.segments:
            raw.narrator = "Victor"
            raw.narrative_level = 1
            raw.location = f"place {n}"  # distinct contexts, so the safety net keeps both
    extractions.update({c.id: ChunkExtraction(segments=[]) for c in chunks[2:]})
    result = validate_and_join(book, chunks, extractions)
    assert any(s.synthetic for s in result.segments)
    assert result.quote_match_rate == 1.0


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


# ---------- folding frames by merged character (Phase 3 fix) ----------


def creature_book():
    """Walton > Victor's tale > the creature's tale, but the creature is
    labelled "the dæmon" in one chunk and "Creature" in the next: name
    clustering nests a second frame inside the first."""
    kept, _ = validate(
        seg("w", 1, 2, narrator="Walton", characters=on_scene("Walton")),
        seg("v1", 3, 3, narrator="Victor", narrative_level=1, characters=on_scene("A")),
        seg("d1", 4, 5, narrator="the dæmon", narrative_level=2, characters=on_scene("B")),
        seg("d2", 6, 6, narrator="the dæmon", narrative_level=2, characters=on_scene("C")),
        seg("c1", 7, 8, narrator="Creature", narrative_level=2, characters=on_scene("D")),
        seg("c2", 9, 10, narrator="Creature", narrative_level=2, characters=on_scene("E")),
        seg("v2", 11, 12, narrator="Victor", narrative_level=1, characters=on_scene("F")),
    )
    return build_frames(kept)


TELLERS = {"victor": "ch001", "the dæmon": "ch002", "creature": "ch002"}


def teller(frame):
    return TELLERS.get(frame.narrator.lower())


def test_name_clustering_alone_nests_one_teller_twice():
    frames = [s for s in creature_book() if s.synthetic]
    assert [f.narrator for f in frames] == ["Victor", "the dæmon", "Creature"]
    assert frames[2].parent_id == frames[1].id  # the same teller nested in itself


def test_fold_frames_merges_a_frame_into_its_same_teller_parent():
    folded = fold_frames(creature_book(), teller)
    frames = [s for s in folded if s.synthetic]
    assert [(f.id, f.narrator, f.narrative_level) for f in frames] == [
        ("f01", "Victor", 1),
        ("f02", "the dæmon", 2),
    ]
    by_title = {s.title: s for s in folded}
    for name in ("d1", "d2", "c1", "c2"):
        assert by_title[f"Segment {name}"].parent_id == "f02"
        assert by_title[f"Segment {name}"].narrative_level == 2
    assert by_title["Segment v2"].parent_id == "f01"
    assert by_title["Segment w"].parent_id is None


def _covers_children(segments):
    by_id = {s.id: s for s in segments}
    for frame in (s for s in segments if s.synthetic):
        kids = [s for s in segments if s.parent_id == frame.id]
        assert frame.position_start == min(k.position_start for k in kids), frame.id
        assert frame.position_end == max(k.position_end for k in kids), frame.id
        first = min(kids, key=lambda k: k.position_start)
        last = max(kids, key=lambda k: k.position_end)
        assert (frame.start, frame.end) == (first.start, last.end), frame.id
    return by_id


def test_fold_frames_recomputes_frame_bounds_from_children():
    """Regression (Frankenstein f02): folding the "Creature" frame into "the
    dæmon" hands it c1 and c2, which run past d2. The frame must grow to
    cover them, or it ends before its own children."""
    folded = fold_frames(creature_book(), teller)
    by_title = {s.title: s for s in folded}
    f02 = next(s for s in folded if s.id == "f02")
    assert f02.end == by_title["Segment c2"].end
    assert f02.position_end == by_title["Segment c2"].position_end
    _covers_children(folded)


def test_build_frames_bounds_cover_nested_sub_frames():
    _covers_children(creature_book())


def test_fold_frames_keeps_different_tellers_apart():
    before = creature_book()
    folded = fold_frames(before, lambda frame: frame.narrator)  # every name a different person
    assert [s.id for s in folded if s.synthetic] == [s.id for s in before if s.synthetic]


def test_fold_frames_recomputes_levels_when_a_middle_frame_goes():
    """Victor (1) > dæmon (2) > Creature (2): if Victor and the dæmon were one
    teller, the creature frame moves up to level 2 under the merged frame and
    the folded frame's own segments become level 1."""
    folded = fold_frames(creature_book(), lambda f: "ch001" if f.narrator in ("Victor", "the dæmon") else "ch002")
    frames = {s.narrator: s for s in folded if s.synthetic}
    assert set(frames) == {"Victor", "Creature"}
    assert frames["Creature"].parent_id == frames["Victor"].id
    assert frames["Creature"].narrative_level == 2
    by_title = {s.title: s for s in folded}
    assert by_title["Segment d1"].narrative_level == 1


def test_expository_books_get_no_frames():
    book, chunks = make_two_chunk_book()
    _, extractions = two_chunk_extractions(book, chunks[:2], continues=False)
    for n, extraction in enumerate(extractions.values()):
        for raw in extraction.segments:
            raw.narrator, raw.narrative_level, raw.location = "Robert", 1, f"place {n}"
    extractions.update({c.id: ChunkExtraction(segments=[]) for c in chunks[2:]})
    with_frames = validate_and_join(book, chunks, extractions)
    without = validate_and_join(book, chunks, extractions, frames=False)
    assert any(s.synthetic for s in with_frames.segments)
    assert not any(s.synthetic for s in without.segments)
    assert all(s.parent_id is None and s.narrative_level == 1 for s in without.segments)


def test_segments_nested_too_deep_once_frames_count_are_dropped():
    from backend.pipeline.validate import drop_too_deep
    from backend.tests.factories import plain

    segments = [
        plain("f01", 0.1, 0.9, synthetic=True),  # Victor's tale
        plain("f02", 0.3, 0.6, synthetic=True, parent_id="f01"),  # the creature's tale inside it
        plain("c08-04", 0.3, 0.5, parent_id="f02"),  # a scene of that tale: depth 3
        plain("c08-05", 0.35, 0.4, parent_id="c08-04"),  # a flashback inside the scene: depth 4
        plain("c08-06", 0.36, 0.38, parent_id="c08-05"),  # and something inside the flashback
        plain("c02-01", 0.1, 0.2, parent_id="f01"),
        plain("c02-02", 0.12, 0.15, parent_id="c02-01"),  # depth 3: fine
    ]
    kept, dropped = drop_too_deep(segments)
    assert dropped == ["c08-05", "c08-06"]
    assert [s.id for s in kept] == ["f01", "f02", "c08-04", "c02-01", "c02-02"]
    assert drop_too_deep(kept) == (kept, [])
