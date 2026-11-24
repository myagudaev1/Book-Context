"""validate_book: the final gate before book.json is saved."""

import pytest

from backend.pipeline.run import BookValidationError, validate_book
from backend.schemas import (
    Book,
    BookMeta,
    BookProfile,
    BookStats,
    BookVersions,
    Shot,
    Trailer,
)
from backend.tests.factories import character, ref, segment, storyline

SENTENCES = [f"P{n:04d}.S1" for n in range(1, 21)]


def sid(n: int) -> str:
    return SENTENCES[n - 1]


def seg(id_, a, b, story, **fields):
    """Segment covering sentences a..b of 20 (positions a-1/20 .. b/20)."""
    built = segment(
        id_, (a - 1) / 20, b / 20, storyline_id=story,
        characters=fields.pop("characters", [ref("ch001")]), **fields,
    )
    return built.model_copy(update={"start": sid(a), "end": sid(b)})


def shots(source: str | None = "s1", words: int = 75) -> list[Shot]:
    times = [0, 5, 10, 15, 20, 25, 30]
    per = [words // 6 + (1 if n < words % 6 else 0) for n in range(6)]
    return [
        Shot(timecode_start=a, timecode_end=b, visual="v", voiceover=" ".join(["w"] * k),
             source_segment_id=source if n == 0 else None, video_prompt="p")
        for n, ((a, b), k) in enumerate(zip(zip(times, times[1:]), per))
    ]


def make_book(segments=None, storylines=None, trailer=None, profile="narrative_fiction") -> Book:
    segments = segments or [
        seg("s1", 1, 2, "st01"), seg("s2", 3, 4, "st01"),
        seg("s3", 5, 6, "st02"), seg("s4", 7, 8, "st02"),
        seg("s5", 9, 10, "st03"), seg("s6", 11, 12, "st03"),
    ]
    if storylines is None:
        ids: dict[str, list[str]] = {}
        for s in segments:
            if s.storyline_id:
                ids.setdefault(s.storyline_id, []).append(s.id)
        storylines = [storyline(k, v) for k, v in ids.items()]
    return Book(
        meta=BookMeta(title="T", author="A", language="en", word_count=1000),
        profile=BookProfile(profile=profile, genre="g", pov="third_person", confidence=0.9),
        characters=[character("ch001", 6)],
        segments=segments,
        storylines=storylines,
        arc=[],
        trailer=trailer or Trailer(logline="l", shots=shots(), selected_segment_ids=["s1", "s2"]),
        stats=BookStats(segments=len(segments), nested_segments=0, quote_match_rate=1.0),
        versions=BookVersions(prompt_versions={}, models={}),
    )


def test_valid_book_passes_unchanged():
    book = make_book()
    fixed, fixes = validate_book(book, SENTENCES)
    assert fixes == []
    assert fixed.segments == book.segments
    assert len(fixed.arc) == 6


def test_stale_frame_bounds_are_recomputed_from_children():
    """The Frankenstein f02 bug: a frame that ends before its last child."""
    frame = seg("f01", 3, 4, "st01", synthetic=True)  # stale: children run to sentence 8
    kids = [
        seg("s2", 3, 4, "st01", parent_id="f01"),
        seg("s3", 5, 6, "st02", parent_id="f01"),
        seg("s4", 7, 8, "st02", parent_id="f01"),
    ]
    rest = [seg("s1", 1, 2, "st01"), seg("s5", 9, 10, "st03"), seg("s6", 11, 12, "st03")]
    fixed, fixes = validate_book(make_book([rest[0], frame, *kids, *rest[1:]]), SENTENCES)
    f01 = next(s for s in fixed.segments if s.id == "f01")
    assert (f01.end, f01.position_end) == (sid(8), 8 / 20)
    assert any("f01" in f for f in fixes)


def test_nested_frames_are_recomputed_innermost_first():
    outer = seg("f01", 3, 3, "st01", synthetic=True)
    inner = seg("f02", 5, 5, "st02", synthetic=True, parent_id="f01")
    segments = [
        seg("s1", 1, 2, "st01"), outer, seg("s2", 3, 4, "st01", parent_id="f01"), inner,
        seg("s3", 5, 6, "st02", parent_id="f02"), seg("s4", 7, 10, "st02", parent_id="f02"),
        seg("s5", 11, 12, "st03"), seg("s6", 13, 14, "st03"),
    ]
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    by_id = {s.id: s for s in fixed.segments}
    assert by_id["f02"].end == by_id["f01"].end == sid(10)


def test_real_child_escaping_its_parent_raises():
    segments = make_book().segments
    segments[1] = segments[1].model_copy(update={"parent_id": "s1"})  # s2 lies after s1
    with pytest.raises(BookValidationError, match="escapes its parent"):
        validate_book(make_book(segments), SENTENCES)


def test_depth_over_three_raises():
    segments = [
        seg("a", 1, 8, "st01"), seg("b", 1, 6, "st01", parent_id="a"),
        seg("c", 1, 4, "st02", parent_id="b"), seg("d", 1, 2, "st02", parent_id="c"),
        seg("s5", 9, 10, "st03"), seg("s6", 11, 12, "st03"),
    ]
    with pytest.raises(BookValidationError, match="nested 4 deep"):
        validate_book(make_book(segments), SENTENCES)


def test_overlapping_top_level_segments_raise():
    segments = make_book().segments
    segments[1] = seg("s2", 2, 4, "st01")
    with pytest.raises(BookValidationError, match="overlap"):
        validate_book(make_book(segments), SENTENCES)


def test_unknown_sentence_id_raises():
    segments = make_book().segments
    segments[0] = segments[0].model_copy(update={"end": "P9999.S1"})
    with pytest.raises(BookValidationError, match="unknown sentence id"):
        validate_book(make_book(segments), SENTENCES)


def test_segment_without_storyline_takes_the_previous_one():
    book = make_book()
    segments = list(book.segments)
    segments[1] = segments[1].model_copy(update={"storyline_id": None})
    fixed, fixes = validate_book(make_book(segments, storylines=book.storylines), SENTENCES)
    assert fixed.segments[1].storyline_id == "st01"
    assert fixed.storylines[0].segment_ids == ["s1", "s2"]
    assert fixes


def test_storyline_segment_lists_are_rebuilt_and_bad_secondaries_dropped():
    book = make_book()
    segments = list(book.segments)
    segments[2] = segments[2].model_copy(update={"secondary_storyline_id": "st99"})
    storylines = [st.model_copy(update={"segment_ids": []}) for st in book.storylines]
    fixed, _ = validate_book(make_book(segments, storylines=storylines), SENTENCES)
    assert [st.segment_ids for st in fixed.storylines] == [["s1", "s2"], ["s3", "s4"], ["s5", "s6"]]
    assert fixed.segments[2].secondary_storyline_id is None


def test_storyline_with_one_segment_merges_into_its_nearest_neighbour():
    segments = make_book().segments
    segments[3] = segments[3].model_copy(update={"storyline_id": "st03"})  # st02 left with s3 only
    fixed, fixes = validate_book(make_book(segments), SENTENCES)
    # s3 (sentences 5-6) touches s2 (st01, before) and s4 (st03, after): earlier wins the tie
    assert fixed.segments[2].storyline_id == "st01"
    assert [st.id for st in fixed.storylines] == ["st01", "st03"]
    assert any(f.startswith("st02: 1 segment(s), merged into st01") for f in fixes)
    assert any("merged into st01" in w for w in fixed.warnings)


def test_merge_picks_the_closer_neighbour():
    segments = [
        seg("s1", 1, 2, "st01"), seg("s2", 3, 4, "st01"),
        seg("s3", 9, 10, "st02"),  # far from s2, right next to s4
        seg("s4", 11, 12, "st03"), seg("s5", 13, 14, "st03"),
    ]
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert fixed.segments[2].storyline_id == "st03"


def test_few_storylines_are_fine_in_a_small_book():
    segments = [s.model_copy(update={"storyline_id": "st01"}) for s in make_book().segments]
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert len(fixed.storylines) == 1
    assert not any("storylines" in w for w in fixed.warnings)


def test_few_storylines_in_a_larger_book_are_a_warning():
    segments = [seg(f"s{n}", n, n, "st01" if n <= 10 else "st02") for n in range(1, 17)]
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert len(fixed.storylines) == 2
    assert "check: only 2 storylines (expected 3 to 12)" in fixed.warnings


def test_unknown_character_refs_are_removed():
    segments = make_book().segments
    segments[0] = segments[0].model_copy(update={"characters": [ref("ch001"), ref("ch404")]})
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert [c.id for c in fixed.segments[0].characters] == ["ch001"]


def test_scores_are_clamped_and_bad_emotions_raise():
    segments = make_book().segments
    level = segments[0].emotional_level.model_copy(update={"intensity": 14, "valence": -9})
    segments[0] = segments[0].model_copy(update={"emotional_level": level})
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert (fixed.segments[0].emotional_level.intensity, fixed.segments[0].emotional_level.valence) == (10, -5)

    feeling = segments[1].reader_feeling.model_copy(update={"primary": "boredom"})
    segments[1] = segments[1].model_copy(update={"reader_feeling": feeling})
    with pytest.raises(BookValidationError, match="unknown emotions"):
        validate_book(make_book(segments), SENTENCES)


def test_long_evidence_quote_is_shortened():
    segments = make_book().segments
    segments[0] = segments[0].model_copy(update={"evidence_quote": " ".join(f"w{n}" for n in range(30))})
    fixed, _ = validate_book(make_book(segments), SENTENCES)
    assert len(fixed.segments[0].evidence_quote.split()) == 19
    assert fixed.segments[0].evidence_quote.startswith("w0 w1")


def test_spoiler_segments_are_dropped_from_the_trailer():
    """Fiction: a segment ending after 85% of the book may not be used."""
    segments = make_book().segments
    segments[5] = seg("s6", 11, 20, "st03")  # ends at 100%
    trailer = Trailer(logline="l", shots=shots(source="s6"), selected_segment_ids=["s1", "s6"])
    fixed, fixes = validate_book(make_book(segments, trailer=trailer), SENTENCES)
    assert fixed.trailer.selected_segment_ids == ["s1"]
    assert all(shot.source_segment_id is None for shot in fixed.trailer.shots)
    assert fixes


def test_spoiler_rule_does_not_apply_to_expository_books():
    segments = make_book().segments
    segments[5] = seg("s6", 11, 20, "st03")
    trailer = Trailer(logline="l", shots=shots(source="s6"), selected_segment_ids=["s1", "s6"])
    fixed, _ = validate_book(make_book(segments, trailer=trailer, profile="expository"), SENTENCES)
    assert fixed.trailer.selected_segment_ids == ["s1", "s6"]


def test_trailer_check_failures_are_warnings_not_errors():
    bad = Trailer(logline="l", shots=shots(words=40), selected_segment_ids=["s1"])
    fixed, _ = validate_book(make_book(trailer=bad), SENTENCES)
    assert len(fixed.trailer.warnings) == 1 and "40 words" in fixed.trailer.warnings[0]
    assert any(w.startswith("check: trailer needs review") for w in fixed.warnings)


def test_warnings_are_idempotent_and_checks_recomputed():
    segments = make_book().segments
    segments[0] = segments[0].model_copy(update={"evidence_quote": " ".join(["w"] * 30)})
    bad = Trailer(logline="l", shots=shots(words=40), selected_segment_ids=["s1"])
    once, fixes = validate_book(make_book(segments, trailer=bad), SENTENCES)
    twice, again = validate_book(once, SENTENCES)
    assert fixes and again == []
    assert twice.warnings == once.warnings  # the repair persists, the check is not doubled

    good = twice.model_copy(update={"trailer": twice.trailer.model_copy(update={"shots": shots()})})
    healed, _ = validate_book(good, SENTENCES)
    assert not any(w.startswith("check:") for w in healed.warnings)
    assert any("evidence quote" in w for w in healed.warnings)
