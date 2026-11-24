"""Trailer: code-side selection, the script checks, regenerate once. LLM mocked."""

import asyncio

from backend import llm
from backend.pipeline.trailer import make_trailer, select_segments, trailer_problems
from backend.schemas import BookMeta, BookProfile, Shot, TrailerScript

from backend.tests.factories import character, ref, segment, storyline

# 20 segments of 5% each. Intensity rises through the book and the two most
# intense segments sit in the last 15% (the ending: spoilers).
INTENSITIES = [2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 6, 10, 10, 9]
SEGMENTS = [
    segment(
        f"c01-{n:02d}", n * 0.05, (n + 1) * 0.05, intensity,
        storyline_id="st01" if n % 3 else "st02",
        characters=[ref("ch001"), ref("ch002")] if n % 2 else [ref("ch001")],
    )
    for n, intensity in enumerate(INTENSITIES)
]
CHARACTERS = [character("ch001", 20), character("ch002", 10), character("ch003", 1)]
STORYLINES = [
    storyline("st01", [s.id for s in SEGMENTS if s.storyline_id == "st01"]),
    storyline("st02", [s.id for s in SEGMENTS if s.storyline_id == "st02"]),
]


def test_fiction_selection_never_uses_the_last_15_percent():
    picks = select_segments("narrative_fiction", SEGMENTS, CHARACTERS, STORYLINES)
    assert picks
    assert all(s.position_end <= 0.85 for s, _ in picks)
    roles = [role for _, role in picks]
    assert roles.count("establishing") == 1
    assert 1 <= roles.count("peak") <= 2 and 2 <= roles.count("rising") <= 4
    opener = next(s for s, role in picks if role == "establishing")
    assert opener.emotional_level.intensity == 2  # the calm start
    peaks = [s for s, role in picks if role == "peak"]
    assert max(p.emotional_level.intensity for p in peaks) == 8  # best one before the cutoff
    assert {s.storyline_id for s, _ in picks} == {"st01", "st02"}  # main plus one other


def test_every_fiction_profile_hides_the_ending():
    for profile in ("memoir", "play", "collection"):
        picks = select_segments(profile, SEGMENTS, CHARACTERS, STORYLINES)
        assert all(s.position_end <= 0.85 for s, _ in picks)


def test_expository_selection_uses_the_whole_book():
    segments = [
        s.model_copy(update={"kind": "anecdote" if n % 4 == 3 else "lesson" if n % 4 == 1 else "argument"})
        for n, s in enumerate(SEGMENTS)
    ]
    picks = select_segments("expository", segments, CHARACTERS, STORYLINES)
    by_role = {}
    for s, role in picks:
        by_role.setdefault(role, []).append(s)
    hook = by_role["hook"][0]
    assert hook.id == "c01-19" and hook.position_start >= 0.85  # most intense anecdote, in the last 15%
    assert len(by_role["central idea"]) == 1
    assert 2 <= len(by_role["key lesson"]) <= 3
    assert any(s.position_end > 0.85 for s, _ in picks)


def test_top_characters_are_brought_in():
    """ch003 is third most frequent but only on scene in one quiet segment."""
    chars = [character("ch001", 20), character("ch002", 10), character("ch003", 5)]
    segments = [
        s.model_copy(update={"characters": [*s.characters, ref("ch003")]}) if s.id == "c01-04" else s
        for s in SEGMENTS
    ]
    picks = select_segments("narrative_fiction", segments, chars, STORYLINES)
    assert any(s.id == "c01-04" for s, _ in picks)


def test_synthetic_frames_are_never_selected():
    frame = segment("f01", 0.0, 0.5, 1, synthetic=True, storyline_id="st01")
    picks = select_segments("narrative_fiction", [frame, *SEGMENTS], CHARACTERS, STORYLINES)
    assert all(s.id != "f01" for s, _ in picks)


def shot(start: float, end: float, voiceover: str = "", source: str | None = None) -> Shot:
    return Shot(timecode_start=start, timecode_end=end, visual="A thing.", voiceover=voiceover,
                source_segment_id=source, video_prompt="A prompt.")


def good_script(source: str = "c01-01") -> TrailerScript:
    words = " ".join(["word"] * 12)  # 6 shots x 12 = 72 words
    times = [0, 5, 10, 15, 20, 27, 30]
    shots = [shot(a, b, words, source) for a, b in zip(times, times[1:])]
    return TrailerScript(logline="A logline.", shots=shots)


def test_a_good_script_passes_the_checks():
    assert trailer_problems(good_script(), ["c01-01"]) == []


def test_checks_catch_count_words_gaps_and_foreign_sources():
    script = good_script("c01-19")
    script.shots[2] = shot(11, 15, "word " * 12, "c01-19")  # gap 10 -> 11
    script.shots[-1] = shot(27, 29, "", None)  # ends at 29; voiceover now 60 words
    text = " ".join(trailer_problems(script, ["c01-01"]))
    assert "Gap or overlap between shot 2" in text
    assert "ends at 29" in text
    assert "60 words" in text
    assert "c01-19" in text
    five = TrailerScript(logline="x", shots=good_script().shots[:5])
    assert any("5 shots" in p for p in trailer_problems(five, ["c01-01"]))


META = BookMeta(title="A Book", language="en", word_count=1000)
PROFILE = BookProfile(profile="narrative_fiction", genre="drama", pov="third_person", confidence=0.9)


def test_trailer_regenerates_once_and_drops_spoiler_citations(monkeypatch):
    calls = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "trailer" and role == "strong"
        calls.append(messages)
        return good_script("c01-19")  # cites a segment from the ending, both times

    monkeypatch.setattr(llm, "call", fake_call)
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert len(calls) == 2  # one regeneration, not more
    assert "c01-19" in calls[1][-1]["content"]
    assert all(s.source_segment_id is None for s in trailer.shots)  # citation removed
    assert trailer.warnings  # still recorded
    assert "c01-19" not in trailer.selected_segment_ids
    assert "c01-19" not in calls[0][-1]["content"].split("Segments chosen")[1]


def test_trailer_keeps_the_attempt_with_fewer_failing_checks(monkeypatch):
    """The regeneration is worse (also too short): the first attempt is kept,
    and its remaining failure becomes a warning instead of an error."""
    calls = []

    async def fake_call(stage, role, messages, schema):
        calls.append(messages)
        selected = [line for line in messages[1]["content"].splitlines() if line.startswith('{"id"')]
        script = good_script(selected[0].split('"')[3])
        script.shots[0] = script.shots[0].model_copy(update={"voiceover": "short"})  # 61 words
        if len(calls) == 2:
            script.shots[1] = script.shots[1].model_copy(update={"timecode_start": 6})  # adds a gap
        return script

    monkeypatch.setattr(llm, "call", fake_call)
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert len(calls) == 2
    assert trailer.shots[1].timecode_start == 5  # the first attempt
    assert len(trailer.warnings) == 1 and "61 words" in trailer.warnings[0]


def test_trailer_passing_first_time_makes_one_call(monkeypatch):
    calls = []

    async def fake_call(stage, role, messages, schema):
        calls.append(messages)
        selected = [line for line in messages[-1]["content"].splitlines() if line.startswith('{"id"')]
        first = selected[0].split('"')[3]
        return good_script(first)

    monkeypatch.setattr(llm, "call", fake_call)
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert len(calls) == 1 and trailer.warnings == []
    assert trailer.shots[0].source_segment_id in trailer.selected_segment_ids


# ---------- unknown author (Phase 3 fix) ----------

from backend.pipeline.trailer import book_line  # noqa: E402


def test_book_line_leaves_out_an_unknown_author():
    assert book_line(META.model_copy(update={"author": "Mary Shelley"})) == "A Book by Mary Shelley"
    line = book_line(META)  # META has no author
    assert line.startswith("A Book (") and " by " not in line and "unknown" not in line


def test_unknown_author_on_the_title_card_is_a_problem():
    script = good_script()
    script.shots[-1] = script.shots[-1].model_copy(update={"on_screen_text": "A Book — Author unknown"})
    assert any("author" in p for p in trailer_problems(script, ["c01-01"], author_known=False))
    assert trailer_problems(script, ["c01-01"], author_known=True) == []
    voiced = good_script()
    voiced.shots[0] = voiced.shots[0].model_copy(update={"voiceover": " ".join(["an unknown visitor"] * 4)})
    assert not any("author" in p for p in trailer_problems(voiced, ["c01-01"], author_known=False))


def test_unknown_author_is_not_in_the_prompt_and_forces_a_retry(monkeypatch):
    calls = []

    async def fake_call(stage, role, messages, schema):
        calls.append(messages)
        selected = [line for line in messages[1]["content"].splitlines() if line.startswith('{"id"')]
        script = good_script(selected[0].split('"')[3])
        if len(calls) == 1:
            script.shots[-1] = script.shots[-1].model_copy(update={"on_screen_text": "A Book — Author unknown"})
        return script

    monkeypatch.setattr(llm, "call", fake_call)
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    book = next(line for line in calls[0][-1]["content"].splitlines() if line.startswith("Book:"))
    assert " by " not in book and "unknown" not in book
    assert len(calls) == 2 and "author" in calls[1][-1]["content"]
    assert trailer.warnings == [] and "unknown" not in trailer.shots[-1].on_screen_text.lower()
