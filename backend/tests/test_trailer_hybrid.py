"""Step A6: Decision guards around the trailer (mocked). Sonnet still writes it."""

import asyncio

import pytest

from backend import llm
from backend.config import use_engine
from backend.pipeline.trailer import make_trailer, select_segments
from backend.schemas import BookProfile
from backend.tests import decision_fakes as fakes
from backend.tests.test_trailer import CHARACTERS, META, PROFILE, SEGMENTS, STORYLINES, good_script


@pytest.fixture(autouse=True)
def hybrid():
    with use_engine("gemini_hybrid"):
        yield


def writer(calls):
    async def fake_call(stage, role, messages, schema):
        assert stage == "trailer" and role == "strong"
        calls.append(messages)
        selected = [line for line in messages[1]["content"].splitlines() if line.startswith('{"id"')]
        return good_script(selected[0].split('"')[3])

    return fake_call


def test_spoiler_candidates_are_dropped_and_replaced(monkeypatch):
    plain_picks = [s.id for s, _ in select_segments("narrative_fiction", SEGMENTS, CHARACTERS, STORYLINES)]
    spoiler = plain_picks[-1]  # the peak

    def answer(q, shared):
        if q.key.startswith("c"):
            return 0.9 if f"id {spoiler}," in q.text else 0.1
        return 0.05 if q.key == "ending" else 0.9

    decisions = fakes.install(monkeypatch, answer)
    calls = []
    monkeypatch.setattr(llm, "call", writer(calls))
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert spoiler not in trailer.selected_segment_ids
    assert len(trailer.selected_segment_ids) >= 4
    assert all(s.position_end <= 0.85 for s in SEGMENTS if s.id in trailer.selected_segment_ids)  # cutoff kept
    guard = [d for d in decisions if d["stage"] == "trailer_guard"]
    assert len(guard) == 2  # all candidates, then only the replacements
    assert spoiler in guard[0]["input"] and spoiler not in guard[1]["input"]
    assert len(guard[1]["questions"]) < len(guard[0]["questions"])
    assert spoiler not in calls[0][1]["content"].split("Segments chosen")[1]
    assert len(calls) == 1 and trailer.warnings == []


def test_script_check_asks_about_the_ending_and_each_sourced_shot(monkeypatch):
    decisions = fakes.install(monkeypatch, lambda q, shared: 0.05 if q.key in ("ending",) or q.key.startswith("c") else 0.9)
    monkeypatch.setattr(llm, "call", writer([]))
    asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    (check,) = [d for d in decisions if d["stage"] == "trailer_check"]
    keys = [q.key for q in check["questions"]]
    assert keys == ["ending", "shot1", "shot2", "shot3", "shot4", "shot5", "shot6"]
    assert "Trailer logline: A logline." in check["input"] and "Shot 6 (27s to 30s)" in check["input"]
    assert "Summary of c01-" in check["questions"][1].text and "Shot 1 " in check["questions"][1].text


def test_a_script_that_reveals_the_ending_is_regenerated_once(monkeypatch):
    checks = []

    def answer(q, shared):
        if q.key.startswith("c"):
            return 0.1
        if q.key == "ending":
            checks.append(1)
            return 0.9 if len(checks) == 1 else 0.1  # the second script is fine
        return 0.9

    fakes.install(monkeypatch, answer)
    calls = []
    monkeypatch.setattr(llm, "call", writer(calls))
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert len(calls) == 2 and "reveals how the story ends" in calls[1][-1]["content"]
    assert trailer.warnings == []


def test_a_shot_that_does_not_match_its_source_is_a_problem(monkeypatch):
    fakes.install(monkeypatch, lambda q, shared: 0.2 if q.key == "shot3" else (0.1 if q.key in ("ending",) or q.key.startswith("c") else 0.9))
    calls = []
    monkeypatch.setattr(llm, "call", writer(calls))
    trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    assert len(calls) == 2 and "Shot 3's visual does not match" in calls[1][-1]["content"]
    assert len(trailer.warnings) == 1  # still failing after the one regeneration: recorded, not fatal


def test_expository_books_get_no_spoiler_guard(monkeypatch):
    decisions = fakes.install(monkeypatch, lambda q, shared: 0.9)
    monkeypatch.setattr(llm, "call", writer([]))
    profile = BookProfile(profile="expository", genre="personal finance", pov="first_person", confidence=0.9)
    asyncio.run(make_trailer(META, profile, CHARACTERS, STORYLINES, SEGMENTS))
    assert [d["stage"] for d in decisions] == ["trailer_check"]
    assert "ending" not in [q.key for q in decisions[0]["questions"]]


def test_guards_that_cannot_run_do_not_block_the_trailer(monkeypatch):
    async def down(stage, shared_input, questions):
        raise llm.LLMError("down")

    monkeypatch.setattr(llm, "decide", down)
    calls = []
    monkeypatch.setattr(llm, "call", writer(calls))
    with llm.track_usage() as usage:
        trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))
    plain_picks = [s.id for s, _ in select_segments("narrative_fiction", SEGMENTS, CHARACTERS, STORYLINES)]
    assert trailer.selected_segment_ids == plain_picks and len(calls) == 1
    assert usage.fallbacks == {"trailer_guard": 1, "trailer_check": 1}


def test_engine_claude_trailer_makes_no_decision_call(monkeypatch):
    monkeypatch.setattr(llm, "call", writer([]))
    with use_engine("claude"):
        trailer = asyncio.run(make_trailer(META, PROFILE, CHARACTERS, STORYLINES, SEGMENTS))  # decide unmocked
    assert trailer.warnings == []
