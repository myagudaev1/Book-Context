"""Storyline validation, retry and repair. LLM mocked."""

import asyncio
from collections import Counter

from backend import llm
from backend.pipeline.storylines import assign_storylines, repair, storyline_bounds, storyline_problems
from backend.schemas import StorylineAssignment, StorylineDraft, StorylineReply

from backend.tests.factories import segment

IDS = [f"c01-{n:02d}" for n in range(1, 9)]
SEGMENTS = [segment(sid, n / 8, (n + 1) / 8) for n, sid in enumerate(IDS)]


def reply(storylines: list[str], primaries: list[str], secondaries=None) -> StorylineReply:
    secondaries = secondaries or [None] * len(primaries)
    return StorylineReply(
        storylines=[StorylineDraft(key=k, name=f"Thread {k}") for k in storylines],
        assignments=[
            StorylineAssignment(segment_id=sid, primary=p, secondary=s)
            for sid, p, s in zip(IDS, primaries, secondaries)
        ],
    )


VALID = reply(["S1", "S2", "S3"], ["S1", "S1", "S2", "S2", "S1", "S3", "S3", "S1"])


def test_valid_reply_has_no_problems():
    assert storyline_problems(VALID, IDS, 3, 12) == []


def test_problems_list_every_kind_of_mistake():
    bad = reply(["S1", "S2", "S1"], ["S1", "S1", "S1", "S9", "S1", "S1", "S2"])  # 7 of 8 assigned
    text = " ".join(storyline_problems(bad, IDS, 3, 12))
    assert "c01-08" in text  # missing segment
    assert "S9" in text  # unknown storyline key
    assert "used twice" in text  # duplicate key S1
    assert "fewer than 2" in text and "S2" in text  # S2 has a single segment


def test_too_few_and_too_many_storylines():
    two = reply(["S1", "S2"], ["S1"] * 4 + ["S2"] * 4)
    assert any("must be 3 to 12" in p for p in storyline_problems(two, IDS, 3, 12))
    keys = [f"S{n}" for n in range(1, 14)]
    many = reply(keys, ["S1"] * 8)
    assert any("13 storylines" in p for p in storyline_problems(many, IDS, 3, 12))


def test_tiny_books_relax_the_minimum():
    assert storyline_bounds(4) == (2, 12)
    assert storyline_bounds(20) == (3, 12)


def test_repair_folds_small_storylines_and_fills_gaps():
    bad = reply(
        ["S1", "S2", "S3"],
        ["S1", "S1", "S3", "S2", "S2", "S1", "S1"],  # S3 has one segment; c01-08 missing
        [None, None, "S2", None, None, None, None],
    )
    names, assigned = repair(bad, IDS, 12)
    assert set(assigned) == set(IDS)
    counts = Counter(p for p, _ in assigned.values())
    assert all(n >= 2 for n in counts.values())
    assert "S3" not in names
    assert assigned["c01-03"][0] == "S2"  # moved to its secondary
    assert assigned["c01-08"][0] == "S1"  # gap takes its neighbour's storyline


def test_assign_retries_once_then_returns_valid_ids(monkeypatch):
    calls = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "storylines" and role == "strong"
        calls.append(messages)
        if len(calls) == 1:
            return reply(["S1"], ["S1"] * 8)  # only one storyline
        return VALID

    monkeypatch.setattr(llm, "call", fake_call)
    storylines, assigned = asyncio.run(
        assign_storylines(SEGMENTS, [], "A Book", "narrative_fiction", "Storylines")
    )
    assert len(calls) == 2 and "must be 3 to 12" in calls[1][-1]["content"]
    assert [s.id for s in storylines] == ["st01", "st02", "st03"]
    assert sum(len(s.segment_ids) for s in storylines) == 8
    assert set(assigned) == set(IDS)


def test_frames_take_the_majority_storyline_of_their_children(monkeypatch):
    frame = segment("f01", 0.25, 0.75, synthetic=True, kind="story_within_story")
    segments = [
        s.model_copy(update={"parent_id": "f01"}) if 2 <= n <= 5 else s
        for n, s in enumerate(SEGMENTS)
    ]
    segments.insert(2, frame)

    async def fake_call(stage, role, messages, schema):
        assert '"id": "f01"' not in messages[-1]["content"]  # frames are not sent
        return VALID

    monkeypatch.setattr(llm, "call", fake_call)
    storylines, assigned = asyncio.run(
        assign_storylines(segments, [], "A Book", "narrative_fiction", "Storylines")
    )
    # children c01-03..c01-06 are S2, S2, S1, S3: S2 wins
    st_of_s2 = assigned["c01-03"][0]
    assert assigned["f01"] == (st_of_s2, None)
