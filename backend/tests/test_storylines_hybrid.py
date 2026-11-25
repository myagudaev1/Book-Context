"""Step A5: Haiku names the threads, the Decisions API (mocked) assigns, code enforces the rules."""

import asyncio

import pytest

from backend import llm
from backend.config import use_engine
from backend.pipeline.storylines import ThreadNames, assign_storylines, storyline_stretches
from backend.schemas import StorylineReply
from backend.tests import decision_fakes as fakes
from backend.tests.factories import segment

IDS = [f"c01-{n:02d}" for n in range(1, 9)]
SEGMENTS = [segment(sid, n / 8, (n + 1) / 8, title=f"Title {sid}") for n, sid in enumerate(IDS)]


@pytest.fixture(autouse=True)
def hybrid():
    with use_engine("gemini_hybrid"):
        yield


def names_call(count=4):
    async def fake_call(stage, role, messages, schema):
        assert (stage, role, schema) == ("storyline_names", "cheap", ThreadNames)
        assert "Label for threads in this book: Storylines" in messages[-1]["content"]
        return ThreadNames(
            storylines=[{"id": f"X{n}", "name": f"Thread {n}", "description": f"About {n}."} for n in range(1, count + 1)]
        )

    return fake_call


def run(monkeypatch, picks, count=4):
    """`picks`: segment id -> winning option, or a function (question) -> DecisionAnswer."""
    monkeypatch.setattr(llm, "call", names_call(count))

    def answer(q, shared):
        sid = next(i for i in IDS if f"id {i} " in q.text)
        pick = picks[sid]
        return pick(q) if callable(pick) else pick

    calls = fakes.install(monkeypatch, answer)
    storylines, assigned = asyncio.run(assign_storylines(SEGMENTS, [], "Test", "narrative_fiction", "Storylines"))
    return storylines, assigned, calls


def test_one_names_call_and_one_decision_call(monkeypatch):
    picks = dict(zip(IDS, ["T1", "T1", "T2", "T2", "T1", "T3", "T3", "T2"]))
    storylines, assigned, calls = run(monkeypatch, picks, count=3)
    assert len(calls) == 1 and calls[0]["stage"] == "storylines"
    assert "T1: Thread 1: About 1." in calls[0]["input"] and '"id": "c01-03"' in calls[0]["input"]
    questions = calls[0]["questions"]
    assert len(questions) == 8
    assert all(set(q.options) == {"T1", "T2", "T3", "other"} and q.catch_all == "other" for q in questions)
    assert "id c01-03 (at position 0.25" in questions[2].text and "Title c01-03" not in questions[2].text
    assert [st.name for st in storylines] == ["Thread 1", "Thread 2", "Thread 3"]
    assert [st.id for st in storylines] == ["st01", "st02", "st03"]
    assert storylines[0].segment_ids == ["c01-01", "c01-02", "c01-05"]
    assert assigned["c01-06"] == ("st03", None)


def test_other_goes_to_the_best_real_thread_and_secondary_needs_the_threshold(monkeypatch):
    picks = dict(zip(IDS, ["T1", "T1", "T2", "T2", "T1", "T3", "T3", "T2"]))
    picks["c01-01"] = lambda q: fakes.choice(q, "other", 0.5, second="T1", p2=0.3)  # T1 is the best real thread
    picks["c01-03"] = lambda q: fakes.choice(q, "T2", 0.6, second="T3", p2=0.3)  # secondary above 0.25
    picks["c01-04"] = lambda q: fakes.choice(q, "T2", 0.7, second="T3", p2=0.25)  # not above
    picks["c01-08"] = lambda q: fakes.choice(q, "T2", 0.6, second="other", p2=0.3)  # "other" is never a secondary
    storylines, assigned, _ = run(monkeypatch, picks, count=3)
    assert assigned["c01-01"][0] == "st01"
    assert assigned["c01-03"] == ("st02", "st03")
    assert assigned["c01-04"] == ("st02", None)
    assert assigned["c01-08"] == ("st02", None)


def test_small_threads_are_dropped_and_their_segments_take_the_next_best(monkeypatch):
    picks = dict(zip(IDS, ["T1", "T1", "T2", "T2", "T1", "T3", "T3", "T2"]))
    picks["c01-05"] = lambda q: fakes.choice(q, "T4", 0.5, second="T3", p2=0.4)  # T4 has this one segment only
    storylines, assigned, _ = run(monkeypatch, picks, count=4)
    assert len(storylines) == 3 and "Thread 4" not in [st.name for st in storylines]
    assert assigned["c01-05"][0] == assigned["c01-06"][0]  # moved to T3, its next best
    assert all(len(st.segment_ids) >= 2 for st in storylines)


def sonnet_reply(messages):
    return StorylineReply.model_validate(
        {
            "storylines": [{"key": k, "name": f"Sonnet {k}"} for k in ("S1", "S2", "S3")],
            "assignments": [{"segment_id": sid, "primary": ("S1", "S2", "S3")[n % 3]} for n, sid in enumerate(IDS)],
        }
    )


def test_fewer_than_3_surviving_threads_falls_back_to_sonnet(monkeypatch):
    names = names_call(3)

    async def fake_call(stage, role, messages, schema):
        if schema is ThreadNames:
            return await names(stage, role, messages, schema)
        assert (stage, role) == ("storylines", "strong")
        return sonnet_reply(messages)

    monkeypatch.setattr(llm, "call", fake_call)
    fakes.install(monkeypatch, lambda q, shared: "T1" if "c01-08" not in q.text else "T2")
    with llm.track_usage() as usage:
        storylines, _ = asyncio.run(assign_storylines(SEGMENTS, [], "Test", "narrative_fiction", "Storylines"))
    assert [st.name for st in storylines] == ["Sonnet S1", "Sonnet S2", "Sonnet S3"]
    assert usage.fallbacks == {"storylines": 1}


def test_failed_decision_call_falls_back_to_sonnet(monkeypatch):
    names = names_call(3)

    async def fake_call(stage, role, messages, schema):
        return await names(stage, role, messages, schema) if schema is ThreadNames else sonnet_reply(messages)

    async def blocked(stage, shared_input, questions):
        raise llm.DecisionBlocked("blocked")

    monkeypatch.setattr(llm, "call", fake_call)
    monkeypatch.setattr(llm, "decide", blocked)
    storylines, _ = asyncio.run(assign_storylines(SEGMENTS, [], "Test", "narrative_fiction", "Storylines"))
    assert storylines[0].name == "Sonnet S1"


def test_storyline_stretches_counts_separate_runs():
    lanes = ["st01", "st01", "st02", "st01", "st03", "st03", "st02", "st01"]
    segments = [s.model_copy(update={"storyline_id": lane}) for s, lane in zip(SEGMENTS, lanes)]
    assert storyline_stretches(segments) == {"st01": 3, "st02": 2, "st03": 1}
    staircase = [s.model_copy(update={"storyline_id": f"st0{1 + n // 3}"}) for n, s in enumerate(SEGMENTS)]
    assert storyline_stretches(staircase) == {"st01": 1, "st02": 1, "st03": 1}


def test_too_few_named_threads_are_asked_for_again_once(monkeypatch):
    asked = []

    async def fake_call(stage, role, messages, schema):
        asked.append(messages)
        count = 2 if len(asked) == 1 else 3
        return ThreadNames(storylines=[{"id": f"T{n}", "name": f"Thread {n}"} for n in range(1, count + 1)])

    monkeypatch.setattr(llm, "call", fake_call)
    picks = dict(zip(IDS, ["T1", "T1", "T2", "T2", "T1", "T3", "T3", "T2"]))
    fakes.install(monkeypatch, lambda q, shared: picks[next(i for i in IDS if f"id {i} " in q.text)])
    storylines, _ = asyncio.run(assign_storylines(SEGMENTS, [], "Test", "narrative_fiction", "Storylines"))
    assert len(asked) == 2 and "You named 2 threads" in asked[1][-1]["content"]
    assert len(storylines) == 3
