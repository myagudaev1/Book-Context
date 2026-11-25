"""Step A1: front-matter check and profile with the Decisions API (mocked)."""

import asyncio

import pytest

from backend import llm
from backend.config import decision_templates, use_engine
from backend.ingest.cleanup import remove_matter
from backend.pipeline.profile import detect_language, detect_profile
from backend.schemas import FrontMatterVerdict, Profile, Section
from backend.tests import decision_fakes as fakes


@pytest.fixture(autouse=True)
def hybrid():
    with use_engine("gemini_hybrid"):
        yield


def sections():
    body = "It was a long road and the story went on for many pages. " * 40
    return [
        Section(title="A Note", paragraphs=["Published by Example House. All rights reserved worldwide."]),
        Section(title="Chapter 1", paragraphs=[body]),
        Section(title="Chapter 2", paragraphs=[body]),
        Section(title="Chapter 3", paragraphs=[body]),
        Section(title="Chapter 4", paragraphs=[body]),
        Section(title="Chapter 5", paragraphs=[body]),
        Section(title="More", paragraphs=["Join our mailing list for news about new releases."]),
    ]


def test_front_matter_is_one_decision_call_with_one_question_per_section(monkeypatch):
    def answer(q, shared):
        return 0.95 if q.key in ("S1", "S6") else 0.05

    calls = fakes.install(monkeypatch, answer)
    kept, removed, status = asyncio.run(remove_matter("Example", sections()))
    assert len(calls) == 1 and calls[0]["stage"] == "front_matter"
    questions = calls[0]["questions"]
    assert [q.key for q in questions] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(q.kind == "yes_no" and f"section {q.key} " in q.text for q in questions)
    assert "=== Section S1 (section 1 of 7, near the start" in calls[0]["input"]
    assert "All rights reserved" in calls[0]["input"]
    assert status == "done"
    assert [s.title for s in kept] == ["Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4", "Chapter 5"]
    assert [(r.title, r.reason) for r in removed] == [("A Note", "llm"), ("More", "llm")]


def test_front_matter_threshold_is_strict(monkeypatch):
    fakes.install(monkeypatch, lambda q, shared: 0.5)
    kept, removed, _ = asyncio.run(remove_matter("Example", sections()))
    assert len(kept) == 7 and removed == []


def test_title_rules_still_run_before_the_decision_call(monkeypatch):
    calls = fakes.install(monkeypatch, lambda q, shared: 0.05)
    book = [Section(title="Copyright", paragraphs=["Copyright 2020."]), *sections()]
    kept, removed, _ = asyncio.run(remove_matter("Example", book))
    assert removed[0].reason == "title_rule"
    assert "Copyright 2020." not in calls[0]["input"]


@pytest.mark.parametrize("error", [llm.DecisionBlocked("blocked"), llm.LLMError("down")])
def test_front_matter_falls_back_to_haiku(monkeypatch, error):
    async def failing_decide(stage, shared_input, questions):
        raise error

    asked = []

    async def fake_call(stage, role, messages, schema):
        asked.append(stage)
        return FrontMatterVerdict(is_matter="mailing list" in messages[-1]["content"], label="ad")

    monkeypatch.setattr(llm, "decide", failing_decide)
    monkeypatch.setattr(llm, "call", fake_call)
    with llm.track_usage() as usage:
        kept, removed, status = asyncio.run(remove_matter("Example", sections()))
    assert len(asked) == 6 and status == "done"
    assert [r.title for r in removed] == ["More"]
    assert usage.fallbacks == {"front_matter": 1}


def test_engine_claude_never_calls_decide(monkeypatch):
    async def fake_call(stage, role, messages, schema):
        return FrontMatterVerdict(is_matter=False)

    monkeypatch.setattr(llm, "call", fake_call)
    with use_engine("claude"):
        kept, _, _ = asyncio.run(remove_matter("Example", sections()))  # decide is not mocked: would fail
    assert len(kept) == 7


BOOK = [Section(title="One", paragraphs=["I went to the house and I saw that the door was open. " * 30])]


def test_profile_is_one_decision_call(monkeypatch):
    def answer(q, shared):
        if q.key == "profile":
            return fakes.choice(q, "memoir", 0.81)
        return {"pov": "first_person", "genre": "memoir"}[q.key]

    calls = fakes.install(monkeypatch, answer)
    profile = asyncio.run(detect_profile("My Life", BOOK, language_hint="fr"))
    assert len(calls) == 1 and calls[0]["stage"] == "profile"
    assert [q.key for q in calls[0]["questions"]] == ["profile", "pov", "genre"]
    assert "Book title: My Life" in calls[0]["input"] and "the door was open" in calls[0]["input"]
    assert profile == Profile(profile="memoir", genre="memoir", pov="first_person", language="en", confidence=0.81)


def test_profile_questions_match_the_schema():
    from typing import get_args

    from backend.schemas import Pov, ProfileName

    templates = decision_templates("decision_profile")
    assert set(templates["profile"]["options"]) == set(get_args(ProfileName))
    assert set(templates["pov"]["options"]) == set(get_args(Pov))
    genres = templates["genre"]["options"]
    assert 35 <= len(genres) <= 60 and templates["genre"]["catch_all"] == "other"
    assert all(len(g) <= 60 for g in genres)  # Profile.genre max length


def test_profile_falls_back_to_haiku_when_blocked(monkeypatch):
    async def blocked(stage, shared_input, questions):
        raise llm.DecisionBlocked("blocked")

    async def fake_call(stage, role, messages, schema):
        return Profile(profile="play", genre="tragedy", pov="none", language="en", confidence=0.7)

    monkeypatch.setattr(llm, "decide", blocked)
    monkeypatch.setattr(llm, "call", fake_call)
    with llm.track_usage() as usage:
        profile = asyncio.run(detect_profile("Hamlet", BOOK))
    assert profile.profile == "play" and usage.fallbacks == {"profile": 1}


def test_detect_language():
    english = "The man went to the house and he saw that it was not his. " * 5
    russian = "Он не знал, что она была в доме, но это было так, как и в тот день. " * 5
    german = "Der Mann ging in das Haus und er sah, dass es nicht sein Haus war. " * 5
    assert detect_language(english) == "en"
    assert detect_language(russian) == "ru"
    assert detect_language(german) == "de"
    assert detect_language("短い文", hint="ja") == "ja"
    assert detect_language("", hint=None) == "en"
