"""Profile sampling and the (mocked) profile call."""

import asyncio

from backend import llm
from backend.pipeline.profile import _samples, detect_profile
from backend.schemas import Profile, Section


def test_samples_do_not_overlap_and_keep_order():
    paragraphs = [f"Paragraph number {n} with a bit of filler text to carry some weight." for n in range(400)]
    start, middle, end = _samples(paragraphs)
    assert start.startswith("Paragraph number 0 ")
    assert end.endswith("number 399 with a bit of filler text to carry some weight.")
    for sample in (start, middle, end):
        assert sample
    pieces = {p for sample in (start, middle, end) for p in sample.split("\n\n")}
    assert len(pieces) == sum(len(s.split("\n\n")) for s in (start, middle, end))  # no paragraph reused


def test_samples_on_a_tiny_book():
    start, middle, end = _samples(["Only one paragraph."])
    assert start == "Only one paragraph."
    assert middle == "" and end == ""


def test_detect_profile_passes_samples(monkeypatch):
    seen = {}

    async def fake_call(stage, role, messages, schema):
        seen.update(stage=stage, role=role, user=messages[-1]["content"])
        return Profile(profile="expository", genre="personal finance", pov="first_person",
                       language="en", confidence=0.9)

    monkeypatch.setattr(llm, "call", fake_call)
    sections = [Section(title="Lesson 1", paragraphs=["Money works for the rich. The poor work for money."])]
    profile = asyncio.run(detect_profile("Rich Dad", sections))
    assert profile.profile == "expository"
    assert seen["stage"] == "profile" and seen["role"] == "cheap"
    assert "Money works for the rich." in seen["user"]
    assert "Rich Dad" in seen["user"]
