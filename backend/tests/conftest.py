"""Shared fixtures. No test may reach a real LLM: `llm.call` is always mocked."""

import pytest

from backend import llm
from backend.config import use_engine, use_segmenter
from backend.schemas import RawBook, RawParagraph


@pytest.fixture(autouse=True)
def engine_claude_unless_chosen():
    """config.yaml on branch gemini-decision defaults to the full Gemini
    pipeline (engine gemini_hybrid, segmenter decision). A test that does not
    choose an engine or segmenter itself runs with engine claude and segmenter
    haiku, which is what it was written for. test_decide checks the config
    default (with `use_engine(None)`, which reads config.yaml)."""
    with use_engine("claude"), use_segmenter("haiku"):
        yield


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Any unmocked LLM call fails the test instead of hitting the network."""

    async def forbidden(*args, **kwargs):
        raise AssertionError("test tried to make a real LLM call")

    def forbidden_client():
        raise AssertionError("test tried to reach the Decisions API")

    monkeypatch.setattr(llm, "call", forbidden)
    monkeypatch.setattr(llm, "_decision_client", forbidden_client)
    return monkeypatch


def make_raw(paragraphs: list[str], **kwargs) -> RawBook:
    defaults = dict(title="Test Book", source_format="txt")
    defaults.update(kwargs)
    return RawBook(paragraphs=[RawParagraph(text=p) for p in paragraphs], **defaults)
