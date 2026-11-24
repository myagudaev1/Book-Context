"""Shared fixtures. No test may reach a real LLM: `llm.call` is always mocked."""

import pytest

from backend import llm
from backend.schemas import RawBook, RawParagraph


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Any unmocked LLM call fails the test instead of hitting the network."""

    async def forbidden(*args, **kwargs):
        raise AssertionError("test tried to make a real LLM call")

    monkeypatch.setattr(llm, "call", forbidden)
    return monkeypatch


def make_raw(paragraphs: list[str], **kwargs) -> RawBook:
    defaults = dict(title="Test Book", source_format="txt")
    defaults.update(kwargs)
    return RawBook(paragraphs=[RawParagraph(text=p) for p in paragraphs], **defaults)
