"""Gutenberg stripping, matter-title rules, and the (mocked) LLM matter check."""

import asyncio

from backend import llm
from backend.ingest.cleanup import gutenberg_bounds, is_matter_title, remove_matter
from backend.ingest.txt import read_txt
from backend.schemas import FrontMatterVerdict, Section

CHAPTER = ["He woke up early. The day was long and nothing went right."] * 3


def test_gutenberg_header_and_footer_removed(tmp_path):
    body = "\n\n".join(
        [
            "The Project Gutenberg eBook of Example Book",
            "Title: Example Book",
            "Author: Jane Doe",
            "*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE BOOK ***",
            "The real story begins here with a long first paragraph of text.",
            "And continues in a second paragraph that is also part of the book.",
            "*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE BOOK ***",
            "This licence text must disappear completely.",
        ]
    )
    path = tmp_path / "book.txt"
    path.write_text(body, encoding="utf-8")
    raw = read_txt(path)
    texts = [p.text for p in raw.paragraphs]
    assert texts == [
        "The real story begins here with a long first paragraph of text.",
        "And continues in a second paragraph that is also part of the book.",
    ]
    assert raw.title == "Example Book"
    assert raw.author == "Jane Doe"


def test_gutenberg_bounds_without_markers_keeps_everything():
    texts = ["one", "two", "three"]
    assert gutenberg_bounds(texts) == (0, 3)


def test_matter_title_rules():
    assert is_matter_title("Copyright", 0.0)
    assert is_matter_title("About the Author", 0.9)
    assert is_matter_title("Praise for This Book", 0.0)
    assert is_matter_title("Index", 0.9)
    assert not is_matter_title("Index", 0.1)  # "Index" at the front is suspicious, keep it
    assert not is_matter_title("Chapter 1", 0.0)
    assert not is_matter_title(None, 0.0)


def test_remove_matter_by_title_rule_without_llm():
    sections = [
        Section(title="Copyright", paragraphs=["(c) 2020 Someone. All rights reserved."]),
        Section(title="Chapter 1", paragraphs=CHAPTER),
        Section(title="Chapter 2", paragraphs=CHAPTER),
    ]
    kept, removed, status = asyncio.run(remove_matter("Example", sections, use_llm=False))
    assert [s.title for s in kept] == ["Chapter 1", "Chapter 2"]
    assert [r.title for r in removed] == ["Copyright"]
    assert removed[0].reason == "title_rule"
    assert status == "skipped"


def test_remove_matter_llm_check(monkeypatch):
    async def fake_call(stage, role, messages, schema):
        assert stage == "front_matter" and role == "cheap"
        text = messages[-1]["content"]
        is_matter = "ISBN" in text
        return FrontMatterVerdict(is_matter=is_matter, label="copyright page" if is_matter else "")

    monkeypatch.setattr(llm, "call", fake_call)
    sections = [
        Section(title=None, paragraphs=["ISBN 978-0-00-000000-0. All rights reserved worldwide."]),
        Section(title="Chapter 1", paragraphs=CHAPTER),
        Section(title="Chapter 2", paragraphs=CHAPTER),
    ]
    kept, removed, status = asyncio.run(remove_matter("Example", sections))
    assert status == "done"
    assert [s.title for s in kept] == ["Chapter 1", "Chapter 2"]
    assert removed[0].reason == "llm"
    assert removed[0].label == "copyright page"


def test_remove_matter_never_deletes_everything():
    sections = [Section(title="Copyright", paragraphs=["All rights reserved."])]
    kept, removed, _ = asyncio.run(remove_matter("Example", sections, use_llm=False))
    assert len(kept) == 1
    assert removed == []


def test_remove_matter_keeps_sections_when_llm_fails(monkeypatch):
    async def failing_call(stage, role, messages, schema):
        raise llm.LLMError("boom")

    monkeypatch.setattr(llm, "call", failing_call)
    sections = [Section(title=f"Chapter {n}", paragraphs=CHAPTER) for n in range(1, 5)]
    kept, removed, status = asyncio.run(remove_matter("Example", sections))
    assert len(kept) == 4
    assert removed == []
    assert status == "failed"


def test_clean_title_tidies_metadata_punctuation():
    from backend.ingest.cleanup import clean_title

    assert clean_title("Frankenstein_Lost Souls_A Novel") == "Frankenstein: Lost Souls: A Novel"
    assert (
        clean_title("Summary of BAD BLOOD--Secrets and Lies( Based on a book)")
        == "Summary of BAD BLOOD — Secrets and Lies (Based on a book)"
    )
    assert clean_title("  Rich Dad  Poor Dad ") == "Rich Dad Poor Dad"
    assert clean_title("Frankenstein; or, The modern Prometheus") == "Frankenstein; or, The modern Prometheus"
