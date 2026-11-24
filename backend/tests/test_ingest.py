"""End-to-end ingest on synthetic files (LLM disabled)."""

import asyncio

import pytest

from backend.ingest import UnsupportedFileError, ingest_file
from backend.pipeline.chunk import make_chunks
from backend.pipeline.sentences import number_sentences


def test_txt_without_chapters_produces_chunks(tmp_path):
    path = tmp_path / "plain.txt"
    path.write_text("\n\n".join(["Just plain sentences here. Nothing resembling a heading."] * 25))
    result = asyncio.run(ingest_file(path, use_llm=False))
    assert result.detection_method == "none"
    assert result.word_count > 0
    book = number_sentences(result.sections, chapters=False)
    chunks = make_chunks(book, chunk_tokens=200)
    assert len(chunks) >= 2


def test_txt_with_chapters(tmp_path):
    chapters = []
    for n in (1, 2, 3):
        chapters.append(f"Chapter {n}")
        chapters.extend([f"Things happened in chapter {n}. They kept happening for a while."] * 4)
    path = tmp_path / "book.txt"
    path.write_text("\n\n".join(chapters))
    result = asyncio.run(ingest_file(path, use_llm=False))
    assert result.detection_method == "heading_regex"
    assert len(result.sections) == 3
    assert result.llm_check == "skipped"


def test_unsupported_extension(tmp_path):
    path = tmp_path / "book.pdf"
    path.write_bytes(b"%PDF-1.4")
    with pytest.raises(UnsupportedFileError):
        asyncio.run(ingest_file(path, use_llm=False))


def test_missing_file(tmp_path):
    with pytest.raises(UnsupportedFileError):
        asyncio.run(ingest_file(tmp_path / "missing.txt", use_llm=False))
