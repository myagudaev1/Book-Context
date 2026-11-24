"""Extraction stage: prompt assembly, parallel runs, failed chunks. LLM mocked."""

import asyncio
import re

import pytest
from pydantic import ValidationError

from backend import llm
from backend.pipeline.chunk import make_chunks
from backend.pipeline.extract import extract_chunks
from backend.pipeline.sentences import number_sentences
from backend.schemas import ChunkExtraction, Section

BOOK = number_sentences(
    [Section(title="Chapter 1", paragraphs=[f"Sentence number {n} of the story." for n in range(1, 40)])]
)
CHUNKS = make_chunks(BOOK, chunk_tokens=150)


def fake_reply(messages) -> ChunkExtraction:
    """Builds one segment covering the chunk, from the user prompt alone."""
    user = messages[-1]["content"]
    chunk_id = re.search(r"\(id `(\w+)`\)", user).group(1)
    body = user.rsplit("---", 2)[1]  # the chunk text between the last pair of --- lines
    ids = re.findall(r"\[(P\d+\.S\d+)\]", body)
    return ChunkExtraction.model_validate(
        {
            "segments": [
                {
                    "local_id": f"{chunk_id}-01",
                    "start": ids[0],
                    "end": ids[-1],
                    "narrative_mode": "scene",
                    "kind": "scene",
                    "time_frame": "present",
                    "title": "A stretch",
                    "summary": "Things happen.",
                    "emotional_level": {"intensity": 4, "valence": 0, "dominant_emotion": "curiosity"},
                    "reader_feeling": {"primary": "curiosity", "why": "It moves."},
                    "evidence_quote": "Sentence number",
                    "confidence": 0.9,
                }
            ]
        }
    )


def test_extraction_runs_all_chunks_and_reports_progress(monkeypatch):
    seen: dict[str, dict] = {}
    progress: list[tuple[int, int]] = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "extract" and role == "cheap" and schema is ChunkExtraction
        reply = fake_reply(messages)
        seen[reply.segments[0].local_id[:-3]] = {"messages": messages}
        return reply

    monkeypatch.setattr(llm, "call", fake_call)
    results = asyncio.run(
        extract_chunks(BOOK, CHUNKS, "narrative_fiction", "My Book", lambda d, t: progress.append((d, t)))
    )
    assert set(results) == {chunk.id for chunk in CHUNKS}
    assert all(extraction is not None for extraction in results.values())
    assert results[CHUNKS[0].id].segments[0].start == CHUNKS[0].start
    assert progress[-1] == (len(CHUNKS), len(CHUNKS))

    first_user = seen[CHUNKS[0].id]["messages"][-1]["content"]
    later_user = seen[CHUNKS[1].id]["messages"][-1]["content"]
    assert "My Book" in first_user and "narrative_fiction" in first_user
    assert "Typical segment kinds: scene, flashback" in first_user  # the profile block
    assert "no earlier context" in first_user
    assert "READ-ONLY context" in later_user
    system = seen[CHUNKS[0].id]["messages"][0]["content"]
    assert "Do not use what you know about this book" in system
    assert "---BLOCK" not in system  # profile blocks are not leaked into the system prompt


def test_failed_chunk_is_none_and_the_rest_continue(monkeypatch):
    async def fake_call(stage, role, messages, schema):
        if f"`{CHUNKS[1].id}`" in messages[-1]["content"]:
            raise llm.LLMError("boom")
        return fake_reply(messages)

    monkeypatch.setattr(llm, "call", fake_call)
    results = asyncio.run(extract_chunks(BOOK, CHUNKS, "narrative_fiction", "My Book"))
    assert results[CHUNKS[1].id] is None
    assert all(results[c.id] is not None for c in CHUNKS if c.id != CHUNKS[1].id)


def test_out_of_range_scores_are_rejected_by_the_schema():
    base = fake_reply(
        [{"role": "user", "content": f"(id `c01`)\n---\n[{CHUNKS[0].start}] x\n---\n"}]
    ).segments[0]
    data = base.model_dump()
    data["emotional_level"]["intensity"] = 11
    with pytest.raises(ValidationError):
        ChunkExtraction.model_validate({"segments": [data]})
    data["emotional_level"]["intensity"] = 5
    data["emotional_level"]["valence"] = -6
    with pytest.raises(ValidationError):
        ChunkExtraction.model_validate({"segments": [data]})
    data["emotional_level"]["valence"] = 0
    data["reader_feeling"]["primary"] = "nostalgia"  # not in the fixed emotion list
    with pytest.raises(ValidationError):
        ChunkExtraction.model_validate({"segments": [data]})