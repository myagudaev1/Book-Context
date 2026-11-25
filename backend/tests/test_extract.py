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

# ---------- engine gemini_hybrid: slim extraction (extract_v4) ----------


def test_hybrid_extraction_uses_the_slim_schema_and_prompt(monkeypatch):
    from backend.config import use_engine
    from backend.pipeline.validate import validate_and_join
    from backend.schemas import SlimChunkExtraction

    prompts: list[str] = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "extract" and role == "cheap" and schema is SlimChunkExtraction
        prompts.append(messages[0]["content"])
        full = fake_reply(messages).segments[0]
        return SlimChunkExtraction.model_validate(
            {
                "segments": [
                    {
                        "local_id": full.local_id, "start": full.start, "end": full.end,
                        "title": "A stretch", "summary": "Things happen.",
                        "characters": [{"name": "Mara", "aliases_seen": ["she"], "type": "character"}],
                        "storyline_hint": "the road",
                    }
                ]
            }
        )

    monkeypatch.setattr(llm, "call", fake_call)
    with use_engine("gemini_hybrid"):
        results = asyncio.run(extract_chunks(BOOK, CHUNKS, "narrative_fiction", "Test"))
    # The slim prompt does not ask for the labels the Decision stage provides.
    for word in ("emotional_level", "reader_feeling", "evidence_quote", "narrative_mode", "time_frame", "presence"):
        assert word not in prompts[0]
    assert "continues_previous" in prompts[0] and "parent_local_id" in prompts[0]
    # The same validation and joining code accepts the converted segments.
    assert all(isinstance(r, ChunkExtraction) for r in results.values())
    extraction = validate_and_join(BOOK, CHUNKS, results)
    first = extraction.segments[0]  # the small placeholder-labelled pieces merge into one
    assert (first.start, first.end) == (CHUNKS[0].start, CHUNKS[-1].end)
    assert first.characters[0].name == "Mara" and first.evidence_quote == ""
    assert first.decision is None


def test_slim_prompt_keeps_every_profile_block():
    from typing import get_args

    from backend.config import prompt_blocks, use_engine
    from backend.schemas import ProfileName

    with use_engine("gemini_hybrid"):
        blocks = prompt_blocks("extract")
    assert set(blocks) == set(get_args(ProfileName))
    assert not any("Intensity anchors" in block for block in blocks.values())
