"""Full pipeline wiring and the cache hit. Every LLM stage is mocked."""

import asyncio
import json
import re

import pytest

from backend import llm
from backend.config import prompts_hash
from backend.pipeline import run as run_module
from backend.pipeline import tokens
from backend.schemas import (
    Book,
    ChunkExtraction,
    FrontMatterVerdict,
    MergeReply,
    Profile,
    StorylineReply,
    TrailerScript,
)

STORY = "\n\n".join(
    ["Chapter 1"]
    + [f"Anna walked to the mill on day {n}. The wheel turned slowly." for n in range(1, 13)]
    + ["Chapter 2"]
    + [f"Boris waited by the river on night {n}. The water was cold." for n in range(1, 13)]
)


def fake_extraction(user: str) -> dict:
    """Six segments per chunk; Anna in the first half, Boris in the second."""
    chunk_id = re.search(r"\(id `(\w+)`\)", user).group(1)
    body = user.rsplit("---", 2)[1]
    ids = re.findall(r"\[(P\d+\.S\d+)\]", body)
    size = max(1, len(ids) // 6)
    parts = [ids[i : i + size] for i in range(0, len(ids), size)][:6]
    parts[-1] = ids[ids.index(parts[-1][0]) :]
    segments = []
    for n, part in enumerate(parts, start=1):
        who = "Anna" if n <= 3 else "Boris"
        segments.append(
            {
                "local_id": f"{chunk_id}-{n:02d}", "start": part[0], "end": part[-1],
                "narrative_mode": "scene", "kind": "scene", "time_frame": "present",
                "title": f"Part {n}", "summary": f"{who} does something.",
                "location": f"place {n}",  # distinct, so the small-sibling merge keeps all six
                "characters": [{"name": who, "presence": "on_scene", "role": "main"}],
                "emotional_level": {"intensity": n + 2, "valence": 0, "dominant_emotion": "suspense"},
                "reader_feeling": {"primary": "suspense", "why": "It builds."},
                "evidence_quote": "The", "storyline_hint": f"{who}'s days", "confidence": 0.9,
            }
        )
    return {"segments": segments}


async def fake_call(stage, role, messages, schema):
    user = messages[-1]["content"]
    if schema is FrontMatterVerdict:
        return FrontMatterVerdict(is_matter=False)
    if schema is Profile:
        return Profile(profile="narrative_fiction", genre="drama", pov="third_person",
                       language="en", confidence=0.9)
    if schema is ChunkExtraction:
        return ChunkExtraction.model_validate(fake_extraction(user))
    if schema is MergeReply:
        rows = [json.loads(line) for line in user.splitlines() if line.startswith('{"key"')]
        return MergeReply.model_validate(
            {"characters": [{"name": r["name"], "type": "character", "locals": [r["key"]]} for r in rows]}
        )
    if schema is StorylineReply:
        ids = [json.loads(line)["id"] for line in user.splitlines() if line.startswith('{"id"')]
        keys = ["S1", "S1", "S2", "S2", "S3", "S3"]
        return StorylineReply.model_validate(
            {
                "storylines": [{"key": k, "name": f"Thread {k}"} for k in ("S1", "S2", "S3")],
                "assignments": [{"segment_id": sid, "primary": keys[n % 6]} for n, sid in enumerate(ids)],
            }
        )
    if schema is TrailerScript:
        prompt = messages[1]["content"]  # on a retry the last message lists the problems
        first = re.search(r'\{"id": "([^"]+)"', prompt.split("Segments chosen")[1]).group(1)
        times = [0, 5, 10, 15, 20, 27, 30]
        return TrailerScript.model_validate(
            {
                "logline": "Two lives by the water.",
                "shots": [
                    {"timecode_start": a, "timecode_end": b, "visual": "Water.",
                     "voiceover": " ".join(["word"] * 12), "source_segment_id": first,
                     "video_prompt": "A river at dusk."}
                    for a, b in zip(times, times[1:])
                ],
            }
        )
    raise AssertionError(f"unexpected stage {stage}")


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tokens, "_encoder", lambda: None)  # no tiktoken download
    monkeypatch.setattr(llm, "call", fake_call)
    book = tmp_path / "story.txt"
    book.write_text(STORY, encoding="utf-8")
    return book


def test_full_run_writes_book_json_and_reports_stages(pipeline):
    stages = []
    book = asyncio.run(run_module.run_book(pipeline, lambda s, p, m: stages.append(s)))
    ordered = list(dict.fromkeys(stages))
    assert ordered == ["ingesting", "profiling", "extracting", "merging", "storylines", "trailer", "done"]

    sha = run_module.file_sha256(pipeline)
    path = run_module.CACHE_DIR / f"{sha}_{prompts_hash()}.json"
    assert path.exists() and run_module.sentences_path(sha).exists()
    saved = Book.model_validate_json(path.read_text(encoding="utf-8"))
    assert saved == book

    assert {c.name for c in book.characters} == {"Anna", "Boris"}
    ids = {c.id for c in book.characters}
    assert all(ref.id in ids for s in book.segments for ref in s.characters)
    assert all(s.storyline_id for s in book.segments)
    assert len(book.storylines) == 3
    assert len(book.arc) == len([s for s in book.segments if not s.synthetic])
    assert book.trailer.warnings == []
    assert set(book.stats.seconds_by_stage) == {
        "ingesting", "profiling", "extracting", "merging", "storylines", "trailer"
    }
    assert book.versions.prompt_versions["extract"] == "v3"
    assert book.versions.prompt_versions["trailer"] == "v2"


def test_cached_book_is_returned_without_any_work(pipeline, monkeypatch):
    first = asyncio.run(run_module.run_book(pipeline))

    async def forbidden(*args, **kwargs):
        raise AssertionError("cache hit must not call the LLM or ingest")

    monkeypatch.setattr(llm, "call", forbidden)
    monkeypatch.setattr(run_module, "ingest_file", forbidden)
    stages = []
    second = asyncio.run(run_module.run_book(pipeline, lambda s, p, m: stages.append((s, m))))
    assert second == first
    assert stages == [("done", "Loaded from cache")]


def test_changing_a_prompt_version_misses_the_cache(pipeline, monkeypatch):
    asyncio.run(run_module.run_book(pipeline))
    sha = run_module.file_sha256(pipeline)
    monkeypatch.setattr(run_module, "prompts_hash", lambda: "deadbeef")
    assert run_module.load_cached(sha) is None


def test_errors_are_reported_as_the_error_stage(pipeline, monkeypatch):
    async def broken(*args, **kwargs):
        raise llm.LLMError("provider down")

    monkeypatch.setattr(llm, "call", broken)
    stages = []
    with pytest.raises(llm.LLMError):
        asyncio.run(run_module.run_book(pipeline, lambda s, p, m: stages.append(s)))
    assert stages[-1] == "error"


def test_run_folds_frames_whose_narrators_merge_into_one_character(pipeline, monkeypatch):
    """Two told-story labels of one teller ("the dæmon", "Creature") nest as two
    frames after validation; the merge says they are one person, so run folds them."""

    def fake_extraction_with_tellers(user: str) -> dict:
        data = fake_extraction(user)
        tellers = [("Walton", 0), ("Victor", 1), ("the dæmon", 2), ("the dæmon", 2), ("Creature", 2), ("Creature", 2)]
        for segment, (name, level) in zip(data["segments"], tellers):
            segment["narrator"], segment["narrative_level"] = name, level
        return data

    async def call(stage, role, messages, schema):
        user = messages[-1]["content"]
        if schema is ChunkExtraction:
            return ChunkExtraction.model_validate(fake_extraction_with_tellers(user))
        if schema is MergeReply:
            rows = [json.loads(line) for line in user.splitlines() if line.startswith('{"key"')]
            groups: dict[str, list[str]] = {}
            for r in rows:
                name = "the creature" if r["name"] in ("the dæmon", "Creature") else r["name"]
                groups.setdefault(name, []).append(r["key"])
            return MergeReply.model_validate(
                {"characters": [{"name": n, "type": "character", "locals": k} for n, k in groups.items()]}
            )
        return await fake_call(stage, role, messages, schema)

    monkeypatch.setattr(llm, "call", call)
    book = asyncio.run(run_module.run_book(pipeline))
    frames = [s for s in book.segments if s.synthetic]
    assert [(f.narrator, f.narrative_level) for f in frames] == [("Victor", 1), ("the creature", 2)]
    assert frames[1].title == "The creature's tale"  # the merged name, not "the dæmon"
    creature = next(c.id for c in book.characters if c.name == "the creature")
    tale = [s for s in book.segments if s.parent_id == frames[1].id]
    assert len(tale) == 4 and all(s.narrative_level == 2 for s in tale)
    assert all(s.storyline_id for s in book.segments)
    assert creature


def test_a_failing_trailer_never_fails_the_book(pipeline, monkeypatch):
    """Both trailer attempts are too short: the book is still saved, with the
    failure recorded in trailer.warnings and book.warnings."""

    async def call(stage, role, messages, schema):
        result = await fake_call(stage, role, messages, schema)
        if schema is TrailerScript:
            result.shots[0] = result.shots[0].model_copy(update={"voiceover": "short"})
        return result

    monkeypatch.setattr(llm, "call", call)
    book = asyncio.run(run_module.run_book(pipeline))
    assert run_module.load_cached(run_module.file_sha256(pipeline)) == book
    assert any("words" in w for w in book.trailer.warnings)
    assert any(w.startswith("check: trailer needs review") for w in book.warnings)
