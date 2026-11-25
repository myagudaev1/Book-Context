"""Full pipeline wiring with engine gemini_hybrid. Every model call is mocked."""

import asyncio
import json

import pytest

from backend import llm
from backend.config import prompts_hash, use_engine
from backend.pipeline import run as run_module
from backend.pipeline import tokens
from backend.pipeline.label import WhyReply
from backend.pipeline.merge import DescriptionReply
from backend.pipeline.storylines import ThreadNames
from backend.schemas import Book, SlimChunkExtraction, TrailerScript
from backend.tests import decision_fakes as fakes
from backend.tests.test_run import STORY, fake_call as claude_call, fake_extraction

SLIM_FIELDS = ("local_id", "start", "end", "title", "summary", "location", "storyline_hint")


async def hybrid_call(stage, role, messages, schema):
    user = messages[-1]["content"]
    if schema is SlimChunkExtraction:
        segments = []
        for full in fake_extraction(user)["segments"]:
            slim = {k: full[k] for k in SLIM_FIELDS}
            slim["characters"] = [{"name": c["name"], "type": "character"} for c in full["characters"]]
            segments.append(slim)
        return SlimChunkExtraction.model_validate({"segments": segments})
    if schema is WhyReply:
        ids = [line.split(" | ")[0].removeprefix("- id: ") for line in user.splitlines() if line.startswith("- id: ")]
        return WhyReply(items=[{"id": i, "why": "It builds."} for i in ids])
    if schema is DescriptionReply:
        rows = [json.loads(line) for line in user.splitlines() if line.startswith('{"id"')]
        return DescriptionReply(items=[{"id": r["id"], "description": f"About {r['name']}."} for r in rows])
    if schema is ThreadNames:
        return ThreadNames(storylines=[{"id": f"T{n}", "name": f"Thread {n}", "description": "x"} for n in (1, 2, 3)])
    if schema is TrailerScript:
        return await claude_call(stage, role, messages, schema)
    raise AssertionError(f"unexpected Claude call in the hybrid engine: {stage} {schema.__name__}")


def decision_answer(q, shared):
    if q.key == "profile":
        return fakes.choice(q, "narrative_fiction", 0.9)
    if q.key in ("pov", "genre"):
        return {"pov": "third_person", "genre": "literary fiction"}[q.key]
    if q.key == "intensity":
        return float(int(shared.split("Passage: segment ")[1].split(" at ")[0][-1]) + 1)  # c01-0n -> intensity n + 2
    if q.key == "valence":
        return 5.0
    if q.key in ("dominant_emotion", "reader_feeling") or q.key.endswith("_emotion"):
        return "suspense"
    if q.key in ("narrative_mode", "kind"):
        return "scene"
    if q.key == "time_frame":
        return "present"
    if q.key.endswith("_presence"):
        return "on_scene"
    if q.key.endswith("_role"):
        return "main"
    if q.key == "evidence":
        return "1"
    if q.options and "T1" in q.options:  # storyline assignment: by segment number
        number = int(q.text.split("with id ")[1].split(" ")[0][-1])  # c01-0n
        return f"T{(number + 1) // 2}"
    if q.key[0] == "p" and q.key[1:].isdigit():
        return 0.05  # character merge: Anna and Boris are two people
    if q.key == "ending" or q.key.startswith("c"):
        return 0.05  # no spoilers
    if q.key.startswith("shot"):
        return 0.95
    raise AssertionError(f"unexpected decision question {q.key}")


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
    monkeypatch.setattr(llm, "call", hybrid_call)
    book = tmp_path / "story.txt"
    book.write_text(STORY, encoding="utf-8")
    with use_engine("gemini_hybrid"):
        yield book


def test_hybrid_run_end_to_end(pipeline, monkeypatch):
    decisions = fakes.install(monkeypatch, decision_answer)
    stages = []
    book = asyncio.run(run_module.run_book(pipeline, lambda s, p, m: stages.append(s)))
    # The status stages the API promises are unchanged.
    assert list(dict.fromkeys(stages)) == ["ingesting", "profiling", "extracting", "merging", "storylines", "trailer", "done"]
    used = [d["stage"] for d in decisions]
    assert used.count("profile") == 1 and used.count("storylines") == 1
    real = [s for s in book.segments if not s.synthetic]
    assert used.count("label") == len(real)
    assert "trailer_guard" in used and "trailer_check" in used

    assert book.versions.engine == "gemini_hybrid"
    assert book.versions.prompt_versions["extract"] == "v4"
    assert "decision_segment" in book.versions.prompt_versions
    assert set(book.stats.seconds_by_stage) == {
        "ingesting", "profiling", "extracting", "labelling", "merging", "storylines", "trailer"
    }
    assert set(book.stats.background_seconds) == {"why"}  # overlaps the later stages: not in the total
    assert book.stats.quote_match_rate == 1.0 and book.stats.fallbacks == {} and book.stats.unlabelled_segments == 0
    assert book.stats.storyline_stretches and set(book.stats.storyline_stretches) == {st.id for st in book.storylines}
    for s in real:
        assert s.decision is not None and s.decision.source == "decision"
        assert s.reader_feeling.why == "It builds." and s.evidence_quote and s.quote_found
        assert s.emotional_level.valence == 0 and s.characters and s.storyline_id
    assert sorted({s.emotional_level.intensity for s in real}) == [3, 4, 5, 6, 7, 8]
    assert {c.name for c in book.characters} == {"Anna", "Boris"}
    assert all(c.description.startswith("About ") for c in book.characters)
    assert len(book.storylines) == 3 and book.trailer.warnings == []

    # Saved under the hybrid hash, which differs from the claude one.
    sha = run_module.file_sha256(pipeline)
    path = run_module.CACHE_DIR / f"{sha}_{prompts_hash()}.json"
    assert path.exists() and prompts_hash() != prompts_hash(engine="claude")
    assert Book.model_validate_json(path.read_text(encoding="utf-8")) == book
    # The final gate accepts it and has nothing to repair.
    _, fixes = run_module.validate_book(book, run_module.load_sentence_ids(sha))
    assert fixes == []


def test_force_runs_again_and_plain_run_uses_the_cache(pipeline, monkeypatch):
    decisions = fakes.install(monkeypatch, decision_answer)
    asyncio.run(run_module.run_book(pipeline))
    first = len(decisions)
    asyncio.run(run_module.run_book(pipeline))
    assert len(decisions) == first  # cache hit
    asyncio.run(run_module.run_book(pipeline, force=True))
    assert len(decisions) == 2 * first


def test_both_engines_cache_side_by_side(pipeline, monkeypatch):
    fakes.install(monkeypatch, decision_answer)
    hybrid = asyncio.run(run_module.run_book(pipeline))
    monkeypatch.setattr(llm, "call", claude_call)
    with use_engine("claude"):
        claude = asyncio.run(run_module.run_book(pipeline))
    assert claude.versions.engine == "claude" and claude.versions.prompt_versions["extract"] == "v3"
    assert all(s.decision is None for s in claude.segments)
    assert claude.stats.decision_calls == 0 and claude.stats.storyline_stretches == {}
    assert len(list(run_module.CACHE_DIR.glob("*.json"))) == 4  # two books, two sentence files
    assert asyncio.run(run_module.run_book(pipeline)) == hybrid  # the hybrid result is still there


def test_hybrid_engine_uses_its_own_chunk_size_and_claude_does_not(pipeline, monkeypatch):
    from backend import config

    sizes = []
    real_make_chunks = run_module.make_chunks

    def spy(book, chunk_tokens=None):
        sizes.append(chunk_tokens)
        return real_make_chunks(book, chunk_tokens)

    monkeypatch.setattr(run_module, "make_chunks", spy)
    fakes.install(monkeypatch, decision_answer)
    asyncio.run(run_module.run_book(pipeline))
    monkeypatch.setattr(llm, "call", claude_call)
    with use_engine("claude"):
        asyncio.run(run_module.run_book(pipeline))
    assert sizes == [config.load_config().hybrid_chunk_tokens, None]  # None = chunk_tokens, as before
    assert config.load_config().chunk_tokens == 8000


def test_why_task_is_cancelled_when_a_later_stage_fails(pipeline, monkeypatch):
    fakes.install(monkeypatch, decision_answer)
    state = {}

    async def slow_call(stage, role, messages, schema):
        if schema is WhyReply:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
        if schema is ThreadNames:
            await asyncio.sleep(0.01)  # let the background task start its call
            raise RuntimeError("storylines exploded")
        return await hybrid_call(stage, role, messages, schema)

    monkeypatch.setattr(llm, "call", slow_call)
    with pytest.raises(RuntimeError):
        asyncio.run(run_module.run_book(pipeline))
    assert state == {"cancelled": True}
