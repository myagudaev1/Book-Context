"""B2: Haiku words for the decision segmenter's contexts, labelling as each
batch arrives, frames from the segmenter's tree, and the full pipeline with
segmenter decision. Every model call is mocked."""

import asyncio
import re

import pytest
from pydantic import ValidationError

from backend import llm
from backend.config import prompts_hash, use_engine, use_segmenter
from backend.pipeline import context_builder as cb
from backend.pipeline import describe as ds
from backend.pipeline import run as run_module
from backend.pipeline import tokens
from backend.pipeline.segmenter import Sentences
from backend.pipeline.sentences import number_sentences
from backend.pipeline.validate import Index
from backend.schemas import Section
from backend.tests import decision_fakes as fakes
from backend.tests import test_run_hybrid as hybrid


@pytest.fixture(autouse=True)
def decision_segmenter(monkeypatch):
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
    with use_engine("gemini_hybrid"), use_segmenter("decision"):
        yield


def small_book(paragraphs: int = 12, sentences: int = 5):
    text = [" ".join(f"Line {p} {s} of the tale goes on here." for s in range(1, sentences + 1)) for p in range(1, paragraphs + 1)]
    return number_sentences([Section(title="One", paragraphs=text[:6]), Section(title="Two", paragraphs=text[6:])])


def row(rid, start, end, parent=None, frame=None, level=0):
    return {"id": rid, "chunk_id": rid.split("-")[0], "start": start, "end": end, "parent_id": parent,
            "narrative_level": level, "frame": frame, "kind": "scene", "words": 0}


ROWS = [
    row("w01-01", "P0001.S1", "P0006.S5"),
    row("w01-02", "P0004.S1", "P0004.S5", parent="w01-01"),
    row("w01-03", "P0007.S1", "P0009.S5"),
    row("w01-04", "P0010.S1", "P0012.S5"),
]


def listed_ids(user: str) -> list[str]:
    return re.findall(r"^- (w\d+-\d+): sentences", user, flags=re.M)


def words_for(ids: list[str]) -> ds.DescribeReply:
    return ds.DescribeReply(segments=[
        {"id": i, "title": f"Title {i}", "summary": "Something happens.", "narrator": "omniscient",
         "location": "the mill", "characters": [{"name": "Anna", "type": "character"}], "storyline_hint": "Anna"}
        for i in ids
    ])


def test_batches_keep_nested_contexts_with_their_parent():
    sents = Sentences.of(small_book())
    size = lambda r: sum(sents.tokens[sents.ids.index(r["start"]) : sents.ids.index(r["end"]) + 1])
    budget = size(ROWS[0]) + 1  # the first context fills a batch; the other two share one
    plan = ds.batches(ROWS, sents, budget)
    assert [[r["id"] for r in b] for b in plan] == [["w01-01", "w01-02"], ["w01-03", "w01-04"]]
    assert [[r["id"] for r in b] for b in ds.batches(ROWS, sents, 10**6)] == [[r["id"] for r in ROWS]]


def test_reply_schema_accepts_only_the_listed_ids():
    schema = ds.reply_schema(["w01-01", "w01-02"])
    schema.model_validate(words_for(["w01-02", "w01-01"]).model_dump())  # order may differ
    for wrong in (["w01-01"], ["w01-01", "w01-02", "w01-03"], ["w01-01", "w01-01"]):
        with pytest.raises(ValidationError, match="return exactly one entry"):
            schema.model_validate(words_for(wrong).model_dump())
    assert schema.__name__ == "DescribeReply"


def test_each_batch_is_labelled_as_soon_as_its_words_arrive(monkeypatch):
    numbered = small_book()
    index = Index(numbered)
    first_labelled = asyncio.Event()
    events: list[str] = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "describe_segments" and role == "cheap"
        user = messages[-1]["content"]
        ids = listed_ids(user)
        assert "inside w01-01" in user if "w01-02" in ids else True
        if "w01-03" in ids:
            # The second batch waits until a context of the first one is being
            # labelled: labelling must not wait for every batch to be described.
            await asyncio.wait_for(first_labelled.wait(), timeout=2)
            raise llm.LLMValidationError("describe: reply failed validation twice")
        events.append(f"describe {ids}")
        return schema.model_validate(words_for(ids).model_dump())

    def label_answer(q, shared):
        if "segment w01-01" in shared:
            first_labelled.set()
        return hybrid.decision_answer(q, shared)

    monkeypatch.setattr(llm, "call", fake_call)
    calls = fakes.install(monkeypatch, label_answer)
    sents = Sentences.of(numbered)
    size = sum(sents.tokens[0 : sents.ids.index("P0006.S5") + 1])
    cfg = run_module.load_config().model_copy(deep=True)
    cfg.segmenter_settings.describe_tokens = size + 1
    monkeypatch.setattr(ds, "load_config", lambda: cfg)
    progress = []
    segments, stats, failed = asyncio.run(
        ds.describe_and_label(numbered, index, ROWS, "Test", "narrative_fiction", lambda d, t: progress.append((d, t)))
    )
    assert [s.id for s in segments] == [r["id"] for r in ROWS]
    assert failed == ["w01-03", "w01-04"] and stats.labelled == 4
    assert [s.title for s in segments] == ["Title w01-01", "Title w01-02", "Context w01-03", "Context w01-04"]
    assert segments[0].characters[0].name == "Anna" and segments[2].characters == []
    assert segments[1].parent_id == "w01-01" and all(s.decision.source == "decision" for s in segments)
    assert sum(1 for c in calls if c["stage"] == "label") == 4
    assert sorted(progress) == [(2, 4), (4, 4)]


def test_a_parent_context_is_labelled_without_its_nested_child(monkeypatch):
    numbered = small_book()

    async def fake_call(stage, role, messages, schema):
        return schema.model_validate(words_for(listed_ids(messages[-1]["content"])).model_dump())

    monkeypatch.setattr(llm, "call", fake_call)
    calls = fakes.install(monkeypatch, hybrid.decision_answer)
    asyncio.run(ds.describe_and_label(numbered, Index(numbered), ROWS, "Test", "narrative_fiction"))
    parent = next(c["input"] for c in calls if "Passage: segment w01-01 " in c["input"])
    child = next(c["input"] for c in calls if "Passage: segment w01-02 " in c["input"])
    assert "Line 4 1 of the tale" not in parent and "Line 3 5 of the tale" in parent and "Line 5 1 of the tale" in parent
    assert "[a nested passage, see its own context]" in parent
    assert "Line 4 1 of the tale" in child and "nested" not in child


def test_frames_come_from_the_segmenter_tree():
    numbered = small_book()
    index = Index(numbered)
    rows = [
        row("w01-01", "P0001.S1", "P0003.S5"),
        row("w01-02", "P0004.S1", "P0006.S5", frame=1, level=1),
        row("w01-03", "P0007.S1", "P0008.S5", frame=1, level=1),
        row("w01-04", "P0009.S1", "P0010.S5", frame=2, level=1),  # a frame with one context only
        row("w01-05", "P0011.S1", "P0012.S5"),
    ]
    tellers = {"w01-02": "Victor", "w01-03": "Narrator", "w01-04": "Clerval"}
    segments = [
        ds.build_segment(index, r, ds.SegmentWords(id=r["id"], title="t", summary="s", narrator=tellers.get(r["id"], "omniscient")))
        for r in rows
    ]
    tree = cb.Tree(nodes=[], frames=[cb.Frame(1, None, 1, 0, [1, 2]), cb.Frame(2, None, 1, 2, [3])])
    out = ds.with_frames(segments, tree, rows)
    assert [(s.id, s.parent_id, s.synthetic) for s in out] == [
        ("w01-01", None, False),
        ("f01", None, True),
        ("w01-02", "f01", False),
        ("w01-03", "f01", False),
        ("w01-04", None, False),  # the single-context frame is collapsed
        ("w01-05", None, False),
    ]
    frame = out[1]
    assert frame.narrator == "Victor" and frame.title == "Victor's tale"
    assert (frame.start, frame.end) == ("P0004.S1", "P0008.S5")
    extraction = ds.finish_decision(segments, tree, rows, frames=False)
    assert not any(s.synthetic for s in extraction.segments)  # expository books: no frames


# ---------- the full pipeline with segmenter decision ----------


def story_sized_dp(monkeypatch):
    """The toy story has 288 words in 4 scenes: pass 2 prefers 72-word contexts here."""
    cfg = run_module.load_config().model_copy(deep=True)
    for shape in cfg.segmenter_settings.dp.values():
        shape.preferred_words = 72
    monkeypatch.setattr(run_module.segmenter, "load_config", lambda: cfg)

CUT_AT = {"P0007.S1": 0.8, "P0013.S1": 0.95, "P0019.S1": 0.95}  # joinable, protected, protected


def pipeline_answer(q, shared):
    text = q.text
    if "does a new context start" in text:
        cur = re.search(r"At sentence (P\d+\.S\d+),", text).group(1)
        if cur in CUT_AT:
            p = CUT_AT[cur]
            return fakes.choice(q, "action", p - 0.1, second="same", p2=1 - p)
        return fakes.choice(q, "same", 0.95)
    if q.key.startswith("j") and "one context?" in text:
        return 0.1
    if text.startswith("What kind of passage is context"):
        return "scene"
    if text.startswith("How does context"):
        return "continues"
    if "told by a different" in text and text.startswith("Is context"):
        return 0.05
    return hybrid.decision_answer(q, shared)


async def pipeline_call(stage, role, messages, schema):
    if stage == "describe_segments":
        user = messages[-1]["content"]
        segments = []
        for rid, start in re.findall(r"^- (w\d+-\d+): sentences (P\d+)", user, flags=re.M):
            who = "Anna" if int(start[1:]) <= 12 else "Boris"
            segments.append({
                "id": rid, "title": f"{who} {rid}", "summary": f"{who} does something.", "narrator": "omniscient",
                "location": f"place {rid}", "characters": [{"name": who, "type": "character"}],
                "storyline_hint": f"{who}'s days",
            })
        return schema.model_validate({"segments": segments})
    return await hybrid.hybrid_call(stage, role, messages, schema)


def test_full_pipeline_with_the_decision_segmenter(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module.segmenter, "MIN_WORDS_PER_CONTEXT", 50)  # the toy story has 72 words per context
    story_sized_dp(monkeypatch)
    monkeypatch.setattr(run_module, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "call", pipeline_call)
    decisions = fakes.install(monkeypatch, pipeline_answer)
    path = tmp_path / "story.txt"
    path.write_text(hybrid.STORY, encoding="utf-8")
    stages = []
    book = asyncio.run(run_module.run_book(path, lambda s, p, m: stages.append(s)))

    assert list(dict.fromkeys(stages)) == ["ingesting", "profiling", "extracting", "merging", "storylines", "trailer", "done"]
    used = [d["stage"] for d in decisions]
    assert {"seg_pass1", "seg_pass3"} <= set(used) and "seg_pass2" not in used and "extract" not in used
    real = [s for s in book.segments if not s.synthetic]
    assert [s.start for s in real] == ["P0001.S1", "P0007.S1", "P0013.S1", "P0019.S1"]
    assert used.count("label") == len(real)
    assert [s.title for s in real] == ["Anna w01-01", "Anna w01-02", "Boris w01-03", "Boris w01-04"]
    assert {c.name for c in book.characters} == {"Anna", "Boris"}
    for s in real:
        assert s.decision is not None and s.decision.source == "decision" and s.evidence_quote and s.quote_found
    assert set(book.stats.seconds_by_stage) == {
        "ingesting", "profiling", "extracting", "segmenting", "labelling", "merging", "storylines", "trailer"
    }
    assert book.versions.prompt_versions["decision_contexts"] == "v4"
    assert book.versions.prompt_versions["describe_segments"] == "v1"
    sha = run_module.file_sha256(path)
    assert (run_module.CACHE_DIR / f"{sha}_{prompts_hash()}.json").exists()
    assert run_module.contexts_path(sha).exists()
    assert book.warnings == []


# ---------- whole-book fallback to the Haiku segmenter ----------


def no_cut_answer(q, shared):
    if "does a new context start" in q.text:
        return fakes.choice(q, "same", 0.95)  # one context for the whole book: unusable
    return pipeline_answer(q, shared)


def run_with_fallback(tmp_path, monkeypatch, answer):
    monkeypatch.setattr(run_module, "CACHE_DIR", tmp_path / "cache")
    claude_stages = []

    async def tracking_call(stage, role, messages, schema):
        claude_stages.append(stage)
        return await pipeline_call(stage, role, messages, schema)

    monkeypatch.setattr(llm, "call", tracking_call)
    fakes.install(monkeypatch, answer)
    path = tmp_path / "story.txt"
    path.write_text(hybrid.STORY, encoding="utf-8")
    return path, asyncio.run(run_module.run_book(path)), claude_stages


def test_unusable_segmenter_result_falls_back_to_the_haiku_segmenter(tmp_path, monkeypatch):
    path, book, claude_stages = run_with_fallback(tmp_path, monkeypatch, no_cut_answer)
    reason = "only 1 context(s), at least 3 expected"
    assert book.stats.segmenter_fallback == reason and book.stats.fallbacks["segmenter"] == 1
    assert f"segmenter: the Haiku segmenter split the whole book instead ({reason})" in book.warnings
    assert "extract" in claude_stages and "describe_segments" not in claude_stages
    real = [s for s in book.segments if not s.synthetic]
    assert len(real) > 1 and all(s.id.startswith("c") for s in real)  # Haiku chunk ids
    assert all(s.decision is not None and s.decision.source == "decision" for s in real)  # still labelled by Decision
    assert {"segmenting", "fallback_extracting", "labelling"} <= set(book.stats.seconds_by_stage)
    sha = run_module.file_sha256(path)
    assert run_module.contexts_path(sha).exists()  # the unusable run is kept for inspection
    assert (run_module.CACHE_DIR / f"{sha}_{prompts_hash()}.json").exists()


def test_failed_segmenter_falls_back_to_the_haiku_segmenter(tmp_path, monkeypatch):
    async def broken(*args, **kwargs):
        raise llm.LLMError("Decisions API unavailable")

    monkeypatch.setattr(run_module.segmenter, "segment", broken)
    _, book, claude_stages = run_with_fallback(tmp_path, monkeypatch, pipeline_answer)
    assert book.stats.segmenter_fallback == "the decision segmenter failed: LLMError: Decisions API unavailable"
    assert book.stats.fallbacks["segmenter"] == 1 and "extract" in claude_stages
    assert any(w.startswith("segmenter: the Haiku segmenter split the whole book instead") for w in book.warnings)


def test_too_many_contexts_for_the_words_falls_back_to_the_haiku_segmenter(tmp_path, monkeypatch):
    story_sized_dp(monkeypatch)
    _, book, claude_stages = run_with_fallback(tmp_path, monkeypatch, pipeline_answer)
    reason = "4 contexts for 288 words, more than one per 80 words on average"
    assert book.stats.segmenter_fallback == reason and "extract" in claude_stages


def test_a_usable_segmenter_result_records_no_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module.segmenter, "MIN_WORDS_PER_CONTEXT", 50)
    story_sized_dp(monkeypatch)
    _, book, claude_stages = run_with_fallback(tmp_path, monkeypatch, pipeline_answer)
    assert book.stats.segmenter_fallback is None and "segmenter" not in book.stats.fallbacks
    assert "extract" not in claude_stages
