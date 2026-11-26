"""Words lazy (branch lean): names per chunk next to the segmenter, candidate
characters by name match, placeholder words, storylines from evidence and
text, the trailer on selected texts only, and the on-demand words endpoint.
Every model call is mocked."""

import asyncio
import json
import re

import pytest
from fastapi.testclient import TestClient

from backend import api, llm
from backend.config import active_prompt_versions, active_words, prompts_hash, use_engine, use_segmenter, use_words
from backend.pipeline import lazy
from backend.pipeline import run as run_module
from backend.pipeline import tokens
from backend.pipeline import words as context_words
from backend.pipeline.describe import SegmentWords, build_segment
from backend.pipeline.label import apply_answers, segment_questions
from backend.pipeline.sentences import number_sentences
from backend.pipeline.storylines import ThreadNames, assign_storylines
from backend.pipeline.trailer import _picks_text, script_guard_problems
from backend.pipeline.validate import Index
from backend.schemas import (
    BookSegment,
    Character,
    DecisionResult,
    Section,
    SegmentCharacterRef,
    SlimCharacter,
    TrailerScript,
)
from backend.tests import decision_fakes as fakes
from backend.tests import test_describe as described
from backend.tests import test_run_hybrid as hybrid


@pytest.fixture(autouse=True)
def lazy_words(monkeypatch):
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
    with use_engine("gemini_hybrid"), use_segmenter("decision"), use_words("lazy"):
        yield


# ---------- config ----------


def test_words_lazy_needs_the_decision_segmenter_and_has_its_own_hash():
    lazy_hash = prompts_hash()
    assert active_words() == "lazy"
    assert active_prompt_versions()["names"] == "v1" and active_prompt_versions()["trailer"] == "v3"
    with use_words("eager"):
        eager_hash = prompts_hash()
        assert active_prompt_versions()["trailer"] == "v2" and "names" not in active_prompt_versions()
    with use_words(None):
        assert active_words() == "eager"  # config.yaml default
        assert prompts_hash() == eager_hash
    with use_segmenter("haiku"):
        assert active_words() == "eager" and "names" not in active_prompt_versions()
    with use_engine("claude"):
        assert active_words() == "eager" and prompts_hash() == "34642109"
    assert lazy_hash != eager_hash


# ---------- candidates by name match ----------


def book_of(paragraphs: list[str]):
    return number_sentences([Section(title="One", paragraphs=paragraphs)])


def row(rid, start, end, parent=None):
    return {"id": rid, "chunk_id": rid.split("-")[0], "start": start, "end": end, "parent_id": parent,
            "narrative_level": 0, "frame": None, "kind": "scene", "words": 0}


def chunk(names, start="P0001.S1", end="P0004.S2"):
    return lazy.ChunkNames("c01", start, end, [SlimCharacter(**n) for n in names])


def sentences_of(book):
    index = Index(book)
    return [s.id for s in index.sentences], [s.text for s in index.sentences]


def test_candidates_are_names_found_in_the_contexts_own_text():
    book = book_of([
        "Will met Holmes at the door. The Creature watched them.",
        "Nothing happens here at all. The rain will fall.",
        "A letter from Irene arrived. It was short.",
        "Holmes read it twice. He smiled at Irene's hand.",
    ])
    ids, texts = sentences_of(book)
    found = [chunk([
        {"name": "Sherlock Holmes", "aliases_seen": ["Holmes"], "type": "character"},
        {"name": "Will", "type": "character"},
        {"name": "the creature", "type": "character"},
        {"name": "Irene Adler", "aliases_seen": ["Irene", "she"], "type": "character"},
    ])]
    rows = [
        row("w01-01", "P0001.S1", "P0002.S2"),
        row("w01-02", "P0003.S1", "P0004.S2"),
        row("w01-03", "P0003.S1", "P0003.S2", parent="w01-02"),
    ]
    out = lazy.candidates(ids, texts, rows, found)
    first = {c.name: c for c in out["w01-01"]}
    # "Will" matches the name only, never the verb "will"; "the creature" in any case.
    assert set(first) == {"Sherlock Holmes", "Will", "the creature"}
    assert first["Sherlock Holmes"].aliases_seen == ["Holmes"]
    # The parent's own text excludes its nested letter: Irene is matched in the
    # parent only through "Irene's" in its own sentence, the letter has her too.
    assert {c.name for c in out["w01-02"]} == {"Sherlock Holmes", "Irene Adler"}
    assert {c.name for c in out["w01-03"]} == {"Irene Adler"}


def test_a_first_person_narrator_is_a_candidate_in_overlapping_chunks_only():
    book = book_of(["I walked to the ship. My hands were cold.", "The captain spoke to the crew. Nobody answered."])
    ids, texts = sentences_of(book)
    found = [
        chunk([{"name": "Walton", "type": "narrator"}], "P0001.S1", "P0001.S2"),
        chunk([{"name": "the captain", "type": "character"}], "P0002.S1", "P0002.S2"),
    ]
    rows = [row("w01-01", "P0001.S1", "P0001.S2"), row("w01-02", "P0002.S1", "P0002.S2")]
    out = lazy.candidates(ids, texts, rows, found)
    assert [(c.name, c.type) for c in out["w01-01"]] == [("Walton", "narrator")]
    assert [c.name for c in out["w01-02"]] == ["the captain"]  # no "I" there: the narrator is not offered


def test_candidates_are_capped_most_named_first(monkeypatch):
    monkeypatch.setattr(lazy, "MAX_CANDIDATES", 2)
    book = book_of(["Ann saw Bob. Bob saw Cid. Bob left with Ann."])
    ids, texts = sentences_of(book)
    found = [chunk([{"name": n} for n in ("Ann", "Bob", "Cid")], "P0001.S1", "P0001.S3")]
    out = lazy.candidates(ids, texts, [row("w01-01", "P0001.S1", "P0001.S3")], found)
    assert [c.name for c in out["w01-01"]] == ["Bob", "Ann"]


# ---------- placeholders and text ----------


def test_snippet_and_cut_words():
    assert lazy.snippet("He came back at last, and nothing was ever the same again.") == "He came back at last, and nothing was…"
    assert lazy.snippet("“Stop!”") == "Stop"
    units = ["One two three.", "Four five six seven.", "Eight nine."]
    assert lazy.cut_words(units, 7) == "One two three. Four five six seven."
    assert lazy.cut_words(units, 2) == "One two"  # a first sentence over the limit is cut at the limit
    assert lazy.cut_words(units, 100) == "One two three. Four five six seven. Eight nine."


# ---------- the teller question ----------


def test_teller_question_sets_the_narrator_only_with_words_lazy():
    book = book_of(["I walked to the ship. My hands were cold."])
    index = Index(book)
    segment = build_segment(index, row("w01-01", "P0001.S1", "P0001.S2"), SegmentWords(
        id="w01-01", title="t", summary="", characters=[
            SlimCharacter(name="Walton", type="narrator"), SlimCharacter(name="the captain", type="character"),
        ],
    ))
    questions = segment_questions(segment, index.sentences, "narrative_fiction")
    teller = next(q for q in questions if q.key == "teller")
    assert set(teller.options) == {"n0", "other"} and "segment w01-01" in teller.text
    answers = {q.key: hybrid.decision_answer(q, "Passage: segment w01-01 at 0%") for q in questions if q.key != "teller"}
    answers = {k: fakes.choice(q, v) if isinstance(v, str) else (fakes.score(q, v) if q.kind == "score" else v)
               for q in questions if q.key != "teller" for k, v in [(q.key, answers[q.key])]}
    answers["teller"] = fakes.choice(teller, "n0")
    assert apply_answers(segment, index.sentences, answers).narrator == "Walton"
    with use_words("eager"):
        assert all(q.key != "teller" for q in segment_questions(segment, index.sentences, "narrative_fiction"))


# ---------- storylines by text ----------


def book_segment(sid, pos, quote, who):
    return BookSegment(
        id=sid, chunk_id="w01", start="P0001.S1", end="P0001.S1", position_start=pos, position_end=pos + 0.1,
        narrative_mode="scene", kind="scene", time_frame="present", title=quote[:10], summary="",
        characters=[SegmentCharacterRef(id=who, name=who, presence="on_scene", role="main")],
        emotional_level={"intensity": 3, "valence": 0, "dominant_emotion": "joy"},
        reader_feeling={"primary": "joy", "why": "x"}, evidence_quote=quote, confidence=0.8,
    )


def test_storylines_named_from_evidence_and_assigned_by_each_contexts_text(monkeypatch):
    segments = [book_segment(f"w01-0{n}", n / 10, f"Quote {n}.", "Anna" if n <= 2 else "Boris") for n in range(1, 5)]
    characters = [Character(id="Anna", name="Anna", type="character"), Character(id="Boris", name="Boris", type="character")]
    texts = {s.id: f"Text of {s.id} with {'Anna' if n < 2 else 'Boris'}." for n, s in enumerate(segments)}
    seen = {}

    async def fake_call(stage, role, messages, schema):
        assert schema is ThreadNames
        seen["names"] = messages[-1]["content"]
        return ThreadNames(storylines=[{"id": f"T{n}", "name": f"Thread {n}"} for n in (1, 2, 3)])

    monkeypatch.setattr(llm, "call", fake_call)

    def answer(q, shared):
        if "w01-04" in q.text:
            raise llm.DecisionBlocked("blocked")
        return "T1" if "with Anna" in shared else "T2"

    calls = []

    async def decide(stage, shared, questions):
        calls.append(shared)
        return DecisionResult(answers={q.key: fakes.choice(q, answer(q, shared)) for q in questions}, input_tokens=1, cost_usd=0, calls=1)

    monkeypatch.setattr(llm, "decide", decide)
    with llm.track_usage() as usage:
        storylines, assigned = asyncio.run(assign_storylines(segments, characters, "Book", "narrative_fiction", "Storylines", texts))
    lines = [json.loads(line) for line in seen["names"].splitlines() if line.startswith('{"id"')]
    assert lines[0]["sentence"] == "Quote 1." and lines[0]["on_scene"] == ["Anna"] and "summary" not in lines[0]
    assert len(calls) == 4 and all(f"Text of {s.id}" in c for s, c in zip(segments, calls))
    assert all(sum(f"Text of {s.id}" in c for s in segments) == 1 for c in calls)  # only its own text
    # w01-04's call is blocked: it takes the answer of the segment before it.
    names = {st.id: st.name for st in storylines}
    assert [names[assigned[s.id][0]] for s in segments] == ["Thread 1", "Thread 1", "Thread 2", "Thread 2"]
    assert usage.fallbacks == {"storylines": 1}


# ---------- trailer on selected texts ----------


def test_trailer_inputs_carry_text_instead_of_titles_and_summaries(monkeypatch):
    s = book_segment("w01-01", 0.1, "Quote.", "Anna").model_copy(update={"summary": "SUMMARY", "title": "TITLE"})
    lazy_rows = [json.loads(line) for line in _picks_text([(s, "peak")], [], {"w01-01": "Her own text."}).splitlines()]
    assert lazy_rows[0]["text"] == "Her own text." and "summary" not in lazy_rows[0] and "title" not in lazy_rows[0]
    eager_rows = [json.loads(line) for line in _picks_text([(s, "peak")], []).splitlines()]
    assert eager_rows[0]["summary"] == "SUMMARY" and "text" not in eager_rows[0]

    seen = []

    async def decide(stage, shared, questions):
        seen.append((shared, questions))
        return DecisionResult(answers={q.key: fakes.yes(0.9) if q.key.startswith("shot") else fakes.yes(0.1) for q in questions},
                              input_tokens=1, cost_usd=0, calls=1)

    monkeypatch.setattr(llm, "decide", decide)
    script = TrailerScript.model_validate({"logline": "x", "shots": [
        {"timecode_start": 0, "timecode_end": 30, "visual": "v", "voiceover": "", "music_sfx": "", "on_screen_text": "",
         "source_segment_id": "w01-01", "video_prompt": "p"}]})
    assert asyncio.run(script_guard_problems(script, {"w01-01": s}, True, {"w01-01": "Her own text."})) == []
    shared, questions = seen[0]
    assert "Passage w01-01: Her own text." in shared and "SUMMARY" not in shared
    assert any("w01-01" in q.text and "SUMMARY" not in q.text for q in questions if q.key == "shot1")


# ---------- the full pipeline with words lazy ----------


def lazy_answer(q, shared):
    if q.options and "T1" in q.options:  # storyline assignment: one call per context, its own text as input
        assert "The passage of segment" in shared and "Segments, one JSON object per line" not in shared
        position = float(re.search(r"at position ([\d.]+)", q.text).group(1))
        return "T1" if position < 0.4 else "T2"
    return described.pipeline_answer(q, shared)


def run_lazy(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module.segmenter, "MIN_WORDS_PER_CONTEXT", 50)
    described.story_sized_dp(monkeypatch)
    monkeypatch.setattr(run_module, "CACHE_DIR", tmp_path / "cache")
    order: list[str] = []
    claude: list[tuple[str, str]] = []
    real_segment = run_module.segmenter.segment

    async def segment(*args):
        order.append("segmenter start")
        out = await real_segment(*args)
        order.append("segmenter end")
        return out

    monkeypatch.setattr(run_module.segmenter, "segment", segment)

    async def call(stage, role, messages, schema):
        claude.append((stage, messages[-1]["content"]))
        if schema is lazy.NamesReply:
            order.append("names")
            text = messages[-1]["content"]
            assert "[P0" not in text  # plain text, no sentence IDs
            people = [{"name": who, "type": "character"} for who in ("Anna", "Boris") if who in text]
            return lazy.NamesReply(characters=people)
        if schema is context_words.SegmentWordsReply:
            return context_words.SegmentWordsReply(title="Anna at the mill", summary="Anna walks.", why="It is calm.")
        return await hybrid.hybrid_call(stage, role, messages, schema)

    monkeypatch.setattr(llm, "call", call)
    decisions = fakes.install(monkeypatch, lazy_answer)
    path = tmp_path / "story.txt"
    path.write_text(hybrid.STORY, encoding="utf-8")
    book = asyncio.run(run_module.run_book(path))
    return path, book, order, claude, decisions


def test_full_pipeline_with_words_lazy(tmp_path, monkeypatch):
    path, book, order, claude, decisions = run_lazy(tmp_path, monkeypatch)
    stages = [stage for stage, _ in claude]
    assert "names" in stages
    assert not {"describe_segments", "why", "describe"} & set(stages)  # no words per context in the main run
    assert order.index("names") < order.index("segmenter end")  # names run next to the segmenter
    real = [s for s in book.segments if not s.synthetic]
    assert [s.start for s in real] == ["P0001.S1", "P0007.S1", "P0013.S1", "P0019.S1"]
    for s in real:
        assert s.words_pending and s.summary == "" and s.location is None
        assert s.title == lazy.snippet(s.evidence_quote) and len(s.title.rstrip("…").split()) <= 8
        assert s.reader_feeling.why.startswith("The passage leaves the reader")
    assert {c.name for c in book.characters} == {"Anna", "Boris"}
    assert all(c.description == "" for c in book.characters)
    assert [c.id for c in real[0].characters] and real[0].characters[0].presence == "on_scene"
    assert book.versions.prompt_versions["names"] == "v1"
    assert len(book.storylines) == 2
    # Storyline assignment: one Decision call per context, each with its own text.
    assignment = [d for d in decisions if d["stage"] == "storylines"]
    assert len(assignment) == len(real)
    # The trailer writer gets only the selected contexts' text, each at most 300 words.
    trailer_prompt = next(text for stage, text in claude if stage == "trailer")
    rows = [json.loads(line) for line in trailer_prompt.split("Segments chosen")[1].splitlines() if line.startswith('{"id"')]
    assert rows and all("text" in r and "summary" not in r and len(r["text"].split()) <= 300 for r in rows)
    selected = set(book.trailer.selected_segment_ids)
    sentences = json.loads(run_module.sentences_path(run_module.file_sha256(path)).read_text(encoding="utf-8"))
    for s in real:
        first = sentences[s.start]["text"]  # the context's first sentence
        assert (first in trailer_prompt) == (s.id in selected)
    timeline = book.stats.timeline
    assert {"names", "segmenting", "labelling", "storylines", "trailer"} <= set(timeline)
    assert timeline["names"][0] <= timeline["segmenting"][1]
    assert book.warnings == []
    assert run_module.load_cached(run_module.file_sha256(path)) is not None


def test_words_on_demand_are_written_once_and_saved(tmp_path, monkeypatch):
    path, book, _, claude, _ = run_lazy(tmp_path, monkeypatch)
    sha = run_module.file_sha256(path)
    sid = next(s.id for s in book.segments if not s.synthetic)
    before = len(claude)
    first = asyncio.run(context_words.segment_words(sha, sid))
    assert first["title"] == "Anna at the mill" and first["summary"] == "Anna walks." and first["why"] == "It is calm."
    assert first["cached"] is False and first["pending"] is False
    stage, prompt = claude[before]
    assert stage == "segment_words" and "Anna walked to the mill on day 1." in prompt and "Boris" not in prompt
    second = asyncio.run(context_words.segment_words(sha, sid))
    assert second["cached"] is True and second["title"] == "Anna at the mill" and len(claude) == before + 1
    saved = run_module.load_cached(sha)
    target = next(s for s in saved.segments if s.id == sid)
    assert not target.words_pending and target.reader_feeling.why == "It is calm."
    assert sum(s.words_pending for s in saved.segments if not s.synthetic) == len([s for s in saved.segments if not s.synthetic]) - 1
    assert saved.stats.words_on_demand_calls == 1 and saved.stats.cost_usd == book.stats.cost_usd

    client = TestClient(api.app)
    reply = client.get(f"/books/{sha}/segments/{sid}/words")
    assert reply.status_code == 200 and reply.json()["cached"] is True
    assert client.get(f"/books/{sha}/segments/nope/words").status_code == 404
    other = next(s.id for s in saved.segments if s.words_pending)
    reply = client.get(f"/books/{sha}/segments/{other}/words")
    assert reply.status_code == 200 and reply.json()["cached"] is False
    assert len(claude) == before + 2


def test_regenerated_trailer_of_a_lazy_book_uses_context_texts(tmp_path, monkeypatch):
    path, book, _, claude, _ = run_lazy(tmp_path, monkeypatch)
    before = len(claude)
    asyncio.run(run_module.regenerate_trailer(run_module.file_sha256(path)))
    prompts = [text for stage, text in claude[before:] if stage == "trailer"]
    assert prompts and all('"text": ' in p and '"summary"' not in p for p in prompts)


def test_an_unusable_segmenter_result_runs_the_eager_haiku_path(tmp_path, monkeypatch):
    def answer(q, shared):
        if q.options and "T1" in q.options:  # 12 contexts here: 3 threads needed
            lazy_answer(q, shared)
            position = float(re.search(r"at position ([\d.]+)", q.text).group(1))
            return "T1" if position < 0.33 else "T2" if position < 0.66 else "T3"
        return described.no_cut_answer(q, shared)

    path, book, claude = described.run_with_fallback(tmp_path, monkeypatch, answer)
    assert book.stats.segmenter_fallback is not None
    assert not any(s.words_pending for s in book.segments)  # extract_v4 wrote the words
    assert "why" in claude  # the names call started next to the segmenter; its result is not used
    # The lazy storyline and trailer prompts are in force, so they still read the contexts' text.
    assert book.storylines and book.trailer.shots
