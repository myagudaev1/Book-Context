"""Step A3: per-segment labels with the Decisions API (mocked)."""

import asyncio

import pytest

from backend import llm
from backend.config import use_engine
from backend.pipeline import label
from backend.pipeline.label import (
    FallbackLabels,
    WhyReply,
    add_whys,
    apply_answers,
    evidence_options,
    label_segments,
    quote_from,
    segment_questions,
)
from backend.pipeline.sentences import number_sentences
from backend.pipeline.validate import Index
from backend.schemas import Section, Sentence
from backend.tests import decision_fakes as fakes
from backend.tests.factories import local, plain

LONG = "The lamp went out and the whole house fell silent while she counted every one of her slow careful breaths in the dark hall tonight."
BOOK = number_sentences(
    [Section(title="One", paragraphs=["Mara opened the door. " + LONG + " Tobin was gone.", "She read his letter twice."])]
)
INDEX = Index(BOOK)


@pytest.fixture(autouse=True)
def hybrid():
    with use_engine("gemini_hybrid"):
        yield


def seg(sid="c01-01", start="P0001.S1", end="P0002.S1", characters=None, **fields):
    characters = [local("Mara"), local("Tobin"), local("The Baker")] if characters is None else characters
    made = plain(sid, 0.0, 1.0, characters=characters, title="The dark hall", **fields)
    return made.model_copy(update={"start": start, "end": end})


def answer(q, shared):
    table = {
        "intensity": 5.6,  # level index: 5.6 -> round 6 -> intensity 7
        "valence": 2.4,  # 2.4 -> round 2 -> valence -3
        "dominant_emotion": "fear",
        "narrative_mode": "scene",
        "kind": "letter",
        "time_frame": "past",
        "evidence": "2",  # the second sentence of the segment
        "c0_presence": "on_scene", "c0_role": "main", "c0_emotion": "fear",
        "c1_presence": "mentioned", "c1_role": "supporting", "c1_emotion": "sadness",
        "c2_presence": "absent", "c2_role": "supporting", "c2_emotion": "no_clear_emotion",
    }
    if q.key == "reader_feeling":
        return fakes.choice(q, "suspense", 0.55, second="sadness", p2=0.3)
    return table[q.key]


def run_labels(segments, profile="narrative_fiction"):
    return asyncio.run(label_segments(INDEX, segments, profile, "Test Book"))


def test_one_decision_call_per_segment_with_self_contained_questions(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    run_labels([seg("c01-01"), seg("c01-02", start="P0002.S1", end="P0002.S1", characters=[])])
    assert len(calls) == 2 and {c["stage"] for c in calls} == {"label"}
    first = next(c for c in calls if len(c["questions"]) > 8)
    assert "[1] Mara opened the door." in first["input"] and "P0001" not in first["input"]
    assert "Passage: segment c01-01 at 0%" in first["input"] and "The dark hall" not in first["input"]
    keys = [q.key for q in first["questions"]]
    assert keys[:7] == ["intensity", "valence", "dominant_emotion", "reader_feeling", "narrative_mode", "kind", "time_frame"]
    assert "c2_emotion" in keys and keys[-1] == "evidence"
    by_key = {q.key: q for q in first["questions"]}
    # Every question names the passage by ID and position; the run-dependent title is never used.
    assert all("(segment c01-01 at 0%)" in q.text for q in first["questions"])
    assert not any("dark hall" in q.text.lower() for q in first["questions"])
    assert "'Tobin'" in by_key["c1_presence"].text
    assert "about the reader, not about the characters" in by_key["reader_feeling"].text
    assert len(by_key["intensity"].levels) == 10 and len(by_key["valence"].levels) == 11
    assert len(by_key["dominant_emotion"].options) == 12 and len(by_key["reader_feeling"].options) == 12
    assert set(by_key["c0_presence"].options) == {"on_scene", "mentioned", "remote", "absent"}
    assert by_key["c0_presence"].catch_all == "absent"
    assert len(by_key["c0_emotion"].options) == 13 and by_key["c0_emotion"].catch_all == "no_clear_emotion"
    # Sentence numbers, no text; the two sentences under 5 words are not offered.
    assert by_key["evidence"].options == {"2": "", "4": ""}
    assert set(by_key["c0_emotion"].options.values()) == {"", "no clear feeling shown"}
    assert all(by_key["reader_feeling"].options.values())  # described once, where it matters most
    assert not any(by_key["dominant_emotion"].options.values())
    # A one-sentence segment has no evidence question: the sentence is the evidence.
    other = next(c for c in calls if c is not first)
    assert "evidence" not in [q.key for q in other["questions"]]


def test_rules_of_the_label_table(monkeypatch):
    fakes.install(monkeypatch, answer)
    (labelled,), stats = run_labels([seg()])
    assert stats.labelled == 1 and stats.fallbacks == 0
    assert labelled.emotional_level.intensity == 7 and labelled.emotional_level.valence == -3
    assert labelled.emotional_level.dominant_emotion == "fear"
    assert labelled.reader_feeling.primary == "suspense" and labelled.reader_feeling.secondary == "sadness"
    assert (labelled.narrative_mode, labelled.kind, labelled.time_frame) == ("scene", "letter", "past")
    assert [(c.name, c.presence, c.role, c.emotion) for c in labelled.characters] == [
        ("Mara", "on_scene", "main", "fear"),
        ("Tobin", "mentioned", "supporting", None),  # emotion ignored unless on_scene or remote
    ]  # The Baker was "absent": dropped
    assert labelled.evidence_quote == " ".join(LONG.split()[:19]) and len(LONG.split()) > 19  # no clause end to cut at
    assert labelled.quote_found is True
    assert labelled.decision.source == "decision" and labelled.decision.reader_feeling == 0.55
    assert labelled.decision.intensity_score == 6.6 and labelled.decision.valence_score == -2.6
    assert 0 < labelled.confidence <= 1


def test_secondary_needs_more_than_the_threshold(monkeypatch):
    def weak_second(q, shared):
        if q.key == "reader_feeling":
            return fakes.choice(q, "suspense", 0.6, second="sadness", p2=0.25)
        return answer(q, shared)

    fakes.install(monkeypatch, weak_second)
    (labelled,), _ = run_labels([seg()])
    assert labelled.reader_feeling.secondary is None


def test_near_tie_always_keeps_the_second_reader_feeling(monkeypatch):
    def near_tie(q, shared):
        if q.key == "reader_feeling":
            return fakes.choice(q, "suspense", 0.22, second="fear", p2=0.18)  # below 0.25 but within 0.05
        return answer(q, shared)

    fakes.install(monkeypatch, near_tie)
    (labelled,), _ = run_labels([seg()])
    assert (labelled.reader_feeling.primary, labelled.reader_feeling.secondary) == ("suspense", "fear")

    def clear_winner(q, shared):
        if q.key == "reader_feeling":
            return fakes.choice(q, "suspense", 0.30, second="fear", p2=0.24)  # 0.06 apart and below 0.25
        return answer(q, shared)

    fakes.install(monkeypatch, clear_winner)
    (labelled,), _ = run_labels([seg()])
    assert labelled.reader_feeling.secondary is None


def test_kind_options_follow_the_profile():
    sentences = INDEX.sentences
    fiction = {q.key: q for q in segment_questions(seg(), sentences, "narrative_fiction")}
    expository = {q.key: q for q in segment_questions(seg(), sentences, "expository")}
    assert set(expository["kind"].options) == {"anecdote", "lesson", "argument", "example"}
    assert "scene" in fiction["kind"].options and "lesson" not in fiction["kind"].options
    assert "neutral definition" in expository["intensity"].levels[0]
    assert "routine" in fiction["intensity"].levels[0]


def test_evidence_options_are_capped_for_very_long_segments():
    many = [Sentence(id=f"P{n:04d}.S1", text="Yes." if n % 3 == 0 else f"This is sentence number {n} of many.") for n in range(600)]
    options = evidence_options(many)
    assert len(options) == 200
    assert set(options.values()) == {""}
    assert not any((int(n) - 1) % 3 == 0 for n in options)  # the short "Yes." sentences were dropped
    assert list(options)[0] == "2" and [int(n) for n in options] == sorted(int(n) for n in options)
    few = [Sentence(id=f"P{n:04d}.S1", text="Yes.") for n in range(255)]
    assert len(evidence_options(few)) == 255  # nothing longer to prefer, and at the limit: untouched
    mixed = [Sentence(id="P1.S1", text="No."), Sentence(id="P1.S2", text="She read his letter twice over."),
             Sentence(id="P1.S3", text="Then she burned it in the grate.")]
    assert evidence_options(mixed) == {"2": "", "3": ""}


def test_quote_window():
    assert quote_from("Short sentence.") == "Short sentence."
    assert len(quote_from(LONG).split()) == 19
    clauses = "The examination passed like a dream from my memory, when I saw the lifeless form of my friend stretched before me that night."
    assert quote_from(clauses) == "The examination passed like a dream from my memory"
    early = "Yes, " + LONG  # the only clause end comes too early to keep
    assert len(quote_from(early).split()) == 19


@pytest.mark.parametrize("error", [llm.DecisionBlocked("blocked"), llm.LLMError("down")])
def test_blocked_segment_gets_one_haiku_call(monkeypatch, error):
    async def failing(stage, shared_input, questions):
        raise error

    seen = []

    async def fake_call(stage, role, messages, schema):
        seen.append((stage, role, schema))
        assert "[P0001.S2]" in messages[-1]["content"] and "Mara, Tobin, The Baker" in messages[-1]["content"]
        return FallbackLabels(
            narrative_mode="summary", kind="flashback", time_frame="past", intensity=4, valence=-1,
            dominant_emotion="sadness", reader_primary="curiosity", reader_secondary="curiosity",
            characters=[
                {"name": "Mara", "presence": "on_scene", "role": "main", "emotion": "sadness"},
                {"name": "Tobin", "presence": "absent"},
            ],
            evidence_sentence_id="P0001.S3",
        )

    monkeypatch.setattr(llm, "decide", failing)
    monkeypatch.setattr(llm, "call", fake_call)
    with llm.track_usage() as usage:
        (labelled,), stats = run_labels([seg()])
    assert seen == [("label", "cheap", FallbackLabels)]
    assert stats.fallbacks == 1 and stats.labelled == 0 and usage.fallbacks == {"label": 1}
    assert labelled.decision.source == "haiku_fallback"
    assert labelled.kind == "flashback" and labelled.emotional_level.intensity == 4
    assert labelled.reader_feeling.secondary is None  # same as primary: dropped
    assert [(c.name, c.presence) for c in labelled.characters] == [("Mara", "on_scene"), ("The Baker", "mentioned")]
    assert labelled.evidence_quote == "Tobin was gone." and labelled.quote_found


def test_segment_stays_unlabelled_when_both_paths_fail(monkeypatch):
    async def failing(*args, **kwargs):
        raise llm.LLMError("down")

    monkeypatch.setattr(llm, "decide", failing)
    monkeypatch.setattr(llm, "call", failing)
    (labelled,), stats = run_labels([seg()])
    assert stats.unlabelled == 1 and labelled.decision.source == "unlabelled" and labelled.confidence == 0.1


def test_whys_are_written_in_batches_of_25(monkeypatch):
    batches = []

    async def fake_call(stage, role, messages, schema):
        assert (stage, role, schema) == ("why", "cheap", WhyReply)
        user = messages[-1]["content"]
        ids = [line.split(" | ")[0].removeprefix("- id: ") for line in user.splitlines() if line.startswith("- id: ")]
        batches.append(ids)
        if "s30" in ids:
            raise llm.LLMError("down")
        return WhyReply(items=[{"id": i, "why": f"Because of {i}."} for i in ids if i != "s03"])

    monkeypatch.setattr(llm, "call", fake_call)
    segments = [seg(f"s{n:02d}") for n in range(60)]
    stats = label.LabelStats()
    out = asyncio.run(add_whys(segments, "Test Book", "narrative_fiction", stats))
    assert sorted(len(b) for b in batches) == [10, 25, 25]
    assert out[0].reader_feeling.why == "Because of s00."
    assert out[3].reader_feeling.why == "The passage leaves the reader with a sense of suspense."  # missing item
    assert out[30].reader_feeling.why.startswith("The passage leaves") and stats.why_failed == 25
    assert out[59].reader_feeling.why == "Because of s59."


def test_apply_answers_is_pure(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    segment = seg()
    run_labels([segment])
    assert segment.evidence_quote == "a quote" and segment.decision is None  # the input is not changed


def test_apply_whys_gives_frames_the_sentence_of_their_strongest_matching_child():
    from backend.pipeline.label import apply_whys
    from backend.schemas import ReaderFeeling

    frame = seg("f01").model_copy(update={"synthetic": True, "reader_feeling": ReaderFeeling(primary="fear", why="")})
    calm = plain("c01-01", 0.0, 0.5, intensity=3, parent_id="f01")
    scary = plain("c01-02", 0.5, 1.0, intensity=8, parent_id="f01", reader_feeling=ReaderFeeling(primary="fear", why=""))
    lost = plain("c01-03", 0.5, 1.0, intensity=9)  # no sentence came back for it
    out = apply_whys([frame, calm, scary, lost], {"c01-01": "Calm why.", "c01-02": "Scary why."})
    assert [s.reader_feeling.why for s in out[:3]] == ["Scary why.", "Calm why.", "Scary why."]
    assert out[3].reader_feeling.why.startswith("The passage leaves")


# ---------- a parent is labelled without its nested children ----------

NESTED_BOOK = number_sentences(
    [
        Section(
            title="One",
            paragraphs=[
                "Mara sat by the fire in the cold kitchen. The post came late that evening.",
                "Dear Mara, the ship has sunk and I am alone on the shore tonight. Yours, Tobin.",
                "She folded the letter and stared into the fire for a long time. Then she went to bed.",
            ],
        )
    ]
)
NESTED_INDEX = Index(NESTED_BOOK)
CHILD_IDS = {"P0002.S1", "P0002.S2"}


def nested_pair():
    parent = seg("w01-01", start="P0001.S1", end="P0003.S2", characters=[local("Mara")])
    child = seg(
        "w01-02", start="P0002.S1", end="P0002.S2", characters=[local("Tobin")], kind="letter", parent_id="w01-01"
    )
    return parent, child


def nested_answer(evidence):
    def answer(q, shared):
        if q.key == "evidence":
            return evidence(q)
        if q.key == "reader_feeling":
            return fakes.choice(q, "sadness", 0.6)
        table = {
            "intensity": 4.0, "valence": 4.0, "dominant_emotion": "sadness", "narrative_mode": "scene",
            "kind": "scene", "time_frame": "present", "c0_presence": "on_scene", "c0_role": "main",
            "c0_emotion": "sadness",
        }
        return table[q.key]

    return answer


def test_parent_input_replaces_its_nested_letter_with_one_placeholder(monkeypatch):
    calls = fakes.install(monkeypatch, nested_answer(lambda q: max(q.options, key=int)))
    asyncio.run(label_segments(NESTED_INDEX, list(nested_pair()), "narrative_fiction", "Test Book"))
    by_passage = {c["input"].split("Passage: segment ")[1].split()[0]: c for c in calls}
    parent_input = by_passage["w01-01"]["input"]
    assert "ship has sunk" not in parent_input and "Yours, Tobin" not in parent_input
    assert "[a nested letter, see its own context]" in parent_input
    assert "not part of this passage" in parent_input  # the note that explains the placeholder line
    # Own sentences are numbered 1..4 around the placeholder, which gets no number.
    lines = parent_input.split("in brackets:\n")[1].splitlines()
    assert lines == [
        "[1] Mara sat by the fire in the cold kitchen.",
        "[2] The post came late that evening.",
        "[a nested letter, see its own context]",
        "[3] She folded the letter and stared into the fire for a long time.",
        "[4] Then she went to bed.",
    ]
    evidence = next(q for q in by_passage["w01-01"]["questions"] if q.key == "evidence")
    assert sorted(evidence.options, key=int) == ["1", "2", "3", "4"]
    # The child itself is labelled on its own text, with no placeholder.
    child_input = by_passage["w01-02"]["input"]
    assert "[1] Dear Mara, the ship has sunk and I am alone on the shore tonight." in child_input
    assert "nested" not in child_input and "fire" not in child_input


@pytest.mark.parametrize("pick", range(4))
def test_parent_evidence_quote_never_comes_from_a_child(monkeypatch, pick):
    fakes.install(monkeypatch, nested_answer(lambda q: sorted(q.options, key=int)[pick % len(q.options)]))
    labelled, _ = asyncio.run(label_segments(NESTED_INDEX, list(nested_pair()), "narrative_fiction", "Test Book"))
    parent = next(s for s in labelled if s.id == "w01-01")
    child_text = " ".join(s.text for s in NESTED_INDEX.sentences if s.id in CHILD_IDS)
    own = [s.text for s in NESTED_INDEX.sentences if s.id not in CHILD_IDS]
    assert parent.evidence_quote in own and parent.evidence_quote not in child_text


def test_parent_without_children_in_the_batch_keeps_all_its_sentences(monkeypatch):
    calls = fakes.install(monkeypatch, nested_answer(lambda q: "1"))
    parent, _ = nested_pair()
    asyncio.run(label_segments(NESTED_INDEX, [parent], "narrative_fiction", "Test Book"))
    assert "ship has sunk" in calls[0]["input"] and "nested" not in calls[0]["input"]


def test_placeholder_names_the_kind_of_the_nested_passage():
    parent, child = nested_pair()
    lines = label.passage_lines(NESTED_INDEX, parent, [child.model_copy(update={"kind": "flashback"})])
    assert "[a nested flashback, see its own context]" in lines
    lines = label.passage_lines(NESTED_INDEX, parent, [child.model_copy(update={"kind": "scene"})])
    assert "[a nested passage, see its own context]" in lines


def test_a_parent_made_only_of_its_child_keeps_its_sentences():
    parent, child = nested_pair()
    whole = child.model_copy(update={"start": parent.start, "end": parent.end})
    lines = label.passage_lines(NESTED_INDEX, parent, [whole])
    assert all(not isinstance(line, str) for line in lines) and len(lines) == len(NESTED_INDEX.sentences)


def test_haiku_fallback_for_a_parent_sees_the_placeholder_and_keeps_its_own_evidence(monkeypatch):
    async def failing(stage, shared_input, questions):
        raise llm.DecisionBlocked("blocked")

    texts = []

    async def fake_call(stage, role, messages, schema):
        texts.append(messages[-1]["content"])
        return FallbackLabels(
            narrative_mode="scene", kind="scene", time_frame="present", intensity=3, valence=-2,
            dominant_emotion="sadness", reader_primary="sadness",
            characters=[{"name": "Mara", "presence": "on_scene", "role": "main"}],
            evidence_sentence_id="P0002.S1",  # a sentence of the child: not allowed for the parent
        )

    monkeypatch.setattr(llm, "decide", failing)
    monkeypatch.setattr(llm, "call", fake_call)
    parent, _ = nested_pair()
    labelled, _ = asyncio.run(label_segments(NESTED_INDEX, [parent, nested_pair()[1]], "narrative_fiction", "Test Book"))
    parent_text = next(t for t in texts if "[P0001.S1]" in t)
    assert "[a nested letter, see its own context]" in parent_text and "[P0002.S1]" not in parent_text
    labelled_parent = next(s for s in labelled if s.id == "w01-01")
    assert labelled_parent.evidence_quote == "Mara sat by the fire in the cold kitchen."
