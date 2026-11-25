"""The decision segmenter's passes, with a fake Decisions API."""

import asyncio
import re

import pytest

from backend import config, llm
from backend.config import Config, Models, use_engine, use_segmenter
from backend.pipeline import segmenter as seg
from backend.pipeline import tokens
from backend.pipeline.sentences import number_sentences
from backend.schemas import Section
from backend.tests import decision_fakes as fakes


TOY_WORDS = 135  # the test books' scenes: 3 paragraphs of 5 sentences of 9 words


def toy_config(**settings):
    """The real config with pass-2 lengths sized for the toy books (the real
    preferred lengths of 350 to 450 words would merge their 135-word scenes)."""
    cfg = config.load_config().model_copy(deep=True)
    for shape in cfg.segmenter_settings.dp.values():
        shape.preferred_words = TOY_WORDS
        shape.cut_price = 0  # the toy cases are written for no cut price
    for key, value in settings.items():
        setattr(cfg.segmenter_settings, key, value)
    return cfg


def use_config(monkeypatch, **settings):
    cfg = toy_config(**settings)
    monkeypatch.setattr(seg, "load_config", lambda: cfg)
    return cfg


@pytest.fixture(autouse=True)
def decision_segmenter(monkeypatch):
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
    use_config(monkeypatch)
    with use_engine("gemini_hybrid"), use_segmenter("decision"):
        yield


def book(paragraphs: int = 12, sentences: int = 5):
    text = [" ".join(f"Line {p} {s} of the tale goes on here." for s in range(1, sentences + 1)) for p in range(1, paragraphs + 1)]
    return number_sentences([Section(title="One", paragraphs=text[:6]), Section(title="Two", paragraphs=text[6:])])


def test_prompts_hash_changes_only_for_segmenter_decision():
    with use_segmenter("haiku"):
        haiku = config.prompts_hash()
    assert config.prompts_hash() != haiku
    assert "decision_contexts" in config.active_prompt_versions()
    with use_engine("claude"):
        assert config.prompts_hash() == "34642109"
        assert config.active_segmenter() == "haiku"  # engine claude never uses the decision segmenter


def test_windows_own_every_sentence_once_and_show_context_on_both_sides():
    sents = seg.Sentences.of(book(30, 6))
    windows = seg.make_windows(sents, window_tokens=300, context_tokens=40)
    owned = [i for w in windows for i in range(w.owned[0], w.owned[1] + 1)]
    assert owned == list(range(len(sents.ids)))
    assert len(windows) > 3
    assert windows[0].before is None and windows[-1].after is None
    for w in windows[1:-1]:
        assert w.before[1] == w.owned[0] - 1 and w.after[0] == w.owned[1] + 1
        assert sum(sents.tokens[w.before[0] : w.before[1] + 1]) <= 40
    # Cuts fall between paragraphs when they can.
    assert all(sents.paragraph_start[w.owned[0]] for w in windows)


def test_groups_overlap_by_one_so_every_pair_is_together_once():
    sents = seg.Sentences.of(book(20, 5))
    ranges = [(i * 5, i * 5 + 4) for i in range(20)]
    plan = seg.groups(ranges, sents, budget=150)
    assert len(plan) > 2
    pairs = {(k, k + 1) for g in plan for k in g if k + 1 in g}
    assert pairs == {(k, k + 1) for k in range(19)}
    assert all(a[-1] == b[0] for a, b in zip(plan, plan[1:]))


CHANGE_AT = {"P0004.S1": "place", "P0007.S1": "time", "P0010.S1": "embed_start", "P0011.S1": "embed_end"}
SURE = {"embed_start", "embed_end"}  # these cuts score above thresholds.protect; place and time score 0.7


def change_answer(q, kind):
    if kind in SURE:
        return fakes.choice(q, kind, 0.9)  # change probability about 0.98: a protected cut
    return fakes.choice(q, kind, 0.6, second="same", p2=0.3)  # change probability 0.7: joinable


def cur_of(q):
    return re.search(r"At sentence (P\d+\.S\d+),", q.text).group(1)


def first_end_option(q):
    """The passage-end option nearest to the passage: it ends right after itself."""
    return min((o for o in q.options if o != "later"), key=lambda o: int(o[1:]))


def answer(q, shared):
    if q.key.startswith("c"):  # pass 1 change
        cur = cur_of(q)
        return change_answer(q, CHANGE_AT[cur]) if cur in CHANGE_AT else fakes.choice(q, "same", 0.95)
    if q.key.startswith("x"):  # sentence-level passage end: the fifth sentence (P0010.S1 -> P0011.S1)
        return fakes.choice(q, "5", 0.95) if "5" in q.options else "later"
    if q.key.startswith("v"):  # pass 3 voice
        return 0.05
    if q.key.startswith("e"):  # pass 3 passage end
        return first_end_option(q)
    if q.key.startswith("j"):  # pass 2 same: never join
        return 0.1
    if q.key.startswith("s"):  # pass 2 split: never split
        return 0.1
    if q.key.startswith("k"):
        return "scene"
    if q.key.startswith("n"):
        c = re.search(r"context (C\d+)", q.text).group(1)
        return {"C4": "inside", "C5": "returns"}.get(c, "continues")
    if q.key.startswith("b"):
        return sorted(o for o in q.options if o != "other")[0]
    raise AssertionError(q.key)


def test_segment_end_to_end_with_a_flashback(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    numbered = book(12, 5)  # 60 sentences, 9 words each
    run = asyncio.run(seg.segment(numbered, "Test", "narrative_fiction"))
    stages = [c["stage"] for c in calls]
    assert stages.count("seg_pass1") >= 1 and "seg_pass3" in stages
    assert "seg_pass2" not in stages  # pass 2 is dynamic programming: no model call
    assert stages.count("seg_ends") == 1  # one strong passage start (P0010.S1)
    assert run.end_cuts == {45: 50} and run.protected == [45, 50]
    # Pass 1 asked one question for every sentence but the first, each naming its sentence.
    q1 = [q for c in calls if c["stage"] == "seg_pass1" for q in c["questions"]]
    assert len(q1) == 59
    assert all(re.search(r"P\d+\.S\d+", q.text) for q in q1)
    # Draft cuts at the four changes; the flashback (P0010) resumes into its scene (P0007).
    rows = seg.segment_rows(run, seg.Sentences.of(numbered))
    assert [(r["start"], r["end"], bool(r["parent_id"])) for r in rows] == [
        ("P0001.S1", "P0003.S5", False),
        ("P0004.S1", "P0006.S5", False),
        ("P0007.S1", "P0012.S5", False),
        ("P0010.S1", "P0010.S5", True),
    ]
    assert rows[3]["parent_id"] == rows[2]["id"]
    assert run.ends == {3: 4}  # the flashback (C4) ends where C5 starts
    assert [e["op"] for e in run.tree.events] == ["end", "resume"]
    data = seg.run_json(run, seg.Sentences.of(numbered))
    assert len(data["pass1"]["change"]) == 60 and data["pass1"]["change"][0] == {}
    assert data["pass2"]["cuts"] == [15, 30, 45, 50] and data["pass2"]["forced"] == [45, 50]
    assert data["pass2"]["exempt"] == [45] and data["pass2"]["settings"]["preferred_words"] == TOY_WORDS
    assert set(data["stats"]) == {"pass1", "ends", "pass2", "pass3"}
    assert data["pass1"]["end_cuts"] == {"45": 50} and data["pass1"]["protected"] == [45, 50]
    assert "Line 1" not in str({k: v for k, v in data.items() if k != "sentences"})  # no book text stored


def test_pass2_drops_a_weak_cut_that_would_leave_short_contexts(monkeypatch):
    def answer2(q, shared):
        if q.key.startswith("c") and cur_of(q) == "P0002.S3":
            return fakes.choice(q, "action", 0.4, second="same", p2=0.55)  # a 0.45 candidate inside D1
        return answer(q, shared)

    calls = fakes.install(monkeypatch, answer2)
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert 7 in run.cuts  # pass 1 proposed it ...
    assert 7 not in run.pass2["cuts"] and run.contexts[0] == (0, 14)  # ... pass 2 keeps the scene whole
    assert not [c for c in calls if c["stage"] == "seg_pass2"]


def test_pass2_cut_price_and_length_change_the_number_of_contexts(monkeypatch):
    fakes.install(monkeypatch, answer)
    cfg = use_config(monkeypatch)
    cfg.segmenter_settings.dp["fiction"].preferred_words = 400
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.pass2["cuts"] == [45, 50]  # longer contexts preferred: only the forced flashback cuts stay
    cfg.segmenter_settings.dp["fiction"].preferred_words = TOY_WORDS
    cfg.segmenter_settings.dp["fiction"].cut_price = 3
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.pass2["cuts"] == [45, 50]  # an expensive cut: the same


def test_pass1_carries_the_rule_and_a_one_line_anchor(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    words = seg._words("narrative_fiction")
    for c in calls:
        if c["stage"] in ("seg_pass1", "seg_pass2"):
            assert c["input"].count(words.rules) == 1
            assert all(words.anchor in q.text for q in c["questions"])
    q1 = [q for c in calls if c["stage"] == "seg_pass1" for q in c["questions"]]
    assert all(q.key.startswith("c") for q in q1)  # no voice questions in pass 1
    assert all(desc == "" for q in q1 for desc in q.options.values())  # no option descriptions
    q3 = [q.key[0] for c in calls if c["stage"] == "seg_pass3" for q in c["questions"]]
    assert q3.count("v") == 4  # one voice question per context start (5 contexts)


def test_split_fallback_only_for_a_draft_still_over_the_cap(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    use_config(monkeypatch, max_context_words=300)
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert not [c for c in calls if c["stage"] == "seg_pass2"] and run.splits == []  # the DP respects the cap
    # A draft over the cap (here: a DP result made to ignore it) gets the split question.
    monkeypatch.setattr(seg.dp, "best_cuts", lambda *a, **k: seg.dp.DPResult(cuts=[45, 50], score=0.0))
    calls.clear()
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    split_keys = [q.key for c in calls if c["stage"] == "seg_pass2" for q in c["questions"]]
    assert split_keys == ["s0"]  # D1 has 405 words
    assert len(run.splits) == 1 and run.splits[0]["events"] == []  # the fake answer never splits


def test_passage_end_question_offers_the_next_contexts_and_later(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    ends = [q for c in calls if c["stage"] == "seg_pass3" for q in c["questions"] if q.key.startswith("e")]
    assert len(ends) == 1 and "Context C4" in ends[0].text
    assert sorted(ends[0].options) == ["C5", "later"]  # only one context follows the flashback
    assert "P0011.S1" in ends[0].options["C5"] and ends[0].catch_all == "later"


BLOCKED = "Line 3 3 of the tale"  # any Decision call that shows this sentence is refused


def refuse_blocked_text(monkeypatch, answerer=None):
    """Fake Decisions API that refuses every call showing BLOCKED. Returns the calls answered."""
    calls = fakes.install(monkeypatch, answerer or answer)
    fake_decide = llm.decide

    async def sometimes_blocked(stage, shared, questions):
        if BLOCKED in shared:
            raise llm.DecisionBlocked("blocked")
        return await fake_decide(stage, shared, questions)

    monkeypatch.setattr(llm, "decide", sometimes_blocked)
    return calls


def small_windows(monkeypatch, **settings):
    """Windows of two paragraphs (window 2 = P0003.S1 to P0004.S5), one sentence of context."""
    use_config(monkeypatch, window_tokens=200, context_tokens=20, **settings)


def haiku_reply(segments):
    async def fake_call(stage, role, messages, schema):
        fake_call.seen.append((stage, messages[-1]["content"]))
        return schema.model_validate({"segments": [{"title": "t", "summary": "s", **x} for x in segments]})

    fake_call.seen = []
    return fake_call


def test_blocked_window_is_split_by_haiku_and_its_cuts_are_protected(monkeypatch):
    refuse_blocked_text(monkeypatch)
    small_windows(monkeypatch)
    # Haiku: one scene over the window with a letter (P0003.S3 to P0003.S4) inside it.
    fake_call = haiku_reply([
        {"local_id": "b02-01", "start": "P0003.S1", "end": "P0004.S5"},
        {"local_id": "b02-02", "start": "P0003.S3", "end": "P0003.S4", "parent_local_id": "b02-01"},
    ])
    monkeypatch.setattr(llm, "call", fake_call)
    numbered = book(12, 5)
    with llm.track_usage() as usage:
        run = asyncio.run(seg.segment(numbered, "Test", "narrative_fiction"))
    assert run.blocked_windows == [2] and usage.fallbacks["seg_pass1"] == 1
    # One extract_v4 call for exactly that window, with the sentence before it as read-only context.
    assert [stage for stage, _ in fake_call.seen] == ["extract"]
    user = fake_call.seen[0][1]
    assert "[P0003.S1]" in user and "[P0004.S5]" in user and "[P0005.S1]" not in user and "[P0002.S5]" in user
    assert run.haiku_windows == [{"window": 2, "owned": [10, 19], "segments": 2, "cuts": [10, 12, 14]}]
    assert {10, 12, 14} <= set(run.cuts) and {10, 12, 14} <= set(run.protected)
    assert run.change[12] == {"embed_start": 1.0} and run.change[14] == {"embed_end": 1.0}
    assert run.change[11] == {"same": 1.0}
    # Later calls that still show the refused text are skipped and counted, not fatal.
    assert run.blocked_calls and all(usage.fallbacks[k] == v for k, v in run.blocked_calls.items())
    # The letter stays nested in its scene, which resumes after it.
    rows = seg.segment_rows(run, seg.Sentences.of(numbered))
    letter = next(r for r in rows if r["start"] == "P0003.S3")
    assert letter["end"] == "P0003.S4" and letter["parent_id"] is not None
    parent = next(r for r in rows if r["id"] == letter["parent_id"])
    assert parent["start"] == "P0003.S1"
    notes = seg.fallback_warnings(run, seg.Sentences.of(numbered))
    assert notes[0] == "window 2 (P0003.S1 to P0004.S5) was refused by the Decisions API: split by Haiku extract_v4 (2 segments)"
    data = seg.run_json(run, seg.Sentences.of(numbered))
    assert data["haiku_windows"] == run.haiku_windows and data["blocked_calls"] == run.blocked_calls


def test_blocked_window_stays_one_context_when_haiku_fails_too(monkeypatch):
    refuse_blocked_text(monkeypatch)
    small_windows(monkeypatch)

    async def failing(stage, role, messages, schema):
        raise llm.LLMValidationError("extract: reply failed validation twice")

    monkeypatch.setattr(llm, "call", failing)
    numbered = book(12, 5)
    run = asyncio.run(seg.segment(numbered, "Test", "narrative_fiction"))
    assert run.haiku_windows == [{"window": 2, "owned": [10, 19], "error": "LLMValidationError", "segments": 0, "cuts": [10]}]
    assert not any(10 < c <= 19 for c in run.cuts) and 10 in run.protected
    assert "Haiku failed too (LLMValidationError): kept as one context" in seg.fallback_warnings(run, seg.Sentences.of(numbered))[0]


def test_first_window_blocked_needs_no_cut_at_the_book_start(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    fake_decide = llm.decide

    async def first_window_blocked(stage, shared, questions):
        if stage == "seg_pass1" and "=== Text to judge ===\n<<CHAPTER 1" in shared:
            raise llm.DecisionBlocked("blocked")
        return await fake_decide(stage, shared, questions)

    monkeypatch.setattr(llm, "decide", first_window_blocked)
    small_windows(monkeypatch)
    monkeypatch.setattr(llm, "call", haiku_reply([{"local_id": "b01-01", "start": "P0001.S1", "end": "P0002.S5"}]))
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.blocked_windows == [1] and run.haiku_windows[0]["cuts"] == []
    assert run.tree is not None and run.contexts[0][0] == 0


def test_a_refused_pass3_call_keeps_the_nesting_pass1_suggested(monkeypatch):
    calls = fakes.install(monkeypatch, answer)
    fake_decide = llm.decide

    async def pass3_blocked(stage, shared, questions):
        if stage == "seg_pass3":
            raise llm.DecisionBlocked("blocked")
        return await fake_decide(stage, shared, questions)

    monkeypatch.setattr(llm, "decide", pass3_blocked)
    numbered = book(12, 5)
    with llm.track_usage() as usage:
        run = asyncio.run(seg.segment(numbered, "Test", "narrative_fiction"))
    assert run.blocked_calls["seg_pass3"] >= 1 and usage.fallbacks["seg_pass3"] == run.blocked_calls["seg_pass3"]
    # P0010.S1 was an embedded start in pass 1, so the flashback is still nested.
    rows = seg.segment_rows(run, seg.Sentences.of(numbered))
    flashback = next(r for r in rows if r["start"] == "P0010.S1")
    assert flashback["parent_id"] is not None
    assert seg.nest_from_pass1({"same": 0.1, "embed_end": 0.8}) == {"continues": 0.0, "inside": 0.0, "returns": 1.0}
    assert seg.nest_from_pass1({}) == {"continues": 1.0, "inside": 0.0, "returns": 0.0}


def test_unusable_results_and_their_reasons():
    rows = [{}] * 3
    assert seg.unusable(rows[:2], 10_000) == "only 2 context(s), at least 3 expected"
    assert seg.unusable(rows, 240) is None  # exactly one context per 80 words is fine
    assert seg.unusable(rows, 239) == "3 contexts for 239 words, more than one per 80 words on average"


def test_sentence_end_question_offers_the_next_sentences_and_later(monkeypatch):
    def answer_end(q, shared):
        return "5" if "P0010.S1" in q.text else "later"

    calls = fakes.install(monkeypatch, answer_end)
    numbered = book(12, 5)  # 60 sentences; index 45 is P0010.S1
    sents = seg.Sentences.of(numbered)
    run = seg.ContextRun(n=len(sents.ids))
    ends = asyncio.run(seg.ask_sentence_ends(numbered, sents, "Test", [45, 57], run))
    assert len(calls) == 2 and all(c["stage"] == "seg_ends" and len(c["questions"]) == 1 for c in calls)
    first = next(c for c in calls if "P0010.S1" in c["questions"][0].text)
    q = first["questions"][0]
    assert sorted(q.options, key=lambda o: (o != "later", int(o) if o.isdigit() else 0)) == ["later", *map(str, range(1, 11))]
    assert q.options["1"] == "sentence P0010.S2" and q.options["10"] == "sentence P0012.S1"
    assert q.catch_all == "later"
    # Two sentences of text on each side of the window, no more.
    assert "[P0009.S4]" in first["input"] and "[P0009.S3]" not in first["input"]
    assert "[P0012.S3]" in first["input"] and "[P0012.S4]" not in first["input"]
    assert ends == {45: 50, 57: None}  # option 5 is the fifth sentence after the start (P0011.S1)
    assert run.sentence_listed[57] == [58, 59]  # near the end of the book, fewer options
    assert run.stats["ends"].questions == 2


def test_a_sure_sentence_end_becomes_a_protected_cut(monkeypatch):
    def answer_end(p_end):
        def answer3(q, shared):
            if q.key.startswith("c") and cur_of(q) == "P0011.S1":
                return fakes.choice(q, "same", 0.95)  # pass 1 misses where the flashback ends
            if q.key.startswith("x"):
                return fakes.choice(q, "3", p_end)  # it ends before P0010.S4
            return answer(q, shared)
        return answer3

    fakes.install(monkeypatch, answer_end(0.95))
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.cuts == [15, 30, 45] and run.end_cuts == {45: 48} and run.protected == [45, 48]
    assert run.contexts[3] == (45, 47)  # 27 words, kept: forced, and a passage start may be short
    fakes.install(monkeypatch, answer_end(0.6))
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.end_cuts == {45: 48} and run.protected == [45]  # placed, but not sure enough to force
    assert 48 in run.pass2["cuts"]  # the answer is that sentence's probability in the DP: 0.6 still wins
    fakes.install(monkeypatch, answer_end(0.2))
    run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert 48 not in run.pass2["cuts"]  # a weak answer: the passage runs on
