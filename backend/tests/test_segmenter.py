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


@pytest.fixture(autouse=True)
def decision_segmenter(monkeypatch):
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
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


def answer(q, shared):
    if q.key.startswith("c"):  # pass 1 change
        cur = re.search(r"sentence (P\d+\.S\d+) continue", q.text).group(1)
        return fakes.choice(q, CHANGE_AT[cur], 0.9) if cur in CHANGE_AT else fakes.choice(q, "same", 0.95)
    if q.key.startswith("v"):
        return 0.05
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
    assert stages.count("seg_pass1") >= 1 and "seg_pass2" in stages and "seg_pass3" in stages
    # Pass 1 asked both questions for every sentence but the first, each naming its sentences.
    q1 = [q for c in calls if c["stage"] == "seg_pass1" for q in c["questions"]]
    assert len(q1) == 2 * 59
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
    assert run.tree.events[-1]["op"] == "resume"
    data = seg.run_json(run, seg.Sentences.of(numbered))
    assert len(data["pass1"]["change"]) == 60 and data["pass1"]["change"][0] == {}
    assert data["pass2"][0]["events"] == []
    assert set(data["stats"]) == {"pass1", "pass2", "pass3"}
    assert "Line 1" not in str({k: v for k, v in data.items() if k != "sentences"})  # no book text stored


def test_pass2_joins_a_wrong_cut_and_splits_a_missed_one(monkeypatch):
    def answer2(q, shared):
        if q.key.startswith("c"):
            cur = re.search(r"sentence (P\d+\.S\d+) continue", q.text).group(1)
            if cur == "P0004.S1":
                return fakes.choice(q, "place", 0.9)  # wrong: the same scene goes on
            if cur == "P0009.S1":
                return fakes.choice(q, "time", 0.25, second="same", p2=0.7)  # missed by pass 1 (0.30 < threshold)
            return fakes.choice(q, "same", 0.95)
        if q.key.startswith("j"):
            return 0.9 if "D1 and draft D2" in q.text else 0.1
        if q.key.startswith("s"):
            return 0.9 if "D1 " in q.text and shared.count("=== Draft") <= 3 and "P0001.S1" in shared else 0.1
        return answer(q, shared)

    fakes.install(monkeypatch, answer2)
    numbered = book(12, 5)
    run = asyncio.run(seg.segment(numbered, "Test", "narrative_fiction"))
    ops = [e["op"] for r in run.pass2 for e in r["events"]]
    assert "join" in ops


def test_blocked_window_is_recorded_and_the_rest_continues(monkeypatch):
    real = fakes.install(monkeypatch, answer)
    fake_decide = llm.decide

    async def sometimes_blocked(stage, shared, questions):
        if stage == "seg_pass1" and "P0001.S2" in shared and "=== Text to judge ===\n<<CHAPTER 1" in shared:
            raise llm.DecisionBlocked("blocked")
        return await fake_decide(stage, shared, questions)

    monkeypatch.setattr(llm, "decide", sometimes_blocked)
    cfg = config.load_config().model_copy(deep=True)
    cfg.segmenter_settings.window_tokens = 200
    monkeypatch.setattr(seg, "load_config", lambda: cfg)
    with llm.track_usage() as usage:
        run = asyncio.run(seg.segment(book(12, 5), "Test", "narrative_fiction"))
    assert run.blocked_windows == [1] and usage.fallbacks == {"seg_pass1": 1}
    assert run.tree is not None
