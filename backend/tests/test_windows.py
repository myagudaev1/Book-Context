"""Pass 1 with `pass1: window`: chunk counts, overlapping sentence windows,
maximum over windows, protected passage starts, and pass 2 pulled by the
chunk counts. Every model call is mocked."""

import asyncio
import re

import pytest

from backend.config import active_pass1, prompts_hash, use_engine, use_pass1, use_segmenter
from backend.pipeline import context_builder as cb
from backend.pipeline import dp_segmenter as dp
from backend.pipeline import segmenter as seg
from backend.pipeline import tokens
from backend.pipeline.sentences import number_sentences
from backend.schemas import Section
from backend.tests import decision_fakes as fakes
from backend.tests import test_describe as described


@pytest.fixture(autouse=True)
def window_mode(monkeypatch):
    monkeypatch.setattr(tokens, "_encoder", lambda: None)
    with use_engine("gemini_hybrid"), use_segmenter("decision"), use_pass1("window"):
        yield


def test_the_switch_defaults_to_sentence_and_has_its_own_hash():
    window_hash = prompts_hash()
    with use_pass1(None):
        assert active_pass1() == "sentence" and prompts_hash() == "ed011dc7"  # the Phase B decision hash
    with use_segmenter("haiku"):
        assert active_pass1() == "sentence"
    assert window_hash not in ("ed011dc7", "34642109")


def test_windows_of_20_with_step_10_cover_the_chunk():
    assert seg.sentence_windows(0, 44, 20, 10) == [(0, 19), (10, 29), (20, 39), (30, 44)]
    assert seg.sentence_windows(5, 12, 20, 10) == [(5, 12)]


def test_a_window_with_one_change():
    answers = [{"start": {3: 0.85, 4: 0.05}, "embed": {3: 0.02}}]
    p_start, p_embed = seg.window_probabilities(10, answers)
    assert p_start[3] == 0.85 and p_start[4] == 0.05 and p_start[5] == 0.0
    change = seg.change_from_windows(p_start[3], p_embed[3])
    assert cb.change_probability(change) == pytest.approx(0.85)
    assert cb.change_type(change) == "action"


def test_two_changes_in_overlapping_windows_each_take_their_best_window():
    # Window 0-19 sees both changes and splits its probability; window 10-29
    # sees only the second one and is sure of it. Each sentence keeps its maximum.
    answers = [
        {"start": {5: 0.55, 15: 0.35}, "embed": {}},
        {"start": {15: 0.9, 25: 0.02}, "embed": {}},
    ]
    p_start, _ = seg.window_probabilities(30, answers)
    assert p_start[5] == 0.55 and p_start[15] == 0.9


def test_an_embedded_start_reads_as_embed_start():
    change = seg.change_from_windows(0.3, 0.95)
    assert cb.change_type(change) == cb.EMBED_START and cb.change_probability(change) == pytest.approx(0.95)


def test_a_chunk_count_pulls_the_number_of_cuts():
    n = 40
    p = [0.0] + [0.02] * (n - 1)
    for i in (8, 16, 24, 32):
        p[i] = 0.3  # four weak candidates
    words = [25] * n
    one = [dp.ChunkCount(0, n - 1, 1.0)]
    five = [dp.ChunkCount(0, n - 1, 5.0)]
    assert dp.best_cuts_counted(p, words, one, 1.0).cuts == []
    assert dp.best_cuts_counted(p, words, five, 1.0).cuts == [8, 16, 24, 32]
    three = [dp.ChunkCount(0, n - 1, 3.0)]
    assert len(dp.best_cuts_counted(p, words, three, 1.0).cuts) == 2
    # Weight 0: the probabilities alone decide (0.3 is under 0.5, so no cut).
    assert dp.best_cuts_counted(p, words, five, 0.0).cuts == []


def test_counts_are_per_chunk_and_a_chunk_first_sentence_is_free():
    n = 40
    p = [0.0] + [0.02] * (n - 1)
    p[10] = p[30] = 0.3
    p[20] = 0.6  # the first sentence of chunk 2
    words = [25] * n
    chunks = [dp.ChunkCount(0, 19, 2.0), dp.ChunkCount(20, 39, 1.0)]
    # Chunk 1 wants one cut (10); chunk 2 wants none inside it (30 dropped); 20 is
    # likely by itself and does not count against chunk 2.
    assert dp.best_cuts_counted(p, words, chunks, 2.0).cuts == [10, 20]


def test_forced_cuts_and_the_cap_still_hold():
    n = 30
    p = [0.0] + [0.01] * (n - 1)
    words = [200] * n  # 2,500-word cap: at most 12 sentences per context
    result = dp.best_cuts_counted(p, words, [dp.ChunkCount(0, n - 1, 1.0)], 3.0, forced={7})
    assert 7 in result.cuts
    starts = [0, *result.cuts, n]
    assert all(sum(words[a:b]) <= 2500 for a, b in zip(starts, starts[1:]))


# ---------- the whole segmenter with pass1 window ----------


def small_book():
    paragraphs = [" ".join(f"Line {p} {s} of the tale goes on here." for s in range(1, 11)) for p in range(1, 7)]
    return number_sentences([Section(title="One", paragraphs=paragraphs)])


STARTS = {"P0003.S1": 0.9}  # a new scene
EMBED = {"P0005.S4": 0.95}  # a letter begins, and ends at P0005.S8
ENDS_AT = "P0005.S8"


def listed(q) -> dict[str, str]:
    return {k: v.removeprefix("sentence ") for k, v in q.options.items() if v.startswith("sentence ")}


def window_answer(q, shared):
    if q.key == "count":
        return fakes.score(q, 2.0)  # three contexts expected (levels start at 1)
    if q.key[0] in "se" and q.key[1:].isdigit() and "none" in q.options:
        wanted = STARTS if q.key[0] == "s" else EMBED
        hits = [(k, wanted[sid]) for k, sid in listed(q).items() if sid in wanted]
        if hits:
            return fakes.choice(q, hits[0][0], hits[0][1])
        return fakes.choice(q, "none", 0.9)
    if "Where does this passage end?" in q.text:
        option = next(k for k, sid in listed(q).items() if sid == ENDS_AT)
        return fakes.choice(q, option, 0.95)
    return described.pipeline_answer(q, shared)


def test_segment_with_window_pass1(monkeypatch):
    calls = fakes.install(monkeypatch, window_answer)
    book = small_book()
    run = asyncio.run(seg.segment(book, "Book", "narrative_fiction"))
    sents = seg.Sentences.of(book)
    first = [c for c in calls if c["stage"] == "seg_pass1"]
    assert len(first) == 1  # one chunk: one call
    keys = [q.key for q in first[0]["questions"]]
    assert keys[0] == "count" and keys[1:] == [f"{x}{w}" for w in range(len(keys) // 2) for x in "se"]
    assert all(len(listed(q)) <= 20 for q in first[0]["questions"][1:])
    assert run.chunk_counts[0]["expected"] == 3.0
    at = {sid: i for i, sid in enumerate(sents.ids)}
    # The letter's start is protected and its end comes from the sentence-level question.
    assert at["P0005.S4"] in run.protected and run.end_cuts[at["P0005.S4"]] == at[ENDS_AT]
    assert at[ENDS_AT] in run.protected
    cuts = run.pass2["cuts"]
    assert at["P0003.S1"] in cuts and at["P0005.S4"] in cuts and at[ENDS_AT] in cuts
    assert run.pass2["settings"]["targets"] == [2.0]
    data = seg.run_json(run, sents)
    assert data["pass1_mode"] == "window" and data["window_answers"] and "sentence_end" in data["pass1"]
    assert re.fullmatch(r"w01-\d\d", seg.segment_rows(run, sents)[0]["id"])
