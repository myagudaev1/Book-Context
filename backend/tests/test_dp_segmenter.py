"""Pass 2 as dynamic programming: hand-made probabilities, no model calls."""

import math

from backend.pipeline.dp_segmenter import DPSettings, best_cuts, length_score

DEFAULT = DPSettings()  # cut_price 0, preferred_words 450, sigma 0.8, max_words 2500


def contexts(cuts, n):
    starts = [0, *cuts]
    return list(zip(starts, [s - 1 for s in starts[1:]] + [n - 1]))


def sizes(cuts, words):
    return [sum(words[a : b + 1]) for a, b in contexts(cuts, len(words))]


def test_twelve_sentences_cut_only_at_s7_and_s12():
    # s3 (0.45) and s9 (0.40) look like changes but would leave contexts far
    # too short for their probability; s7 (0.85) and s12 (0.97) are the scene changes.
    p = [1.0, 0.10, 0.45, 0.10, 0.15, 0.05, 0.85, 0.10, 0.40, 0.10, 0.05, 0.97]
    words = [75] * 11 + [120]
    result = best_cuts(p, words, DEFAULT)
    assert [c + 1 for c in result.cuts] == [7, 12]
    # A high cut price removes the weaker of the two.
    assert [c + 1 for c in best_cuts(p, words, DPSettings(cut_price=2)).cuts] == [12]


def test_a_protected_two_sentence_flashback_survives():
    n = 30
    p = [0.05] * n
    p[12], p[14] = 0.95, 0.92  # flashback starts at 12, the scene resumes at 14
    words = [30] * n
    free = best_cuts(p, words, DEFAULT)
    assert 14 not in free.cuts  # unprotected, the 60-word flashback runs on into the scene after it
    kept = best_cuts(p, words, DEFAULT, forced={12, 14}, exempt={12})
    assert {12, 14} <= set(kept.cuts)
    assert all(abs(c - 12) > 3 or c in (12, 14) for c in kept.cuts)  # no extra cut around it
    # The exemption is what keeps the flashback cheap: without it the same cuts score lower.
    assert kept.score > best_cuts(p, words, DEFAULT, forced={12, 14}).score


def test_a_long_flat_stretch_gets_one_cut_at_its_strongest_point():
    n = 80  # 3,200 words: over the cap, so it must be cut once
    p = [0.05] * n
    p[37] = 0.2
    words = [40] * n
    assert best_cuts(p, words, DEFAULT).cuts == [37]


def test_no_context_is_longer_than_the_cap():
    n = 200
    p = [0.01] * n  # nothing looks like a change at all
    words = [30] * n  # 6,000 words
    cuts = best_cuts(p, words, DEFAULT).cuts
    assert max(sizes(cuts, words)) <= 2500 and len(cuts) >= 2
    # A single sentence longer than the cap is its own context; the cap never makes the problem unsolvable.
    words = [30] * 10 + [3000] + [30] * 10
    cuts = best_cuts([0.01] * 21, words, DEFAULT).cuts
    assert 10 in cuts and 11 in cuts
    assert all(size <= 2500 for size in sizes(cuts, words) if size != 3000)


def test_forced_cuts_hold_even_against_the_length_score():
    p = [0.01] * 10
    cuts = best_cuts(p, [50] * 10, DEFAULT, forced={1, 2, 9}).cuts
    assert {1, 2, 9} <= set(cuts)
    assert best_cuts(p, [50] * 10, DEFAULT, forced={0, 10, 99}).cuts == []  # out-of-range forced cuts are ignored


def test_length_score_is_lognormal():
    assert length_score(450, 450, 0.8) == 0.0
    assert math.isclose(length_score(225, 450, 0.8), length_score(900, 450, 0.8))  # symmetric in log
    assert length_score(100, 450, 0.8) < length_score(300, 450, 0.8) < 0
    assert best_cuts([], [], DEFAULT).cuts == []
