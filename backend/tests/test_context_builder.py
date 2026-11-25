"""The decision segmenter's context builder, with made-up probabilities. No model calls."""

from backend.pipeline.context_builder import (
    apply_pass2,
    build_tree,
    cuts_from_pass1,
    depth,
    drafts_from_cuts,
    fold_passages,
    join_round,
    merge_small,
    open_contexts,
    oversized,
    pairs_around,
    passages,
    peak_cuts,
    reconcile_nest,
    resolve_ends,
)

TH = {"voice": 0.5}
C, I, R = {"continues": 0.8, "inside": 0.1, "returns": 0.1}, {"continues": 0.1, "inside": 0.8, "returns": 0.1}, {
    "continues": 0.1, "inside": 0.1, "returns": 0.8}


def p_change_with(n, cuts, high=0.9, low=0.05):
    return [high if i in cuts else low for i in range(n)]


def tree(ranges, nest, voice=None, back=None, words=None, frames_allowed=True, ends=None):
    n = len(ranges)
    return build_tree(
        ranges, nest, back or {}, voice or [0.0] * n, [None] * n,
        words or [20] * (ranges[-1][1] + 1), TH, frames_allowed, ends=ends,
    )


def shape(t):
    return [(n.start, n.end, n.parent, n.level, n.frame) for n in t.contexts()]


def test_simple_scenes_cut_where_pass1_is_confident():
    p = p_change_with(30, {10, 20})
    p[15] = 0.2  # below the candidate threshold
    assert cuts_from_pass1(p, 0.3) == [10, 20]
    assert drafts_from_cuts(30, [10, 20]) == [(0, 9), (10, 19), (20, 29)]
    t = tree([(0, 9), (10, 19), (20, 29)], [{}, C, C])
    assert shape(t) == [(0, 9, None, 0, None), (10, 19, None, 0, None), (20, 29, None, 0, None)]


def test_two_sentence_flashback_inside_a_paragraph_is_a_child_and_the_scene_resumes():
    # sentences 0-9 scene, 10-11 flashback (mid-paragraph), 12-19 the same scene goes on
    t = tree([(0, 9), (10, 11), (12, 19)], [{}, I, R])
    assert shape(t) == [(0, 19, None, 0, None), (10, 11, 0, 0, None)]  # the scene grew over its return
    assert t.nodes[2].resumes == 0


def test_a_context_crossing_a_chapter_break_is_not_cut_there():
    # The chapter starts at sentence 12, but the scene goes on: pass 1 says "same" there.
    p = p_change_with(25, {20})
    p[12] = 0.1
    assert drafts_from_cuts(25, cuts_from_pass1(p, 0.3)) == [(0, 19), (20, 24)]


def test_a_letter_inside_a_scene_is_a_child_not_a_frame():
    # A different writer, one passage, and the text returns right after: a real child.
    t = tree([(0, 9), (10, 14), (15, 20)], [{}, I, R], voice=[0, 0.9, 0.9])
    assert t.frames == []
    assert shape(t) == [(0, 20, None, 0, None), (10, 14, 0, 0, None)]


def test_three_level_frame_like_frankenstein():
    # 0 Walton writes; 1-2 Victor's tale; 3-4 the creature's tale inside it;
    # 5 back to Victor; 6 back to Walton.
    ranges = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29), (30, 34)]
    nest = [{}, I, C, I, C, R, R]
    voice = [0, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9]
    back = {5: 1, 6: 0}  # 5 returns to Victor's tale (anchor 2's frame), 6 to Walton (context 0)
    t = tree(ranges, nest, voice, back)
    assert [(f.id, f.parent, f.level, f.anchor, f.members) for f in t.frames] == [
        (1, None, 1, 0, [1, 2, 5]),
        (2, 1, 2, 2, [3, 4]),
    ]
    levels = [(n.index, n.level, n.frame) for n in t.contexts()]
    assert levels == [(0, 0, None), (1, 1, 1), (2, 1, 1), (3, 2, 2), (4, 2, 2), (5, 1, 1), (6, 0, None)]
    assert max(depth(t.nodes, n) for n in t.contexts()) == 3
    assert t.warnings == []


def test_returns_offers_ancestors_then_frame_anchors():
    ranges = [(0, 4), (5, 9), (10, 14), (15, 19)]
    t = tree(ranges, [{}, I, C, I], voice=[0, 0.9, 0.0, 0.0])  # frame at 1; 3 is a real child of 2
    frames = {f.id: f for f in t.frames}
    assert open_contexts(t.nodes, frames, 3) == [2, 0]


def test_a_wrong_pass1_cut_is_joined_by_pass2_and_a_missed_one_split():
    words = [10] * 40
    p = p_change_with(40, {10, 20, 30})
    p[25] = 0.25  # a real change pass 1 scored below the threshold
    drafts = drafts_from_cuts(40, cuts_from_pass1(p, 0.3))
    assert drafts == [(0, 9), (10, 19), (20, 29), (30, 39)]
    result = apply_pass2(drafts, p_same={0: 0.9, 1: 0.1, 2: 0.2}, p_split={2: 0.8}, p_change=p, join=0.5, split=0.5)
    assert result.drafts == [(0, 19), (20, 24), (25, 29), (30, 39)]
    assert result.changed == {0, 1, 2}  # asked again in round 2
    assert [e["op"] for e in result.events] == ["split", "join"]
    assert oversized(result.drafts, words, 150) == {0}  # 200 words; the others are 50 to 100


def test_joins_chain_and_a_split_draft_takes_no_join():
    drafts = [(0, 4), (5, 9), (10, 14), (15, 19)]
    p = [0.0] * 20
    p[12] = 0.4
    result = apply_pass2(drafts, {0: 0.9, 1: 0.9, 2: 0.9}, {2: 0.9}, p, 0.5, 0.5)
    assert result.drafts == [(0, 9), (10, 11), (12, 14), (15, 19)]  # 0+1 joined; 2 split, so no 1+2 or 2+3


def test_small_contexts_merge_into_the_likelier_neighbour_but_embedded_ones_stay():
    words = [10] * 30
    p = [0.0] * 30
    p[10], p[12], p[20] = 0.9, 0.4, 0.9  # (10, 11) is 20 words; its end boundary is weaker
    drafts, events = merge_small([(0, 9), (10, 11), (12, 19), (20, 29)], words, p, embedded=set(), min_words=60)
    assert drafts == [(0, 9), (10, 19), (20, 29)] and events[0]["op"] == "merge_small"
    kept, _ = merge_small([(0, 9), (10, 11), (12, 19), (20, 29)], words, p, embedded={10}, min_words=60)
    assert kept == [(0, 9), (10, 11), (12, 19), (20, 29)]


def test_depth_over_3_becomes_a_sibling_with_a_warning():
    ranges = [(i * 5, i * 5 + 4) for i in range(5)]
    t = tree(ranges, [{}, I, I, I, I])  # each passage inside the one before
    assert [n.parent for n in t.contexts()] == [None, 0, 1, 1, 1]
    assert len(t.warnings) == 2 and "kept as a sibling" in t.warnings[0]
    assert max(depth(t.nodes, n) for n in t.contexts()) == 3


def test_frames_count_toward_depth():
    # A frame at level 2 holds contexts at depth 3; a flashback inside them is refused.
    ranges = [(i * 5, i * 5 + 4) for i in range(4)]
    t = tree(ranges, [{}, I, I, I], voice=[0, 0.9, 0.9, 0.0])
    assert [(n.level, n.parent) for n in t.contexts()] == [(0, None), (1, None), (2, None), (2, None)]
    assert t.warnings and all(depth(t.nodes, n) <= 3 for n in t.contexts())


def test_expository_books_get_no_frames():
    t = tree([(0, 4), (5, 9), (10, 14)], [{}, I, C], voice=[0, 0.9, 0.1], frames_allowed=False)
    assert t.frames == [] and t.contexts()[1].parent == 0


# ---------- B1: peaks, join rounds, embedded passages ----------

SCENE, STORY, LETTER = {"scene": 0.9, "letter": 0.1}, {"story_within_story": 0.9, "scene": 0.1}, {"letter": 0.8, "scene": 0.2}


def test_peak_picking_keeps_one_cut_per_cluster():
    p = [0.0] * 30
    p[10], p[11], p[12] = 0.6, 0.8, 0.5  # beats of one change: only the strongest stays
    p[20], p[22] = 0.4, 0.45  # two candidates 2 apart: the stronger one
    p[27] = 0.2  # under the candidate threshold
    types = ["same"] + ["action"] * 29
    assert cuts_from_pass1(p, 0.3) == [10, 11, 12, 20, 22]
    assert peak_cuts(p, types, 0.3, radius=3, min_gap=4) == [11, 22]


def test_min_gap_keeps_the_stronger_of_two_close_peaks():
    p = [0.0] * 20
    p[5], p[9] = 0.7, 0.9  # both local peaks with radius 3, but closer than 5 sentences
    assert peak_cuts(p, ["action"] * 20, 0.3, radius=3, min_gap=5) == [9]


def test_a_one_sentence_letter_keeps_its_start_and_its_end():
    p = [0.0] * 20
    p[10], p[11] = 0.9, 0.85
    types = ["same"] * 20
    types[10], types[11] = "embed_start", "embed_end"
    assert peak_cuts(p, types, 0.3) == [10, 11]
    assert peak_cuts(p, ["action"] * 20, 0.3) == [10]  # without the types, one cut swallows the other


def test_join_round_joins_the_strongest_pair_first_and_never_chains():
    drafts = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)]
    result = join_round(drafts, {0: 0.9, 1: 0.95, 2: 0.6, 3: 0.7}, join=0.5)
    # 1+2 first (0.95); 0+1 and 2+3 touch it; 3+4 is free (0.7)
    assert result.drafts == [(0, 4), (5, 14), (15, 24)]
    assert result.changed == {1, 2}
    assert [e["p"] for e in result.events] == [0.95, 0.7]
    assert pairs_around(result.changed, len(result.drafts)) == {0, 1}
    assert join_round(drafts, {0: 0.4}, join=0.5).events == []


def test_reconcile_makes_a_told_story_inside_once():
    nest = [{}, C, C, C, I, C]
    kinds = [SCENE, SCENE, STORY, STORY, STORY, SCENE]
    out, events = reconcile_nest(nest, kinds, 0.5)
    assert passages(out) == [2]  # the first part opens the passage; later parts go on inside it
    assert out[4] == {"continues": 1.0, "inside": 0.0, "returns": 0.0}
    assert [(e["context"], e["to"]) for e in events] == [(2, "inside"), (4, "continues")]
    weak = [SCENE, SCENE, {"story_within_story": 0.45, "scene": 0.55}, SCENE, SCENE, SCENE]
    assert reconcile_nest(nest, weak, 0.5)[1] == []


def test_resolve_ends_takes_the_answer_or_runs_on_through_embedded_contexts():
    embedded = [False, False, True, True, True, True, True, True, True, False, False]
    assert resolve_ends([2], {2: {"C4": 0.7, "C5": 0.1, "later": 0.2}}, embedded) == {2: 3}
    # "later": past the 5 listed contexts (3 to 7), then on while the contexts are embedded
    assert resolve_ends([2], {2: {"C4": 0.1, "later": 0.9}}, embedded) == {2: 9}
    assert resolve_ends([2], {}, embedded) == {2: 9}  # not asked: the run of embedded contexts
    assert resolve_ends([8], {8: {"later": 0.9}}, embedded[:9] + [True, True]) == {8: None}


def test_fold_passages_makes_a_short_told_story_one_context():
    ranges = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29)]
    folded = fold_passages(ranges, {2: 5}, [10] * 30, max_words=200)
    assert folded.ranges == [(0, 4), (5, 9), (10, 24), (25, 29)]
    assert folded.members == [[0], [1], [2, 3, 4], [5]]
    assert folded.ends == {2: 3}
    assert folded.events[0]["op"] == "fold"
    long = fold_passages(ranges, {2: 5}, [10] * 30, max_words=100)  # 150 words: kept in parts
    assert long.ranges == ranges and long.ends == {2: 5} and long.events[0]["op"] == "keep_parts"
    inner = fold_passages(ranges, {1: 4, 2: 3}, [10] * 30, max_words=200)  # a passage inside a folded one
    assert inner.ranges == [(0, 4), (5, 19), (20, 24), (25, 29)] and inner.ends == {1: 2}


def test_a_note_with_a_known_end_closes_right_after_itself():
    # 0 scene, 1 the note (another writer), 2 and later: the story goes on.
    ranges = [(0, 9), (10, 12), (13, 20), (21, 30), (31, 40)]
    nest = [{}, I, C, C, C]
    voice = [0, 0.9, 0.1, 0.1, 0.1]
    stuck = tree(ranges, nest, voice)  # without a known end the note opens a frame that never closes
    assert len(stuck.frames) == 1 and stuck.frames[0].members == [1, 2, 3, 4]
    t = tree(ranges, nest, voice, ends={1: 2})
    assert t.frames == []
    assert shape(t) == [(0, 20, None, 0, None), (10, 12, 0, 0, None), (21, 30, None, 0, None), (31, 40, None, 0, None)]
    assert [e["op"] for e in t.events] == ["end", "resume"]


def test_a_return_before_the_passage_end_is_read_as_continues():
    ranges = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)]
    t = tree(ranges, [{}, I, R, C, R], ends={1: 4})
    assert [n.parent for n in t.contexts()] == [None, 0, 0, 0]  # 2 and 3 stay inside with 1
    assert {"op": "ignore_return", "context": 2} in t.events
    assert t.nodes[4].resumes == 0


def test_a_told_story_in_parts_becomes_one_context_under_its_scene():
    # 0 opening, 1 the scene with the listener, 2-4 the told story in three parts, 5 the scene goes on.
    ranges = [(0, 9), (10, 12), (13, 20), (21, 30), (31, 40), (41, 50)]
    nest, _ = reconcile_nest([{}, C, C, C, C, R], [SCENE, SCENE, STORY, STORY, STORY, SCENE], 0.5)
    starts = passages(nest)
    ends = resolve_ends(starts, {2: {"C6": 0.8, "later": 0.1}}, [False, False, True, True, True, False])
    folded = fold_passages(ranges, ends, [10] * 51, max_words=2500)
    first = [m[0] for m in folded.members]
    t = build_tree(
        folded.ranges, [nest[k] for k in first], {}, [0.0] * len(first), [None] * len(first),
        [10] * 51, TH, True, 2500, ends=folded.ends,
    )
    assert shape(t) == [(0, 9, None, 0, None), (10, 50, None, 0, None), (13, 40, 1, 0, None)]
    assert t.frames == [] and t.nodes[3].resumes == 1


def test_strong_starts_and_sentence_ends_add_the_end_cut():
    from backend.pipeline.context_builder import add_end_cuts, sentence_ends, strong_starts

    p = [0.0] * 40
    types = ["same"] * 40
    p[10], types[10] = 0.95, "embed_start"  # a strong start
    p[20], types[20] = 0.85, "embed_start"  # too weak for the question
    p[30], types[30] = 0.97, "place"  # strong, but not a passage
    assert strong_starts([10, 20, 30], p, types, 0.9) == [10]
    listed = {10: list(range(11, 21)), 25: list(range(26, 36))}
    answers = {10: {"later": 0.1, "1": 0.8, "2": 0.1}, 25: {"later": 0.7, "3": 0.3}}
    ends = sentence_ends(answers, listed)
    assert ends == {10: 11, 25: None}  # option "1" is the first listed sentence
    assert add_end_cuts([10, 20, 30], ends) == [10, 11, 20, 30]
    assert sentence_ends({}, {10: [11, 12]}) == {10: None}  # no answer: not placed


def test_join_round_with_chain_joins_every_pair_above_the_threshold():
    drafts = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)]
    result = join_round(drafts, {0: 0.9, 1: 0.95, 2: 0.6, 3: 0.7}, join=0.65, chain=True)
    assert result.drafts == [(0, 14), (15, 24)]
    assert result.changed == {0, 1} and len(result.events) == 3
