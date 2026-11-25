"""The decision segmenter's context builder, with made-up probabilities. No model calls."""

from backend.pipeline.context_builder import (
    apply_pass2,
    build_tree,
    cuts_from_pass1,
    drafts_from_cuts,
    merge_small,
    open_contexts,
    oversized,
    depth,
)

TH = {"voice": 0.5}
C, I, R = {"continues": 0.8, "inside": 0.1, "returns": 0.1}, {"continues": 0.1, "inside": 0.8, "returns": 0.1}, {
    "continues": 0.1, "inside": 0.1, "returns": 0.8}


def p_change_with(n, cuts, high=0.9, low=0.05):
    return [high if i in cuts else low for i in range(n)]


def tree(ranges, nest, voice=None, back=None, words=None, frames_allowed=True):
    n = len(ranges)
    return build_tree(
        ranges, nest, back or {}, voice or [0.0] * n, [None] * n,
        words or [20] * (ranges[-1][1] + 1), TH, frames_allowed,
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
