"""Step A4: character merge with candidate pairs, the Decisions API (mocked) and union-find."""

import asyncio
import json

import pytest

from backend import llm
from backend.config import use_engine
from backend.pipeline.merge import (
    DescriptionReply,
    apply_merge,
    _on_scene_segments,
    candidate_pairs,
    describe_characters,
    join_pairs,
    local_entries,
    merge_characters,
)
from backend.schemas import MergeReply
from backend.tests import decision_fakes as fakes
from backend.tests.factories import local, plain


@pytest.fixture(autouse=True)
def hybrid():
    with use_engine("gemini_hybrid"):
        yield


def book(*casts):
    """One segment per cast; a cast is a list of names or SegmentCharacter objects."""
    return [
        plain(f"c01-{n:02d}", n / 100, (n + 1) / 100, summary=f"Summary {n}.",
              characters=[c if not isinstance(c, str) else local(c) for c in cast])
        for n, cast in enumerate(casts, start=1)
    ]


def pair_names(segments):
    entries = local_entries(segments)
    pairs = candidate_pairs(entries, _on_scene_segments(segments))
    return {tuple(sorted((entries[a]["name"], entries[b]["name"]))) for a, b in pairs}


def test_candidate_pairs_rules():
    segments = book(
        ["Holmes", "Watson", "Mr. Holmes"],
        ["Sherlock Holmes", local("the King", aliases_seen=["Count Von Kramm"])],
        ["Count Von Kramm", "Irene Adler", "Irene Adlar"],
        [local("the sailors", type="group"), local("Sailors", type="group"), local("Sailor", type="animal")],
    )
    pairs = pair_names(segments)
    assert ("Holmes", "Sherlock Holmes") in pairs  # shared name word
    assert ("Holmes", "Mr. Holmes") in pairs  # title ignored
    assert ("Count Von Kramm", "the King") in pairs  # a name is the other's alias
    assert ("Irene Adlar", "Irene Adler") in pairs  # fuzzy
    assert ("Sailors", "the sailors") in pairs
    assert ("Holmes", "Watson") not in pairs
    assert not any("Sailor" in pair and "the sailors" in pair for pair in pairs)  # other type group
    assert not any("the King" in pair and "the sailors" in pair for pair in pairs)  # "the" is not a name word


def test_rich_dad_and_poor_dad_are_never_a_pair_or_a_cluster():
    segments = book([local("Rich Dad", type="persona")], [local("Poor Dad", type="persona")],
                    [local("Dad", type="persona")])
    entries = local_entries(segments)
    assert ("Poor Dad", "Rich Dad") not in pair_names(segments)
    # Both join "Dad" with high probability: the second join would put them in one cluster.
    clusters = join_pairs(
        [("rich dad", "dad", 0.9), ("poor dad", "dad", 0.8)], entries, {}, 0.5
    )
    assert sorted(map(sorted, clusters)) == [["dad", "rich dad"], ["poor dad"]]


def test_union_find_order_threshold_and_on_scene_guard():
    segments = book(
        [local("Mr. Darcy"), local("Darcy senior")],  # both on scene together: two people
        [local("Darcy")],
        [local("Fitzwilliam Darcy", presence="mentioned")],
    )
    entries = local_entries(segments)
    on_scene = {"mr darcy": {"c01-01"}, "darcy senior": {"c01-01"}, "darcy": {"c01-02"}}
    scored = [
        ("mr darcy", "darcy senior", 0.95),  # refused: on scene in the same segment
        ("mr darcy", "darcy", 0.9),
        ("darcy senior", "darcy", 0.7),  # refused: darcy is now with mr darcy
        ("darcy", "fitzwilliam darcy", 0.6),
        ("darcy senior", "fitzwilliam darcy", 0.5),  # not above the threshold
    ]
    clusters = join_pairs(scored, entries, on_scene, 0.5)
    assert sorted(map(sorted, clusters)) == [["darcy", "fitzwilliam darcy", "mr darcy"], ["darcy senior"]]


def test_hybrid_merge_end_to_end(monkeypatch):
    segments = book(
        ["Holmes", local("Watson", type="narrator")],
        [local("Sherlock Holmes", type="narrator"), "Watson"],  # Holmes tells one story: still a character
        ["Holmes", "Mycroft Holmes"],
        [local("Narrator", type="narrator")],
    )
    for n, s in enumerate(segments):
        segments[n] = s.model_copy(update={"narrator": "Watson"})

    def answer(q, shared):
        return 0.97 if "'Holmes'" in q.text and "'Sherlock Holmes'" in q.text else 0.04

    calls = fakes.install(monkeypatch, answer)

    async def fake_call(stage, role, messages, schema):
        assert (stage, role, schema) == ("describe", "cheap", DescriptionReply)
        rows = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"id"')]
        return DescriptionReply(items=[{"id": r["id"], "description": f"About {r['name']}."} for r in rows])

    monkeypatch.setattr(llm, "call", fake_call)
    characters, resolved, local_map = asyncio.run(merge_characters(segments, "Test", "narrative_fiction"))
    assert not any(c.description for c in characters)  # written by describe_characters
    characters = asyncio.run(describe_characters(characters, local_map, resolved, "Test", "narrative_fiction"))
    assert len(calls) == 1 and calls[0]["stage"] == "merge"
    assert "name 'Holmes'" in calls[0]["input"] and "first appearances: Summary 1. / Summary 3." in calls[0]["input"]
    assert all(q.kind == "yes_no" and "same person or entity" in q.text for q in calls[0]["questions"])
    names = {c.name: c for c in characters}
    assert set(names) == {"Holmes", "Watson", "Mycroft Holmes"}  # the name used in the most segments
    assert names["Holmes"].segment_count == 3 and "Sherlock Holmes" in names["Holmes"].aliases
    assert names["Holmes"].type == "character"
    assert names["Watson"].type == "narrator" and names["Watson"].segment_count == 3  # Narrator resolved to Watson
    assert names["Holmes"].description == "About Holmes."
    assert local_map["holmes"] == local_map["sherlock holmes"] != local_map["mycroft holmes"]
    refs = apply_merge(resolved, local_map)
    assert [r.id for r in refs[2]] == [local_map["holmes"], local_map["mycroft holmes"]]


def test_only_the_top_8_get_a_description_and_a_failed_call_leaves_them_empty(monkeypatch):
    segments = book(*[[f"Person{n}" for n in range(12) if n <= k] for k in range(12)])
    fakes.install(monkeypatch, lambda q, shared: 0.01)

    async def fake_call(stage, role, messages, schema):
        rows = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"id"')]
        assert len(rows) == 8
        return DescriptionReply(items=[{"id": r["id"], "description": "Someone."} for r in rows])

    monkeypatch.setattr(llm, "call", fake_call)
    merged, resolved, local_map = asyncio.run(merge_characters(segments, "Test", "narrative_fiction"))
    characters = asyncio.run(describe_characters(merged, local_map, resolved, "Test", "narrative_fiction"))
    assert [bool(c.description) for c in characters] == [True] * 8 + [False] * 4

    async def failing(stage, role, messages, schema):
        raise llm.LLMError("down")

    monkeypatch.setattr(llm, "call", failing)
    characters = asyncio.run(describe_characters(merged, local_map, resolved, "Test", "narrative_fiction"))
    assert len(characters) == 12 and not any(c.description for c in characters)


def test_no_candidate_pairs_means_no_decision_call(monkeypatch):
    # Neither llm.decide nor llm.call is mocked: any model call would fail.
    # Two unrelated names that share a scene are two people: nothing to ask.
    characters, _, _ = asyncio.run(merge_characters(book(["Anna", "Boris"]), "Test", "narrative_fiction"))
    assert {c.name for c in characters} == {"Anna", "Boris"}


def test_failed_decision_call_falls_back_to_the_sonnet_merge(monkeypatch):
    async def blocked(stage, shared_input, questions):
        raise llm.DecisionBlocked("blocked")

    async def fake_call(stage, role, messages, schema):
        assert (stage, role, schema) == ("merge", "strong", MergeReply)
        rows = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"key"')]
        return MergeReply.model_validate(
            {"characters": [{"name": "Sherlock Holmes", "type": "character", "locals": [r["key"] for r in rows]}]}
        )

    monkeypatch.setattr(llm, "decide", blocked)
    monkeypatch.setattr(llm, "call", fake_call)
    with llm.track_usage() as usage:
        characters, _, _ = asyncio.run(merge_characters(book(["Holmes"], ["Sherlock Holmes"]), "T", "narrative_fiction"))
    assert [c.name for c in characters] == ["Sherlock Holmes"] and usage.fallbacks == {"merge": 1}


def test_frequent_names_never_on_scene_together_are_paired_even_without_a_shared_word():
    segments = book(
        ["Holmes", "Watson", "Count von Kramm"],
        ["Holmes", "the King of Bohemia", local("Irene Adler", presence="mentioned")],
        ["Irene Adler", local("the King of Bohemia", presence="mentioned")],
        [local("the mob", type="group")],
    )
    pairs = pair_names(segments)
    assert ("Count von Kramm", "the King of Bohemia") in pairs  # never in one scene: may be one person
    assert ("Count von Kramm", "Irene Adler") in pairs
    assert ("Holmes", "Watson") not in pairs and ("Count von Kramm", "Holmes") not in pairs  # share a scene
    assert ("Irene Adler", "the King of Bohemia") in pairs  # he is only mentioned in her scene
    assert not any("the mob" in pair for pair in pairs)  # another type group


def test_only_the_30_most_frequent_names_are_paired_by_frequency():
    from backend.pipeline.merge import TOP_PAIRED

    # 40 unrelated names, one segment each: 30 * 29 / 2 pairs, the rest are left alone.
    names = [f"{chr(65 + n // 26)}{chr(97 + n % 26)}zq{n}" for n in range(40)]
    entries = local_entries(book(*[[name] for name in names]))
    pairs = candidate_pairs(entries, {})
    assert TOP_PAIRED == 30 and len(pairs) == 435
    assert {name for pair in pairs for name in pair} == set(list(entries)[:30])


def test_canonical_name_is_the_one_used_in_the_most_segments(monkeypatch):
    segments = book(
        [local("Poor Dad", type="persona")],
        [local("Poor Dad", type="persona")],
        [local("Educated Dad", type="persona")],
        [local("Dad", type="persona")],
        [local("Pa", type="persona")],
    )
    fakes.install(monkeypatch, lambda q, shared: 0.9)
    characters, _, _ = asyncio.run(merge_characters(segments, "Test", "expository"))
    assert [c.name for c in characters] == ["Poor Dad"]
    assert set(characters[0].aliases) == {"Educated Dad", "Dad", "Pa"}
    # A tie goes to the shorter name.
    tie = book([local("Mister Fogg")], [local("Fogg")])
    characters, _, _ = asyncio.run(merge_characters(tie, "Test", "narrative_fiction"))
    assert [c.name for c in characters] == ["Fogg"]


def test_descriptions_use_only_summaries_of_segments_where_the_character_is_on_scene(monkeypatch):
    segments = book(
        ["Victor", local("William", presence="mentioned")],  # Summary 1: William is only talked about
        ["William", "Victor"],  # Summary 2
        [local("Elizabeth", presence="mentioned"), "Victor"],  # Summary 3: Elizabeth never on scene
    )
    fakes.install(monkeypatch, lambda q, shared: 0.01)
    seen = {}

    async def fake_call(stage, role, messages, schema):
        assert "outside knowledge" in messages[0]["content"]
        rows = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"id"')]
        seen.update({r["name"]: r["summaries"] for r in rows})
        return DescriptionReply(items=[{"id": r["id"], "description": "Someone."} for r in rows])

    monkeypatch.setattr(llm, "call", fake_call)
    merged, resolved, local_map = asyncio.run(merge_characters(segments, "Test", "narrative_fiction"))
    characters = asyncio.run(describe_characters(merged, local_map, resolved, "Test", "narrative_fiction"))
    assert seen == {"Victor": ["Summary 1.", "Summary 2.", "Summary 3."], "William": ["Summary 2."]}
    assert {c.name: c.description for c in characters} == {"Victor": "Someone.", "William": "Someone.", "Elizabeth": ""}


def test_one_double_listing_does_not_keep_a_main_character_split():
    """The extractor listed "Victor" and "Frankenstein" together in 2 of 26 scenes:
    still one person. Names that share most of their scenes stay two people."""
    segments = book(*[["Victor"] for _ in range(30)], *[["Frankenstein"] for _ in range(24)],
                    ["Victor", "Frankenstein"], ["Victor", "Frankenstein"],
                    ["Felix", "Agatha"], ["Felix", "Agatha"], ["Felix"], ["Agatha"])
    entries = local_entries(segments)
    on_scene = _on_scene_segments(segments)
    clusters = join_pairs([("victor", "frankenstein", 0.9), ("felix", "agatha", 0.9)], entries, on_scene, 0.5)
    assert sorted(map(sorted, clusters)) == [["agatha"], ["felix"], ["frankenstein", "victor"]]
