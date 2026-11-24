"""Character merge: narrator resolution, grouping checks, repair, global refs. LLM mocked."""

import asyncio

from backend import llm
from backend.pipeline.merge import (
    apply_merge,
    build_characters,
    local_entries,
    merge_characters,
    merge_problems,
    resolve_narrators,
)
from backend.schemas import MergedCharacter, MergeReply

from backend.tests.factories import local, plain


def test_generic_narrator_takes_the_named_narrator_of_the_book():
    """Watson narrates most segments by name; a chunk that only says "Narrator" maps to him."""
    segments = [
        plain("c01-01", 0.0, 0.3, narrator="Watson", characters=[local("Watson", type="narrator")]),
        plain("c02-01", 0.3, 0.6, narrator="Watson", characters=[local("Holmes")]),
        plain("c03-01", 0.6, 1.0, narrator="Narrator",
              characters=[local("Narrator", type="narrator"), local("Holmes")]),
    ]
    resolved = resolve_narrators(segments)
    assert [c.name for c in resolved[2].characters] == ["Watson", "Holmes"]
    assert "Narrator" in resolved[2].characters[0].aliases_seen


def test_generic_narrator_inside_a_frame_takes_the_frame_teller():
    segments = [
        plain("c01-01", 0.0, 0.2, narrator="Walton", characters=[local("Walton")]),
        plain("f01", 0.2, 0.8, narrator="the creature", narrative_level=1, synthetic=True,
              kind="story_within_story"),
        plain("c02-01", 0.2, 0.8, narrator="Narrator", narrative_level=1, parent_id="f01",
              characters=[local("Narrator", type="narrator")]),
    ]
    resolved = resolve_narrators(segments)
    assert resolved[2].characters[0].name == "the creature"


def test_narrator_never_named_stays_narrator():
    segments = [plain("c01-01", 0, 1, narrator="Narrator", characters=[local("Narrator", type="narrator")])]
    assert resolve_narrators(segments)[0].characters[0].name == "Narrator"


def entries_for(*names_per_segment: list[str]):
    segments = [
        plain(f"c01-{n:02d}", n / 10, (n + 1) / 10, characters=[local(name) for name in names])
        for n, names in enumerate(names_per_segment, start=1)
    ]
    return segments, local_entries(segments)


def test_problems_flag_missing_unknown_and_rich_poor_dad():
    _, entries = entries_for(["Rich Dad", "Poor Dad"], ["Mike"])
    keys = {e["name"]: e["key"] for e in entries.values()}
    reply = MergeReply(
        characters=[
            MergedCharacter(name="Dad", type="persona", locals=[keys["Rich Dad"], keys["Poor Dad"]]),
            MergedCharacter(name="Ghost", type="character", locals=["L999"]),
        ]
    )
    problems = " ".join(merge_problems(reply, entries))
    assert "Rich Dad and Poor Dad" in problems
    assert "L999" in problems
    assert keys["Mike"] in problems  # missing


def test_build_characters_repairs_what_the_retry_left_wrong():
    _, entries = entries_for(["Rich Dad", "Poor Dad", "Mike"], ["Rich Dad", "Mike"])
    keys = {e["name"]: e["key"] for e in entries.values()}
    groups = [MergedCharacter(name="Dad", type="persona", locals=[keys["Rich Dad"], keys["Poor Dad"]])]
    characters, mapping = build_characters(groups, entries, set(keys.values()))
    by_name = {c.name: c for c in characters}
    assert mapping["rich dad"] != mapping["poor dad"]  # split apart in code
    assert "Mike" in by_name  # unclaimed name became its own character
    assert characters[0].segment_count == 2  # ordered by segment count
    assert [c.id for c in characters] == ["ch001", "ch002", "ch003"]


def test_apply_merge_dedupes_two_names_of_one_person_in_a_segment():
    segments = [plain("c01-01", 0, 1, characters=[local("Holmes", "mentioned"), local("Sherlock Holmes", "on_scene", role="main")])]
    refs = apply_merge(segments, {"holmes": "ch001", "sherlock holmes": "ch001"})
    assert len(refs[0]) == 1
    assert refs[0][0].presence == "on_scene" and refs[0][0].role == "main"


def test_merge_retries_once_with_the_problems(monkeypatch):
    segments, _ = entries_for(["Holmes", "Sherlock Holmes"], ["Watson", "Holmes"])
    calls = []

    async def fake_call(stage, role, messages, schema):
        assert stage == "merge" and role == "strong"
        calls.append(messages)
        entries = local_entries(resolve_narrators(segments))
        keys = {e["name"]: e["key"] for e in entries.values()}
        if len(calls) == 1:  # forgets Watson
            return MergeReply(characters=[MergedCharacter(
                name="Sherlock Holmes", type="character", locals=[keys["Holmes"], keys["Sherlock Holmes"]])])
        return MergeReply(characters=[
            MergedCharacter(name="Sherlock Holmes", type="character",
                            locals=[keys["Holmes"], keys["Sherlock Holmes"]]),
            MergedCharacter(name="John Watson", type="narrator", locals=[keys["Watson"]]),
        ])

    monkeypatch.setattr(llm, "call", fake_call)
    characters, _, mapping = asyncio.run(merge_characters(segments, "A Book", "narrative_fiction"))
    assert len(calls) == 2
    assert "missing" in calls[1][-1]["content"]
    assert [c.name for c in characters] == ["Sherlock Holmes", "John Watson"]
    assert mapping["holmes"] == mapping["sherlock holmes"] == "ch001"
    user_prompt = calls[0][-1]["content"]
    assert "Summary of" not in user_prompt  # titles and names only, no summaries or text
