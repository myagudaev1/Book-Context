"""Words for the decision segmenter's contexts (engine gemini_hybrid, segmenter
decision; Phase B, step B2).

The segmenter has already fixed where every context starts and ends and how
the contexts nest. Haiku only writes their words (title, summary, location,
narrator, cast, storyline hint) for several consecutive contexts per call
(`describe_tokens` of text), all calls in parallel. As soon as one batch's
words arrive, its contexts go to the label stage (Decision) while the other
batches are still being written, so labelling overlaps describing.

Narrative frames come from the segmenter's tree (`with_frames`), not from
`build_frames`: the tree already knows which contexts form a told story.
`fold_frames` still runs later, after the character merge, as for the Haiku
segmenter. Sibling merging is skipped: the segmenter's own size rules decide.
"""

import asyncio
from collections.abc import Callable

from pydantic import BaseModel, Field, model_validator

from backend import llm
from backend.config import claude_concurrency, load_config, prompt_blocks, render_prompt
from backend.pipeline import context_builder as cb
from backend.pipeline.label import LabelStats, label_segments
from backend.pipeline.segmenter import Sentences
from backend.pipeline.sentences import render_range
from backend.pipeline.validate import Index, _collapse_single_child_frames, _frame_segment, _is_generic
from backend.schemas import (
    BookExtraction,
    EmotionalLevel,
    NumberedBook,
    ProfileName,
    ReaderFeeling,
    Segment,
    SegmentCharacter,
    SlimCharacter,
)

CONTEXT_TOKENS = 300  # read-only text shown before each batch, for names

Progress = Callable[[int, int], None]


class SegmentWords(BaseModel):
    """Haiku's words for one fixed context."""

    id: str
    narrator: str = Field(default="omniscient", min_length=1, max_length=80)
    location: str | None = Field(default=None, max_length=120)
    title: str = Field(max_length=120)
    summary: str = Field(max_length=400)
    characters: list[SlimCharacter] = []
    storyline_hint: str = Field(default="", max_length=120)


class DescribeReply(BaseModel):
    segments: list[SegmentWords]


def reply_schema(expected: list[str]) -> type[DescribeReply]:
    """A reply schema that accepts exactly the listed IDs, so a reply that
    splits, merges, renames or drops a context fails validation and the call
    is retried once with the error."""

    class Reply(DescribeReply):
        @model_validator(mode="after")
        def same_ids(self) -> "Reply":
            got = [s.id for s in self.segments]
            if sorted(got) != sorted(expected):
                missing = [i for i in expected if i not in got]
                extra = [i for i in got if i not in expected]
                raise ValueError(
                    f"return exactly one entry for each listed segment id {expected}; "
                    f"missing {missing}, not listed or repeated {extra}"
                )
            return self

    Reply.__name__ = Reply.__qualname__ = "DescribeReply"
    return Reply


def batches(rows: list[dict], sents: Sentences, budget: int) -> list[list[dict]]:
    """Consecutive top-level contexts, each with the contexts nested in it,
    about `budget` tokens of text per batch. `rows` are in reading order, so a
    nested context comes right after its parent."""
    position = {sid: i for i, sid in enumerate(sents.ids)}
    out: list[list[dict]] = []
    current: list[dict] = []
    used = 0
    for row in rows:
        if row["parent_id"] is not None and current:
            current.append(row)
            continue
        size = sum(sents.tokens[position[row["start"]] : position[row["end"]] + 1])
        if current and used + size > budget:
            out.append(current)
            current, used = [], 0
        current.append(row)
        used += size
    if current:
        out.append(current)
    return out


def context_before(book: NumberedBook, sents: Sentences, first: int) -> str:
    j, used = first, 0
    while j > 0 and used + sents.tokens[j - 1] <= CONTEXT_TOKENS:
        j -= 1
        used += sents.tokens[j]
    if j == first:
        return "These segments open the book: there is no earlier text."
    return (
        "READ-ONLY context: the text right before these segments, only to know who is who. "
        "Do not describe it.\n---\n" + render_range(book, sents.ids[j], sents.ids[first - 1]) + "\n---"
    )


async def describe_batch(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, batch: list[dict]
) -> dict[str, SegmentWords]:
    """One Haiku call for a batch of fixed contexts. Raises llm.LLMError."""
    position = {sid: i for i, sid in enumerate(sents.ids)}
    first = position[batch[0]["start"]]
    last = max(position[row["end"]] for row in batch)
    listing = "\n".join(
        f"- {row['id']}: sentences {row['start']} to {row['end']}"
        + (f", inside {row['parent_id']}" if row["parent_id"] else "")
        for row in batch
    )
    messages = render_prompt(
        "describe_segments",
        title=title,
        profile=profile,
        profile_block=prompt_blocks("describe_segments")[profile],
        context=context_before(book, sents, first),
        segments=listing,
        text=render_range(book, sents.ids[first], sents.ids[last]),
    )
    reply = await llm.call("describe_segments", "cheap", messages, reply_schema([row["id"] for row in batch]))
    return {words.id: words for words in reply.segments}


def build_segment(index: Index, row: dict, words: SegmentWords | None) -> Segment:
    """A context as a Segment with Haiku's words and neutral placeholder
    labels, the same shape `SlimSegment.to_extracted` gives the label stage.
    Without words (the describe call failed) it gets a placeholder title."""
    start, end = index.position[row["start"]], index.position[row["end"]]
    position_start, position_end = index.span(start, end)
    words = words or SegmentWords(id=row["id"], title=f"Context {row['id']}", summary="")
    return Segment(
        id=row["id"],
        chunk_id=row["chunk_id"],
        start=row["start"],
        end=row["end"],
        position_start=position_start,
        position_end=position_end,
        parent_id=row["parent_id"],
        narrative_mode="scene",
        kind=row["kind"] or "scene",
        time_frame="present",
        narrator=words.narrator,
        narrative_level=row["narrative_level"],
        location=words.location,
        title=words.title,
        summary=words.summary,
        characters=[
            SegmentCharacter(**c.model_dump(), presence="on_scene", role="supporting") for c in words.characters
        ],
        emotional_level=EmotionalLevel(intensity=1, valence=0, dominant_emotion="curiosity"),
        reader_feeling=ReaderFeeling(primary="curiosity", why=""),
        evidence_quote="",
        storyline_hint=words.storyline_hint,
        confidence=0.5,
    )


async def describe_and_label(
    book: NumberedBook,
    index: Index,
    rows: list[dict],
    title: str,
    profile: ProfileName,
    on_progress: Progress | None = None,
) -> tuple[list[Segment], LabelStats, list[str]]:
    """Describe every batch with Haiku and label each batch with Decision as
    soon as its words arrive. Returns the labelled segments in reading order,
    the label stats, and the IDs of contexts whose words could not be written
    (they keep a placeholder title and no cast)."""
    cfg = load_config().segmenter_settings
    sents = Sentences.of(book)
    plan = batches(rows, sents, cfg.describe_tokens)
    semaphore = asyncio.Semaphore(claude_concurrency())
    failed: list[str] = []
    done = 0

    async def one(batch: list[dict]) -> tuple[list[Segment], LabelStats]:
        nonlocal done
        try:
            async with semaphore:
                words = await describe_batch(book, sents, title, profile, batch)
        except llm.LLMError:
            words = {}
            failed.extend(row["id"] for row in batch)
        segments = [build_segment(index, row, words.get(row["id"])) for row in batch]
        labelled, stats = await label_segments(index, segments, profile, title)
        done += len(batch)
        if on_progress:
            on_progress(done, len(rows))
        return labelled, stats

    results = await asyncio.gather(*(one(batch) for batch in plan))
    total = LabelStats()
    for _, stats in results:
        total.labelled += stats.labelled
        total.fallbacks += stats.fallbacks
        total.unlabelled += stats.unlabelled
    return [s for labelled, _ in results for s in labelled], total, failed


def with_frames(segments: list[Segment], tree: cb.Tree, rows: list[dict]) -> list[Segment]:
    """Synthetic frame segments (f01, ...) from the segmenter's tree: the
    contexts sitting directly in a frame become its children, a frame inside
    another gets it as parent. Run after labelling (a frame takes its
    strongest child's labels). Single-child frames are collapsed, as with
    `build_frames`."""
    if not tree.frames:
        return segments
    frame_of = {row["id"]: row["frame"] for row in rows}
    name = {f.id: f"f{f.id:02d}" for f in tree.frames}
    moved = [
        s.model_copy(update={"parent_id": name[frame_of[s.id]]})
        if s.parent_id is None and frame_of.get(s.id) in name
        else s
        for s in segments
    ]
    frames: dict[str, Segment] = {}
    for frame in tree.frames:
        children = [s for s in moved if s.parent_id == name[frame.id]]
        if not children:
            continue
        teller = next((c.narrator for c in children if not _is_generic(c.narrator)), children[0].narrator)
        frames[name[frame.id]] = _frame_segment(
            {
                "id": name[frame.id],
                "display": teller,
                "kind": "letter" if children[0].kind == "letter" else "story_within_story",
                "level": frame.level,
                "parent_id": name[frame.parent] if frame.parent in name else None,
                "children": children,
            }
        )
    out: list[Segment] = []
    placed: set[str] = set()
    for s in moved:
        if s.parent_id in frames and s.parent_id not in placed:
            out.append(frames[s.parent_id])  # a frame goes right before its first child
            placed.add(s.parent_id)
        out.append(s)
    return _collapse_single_child_frames(out)


def finish_decision(segments: list[Segment], tree: cb.Tree, rows: list[dict], frames: bool = True) -> BookExtraction:
    """The decision segmenter's counterpart of `finish_extraction`."""
    if frames:
        segments = with_frames(segments, tree, rows)
    real = [s for s in segments if not s.synthetic]
    found = sum(1 for s in real if s.quote_found)
    return BookExtraction(
        segments=segments,
        failed_chunks=[],
        dropped_segments=0,
        quote_match_rate=round(found / len(real), 3) if real else 1.0,
    )
