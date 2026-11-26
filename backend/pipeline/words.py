"""On-demand words of one context (words lazy, GET /books/{id}/segments/{sid}/words).

The main run leaves a context's title as an evidence snippet and its summary
and reader "why" as placeholders (`words_pending`). The first time a user
opens the context, one Haiku call (`segment_words_v1`) writes all three from
the context's own text and its labels. They are saved into the cached
book.json, so the next open (by anyone) is instant and costs nothing.
"""

import asyncio
import time

from pydantic import BaseModel, Field

from backend import llm
from backend.config import render_prompt
from backend.pipeline import lazy as lazy_words
from backend.pipeline import run as pipeline
from backend.schemas import Book, BookSegment

MAX_WORDS = 2500  # text sent per call (the decision segmenter's largest context)

_book_locks: dict[str, asyncio.Lock] = {}  # one writer per book file
_segment_locks: dict[tuple[str, str], asyncio.Lock] = {}  # one call per context, even if opened twice at once


class SegmentWordsReply(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=400)
    why: str = Field(min_length=1, max_length=300)


class SegmentNotFound(Exception):
    pass


def words_of(segment: BookSegment) -> dict:
    return {
        "segment_id": segment.id,
        "title": segment.title,
        "summary": segment.summary,
        "why": segment.reader_feeling.why,
        "pending": segment.words_pending,
    }


def find(book: Book, segment_id: str) -> BookSegment:
    for s in book.segments:
        if s.id == segment_id:
            return s
    raise SegmentNotFound(segment_id)


async def segment_words(sha: str, segment_id: str) -> dict:
    """The words of one context: from the cache when written, else one Haiku
    call, saved before returning. Raises PipelineError (book not analysed),
    SegmentNotFound, or llm.LLMError (the call failed; nothing is saved)."""
    lock = _segment_locks.setdefault((sha, segment_id), asyncio.Lock())
    async with lock:
        book = pipeline.load_cached(sha)
        if book is None:
            raise pipeline.PipelineError("This book is not analysed yet.")
        segment = find(book, segment_id)
        if not segment.words_pending:
            return {**words_of(segment), "cached": True, "seconds": 0.0, "cost_usd": 0.0}
        started = time.perf_counter()
        units = (await asyncio.to_thread(pipeline.cached_texts, sha, book)).get(segment_id, [])
        names = {c.id: c.name for c in book.characters}
        people = [names.get(c.id, c.id) for c in segment.characters if c.presence == "on_scene"]
        feeling = segment.reader_feeling
        messages = render_prompt(
            "segment_words",
            book_title=book.meta.title,
            profile=book.profile.profile,
            position=f"{round(segment.position_start * 100)}% into the book",
            kind=segment.kind,
            people=", ".join(people) or "none named",
            reader=feeling.primary + (f" (also {feeling.secondary})" if feeling.secondary else ""),
            intensity=str(segment.emotional_level.intensity),
            text=lazy_words.cut_words(units, MAX_WORDS),
        )
        with llm.track_usage() as usage:
            reply = await llm.call("segment_words", "cheap", messages, SegmentWordsReply)
        seconds = round(time.perf_counter() - started, 2)
        written = await save(sha, segment_id, reply, usage.cost_usd)
        return {**words_of(written), "cached": False, "seconds": seconds, "cost_usd": round(usage.cost_usd, 6)}


async def save(sha: str, segment_id: str, reply: SegmentWordsReply, cost: float) -> BookSegment:
    """Write the words into the cached book (re-read under the book's lock, so
    words written for other contexts in the meantime are kept)."""
    lock = _book_locks.setdefault(sha, asyncio.Lock())
    async with lock:
        book = pipeline.load_cached(sha)
        if book is None:
            raise pipeline.PipelineError("This book is not analysed yet.")
        segments = []
        written = None
        for s in book.segments:
            if s.id == segment_id:
                s = s.model_copy(
                    update={
                        "title": " ".join(reply.title.split()),
                        "summary": " ".join(reply.summary.split()),
                        "reader_feeling": s.reader_feeling.model_copy(update={"why": " ".join(reply.why.split())}),
                        "words_pending": False,
                    }
                )
                written = s
            segments.append(s)
        if written is None:
            raise SegmentNotFound(segment_id)
        stats = book.stats.model_copy(
            update={
                "words_on_demand_calls": book.stats.words_on_demand_calls + 1,
                "words_on_demand_cost_usd": round(book.stats.words_on_demand_cost_usd + cost, 6),
            }
        )
        updated = Book.model_validate(book.model_copy(update={"segments": segments, "stats": stats}).model_dump())
        await asyncio.to_thread(pipeline.write_atomic, pipeline.book_path(sha), updated.model_dump_json(indent=1))
        return written
