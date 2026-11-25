"""Segment extraction (spec section 3.5).

One cheap-model call per chunk, run in parallel under an asyncio semaphore.
A chunk whose call fails (even after llm.py's validation retry) is recorded as
failed and the rest of the book continues.

Because chunks run in parallel, the previous chunk's extraction is not available
when a chunk starts, so `carry_over.open_segment_summary` stays empty and each
chunk gets the carry-over paragraphs only; continuity across chunk borders is
restored by the `continues_previous` join in validate.py.
"""

import asyncio
from typing import Callable

from backend import llm
from backend.config import active_engine, claude_concurrency, prompt_blocks, render_prompt
from backend.pipeline.chunk import chunk_text
from backend.schemas import Chunk, ChunkExtraction, NumberedBook, ProfileName, SlimChunkExtraction

Progress = Callable[[int, int], None]  # (chunks done, chunks total)


async def extract_chunks(
    book: NumberedBook,
    chunks: list[Chunk],
    profile: ProfileName,
    title: str,
    on_progress: Progress | None = None,
) -> dict[str, ChunkExtraction | None]:
    """Extract all chunks in parallel. A failed chunk maps to None."""
    semaphore = asyncio.Semaphore(claude_concurrency())
    done = 0

    async def one(chunk: Chunk) -> ChunkExtraction | None:
        nonlocal done
        async with semaphore:
            try:
                return await extract_chunk(book, chunk, profile, title)
            except llm.LLMError:
                return None
            finally:
                done += 1
                if on_progress:
                    on_progress(done, len(chunks))

    results = await asyncio.gather(*(one(chunk) for chunk in chunks))
    return {chunk.id: result for chunk, result in zip(chunks, results)}


async def extract_chunk(
    book: NumberedBook, chunk: Chunk, profile: ProfileName, title: str
) -> ChunkExtraction:
    context, body = chunk_text(book, chunk)
    messages = render_prompt(
        "extract",
        title=title,
        profile=profile,
        profile_block=prompt_blocks("extract")[profile],
        context=_context_block(context),
        chunk_id=chunk.id,
        text=body,
    )
    if active_engine() == "gemini_hybrid":
        # extract_v4: boundaries and words only; labels are added by pipeline/label.py.
        slim = await llm.call("extract", "cheap", messages, SlimChunkExtraction)
        return slim.to_extraction()
    return await llm.call("extract", "cheap", messages, ChunkExtraction)


def _context_block(context: str) -> str:
    if not context:
        return "This is the first chunk of the book: there is no earlier context."
    return (
        "READ-ONLY context: the text right before this chunk. Do not segment it "
        "and never use its sentence IDs.\n---\n" + context + "\n---"
    )
