"""The whole pipeline, file to book.json (spec section 3).

    upload -> ingest -> profile -> number sentences -> chunk -> extract
           -> validate and join -> merge characters -> storylines -> trailer

`run_book` reports progress with the stage names of section 7 (ingesting,
profiling, extracting, merging, storylines, trailer, done, error) and writes
backend/cache/{sha256}_{prompts_hash}.json plus a `_sentences.json` file next
to it. A cached result for the same file hash and prompt versions is returned
without any work.
"""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from backend import llm
from backend.config import ROOT, load_config, prompts_hash
from backend.ingest import ingest_file
from backend.pipeline.chunk import make_chunks
from backend.pipeline.extract import extract_chunks
from backend.pipeline.merge import apply_merge, merge_characters, normalize
from backend.pipeline.profile import detect_profile
from backend.pipeline.sentences import number_sentences
from backend.pipeline.storylines import assign_storylines
from backend.pipeline.trailer import make_trailer
from backend.pipeline.validate import fold_frames, validate_and_join
from backend.schemas import (
    ArcPoint,
    Book,
    BookMeta,
    BookProfile,
    BookSegment,
    BookStats,
    BookVersions,
    ProfileName,
)

CACHE_DIR = ROOT / "backend" / "cache"
STORYLINE_LABELS = {
    "narrative_fiction": "Storylines",
    "memoir": "Life threads",
    "expository": "Themes",
    "collection": "Stories",
    "play": "Storylines",
}

Progress = Callable[[str, float, str], None]  # (stage, progress 0 to 1, message)


class PipelineError(Exception):
    """The book could not be analysed. The message is safe to show to the user."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def book_path(sha: str) -> Path:
    return CACHE_DIR / f"{sha}_{prompts_hash()}.json"


def sentences_path(sha: str) -> Path:
    return CACHE_DIR / f"{sha}_{prompts_hash()}_sentences.json"


def load_cached(sha: str) -> Book | None:
    path = book_path(sha)
    if not path.exists():
        return None
    try:
        return Book.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return None  # written by an older schema: recompute


async def run_book(
    path: Path, on_progress: Progress | None = None, profile_override: ProfileName | None = None
) -> Book:
    """Analyse one book, or return its cached result. Raises IngestError,
    PipelineError or llm.LLMError; progress gets an `error` stage first."""
    report = on_progress or (lambda stage, progress, message: None)
    path = Path(path)
    sha = file_sha256(path)
    if profile_override is None:
        cached = load_cached(sha)
        if cached is not None:
            report("done", 1.0, "Loaded from cache")
            return cached
    try:
        return await _run(path, sha, report, profile_override)
    except Exception as err:
        report("error", 1.0, str(err)[:300])
        raise


async def _run(path: Path, sha: str, report: Progress, profile_override: ProfileName | None) -> Book:
    cfg = load_config()
    seconds: dict[str, float] = {}

    @contextmanager
    def stage(name: str, message: str) -> Iterator[None]:
        report(name, 0.0, message)
        started = time.perf_counter()
        yield
        seconds[name] = round(time.perf_counter() - started, 2)

    with llm.track_usage() as usage:
        with stage("ingesting", "Reading the book"):
            result = await ingest_file(path)
        with stage("profiling", "Detecting the kind of book"):
            detected = await detect_profile(result.title, result.sections)
        profile = BookProfile(
            profile=profile_override or detected.profile,
            genre=detected.genre,
            pov=detected.pov,
            confidence=detected.confidence,
            overridden=profile_override is not None and profile_override != detected.profile,
        )
        meta_title = result.title
        with stage("extracting", "Splitting the book into contexts"):
            book = number_sentences(
                result.sections,
                language=detected.language,
                chapters=result.detection_method != "none",
            )
            chunks = make_chunks(book)

            def progress(done: int, total: int) -> None:
                report("extracting", done / total, f"extracting {done}/{total}")

            extractions = await extract_chunks(book, chunks, profile.profile, meta_title, progress)
            extraction = validate_and_join(
                book, chunks, extractions, frames=profile.profile != "expository"
            )
        if not extraction.segments:
            raise PipelineError("No contexts could be extracted from this book.")

        with stage("merging", "Merging characters"):
            characters, resolved, local_map = await merge_characters(
                extraction.segments, meta_title, profile.profile
            )
            resolved = fold_frames(
                resolved, lambda frame: local_map.get(normalize(frame.narrator))
            )
            refs = apply_merge(resolved, local_map)
            segments = [
                BookSegment(**segment.model_dump(exclude={"characters"}), characters=chars)
                for segment, chars in zip(resolved, refs)
            ]
        with stage("storylines", "Finding storylines"):
            storylines, assigned = await assign_storylines(
                segments, characters, meta_title, profile.profile, STORYLINE_LABELS[profile.profile]
            )
            segments = [
                s.model_copy(
                    update={
                        "storyline_id": assigned.get(s.id, (None, None))[0],
                        "secondary_storyline_id": assigned.get(s.id, (None, None))[1],
                    }
                )
                for s in segments
            ]
        meta = BookMeta(
            title=meta_title,
            author=result.author,
            language=detected.language,
            word_count=result.word_count,
            chapters=book.chapters,
        )
        with stage("trailer", "Writing the trailer"):
            trailer = await make_trailer(meta, profile, characters, storylines, segments)

    real = [s for s in segments if not s.synthetic]
    output = Book(
        meta=meta,
        profile=profile,
        characters=characters,
        segments=segments,
        storylines=storylines,
        arc=[
            ArcPoint(
                segment_id=s.id,
                position=round((s.position_start + s.position_end) / 2, 6),
                intensity=s.emotional_level.intensity,
                valence=s.emotional_level.valence,
            )
            for s in sorted(real, key=lambda s: s.position_start)
        ],
        trailer=trailer,
        stats=BookStats(
            segments=len(segments),
            nested_segments=extraction.nested_count,
            failed_chunks=extraction.failed_chunks,
            quote_match_rate=extraction.quote_match_rate,
            tokens_in=usage.tokens_in,
            tokens_out=usage.tokens_out,
            cost_usd=round(usage.cost_usd, 4),
            seconds_by_stage=seconds,
        ),
        versions=BookVersions(
            prompt_versions=dict(cfg.prompt_versions),
            models={"cheap": cfg.models.cheap, "strong": cfg.models.strong},
        ),
    )
    _write(book_path(sha), output.model_dump_json(indent=1))
    _write(
        sentences_path(sha),
        json.dumps({sid: info.model_dump() for sid, info in book.lookup().items()}, ensure_ascii=False),
    )
    report("done", 1.0, "Done")
    return output


def _write(path: Path, text: str) -> None:
    """Atomic: a half-written cache file must never look like a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
