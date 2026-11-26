"""The whole pipeline, file to book.json (spec section 3).

    upload -> ingest -> profile -> number sentences -> chunk -> extract
           -> validate and join -> merge characters -> storylines -> trailer

`run_book` reports progress with the stage names of section 7 (ingesting,
profiling, extracting, merging, storylines, trailer, done, error) and writes
backend/cache/{sha256}_{prompts_hash}.json plus a `_sentences.json` file next
to it. A cached result for the same file hash and prompt versions is returned
without any work.
"""

import asyncio
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Awaitable, Callable, Iterator, get_args

from backend import llm
from backend.config import (
    ROOT,
    active_engine,
    active_prompt_versions,
    active_segmenter,
    active_words,
    load_config,
    prompts_hash,
)
from backend.ingest import ingest_file
from backend.pipeline import lazy as lazy_words
from backend.pipeline import segmenter
from backend.pipeline.chunk import make_chunks
from backend.pipeline.describe import SegmentWords, build_segment, describe_and_label, finish_decision
from backend.pipeline.extract import extract_chunks
from backend.pipeline.merge import apply_merge, describe_characters, merge_characters, normalize
from backend.pipeline.profile import detect_profile
from backend.pipeline.sentences import number_sentences
from backend.pipeline.storylines import (
    MAX_STORYLINES,
    MIN_SEGMENTS,
    MIN_STORYLINES,
    assign_storylines,
    storyline_stretches,
)
from backend.pipeline.trailer import FICTION_PROFILES, SPOILER_CUTOFF, make_trailer, trailer_problems
from backend.pipeline.label import LabelStats, apply_whys, label_segments, write_whys
from backend.pipeline.validate import (
    Index,
    drop_too_deep,
    finish_extraction,
    fold_frames,
    recompute_frame_bounds,
    validate_and_join,
    validate_chunks,
)
from backend.schemas import (
    MAX_SEGMENT_DEPTH,
    ArcPoint,
    Book,
    BookMeta,
    BookProfile,
    BookSegment,
    BookStats,
    BookVersions,
    Character,
    Emotion,
    Profile,
    ProfileName,
    Storyline,
)

CACHE_DIR = ROOT / "backend" / "cache"
STORYLINE_LABELS = {
    "narrative_fiction": "Storylines",
    "memoir": "Life threads",
    "expository": "Themes",
    "collection": "Stories",
    "play": "Storylines",
}

MAX_QUOTE_WORDS = 19  # evidence quotes stay under 20 words
SMALL_BOOK_SEGMENTS = 15  # below this many real segments, fewer than 3 storylines is fine
POSITION_EPSILON = 1e-6  # rounding slack when comparing word-offset positions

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


def contexts_path(sha: str) -> Path:
    """Every probability the decision segmenter asked for (segmenter decision only)."""
    return CACHE_DIR / f"{sha}_{prompts_hash()}_contexts.json"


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
    path: Path,
    on_progress: Progress | None = None,
    profile_override: ProfileName | None = None,
    force: bool = False,
) -> Book:
    """Analyse one book, or return its cached result. Raises IngestError,
    PipelineError or llm.LLMError; progress gets an `error` stage first.

    With `profile_override` the book is re-analysed with that profile and
    `profile.overridden` is set. Genre, POV and language are reused from the
    cached result when there is one, so the profile call is skipped; the new
    result replaces the cached one. `force` analyses the book again even
    when a cached result exists, and replaces it."""
    report = on_progress or (lambda stage, progress, message: None)
    path = Path(path)
    sha = file_sha256(path)
    cached = load_cached(sha)
    if profile_override is None and cached is not None and not force:
        report("done", 1.0, "Loaded from cache")
        return cached
    previous = None
    if profile_override is not None and cached is not None:
        previous = Profile(
            profile=profile_override, genre=cached.profile.genre[:60], pov=cached.profile.pov,
            language=cached.meta.language, confidence=cached.profile.confidence,
        )
    try:
        return await _run(path, sha, report, profile_override, previous)
    except Exception as err:
        report("error", 1.0, str(err)[:300])
        raise


async def _run(
    path: Path,
    sha: str,
    report: Progress,
    profile_override: ProfileName | None,
    previous: Profile | None = None,
) -> Book:
    background: list[asyncio.Task] = []  # hybrid engine: Haiku calls that run next to later stages
    try:
        return await _run_stages(path, sha, report, profile_override, previous, background)
    finally:
        for task in background:
            if not task.done():
                task.cancel()


async def _run_stages(
    path: Path,
    sha: str,
    report: Progress,
    profile_override: ProfileName | None,
    previous: Profile | None,
    background: list[asyncio.Task],
) -> Book:
    cfg = load_config()
    hybrid = active_engine() == "gemini_hybrid"
    decision = hybrid and active_segmenter() == "decision"  # Phase B: Gemini finds the contexts
    lazy = decision and active_words() == "lazy"  # no words per context in the main run
    why_task: asyncio.Task | None = None  # hybrid engine, words eager: the reader "why" sentences
    label_stats = LabelStats()
    segmenter_fallback: str | None = None  # why the decision segmenter's result was not used
    warnings: list[str] = []
    seconds: dict[str, float] = {}
    background_seconds: dict[str, float] = {}
    timeline: dict[str, list[float]] = {}  # stage -> [start, end], seconds from the start of the run
    t0 = time.perf_counter()

    def mark(name: str, started: float) -> float:
        ended = time.perf_counter()
        timeline[name] = [round(started - t0, 2), round(ended - t0, 2)]
        return round(ended - started, 2)

    @contextmanager
    def stage(name: str, message: str, shown_as: str | None = None) -> Iterator[None]:
        """Times a stage. `shown_as` is the status stage the user sees when
        `name` is only a timing key (the API's stage list is fixed)."""
        report(shown_as or name, 0.0, message)
        started = time.perf_counter()
        yield
        seconds[name] = mark(name, started)

    async def in_background(name: str, work: Callable[[], Awaitable]):
        """Run `work()`, recording its time as background work."""
        started = time.perf_counter()
        try:
            return await work()
        finally:
            background_seconds[name] = mark(name, started)

    with llm.track_usage() as usage:
        with stage("ingesting", "Reading the book"):
            result = await ingest_file(path)
        if previous is not None:
            report("profiling", 0.0, "Using the chosen profile")
            detected = previous
        else:
            with stage("profiling", "Detecting the kind of book"):
                detected = await detect_profile(result.title, result.sections, result.language_hint)
        profile = BookProfile(
            profile=profile_override or detected.profile,
            genre=detected.genre,
            pov=detected.pov,
            confidence=detected.confidence,
            overridden=profile_override is not None,
        )
        meta_title = result.title

        def progress(done: int, total: int) -> None:
            report("extracting", done / total, f"extracting {done}/{total}")

        with stage("extracting", "Splitting the book into contexts"):
            # CPU-bound steps run in a thread so the API keeps answering status polls.
            book = await asyncio.to_thread(
                number_sentences,
                result.sections,
                language=detected.language,
                chapters=result.detection_method != "none",
            )
            names_task = None
            if lazy:
                # Character names for the whole book (Haiku, per chunk) run next to the segmenter.
                names_task = asyncio.create_task(
                    in_background("names", lambda: lazy_words.find_names(book, meta_title, profile.profile))
                )
                background.append(names_task)
            if not decision:
                # The hybrid engine uses smaller chunks: more, shorter extraction calls in parallel.
                chunks = await asyncio.to_thread(make_chunks, book, cfg.hybrid_chunk_tokens if hybrid else None)
                extractions = await extract_chunks(book, chunks, profile.profile, meta_title, progress)
            if not hybrid:
                extraction = await asyncio.to_thread(
                    validate_and_join, book, chunks, extractions, frames=profile.profile != "expository"
                )
        if hybrid:
            # Labels go between the two halves of validation: sibling merging
            # and frame building need the kind and time frame of each segment.
            index = await asyncio.to_thread(Index, book)

            def labelled(done: int, total: int) -> None:
                report("extracting", done / total, f"labelling {done}/{total}")

            if decision:
                # Gemini Decision fixes the contexts; Haiku writes their words and
                # each batch is labelled as soon as its words arrive.
                with stage("segmenting", "Finding contexts", shown_as="extracting"):
                    contexts, rows, segmenter_fallback = await decision_contexts(
                        book, sha, meta_title, profile.profile
                    )
                if segmenter_fallback is None:
                    sents = segmenter.Sentences.of(book)
                    warnings += [f"segmenter: {w}" for w in contexts.tree.warnings]
                    warnings += [f"segmenter: {w}" for w in segmenter.fallback_warnings(contexts, sents)]
                else:
                    # Unusable or failed: the whole book goes to the Haiku segmenter.
                    decision = lazy = False
                    if names_task is not None:
                        names_task.cancel()  # extract_v4 finds the names itself
                    llm.note_fallback("segmenter")
                    warnings.append(f"segmenter: the Haiku segmenter split the whole book instead ({segmenter_fallback})")
                    with stage("fallback_extracting", "Splitting the book into contexts", shown_as="extracting"):
                        chunks = await asyncio.to_thread(make_chunks, book, cfg.hybrid_chunk_tokens)
                        extractions = await extract_chunks(book, chunks, profile.profile, meta_title, progress)
            if lazy:
                with stage("labelling", "Labelling contexts", shown_as="extracting"):
                    pieces, label_stats, missing = await label_lazy(book, index, rows, names_task, meta_title, profile.profile, labelled)
                    warnings += [f"names: chunk {cid} failed, its names may be missing" for cid in missing]
            elif decision:
                with stage("labelling", "Describing and labelling contexts", shown_as="extracting"):
                    pieces, label_stats, undescribed = await describe_and_label(
                        book, index, rows, meta_title, profile.profile, labelled
                    )
                    warnings += [f"{sid}: no words written (describe call failed)" for sid in undescribed]
            else:
                pieces, failed, dropped = validate_chunks(index, chunks, extractions)
                with stage("labelling", "Labelling contexts", shown_as="extracting"):
                    pieces, label_stats = await label_segments(index, pieces, profile.profile, meta_title, labelled)
            # The "why" sentences need only the labelled segments. They are
            # written in the background while merge, storylines and trailer run.

            # Words lazy: no "why" in the main run (written when a context is opened).
            if not lazy:
                why_task = asyncio.create_task(
                    in_background("why", lambda: write_whys(pieces, meta_title, profile.profile, label_stats))
                )
                background.append(why_task)
            frames = profile.profile != "expository"
            extraction = (
                finish_decision(pieces, contexts.tree, rows, frames)
                if decision
                else finish_extraction(index, pieces, failed, dropped, frames=frames)
            )
        if not extraction.segments:
            raise PipelineError("No contexts could be extracted from this book.")

        with stage("merging", "Merging characters"):
            characters, resolved, local_map = await merge_characters(
                extraction.segments, meta_title, profile.profile
            )
            describing = None
            if hybrid and not lazy:  # words lazy writes no character descriptions
                # One Haiku call for the top characters' descriptions. Only the
                # trailer and the saved book need them, so it runs next to the
                # storyline stage instead of in front of it.
                describing = asyncio.create_task(
                    describe_characters(characters, local_map, resolved, meta_title, profile.profile)
                )
                background.append(describing)
            resolved = fold_frames(
                resolved, lambda frame: local_map.get(normalize(frame.narrator))
            )
            refs = apply_merge(resolved, local_map)
            segments = name_frames(
                [
                    BookSegment(**segment.model_dump(exclude={"characters"}), characters=chars)
                    for segment, chars in zip(resolved, refs)
                ],
                characters,
            )
            too_deep: list[str] = []
            if hybrid:
                # Frames can push a nested segment past the depth limit, which the
                # final gate treats as fatal. Engine claude is left as it was at
                # demo-v1 (it has the same rare failure).
                segments, too_deep = drop_too_deep(segments)
        texts = trailer_texts = None
        if active_words() == "lazy":
            # Even after a segmenter fallback: the lazy storyline and trailer prompts are in force.
            units = lazy_words.context_units(
                [x.id for x in index.sentences], [x.text for x in index.sentences], segments
            )
            texts = {sid: lazy_words.join_units(u) for sid, u in units.items()}
            trailer_texts = {sid: lazy_words.cut_words(u) for sid, u in units.items()}
        with stage("storylines", "Finding storylines"):
            storylines, assigned = await assign_storylines(
                segments, characters, meta_title, profile.profile, STORYLINE_LABELS[profile.profile], texts
            )
            if describing is not None:
                characters = await describing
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
            trailer = await make_trailer(meta, profile, characters, storylines, segments, texts=trailer_texts)
        if why_task is not None:
            segments = apply_whys(segments, await why_task)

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
            background_seconds=background_seconds,
            calls=usage.calls,
            cost_by_stage={k: round(v, 5) for k, v in usage.cost_by_stage.items()},
            calls_by_stage=dict(usage.calls_by_stage),
            decision_calls=usage.decision_calls,
            fallbacks=dict(usage.fallbacks),
            unlabelled_segments=label_stats.unlabelled,
            storyline_stretches=storyline_stretches(segments) if hybrid else {},
            segmenter_fallback=segmenter_fallback,
            timeline=timeline if hybrid else {},
        ),
        versions=BookVersions(
            prompt_versions=active_prompt_versions(),
            models={
                "cheap": cfg.models.cheap,
                "strong": cfg.models.strong,
                **({"decision": cfg.decision.model} if hybrid else {}),
            },
            engine=active_engine(),
        ),
    )
    warnings += [f"{sid}: removed, nested deeper than {MAX_SEGMENT_DEPTH} levels inside story frames" for sid in too_deep]
    if warnings:
        output = output.model_copy(update={"warnings": warnings})
    output, _ = validate_book(output, list(book.lookup()))
    write_atomic(book_path(sha), output.model_dump_json(indent=1))
    write_atomic(
        sentences_path(sha),
        json.dumps({sid: info.model_dump() for sid, info in book.lookup().items()}, ensure_ascii=False),
    )
    report("done", 1.0, "Done")
    return output


async def decision_contexts(
    book, sha: str, title: str, profile: ProfileName
) -> tuple["segmenter.ContextRun | None", list[dict], str | None]:
    """Run the decision segmenter. Returns (run, segment rows, None), or
    (run or None, rows, why) when its result cannot be used: it failed (an
    API error after retries, or any other error) or `segmenter.unusable`
    says so. Every probability is saved next to the book either way."""
    try:
        contexts = await segmenter.segment(book, title, profile)
        sents = segmenter.Sentences.of(book)
        rows = segmenter.segment_rows(contexts, sents)
    except Exception as err:  # noqa: BLE001 - the Haiku segmenter takes over; the reason is recorded
        return None, [], f"the decision segmenter failed: {type(err).__name__}: {str(err)[:200]}"
    write_atomic(contexts_path(sha), json.dumps({**segmenter.run_json(contexts, sents), "profile": profile}))
    return contexts, rows, segmenter.unusable(rows, sum(sents.words))


async def label_lazy(
    book, index: Index, rows: list[dict], names_task, title: str, profile: ProfileName, on_progress
) -> tuple[list, LabelStats, list[str]]:
    """Words lazy: candidate characters by name match, one Decision call per
    context, then placeholder words. Returns the labelled segments, the label
    stats and the IDs of name chunks whose call failed."""
    found = await names_task
    ids = [x.id for x in index.sentences]
    candidates = lazy_words.candidates(ids, [x.text for x in index.sentences], rows, found)
    segments = [
        build_segment(
            index, row, SegmentWords(id=row["id"], title=f"Context {row['id']}", summary="", characters=candidates[row["id"]])
        )
        for row in rows
    ]
    labelled, stats = await label_segments(index, segments, profile, title, on_progress)
    return [lazy_words.with_placeholders(s) for s in labelled], stats, [c.chunk_id for c in found if c.failed]


def is_lazy(book: Book) -> bool:
    """A book analysed with words lazy (its prompt versions include the names prompt)."""
    return "names" in book.versions.prompt_versions


def cached_texts(sha: str, book: Book) -> dict[str, list[str]]:
    """Segment ID -> own sentences, from the cached sentences.json."""
    path = sentences_path(sha)
    if not path.exists():
        raise PipelineError("The sentence file for this book is missing.")
    sentences = json.loads(path.read_text(encoding="utf-8"))
    return lazy_words.context_units(list(sentences), [v["text"] for v in sentences.values()], book.segments)


def name_frames(segments: list[BookSegment], characters: list[Character]) -> list[BookSegment]:
    """Title synthetic frames after the merged character who tells them, not
    the label one chunk used: "The creature's tale", not "the dæmon's tale".
    A frame's only character ref is its teller. Idempotent."""
    name_of = {c.id: c.name for c in characters}
    out = []
    for s in segments:
        teller = name_of.get(s.characters[0].id) if s.synthetic and s.characters else None
        if teller:
            what = "letter" if s.kind == "letter" else "tale"
            title = f"{teller}'s {what}"
            s = s.model_copy(
                update={
                    "title": title[:1].upper() + title[1:],
                    "narrator": teller,
                    "summary": f"A continuous stretch of the book narrated by {teller}.",
                }
            )
        out.append(s)
    return out


class BookValidationError(PipelineError):
    """book.json breaks a rule that code cannot repair without a model call."""


def validate_book(book: Book, sentence_ids: list[str] | None = None) -> tuple[Book, list[str]]:
    """Final gate before book.json is saved. Returns the repaired book and the
    repairs made in this run (empty when nothing changed).

    Structural errors raise BookValidationError: unknown sentence ids (when
    `sentence_ids`, in reading order, is given), start after end, duplicate
    ids, parent cycles, depth over 3, a real child outside its parent,
    overlapping siblings, invalid positions, unknown emotion values.

    Everything else is repaired or recorded, never fatal: frame bounds are
    recomputed from children; scores clamped; evidence quotes cut to 19
    words; unknown character and storyline references dropped; a segment
    without a storyline takes its neighbour's; a storyline with fewer than 2
    real segments merges into its nearest neighbour's; spoiler and unknown
    trailer citations dropped. Quality checks that still fail (trailer
    checks, a storyline count outside 3 to 12 — fewer than 3 is fine for a
    book under 15 real segments) go to `trailer.warnings` and, with every
    repair, to `book.warnings`."""
    fixes: list[str] = []  # repairs made in this run
    checks: list[str] = []  # quality checks that still fail ("check: ...")
    errors: list[str] = []  # structural: raise
    segments = list(book.segments)

    # --- scores, emotions, quotes (model_copy skips pydantic validation) ---
    emotions = set(get_args(Emotion))
    for n, s in enumerate(segments):
        level, feeling = s.emotional_level, s.reader_feeling
        intensity = min(10, max(1, level.intensity))
        valence = min(5, max(-5, level.valence))
        if (intensity, valence) != (level.intensity, level.valence):
            fixes.append(f"{s.id}: scores clamped into range")
            s = s.model_copy(
                update={"emotional_level": level.model_copy(update={"intensity": intensity, "valence": valence})}
            )
        used = [level.dominant_emotion, feeling.primary, feeling.secondary, *(c.emotion for c in s.characters)]
        bad = sorted({e for e in used if e is not None and e not in emotions})
        if bad:
            errors.append(f"{s.id}: unknown emotions {bad}")
        if not (0 <= s.position_start <= s.position_end <= 1):
            errors.append(f"{s.id}: positions {s.position_start}..{s.position_end} invalid")
        words = s.evidence_quote.split()
        if len(words) > MAX_QUOTE_WORDS:
            fixes.append(f"{s.id}: evidence quote shortened to {MAX_QUOTE_WORDS} words")
            s = s.model_copy(update={"evidence_quote": " ".join(words[:MAX_QUOTE_WORDS])})
        segments[n] = s

    # --- sentence ids ---
    if sentence_ids is not None:
        order = {sid: i for i, sid in enumerate(sentence_ids)}
        for s in segments:
            if s.start not in order or s.end not in order:
                errors.append(f"{s.id}: unknown sentence id {s.start} or {s.end}")
            elif order[s.start] > order[s.end]:
                errors.append(f"{s.id}: start {s.start} after end {s.end}")

    # --- nesting: ids, depth, frames from children, children inside parents ---
    ids = [s.id for s in segments]
    if len(set(ids)) != len(ids):
        errors.append("duplicate segment ids")
    by_id = {s.id: s for s in segments}
    for n, s in enumerate(segments):
        if s.parent_id is not None and s.parent_id not in by_id:
            fixes.append(f"{s.id}: unknown parent {s.parent_id} removed")
            segments[n] = s.model_copy(update={"parent_id": None})
    by_id = {s.id: s for s in segments}
    for s in segments:
        depth, walker, seen = 1, s, {s.id}
        while walker.parent_id is not None:
            walker = by_id[walker.parent_id]
            depth += 1
            if walker.id in seen:
                errors.append(f"{s.id}: parent cycle")
                break
            seen.add(walker.id)
        if depth > MAX_SEGMENT_DEPTH:
            errors.append(f"{s.id}: nested {depth} deep (max {MAX_SEGMENT_DEPTH})")
    if errors:
        raise BookValidationError("; ".join(errors[:20]))

    recomputed = recompute_frame_bounds(segments)
    for old, new in zip(segments, recomputed):
        if (old.start, old.end, old.position_start, old.position_end) != (
            new.start, new.end, new.position_start, new.position_end
        ):
            fixes.append(f"{new.id}: frame bounds recomputed from its children")
    segments = recomputed
    by_id = {s.id: s for s in segments}
    for s in segments:
        parent = by_id.get(s.parent_id) if s.parent_id else None
        if parent is not None and not (
            parent.position_start <= s.position_start and s.position_end <= parent.position_end
        ):
            errors.append(f"{s.id} escapes its parent {parent.id}")
    siblings: dict[str | None, list[BookSegment]] = {}
    for s in segments:
        siblings.setdefault(s.parent_id, []).append(s)
    for group in siblings.values():  # top level (None) included
        group.sort(key=lambda s: s.position_start)
        for a, b in zip(group, group[1:]):
            if b.position_start < a.position_end - POSITION_EPSILON:
                errors.append(f"siblings {a.id} and {b.id} overlap")

    # --- characters ---
    character_ids = [c.id for c in book.characters]
    if len(set(character_ids)) != len(character_ids):
        errors.append("duplicate character ids")
    known_characters = set(character_ids)
    for n, s in enumerate(segments):
        kept = [c for c in s.characters if c.id in known_characters]
        if len(kept) != len(s.characters):
            fixes.append(f"{s.id}: references to unknown characters removed")
            segments[n] = s.model_copy(update={"characters": kept})

    # --- storylines ---
    segments, storylines = _repair_storylines(segments, book.storylines, fixes, errors)
    real = [s for s in segments if not s.synthetic]
    if len(storylines) < MIN_STORYLINES and len(real) >= SMALL_BOOK_SEGMENTS:
        checks.append(f"check: only {len(storylines)} storylines (expected {MIN_STORYLINES} to {MAX_STORYLINES})")
    if len(storylines) > MAX_STORYLINES:
        checks.append(f"check: {len(storylines)} storylines (expected {MIN_STORYLINES} to {MAX_STORYLINES})")

    # --- trailer: citations, spoiler rule, quality checks ---
    trailer = book.trailer
    fiction = book.profile.profile in FICTION_PROFILES
    real_ids = {s.id: s for s in real}

    def allowed(sid: str) -> bool:
        s = real_ids.get(sid)
        return s is not None and (not fiction or s.position_end <= SPOILER_CUTOFF)

    selected = [sid for sid in trailer.selected_segment_ids if allowed(sid)]
    if selected != trailer.selected_segment_ids:
        fixes.append("trailer: unknown or spoiler segments dropped from the selection")
    shots = []
    for shot in trailer.shots:
        if shot.source_segment_id is not None and shot.source_segment_id not in selected:
            fixes.append(f"trailer: citation {shot.source_segment_id} removed (unknown, unselected or spoiler)")
            shot = shot.model_copy(update={"source_segment_id": None})
        shots.append(shot)
    trailer_warnings = trailer_problems(
        trailer.model_copy(update={"shots": shots}), selected, author_known=bool(book.meta.author)
    )
    trailer = trailer.model_copy(
        update={"selected_segment_ids": selected, "shots": shots, "warnings": trailer_warnings}
    )
    checks.extend(f"check: trailer needs review: {w}" for w in trailer_warnings)

    if errors:
        raise BookValidationError("; ".join(errors[:20]))

    arc = [
        ArcPoint(
            segment_id=s.id,
            position=round((s.position_start + s.position_end) / 2, 6),
            intensity=s.emotional_level.intensity,
            valence=s.emotional_level.valence,
        )
        for s in sorted(real, key=lambda s: s.position_start)
    ]
    # Repairs persist across runs (the repaired data no longer shows them);
    # "check:" warnings describe the current state and are recomputed.
    earlier = [w for w in book.warnings if not w.startswith("check:")]
    warnings = list(dict.fromkeys([*earlier, *fixes, *checks]))
    repaired = book.model_copy(
        update={
            "segments": segments,
            "storylines": storylines,
            "arc": arc,
            "trailer": trailer,
            "stats": book.stats.model_copy(update={"segments": len(segments)}),
            "warnings": warnings,
        }
    )
    # Round-trip through pydantic so anything model_copy let slip is caught here.
    return Book.model_validate(repaired.model_dump()), fixes


def _reading_key(s: BookSegment) -> tuple[float, float]:
    return (s.position_start, -s.position_end)


def _repair_storylines(
    segments: list[BookSegment], storylines: list[Storyline], fixes: list[str], errors: list[str]
) -> tuple[list[BookSegment], list[Storyline]]:
    """Unknown references dropped; a real segment without a storyline takes
    its previous (else next) real neighbour's; a storyline with fewer than
    MIN_SEGMENTS real segments merges into the storyline of its nearest
    neighbouring segment; segment lists rebuilt; empty storylines removed."""
    known = {st.id for st in storylines}
    segments = list(segments)
    for n, s in enumerate(segments):
        primary = s.storyline_id if s.storyline_id in known else None
        secondary = s.secondary_storyline_id
        if secondary is not None and (secondary not in known or secondary == primary):
            secondary = None
        if (primary, secondary) != (s.storyline_id, s.secondary_storyline_id):
            fixes.append(f"{s.id}: unknown storyline reference removed")
            segments[n] = s.model_copy(update={"storyline_id": primary, "secondary_storyline_id": secondary})

    real = sorted((s for s in segments if not s.synthetic), key=_reading_key)
    assigned = [s.storyline_id for s in real if s.storyline_id]
    if real and not assigned:
        errors.append("no segment has a storyline")
        return segments, storylines
    fill: dict[str, str] = {}
    for i, s in enumerate(real):
        if s.storyline_id is None:
            before = next((r.storyline_id for r in reversed(real[:i]) if r.storyline_id), None)
            after = next((r.storyline_id for r in real[i + 1 :] if r.storyline_id), None)
            fill[s.id] = before or after  # type: ignore[assignment]
            fixes.append(f"{s.id}: storyline taken from the neighbouring segment")
    segments = [s.model_copy(update={"storyline_id": fill[s.id]}) if s.id in fill else s for s in segments]

    while True:
        real = sorted((s for s in segments if not s.synthetic), key=_reading_key)
        counts = Counter(s.storyline_id for s in real)
        live = list(dict.fromkeys(s.storyline_id for s in segments if s.storyline_id))
        small = [k for k in live if counts[k] < MIN_SEGMENTS]
        if not small or len(counts) <= 1:
            break
        victim = min(small, key=lambda k: (counts[k], k))
        target = _nearest_other_storyline(segments, real, victim)
        if target is None:
            break
        fixes.append(
            f"{victim}: {counts[victim]} segment(s), merged into {target} "
            "(the storyline of its nearest neighbouring segment)"
        )
        segments = [_reassign(s, victim, target) for s in segments]

    reading = sorted(segments, key=_reading_key)
    kept = []
    for st in storylines:
        members = [s.id for s in reading if s.storyline_id == st.id]
        if not members:
            if st.segment_ids:
                fixes.append(f"{st.id}: empty storyline removed")
            continue
        if members != st.segment_ids:
            fixes.append(f"{st.id}: segment list rebuilt from the segments")
        kept.append(st.model_copy(update={"segment_ids": members}))
    return segments, kept


def _nearest_other_storyline(
    segments: list[BookSegment], real: list[BookSegment], victim: str
) -> str | None:
    """The storyline of the real segment closest (by position) to the
    victim's first segment that belongs to another storyline; earlier wins ties."""
    anchor = min((s for s in segments if s.storyline_id == victim), key=_reading_key)
    best: tuple[float, int, str] | None = None
    for s in real:
        if s.storyline_id in (None, victim):
            continue
        if s.position_end <= anchor.position_start:
            gap, side = anchor.position_start - s.position_end, 0
        else:
            gap, side = max(0.0, s.position_start - anchor.position_end), 1
        if best is None or (gap, side) < best[:2]:
            best = (gap, side, s.storyline_id)
    return best[2] if best else None


def _reassign(s: BookSegment, victim: str, target: str) -> BookSegment:
    primary = target if s.storyline_id == victim else s.storyline_id
    secondary = None if s.secondary_storyline_id in (victim, primary) else s.secondary_storyline_id
    if (primary, secondary) == (s.storyline_id, s.secondary_storyline_id):
        return s
    return s.model_copy(update={"storyline_id": primary, "secondary_storyline_id": secondary})


def load_sentence_ids(sha: str) -> list[str] | None:
    """Sentence ids in reading order from the cached sentences.json."""
    path = sentences_path(sha)
    if not path.exists():
        return None
    return list(json.loads(path.read_text(encoding="utf-8")))


async def regenerate_trailer(sha: str) -> Book:
    """New trailer for a cached book (one strong-model call, plus the one
    regeneration), then validate_book so trailer.warnings and book.warnings
    reflect the new trailer. Saves and returns the updated book."""
    book = load_cached(sha)
    if book is None:
        raise PipelineError("This book is not analysed yet.")
    texts = None
    if is_lazy(book):
        texts = {sid: lazy_words.cut_words(u) for sid, u in cached_texts(sha, book).items()}
    with llm.track_usage() as usage:
        trailer = await make_trailer(book.meta, book.profile, book.characters, book.storylines, book.segments, texts=texts)
    stats = book.stats.model_copy(
        update={
            "tokens_in": book.stats.tokens_in + usage.tokens_in,
            "tokens_out": book.stats.tokens_out + usage.tokens_out,
            "cost_usd": round(book.stats.cost_usd + usage.cost_usd, 4),
        }
    )
    book = book.model_copy(update={"trailer": trailer, "stats": stats})
    book, _ = validate_book(book, load_sentence_ids(sha))
    write_atomic(book_path(sha), book.model_dump_json(indent=1))
    return book


def write_atomic(path: Path, text: str) -> None:
    """Atomic: a half-written cache file must never look like a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
