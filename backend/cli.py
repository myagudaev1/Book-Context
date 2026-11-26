"""Command line entry points.

    python -m backend.cli ingest <file> [--no-llm]
    python -m backend.cli extract <file>
    python -m backend.cli review <file>
    python -m backend.cli run <file>
    python -m backend.cli revalidate
    python -m backend.cli stats
    python -m backend.cli compare <file> [<file> ...] [--stability RUN1.json RUN2.json]...
    python -m backend.cli segment <file> [--no-cache]
    python -m backend.cli label-sheet <file>
    python -m backend.cli label-import <file>

`segment` runs only the decision segmenter (engine gemini_hybrid, segmenter
decision) and writes backend/cache/<id>_<hash>_contexts.json with every
probability it asked for; it prints counts, cost and time, never book text.
`label-sheet` writes reports/labels/<book>_sheet.md for hand-marking context
starts; `label-import` reads the marks into reports/labels/<book>.json.

`ingest`, `extract`, `run`, `revalidate` and `stats` take `--engine claude|gemini_hybrid`
to override `engine` from config.yaml (and `--segmenter`, `--words eager|lazy` likewise); `run --no-cache` analyses again (hybrid
only: the claude cache holds the demo results). `compare` reads the cached
results of both engines for each book and writes reports/engine_comparison.md.

`ingest` runs ingest -> profile -> sentence numbering -> chunking and prints the
stats; `--no-llm` skips the two LLM stages (matter check and profile) for
offline debugging. `extract` continues through segment extraction and
validation, prints segment stats and writes backend/cache/<id>_segments.json
(plus <id>_sentences.json for highlighting). `review` writes
reports/<book>_segments_review.md with sample segments and their full original
text — the review file is the one deliberate exception to the no-book-text rule
and is git-ignored. `run` runs the full pipeline (or loads the cached
book.json) and prints stats, storylines, top characters and the trailer
script. `revalidate` brings every cached book.json of the current prompt
versions up to the current deterministic rules (no model calls): frames are
titled after their merged teller, a TXT title taken from the file name is
title-cased (the source is found in books/ by hash), then validate_book runs.
Changed files are rewritten; pass or fail is reported per book. `stats` writes
reports/metrics.md for every cached book of the current prompt versions.
Terminal output never contains book text.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from backend.config import ROOT
from backend.llm import LLMError
from backend.metrics import load_books, metrics_markdown
from backend.ingest import IngestError, ingest_file
from backend.pipeline.chunk import make_chunks
from backend.pipeline.extract import extract_chunks
from backend.pipeline.profile import detect_profile
from backend.config import active_engine, prompts_hash, use_engine, use_pass1, use_segmenter, use_words
from backend.ingest.cleanup import clean_title
from backend.ingest.txt import filename_words, title_from_filename
from backend.pipeline.run import (
    BookValidationError,
    contexts_path,
    PipelineError,
    file_sha256,
    name_frames,
    run_book,
    validate_book,
    write_atomic,
)
from backend.pipeline.trailer import voiceover_words
from backend.pipeline.sentences import number_sentences, sentence_key
from backend.pipeline.validate import validate_and_join
from backend.schemas import Book, BookExtraction, IngestResult, Profile, Segment

CACHE_DIR = ROOT / "backend" / "cache"
REPORTS_DIR = ROOT / "reports"
BOOKS_DIR = ROOT / "books"
REVIEW_TOTAL = 15
REVIEW_NESTED = 5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="ingest one book and print its stats")
    ingest.add_argument("file", type=Path)
    ingest.add_argument("--no-llm", action="store_true", help="skip the matter check and profile calls")
    extract = commands.add_parser("extract", help="ingest, then extract and validate segments")
    extract.add_argument("file", type=Path)
    review = commands.add_parser("review", help="write a human review file of sample segments")
    review.add_argument("file", type=Path)
    run = commands.add_parser("run", help="run the full pipeline and print the results")
    run.add_argument("file", type=Path)
    run.add_argument("--no-cache", action="store_true", help="analyse again even if a cached result exists")
    revalidate = commands.add_parser("revalidate", help="re-check every cached book.json, no model calls")
    stats = commands.add_parser("stats", help="write reports/metrics.md for every cached book")
    compare = commands.add_parser("compare", help="write reports/engine_comparison.md for the given books")
    compare.add_argument("files", type=Path, nargs="+")
    compare.add_argument(
        "--stability", type=Path, nargs=2, metavar=("RUN1", "RUN2"), action="append", default=None,
        help="two saved book.json files of the same book and engine, for run-to-run agreement (repeatable)",
    )
    seg = commands.add_parser("segment", help="run the decision segmenter only and print its summary")
    seg.add_argument("file", type=Path)
    seg.add_argument("--no-cache", action="store_true", help="ask again even if a stored run exists")
    sheet = commands.add_parser("label-sheet", help="write a sheet for hand-marking context starts")
    sheet.add_argument("file", type=Path)
    imp = commands.add_parser("label-import", help="read hand-marked context starts from the sheet")
    imp.add_argument("file", type=Path)
    for command in (ingest, extract, run, revalidate, stats):
        command.add_argument(
            "--segmenter", choices=["haiku", "decision"], default=None,
            help="override `segmenter` from config.yaml (engine gemini_hybrid only)",
        )
    for command in (run, seg):
        command.add_argument(
            "--pass1", choices=["sentence", "window"], default=None,
            help="override segmenter_settings.pass1 from config.yaml (segmenter decision only)",
        )
    for command in (ingest, extract, run, revalidate, stats):
        command.add_argument(
            "--words", choices=["eager", "lazy"], default=None,
            help="override `words` from config.yaml (engine gemini_hybrid with segmenter decision only)",
        )
    for command in (ingest, extract, run, revalidate, stats):
        command.add_argument(
            "--engine", choices=["claude", "gemini_hybrid"], default=None,
            help="override `engine` from config.yaml for this run",
        )
    args = parser.parse_args(argv)
    engine = getattr(args, "engine", None)
    segmenter = getattr(args, "segmenter", None)
    if args.command == "segment":
        engine, segmenter = "gemini_hybrid", "decision"
    with use_engine(engine), use_segmenter(segmenter), use_words(getattr(args, "words", None)), \
            use_pass1(getattr(args, "pass1", None)):
        return _dispatch(args)


def _dispatch(args: argparse.Namespace) -> int:
    try:
        if args.command == "ingest":
            asyncio.run(_ingest(args.file, use_llm=not args.no_llm))
        elif args.command == "extract":
            asyncio.run(_extract(args.file))
        elif args.command == "review":
            asyncio.run(_review(args.file))
        elif args.command == "revalidate":
            return _revalidate()
        elif args.command == "stats":
            return _stats()
        elif args.command == "segment":
            asyncio.run(_segment(args.file, force=args.no_cache))
        elif args.command == "label-sheet":
            return _label_sheet(args.file)
        elif args.command == "label-import":
            return _label_import(args.file)
        elif args.command == "compare":
            return _compare(args.files, args.stability)
        else:
            asyncio.run(_run(args.file, force=args.no_cache))
    except (IngestError, PipelineError, LLMError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


async def _prepare(path: Path, use_llm: bool):
    result = await ingest_file(path, use_llm=use_llm)
    profile = await detect_profile(result.title, result.sections, result.language_hint) if use_llm else None
    language = profile.language if profile else (result.language_hint or "en")
    has_chapters = result.detection_method != "none"
    book = number_sentences(result.sections, language=language, chapters=has_chapters)
    chunks = make_chunks(book)
    return result, profile, book, chunks


async def _ingest(path: Path, use_llm: bool) -> None:
    result, profile, book, chunks = await _prepare(path, use_llm)
    _report(result, profile, book.sentence_count, len(book.chapters), len(chunks))


async def _extract(path: Path) -> tuple[dict, dict]:
    """Run Phase 1 + 2, print stats, write the cache files. Returns their contents."""
    result, profile, book, chunks = await _prepare(path, use_llm=True)
    _report(result, profile, book.sentence_count, len(book.chapters), len(chunks))

    def progress(done: int, total: int) -> None:
        print(f"\rextracting:   {done}/{total} chunks", end="", flush=True)

    extractions = await extract_chunks(book, chunks, profile.profile, result.title, progress)
    print()
    extraction = validate_and_join(book, chunks, extractions)
    _report_extraction(extraction)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    segments_data = {
        "title": result.title,
        "profile": profile.profile,
        **json.loads(extraction.model_dump_json()),
    }
    sentences_data = {
        sid: info.model_dump() for sid, info in book.lookup().items()
    }
    (CACHE_DIR / f"{result.sha256}_segments.json").write_text(
        json.dumps(segments_data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (CACHE_DIR / f"{result.sha256}_sentences.json").write_text(
        json.dumps(sentences_data, ensure_ascii=False), encoding="utf-8"
    )
    print(f"cached:       backend/cache/{result.sha256[:12]}…_segments.json")
    return segments_data, sentences_data


async def _review(path: Path) -> None:
    """Write reports/<book>_segments_review.md from the cache (extracting if needed)."""
    from backend.ingest import _sha256  # reuse the hashing helper

    sha = _sha256(path)
    seg_path = CACHE_DIR / f"{sha}_segments.json"
    sen_path = CACHE_DIR / f"{sha}_sentences.json"
    if seg_path.exists() and sen_path.exists():
        segments_data = json.loads(seg_path.read_text(encoding="utf-8"))
        sentences_data = json.loads(sen_path.read_text(encoding="utf-8"))
    else:
        segments_data, sentences_data = await _extract(path)

    segments = [Segment.model_validate(s) for s in segments_data["segments"]]
    picked = _pick_for_review(segments)
    slug = re.sub(r"[^a-z0-9]+", "_", segments_data["title"].lower()).strip("_")[:40]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"{slug}_segments_review.md"
    out.write_text(
        _review_markdown(segments_data, segments, picked, sentences_data), encoding="utf-8"
    )
    print(f"review:       {out.relative_to(ROOT)}   ({len(picked)} segments)")


def _pick_for_review(segments: list[Segment]) -> list[Segment]:
    """Up to REVIEW_NESTED nested segments, the rest top-level, spread across the book.
    Synthetic frames are shown in the frame tree, not here; their children count
    as top-level for the spread."""
    frames = {s.id for s in segments if s.synthetic}
    real = [s for s in segments if not s.synthetic]
    nested = [s for s in real if s.parent_id and s.parent_id not in frames][:REVIEW_NESTED]
    top = [s for s in real if not s.parent_id or s.parent_id in frames]
    want = max(0, REVIEW_TOTAL - len(nested))
    if len(top) <= want:
        spread = top
    else:
        step = (len(top) - 1) / (want - 1) if want > 1 else 0
        spread = [top[round(i * step)] for i in range(want)]
    picked = {s.id: s for s in [*spread, *nested]}
    return sorted(picked.values(), key=lambda s: sentence_key(s.start))


def _review_markdown(
    data: dict, segments: list[Segment], picked: list[Segment], sentences: dict
) -> str:
    by_id = {s.id: s for s in segments}
    ordered_ids = list(sentences)
    position = {sid: i for i, sid in enumerate(ordered_ids)}
    lines = [
        f"# Segment review: {data['title']}",
        "",
        f"Profile: {data['profile']}. {len(segments)} segments "
        f"({sum(1 for s in segments if s.synthetic)} synthetic frames), "
        f"{sum(1 for s in segments if s.parent_id and not (by_id.get(s.parent_id) and by_id[s.parent_id].synthetic))} nested, "
        f"quote match rate {data['quote_match_rate']:.0%}, "
        f"failed chunks: {', '.join(data['failed_chunks']) or 'none'}.",
        "",
        f"Showing all segments in brief, then {len(picked)} in detail. The original text "
        "below is for this local review only.",
    ]

    def words(segment: Segment) -> int:
        return sum(
            len(sentences[sid]["text"].split())
            for sid in ordered_ids[position[segment.start] : position[segment.end] + 1]
        )

    frames = [s for s in segments if s.synthetic]
    if frames:
        lines += ["", "## Frame tree", ""]
        level0 = [
            s for s in segments if not s.parent_id and not s.synthetic and s.narrative_level == 0
        ]
        tellers = ", ".join(dict.fromkeys(s.narrator for s in level0)) or "—"
        lines.append(
            f"- Level 0 ({tellers}): {sum(words(s) for s in level0):,} words "
            f"in {len(level0)} segments"
        )
        children_of = {f.id: [s for s in segments if s.parent_id == f.id] for f in frames}

        def tree(parent_id: str | None, indent: str) -> None:
            for frame in (f for f in frames if f.parent_id == parent_id):
                own = [s for s in children_of[frame.id] if not s.synthetic]
                lines.append(
                    f"{indent}- {frame.id} {frame.title} (level {frame.narrative_level}): "
                    f"{words(frame):,} words, {len(own)} segments"
                )
                tree(frame.id, indent + "  ")

        tree(None, "")

    lines += ["", "## All segments", "", "| id | words | kind | narrator | lvl | title |", "|---|---|---|---|---|---|"]
    for segment in segments:
        marker = "&nbsp;&nbsp;↳ " if segment.parent_id else ""
        name = ("**" + segment.id + "**") if segment.synthetic else segment.id
        lines.append(
            f"| {name} | {words(segment):,} | {segment.kind} | {segment.narrator} "
            f"| {segment.narrative_level} | {marker}{segment.title} |"
        )

    for segment in picked:
        parent = by_id.get(segment.parent_id) if segment.parent_id else None
        characters = ", ".join(
            f"{c.name} ({c.presence}" + (f", {c.emotion}" if c.emotion else "") + ")"
            for c in segment.characters
        ) or "none"
        text = " ".join(
            sentences[sid]["text"]
            for sid in ordered_ids[position[segment.start] : position[segment.end] + 1]
        )
        feeling = segment.reader_feeling
        lines += [
            "",
            f"## {segment.id}: {segment.title}",
            "",
            f"- **Range**: {segment.start} – {segment.end}"
            + (f" (joined from {', '.join(segment.joined_from)})" if segment.joined_from else ""),
            f"- **Kind / mode / time**: {segment.kind} / {segment.narrative_mode} / {segment.time_frame}",
            f"- **Narrator**: {segment.narrator} (level {segment.narrative_level})",
            f"- **Parent**: {parent.id + ' — ' + parent.title if parent else 'none'}",
            f"- **Location**: {segment.location or '—'}",
            f"- **Characters**: {characters}",
            f"- **Emotional level**: intensity {segment.emotional_level.intensity}, "
            f"valence {segment.emotional_level.valence:+d}, {segment.emotional_level.dominant_emotion}",
            f"- **Reader feeling**: {feeling.primary}"
            + (f" / {feeling.secondary}" if feeling.secondary else "")
            + f" — {feeling.why}",
            f"- **Evidence quote** ({'found' if segment.quote_found else 'NOT FOUND'}): "
            f"“{segment.evidence_quote}”",
            f"- **Summary**: {segment.summary}",
            "",
            "> " + text,
        ]
    return "\n".join(lines) + "\n"


def _revalidate() -> int:
    """Run validate_book over the cached books; returns 1 if any fails."""
    failed = 0
    paths = sorted(CACHE_DIR.glob(f"*_{prompts_hash()}.json"))
    sources = {file_sha256(p): p for p in BOOKS_DIR.iterdir() if p.is_file()} if BOOKS_DIR.exists() else {}
    if not paths:
        print("No cached books for the current prompt versions.")
    for path in paths:
        loaded = Book.model_validate_json(path.read_text(encoding="utf-8"))
        book = upgrade_cached(loaded, sources.get(path.stem.split("_")[0]))
        sentences_file = path.with_name(path.stem + "_sentences.json")
        order = list(json.loads(sentences_file.read_text(encoding="utf-8"))) if sentences_file.exists() else None
        try:
            fixed, fixes = validate_book(book, order)
        except BookValidationError as err:
            failed += 1
            print(f"FAIL  {book.meta.title}: {err}")
            continue
        # Rewrite only when the content changed. A file that merely lacks fields
        # added to the schema later (the demo-v1 results) is left untouched.
        if fixed != loaded:
            write_atomic(path, fixed.model_dump_json(indent=1))
        print(f"PASS  {book.meta.title}: {len(fixes)} repair(s)")
        for fix in fixes:
            print(f"        {fix}")
    return 1 if failed else 0


def _stats() -> int:
    books = load_books(CACHE_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "metrics.md"
    out.write_text(metrics_markdown(books), encoding="utf-8")
    print(f"metrics:      {out.relative_to(ROOT)}   ({len(books)} book(s))")
    return 0


LABELS_DIR = REPORTS_DIR / "labels"
NUMBERING_HASH = "34642109"  # label sheets use the demo-v1 sentence numbering, which never changes


def _book_slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")[:60]


def _numbering(sha: str) -> tuple[str, dict]:
    path = CACHE_DIR / f"{sha}_{NUMBERING_HASH}_sentences.json"
    if not path.exists():
        raise PipelineError(f"No demo-v1 sentence numbering for this book ({path.name}).")
    return path.name, json.loads(path.read_text(encoding="utf-8"))


def _label_sheet(path: Path) -> int:
    from backend import labels

    sha = file_sha256(path)
    numbering, sentences = _numbering(sha)
    cached = CACHE_DIR / f"{sha}_{NUMBERING_HASH}.json"
    title = Book.model_validate_json(cached.read_text(encoding="utf-8")).meta.title if cached.exists() else path.stem
    out = LABELS_DIR / f"{_book_slug(path)}_sheet.md"
    if out.exists():
        print(f"exists:       {out.relative_to(ROOT)} (not overwritten: it may hold your marks)")
        return 1
    labels.write_sheet(out, title, sha, numbering, sentences)
    print(f"sheet:        {out.relative_to(ROOT)}   ({len(sentences):,} sentences)")
    return 0


def _label_import(path: Path) -> int:
    from backend import labels

    sha = file_sha256(path)
    numbering, sentences = _numbering(sha)
    sheet = LABELS_DIR / f"{_book_slug(path)}_sheet.md"
    if not sheet.exists():
        raise PipelineError(f"No label sheet at {sheet.relative_to(ROOT)}; run label-sheet first.")
    try:
        gold = labels.read_sheet(sheet, list(sentences))
    except ValueError as err:
        raise PipelineError(str(err)) from err
    if gold["sha"] != sha:
        raise PipelineError("The sheet was written for a different book file.")
    gold["book"] = path.name
    out = LABELS_DIR / f"{_book_slug(path)}.json"
    out.write_text(json.dumps(gold, indent=1), encoding="utf-8")
    print(f"labels:       {out.relative_to(ROOT)}   starts {len(gold['starts'])}, "
          f"embedded begins {len(gold['embed_begin'])}, ends {len(gold['embed_end'])}")
    return 0


async def _segment(path: Path, force: bool) -> None:
    """The decision segmenter on one book; prints a summary without book text."""
    from backend import llm
    from backend.pipeline import segmenter as seg

    out = contexts_path(file_sha256(path))
    if out.exists() and not force:
        data = json.loads(out.read_text(encoding="utf-8"))
        print(f"stored run:   {out.relative_to(ROOT)} (use --no-cache to ask again)")
    else:
        started = time.perf_counter()
        result, profile, book, _ = await _prepare(path, use_llm=True)
        with llm.track_usage():
            run = await seg.segment(book, result.title, profile.profile)
        data = seg.run_json(run, seg.Sentences.of(book))
        data["profile"] = profile.profile
        data["seconds_total"] = round(time.perf_counter() - started, 1)
        write_atomic(out, json.dumps(data))
        print(f"written:      {out.relative_to(ROOT)}")
    print_segment_summary(data)


def print_segment_summary(data: dict) -> None:
    rows = data["segments"]
    words = sorted(r["words"] for r in rows)
    nested = sum(1 for r in rows if r["parent_id"])
    print(f"segments:     {len(rows)}   nested: {nested}   frames: {len(data['tree']['frames'])}   "
          f"in frames: {sum(1 for r in rows if r['frame'])}")
    if words:
        print(f"words:        min {words[0]}   median {words[len(words) // 2]}   max {words[-1]}   "
              f"total {sum(words):,}")
    if data.get("version", 1) >= 2:
        p1 = data["pass1"]
        print(f"pass 1:       {p1['candidates']} candidates, {len(p1['cuts'])} cuts at local peaks; "
              f"passage ends asked {len(p1.get('sentence_listed', {}))}, placed {len(p1.get('end_cuts', {}))}; "
              f"protected cuts {len(p1.get('protected', []))}")
        splits = sum(e["op"] == "split" for r in data.get("splits", []) for e in r["events"])
        if data["version"] >= 3:
            dp = data["pass2"]
            print(f"pass 2:       dynamic programming {dp['settings']}; {len(dp['cuts'])} cuts "
                  f"({len(dp['forced'])} forced); fallback splits {splits}")
        else:
            joins = [sum(e["op"] == "join" for e in r["events"]) for r in data["pass2"]]
            print(f"pass 2:       drafts at start {len(data['pass2'][0]['drafts']) if data['pass2'] else 0}; "
                  f"joins per round {joins}; splits {splits}; small merges {len(data['merge_small'])}")
        p3 = data["pass3"]
        folds = [e for e in (p3.get("folded") or {}).get("events", []) if e["op"] == "fold"]
        print(f"pass 3:       {len(p3['contexts'])} contexts; reconciled {len(p3['reconcile'])}; "
              f"passages {len(p3['ends'])}; folded {len(folds)}")
    else:
        ops = Counter(e["op"] for round_ in data["pass2"] for e in round_["events"])
        print(f"pass 2:       {len(data['pass2'])} round(s); drafts at start {len(data['pass2'][0]['drafts']) if data['pass2'] else 0}; "
              f"joins {ops['join']}, splits {ops['split']}; small merges {len(data['merge_small'])}")
    if data.get("chunk_counts"):
        counts = ", ".join(f"{c['expected']:.1f}" for c in data["chunk_counts"])
        print(f"windows:      {len(data['window_answers'])} windows in {len(data['chunk_counts'])} chunks; "
              f"expected contexts per chunk: {counts}")
    for name, s in data["stats"].items():
        print(f"{name}:        {s['calls']} call(s), {s['questions']:,} questions, {s['tokens']:,} tokens, "
              f"${s['cost_usd']:.4f}, {s['seconds']:.1f}s")
    if data["tree"]["warnings"]:
        print(f"warnings:     {len(data['tree']['warnings'])}: " + "; ".join(data["tree"]["warnings"][:5]))
    if data.get("blocked_windows"):
        print(f"blocked:      windows {data['blocked_windows']}")


def _compare(files: list[Path], stability: list[list[Path]] | None) -> int:
    """reports/engine_comparison.md from the cached results of both engines."""
    from backend import compare as cmp
    from backend.llm import LOG_PATH

    hashes = {engine: prompts_hash(engine=engine) for engine in ("claude", "gemini_hybrid")}
    lines = [
        "# Engine comparison: claude and gemini_hybrid",
        "",
        "Built by `python -m backend.cli compare` from the cached results of both engines. "
        "No model calls, no book text. The claude results are the demo-v1 runs. " + cmp.DECISION_STAGES_NOTE,
        "",
    ]
    rows, sections, missing = [], [], 0
    for file in files:
        sha = file_sha256(file)
        paths = {engine: CACHE_DIR / f"{sha}_{h}.json" for engine, h in hashes.items()}
        absent = [engine for engine, path in paths.items() if not path.exists()]
        if absent:
            missing += 1
            print(f"skip          {file.name}: no cached result for {', '.join(absent)}")
            continue
        claude = Book.model_validate_json(paths["claude"].read_text(encoding="utf-8"))
        hybrid = Book.model_validate_json(paths["gemini_hybrid"].read_text(encoding="utf-8"))
        order = cmp.shared_order(*(p.with_name(p.stem + "_sentences.json") for p in paths.values()))
        rows.append((claude, hybrid, cmp.agreement(claude, hybrid, order)))
        sections += cmp.book_section(claude, hybrid, order, LOG_PATH)
        print(f"compared      {hybrid.meta.title}")
    lines += cmp.summary_table(rows) + sections
    for pair in stability or []:
        first, second = (Book.model_validate_json(p.read_text(encoding="utf-8")) for p in pair)
        sentence_files = [p.with_name(p.stem + "_sentences.json") for p in pair]
        order = cmp.shared_order(*sentence_files)
        lines += cmp.stability_section(second.meta.title, first, second, order)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "engine_comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"report:       {out.relative_to(ROOT)}")
    return 1 if missing else 0


def upgrade_cached(book: Book, source: Path | None) -> Book:
    """Apply the deterministic fixes made after a book was cached."""
    book = book.model_copy(update={"segments": name_frames(book.segments, book.characters)})
    if clean_title(book.meta.title) != book.meta.title:
        book = book.model_copy(update={"meta": book.meta.model_copy(update={"title": clean_title(book.meta.title)})})
    if source is not None and source.suffix.lower() == ".txt":
        if book.meta.title == filename_words(source.stem):  # the title came from the file name
            meta = book.meta.model_copy(update={"title": title_from_filename(source.stem)})
            book = book.model_copy(update={"meta": meta})
    return book


async def _run(path: Path, force: bool = False) -> None:
    if force and active_engine() == "claude":
        # The claude cache files are the demo-v1 results: never overwrite them.
        raise PipelineError("--no-cache is only allowed with --engine gemini_hybrid.")
    last = {"line": ""}

    def progress(stage: str, fraction: float, message: str) -> None:
        line = f"stage:        {stage:<11} {message}"
        end = "\n" if stage != "extracting" or fraction >= 1 else ""
        if line != last["line"]:
            print("\r" + line.ljust(60), end=end, flush=True)
            last["line"] = line

    started = time.perf_counter()
    book = await run_book(path, progress, force=force)
    print()
    print_book(book, time.perf_counter() - started)


def print_book(book: Book, wall_seconds: float) -> None:
    stats = book.stats
    frames = sum(1 for s in book.segments if s.synthetic)
    print(f"title:        {book.meta.title}" + (f" — {book.meta.author}" if book.meta.author else ""))
    print(f"profile:      {book.profile.profile}   genre: {book.profile.genre}   "
          f"words: {book.meta.word_count:,}   chapters: {len(book.meta.chapters)}")
    print(f"segments:     {stats.segments} ({frames} frames)   nested: {stats.nested_segments}   "
          f"failed chunks: {', '.join(stats.failed_chunks) or 'none'}   "
          f"quote match: {stats.quote_match_rate:.0%}")
    print(f"usage:        {stats.tokens_in:,} tokens in, {stats.tokens_out:,} out, "
          f"${stats.cost_usd:.4f}")
    stages = ", ".join(f"{name} {secs:.0f}s" for name, secs in stats.seconds_by_stage.items())
    stages += "".join(f"; {name} {secs:.0f}s in the background" for name, secs in stats.background_seconds.items())
    print(f"time:         {sum(stats.seconds_by_stage.values()):.0f}s pipeline ({stages}); "
          f"this command {wall_seconds:.0f}s")
    if stats.timeline:
        print("timeline:     " + ", ".join(f"{name} {a:.1f}-{b:.1f}s" for name, (a, b) in stats.timeline.items()))

    print(f"\nStorylines ({len(book.storylines)}):")
    for st in book.storylines:
        print(f"  {st.id}  {st.name} — {len(st.segment_ids)} segments")
    print("\nTop characters:")
    for c in book.characters[:10]:
        print(f"  {c.id}  {c.name} ({c.type}) — {c.segment_count} segments"
              + (f" — {c.description}" if c.description else ""))

    trailer = book.trailer
    position = {s.id: s.position_end for s in book.segments}
    print(f"\nTrailer: {trailer.logline}")
    for shot in trailer.shots:
        source = shot.source_segment_id
        where = f"{source}, ends at {position[source]:.0%}" if source in position else "no source"
        print(f"\n  [{shot.timecode_start:4.1f}–{shot.timecode_end:4.1f}s]  ({where})")
        print(f"    visual:  {shot.visual}")
        if shot.voiceover:
            print(f"    VO:      “{shot.voiceover}”")
        if shot.on_screen_text:
            print(f"    text:    {shot.on_screen_text}")
        print(f"    sound:   {shot.music_sfx}")
    words = voiceover_words(trailer)
    print(f"\n  {len(trailer.shots)} shots, {words} voiceover words, "
          f"checks: {'; '.join(trailer.warnings) or 'all passed'}")


def _report_extraction(extraction: BookExtraction) -> None:
    segments = extraction.segments
    frames = sum(1 for s in segments if s.synthetic)
    print(f"segments:     {len(segments)}   nested: {extraction.nested_count}"
          f"   frames: {frames}"
          f"   joined across chunks: {sum(len(s.joined_from) for s in segments)}")
    print(f"validation:   dropped {extraction.dropped_segments}, failed chunks: "
          f"{', '.join(extraction.failed_chunks) or 'none'}, quote match rate: "
          f"{extraction.quote_match_rate:.0%}")
    if segments:
        kinds = Counter(s.kind for s in segments)
        modes = Counter(s.narrative_mode for s in segments)
        intensity = sum(s.emotional_level.intensity for s in segments) / len(segments)
        print(f"kinds:        {_hist(kinds)}")
        print(f"modes:        {_hist(modes)}")
        print(f"intensity:    avg {intensity:.1f}")


def _hist(counter: Counter) -> str:
    return ", ".join(f"{name} {count}" for name, count in counter.most_common())


def _report(
    result: IngestResult, profile: Profile | None, sentences: int, chapters: int, chunks: int
) -> None:
    print(f"title:        {result.title}" + (f" — {result.author}" if result.author else ""))
    print(f"format:       {result.source_format}   sha256: {result.sha256[:12]}…")
    print(f"word count:   {result.word_count:,}")
    print(f"chapters:     {chapters}   (detection: {result.detection_method})")
    if result.removed:
        print(f"removed:      {len(result.removed)} section(s)   (llm check: {result.llm_check})")
        for section in result.removed:
            label = f" [{section.label}]" if section.label else ""
            print(f"  - {section.title or '(untitled)'} ({section.words} words, {section.reason}{label})")
    else:
        print(f"removed:      none   (llm check: {result.llm_check})")
    if profile:
        print(
            f"profile:      {profile.profile}   genre: {profile.genre}   pov: {profile.pov}"
            f"   language: {profile.language}   confidence: {profile.confidence:.2f}"
        )
    else:
        print("profile:      (skipped, --no-llm)")
    print(f"sentences:    {sentences:,}")
    print(f"chunks:       {chunks}")


if __name__ == "__main__":
    sys.exit(main())
