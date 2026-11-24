"""Command line entry points.

    python -m backend.cli ingest <file> [--no-llm]

Runs ingest -> profile -> sentence numbering -> chunking on one book and prints
the stats. `--no-llm` skips the two LLM stages (matter check and profile) for
offline debugging. Never prints book text.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from backend.ingest import IngestError, ingest_file
from backend.pipeline.chunk import make_chunks
from backend.pipeline.profile import detect_profile
from backend.pipeline.sentences import number_sentences
from backend.schemas import IngestResult, Profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="ingest one book and print its stats")
    ingest.add_argument("file", type=Path)
    ingest.add_argument("--no-llm", action="store_true", help="skip the matter check and profile calls")
    args = parser.parse_args(argv)
    try:
        asyncio.run(_ingest(args.file, use_llm=not args.no_llm))
    except IngestError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


async def _ingest(path: Path, use_llm: bool) -> None:
    result = await ingest_file(path, use_llm=use_llm)
    profile = await detect_profile(result.title, result.sections) if use_llm else None
    language = profile.language if profile else (result.language_hint or "en")
    has_chapters = result.detection_method != "none"
    book = number_sentences(result.sections, language=language, chapters=has_chapters)
    chunks = make_chunks(book)
    _report(result, profile, book.sentence_count, len(book.chapters), len(chunks))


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
