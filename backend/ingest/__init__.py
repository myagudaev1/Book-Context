"""Ingest: file on disk -> cleaned, chapter-level sections (spec section 3.1)."""

import hashlib
from pathlib import Path


class IngestError(Exception):
    """Base class. The message is safe to show to the user."""


class DRMError(IngestError):
    """The book is DRM-protected."""


class UnsupportedFileError(IngestError):
    """Wrong file type, unreadable file, or no usable text."""


from backend.ingest.chapters import detect_sections  # noqa: E402
from backend.ingest.cleanup import remove_matter  # noqa: E402
from backend.ingest.epub import read_epub  # noqa: E402
from backend.ingest.txt import read_txt  # noqa: E402
from backend.schemas import IngestResult  # noqa: E402

READERS = {".epub": read_epub, ".txt": read_txt}


async def ingest_file(path: Path, use_llm: bool = True) -> IngestResult:
    """Read a TXT or EPUB file, detect chapters and drop front and back matter."""
    path = Path(path)
    if not path.is_file():
        raise UnsupportedFileError(f"File not found: {path.name}")
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise UnsupportedFileError(
            f"Unsupported file type '{path.suffix or path.name}'. Upload a TXT or a DRM-free EPUB."
        )
    raw = reader(path)
    if not raw.paragraphs:
        raise UnsupportedFileError("No text found in this file. Image-based books are not supported.")

    sections, method = detect_sections(raw)
    sections, removed, llm_check = await remove_matter(raw.title, sections, use_llm=use_llm)
    return IngestResult(
        sha256=_sha256(path),
        source_format=raw.source_format,
        title=raw.title,
        author=raw.author,
        language_hint=raw.language_hint,
        detection_method=method,
        sections=sections,
        removed=removed,
        llm_check=llm_check,
        word_count=sum(s.words for s in sections),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
