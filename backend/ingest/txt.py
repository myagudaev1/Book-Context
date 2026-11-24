"""TXT reader: encoding detection, paragraph splitting, Gutenberg header and footer removal."""

import re
from pathlib import Path
from statistics import median

from charset_normalizer import from_bytes

from backend.ingest import UnsupportedFileError
from backend.ingest.cleanup import clean_title, strip_gutenberg
from backend.schemas import RawBook, RawParagraph

_LANGUAGES = {
    "english": "en", "russian": "ru", "french": "fr", "german": "de", "spanish": "es",
    "italian": "it", "portuguese": "pt", "dutch": "nl", "polish": "pl",
}  # fmt: skip
_CREDITS = ("produced by", "e-text prepared by", "etext prepared by", "transcribed by", "[illustration")
_FILLER = {"by", "a", "an", "the", "and", "novel", "story", "of", "or"}
# Lower-case in a title unless first or last ("A Scandal in Bohemia").
_SMALL_WORDS = {
    "a", "an", "the", "and", "but", "or", "nor", "for", "so", "yet",
    "at", "by", "in", "of", "on", "to", "up", "as", "from", "with", "into", "over",
}  # fmt: skip


def filename_words(stem: str) -> str:
    """The file name as plain words: underscores to spaces, runs of spaces squeezed."""
    return " ".join(stem.replace("_", " ").split())


def title_from_filename(stem: str) -> str:
    """Title case for a title taken from the file name: "a_scandal_in_bohemia"
    becomes "A Scandal in Bohemia". Only first letters change, so names like
    "McGee" or "NASA" survive."""
    words = filename_words(stem).split()
    out = []
    for n, word in enumerate(words):
        small = word.lower() in _SMALL_WORDS and 0 < n < len(words) - 1
        out.append(word.lower() if small else word[:1].upper() + word[1:])
    return " ".join(out)


def read_txt(path: Path) -> RawBook:
    text = _decode(path.read_bytes())
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "").replace("\x0c", "\n\n")
    meta = _gutenberg_meta(text)
    raw = strip_gutenberg(
        RawBook(
            title=clean_title(meta["title"]) if meta.get("title") else title_from_filename(path.stem),
            author=meta.get("author"),
            language_hint=_LANGUAGES.get(meta.get("language", "").lower()),
            source_format="txt",
            paragraphs=[RawParagraph(text=paragraph) for paragraph in _paragraphs(text)],
        )
    )
    return raw.model_copy(update={"paragraphs": _drop_title_block(raw)})


def _decode(data: bytes) -> str:
    if not data.strip():
        raise UnsupportedFileError("This file is empty.")
    try:
        text = data.decode("utf-8-sig")  # by far the most common case
    except UnicodeDecodeError:
        match = from_bytes(data).best()
        if match is None:
            raise UnsupportedFileError("This does not look like a text file. Upload a TXT or a DRM-free EPUB.")
        text = str(match)
    if "\x00" in text:
        raise UnsupportedFileError("This does not look like a text file. Upload a TXT or a DRM-free EPUB.")
    return text


def _paragraphs(text: str) -> list[str]:
    """Split into paragraphs and undo hard line wrapping.

    Normal case: paragraphs are separated by blank lines. Files with (almost) no
    blank lines use one line per paragraph, or an indented first line.
    """
    lines = [line for line in text.split("\n") if line.strip()]
    blocks = [block for block in re.split(r"\n[ \t]*\n", text) if block.strip()]
    if len(lines) > 20 and len(blocks) < len(lines) / 30:
        if median(len(line) for line in lines) > 100:
            blocks = lines
        elif sum(1 for line in lines if re.match(r"(\t| {2,})\S", line)) > len(lines) / 30:
            blocks = re.split(r"\n(?=\t| {2,}\S)", text)
    return [clean for block in blocks if (clean := " ".join(block.split()))]


def _gutenberg_meta(text: str) -> dict[str, str]:
    """Title, author and language from a Project Gutenberg header, if there is one."""
    head = text[:6000]
    if "project gutenberg" not in head.lower():
        return {}
    meta = {}
    for field in ("title", "author", "language"):
        match = re.search(rf"^{field}:[ \t]*(\S.*)$", head, re.I | re.M)
        if match:
            meta[field] = match.group(1).strip()
    return meta


def _drop_title_block(raw: RawBook) -> list[RawParagraph]:
    """Drop the title, byline and credit lines that open the text."""
    known = set(re.findall(r"\w+", f"{raw.title} {raw.author or ''}".lower())) | _FILLER
    paragraphs = raw.paragraphs
    dropped = 0
    while dropped < min(8, len(paragraphs) - 1):
        text = paragraphs[dropped].text
        words = re.findall(r"\w+", text.lower())
        is_title = 0 < len(words) <= 15 and all(word in known for word in words)
        if not is_title and not text.lower().startswith(_CREDITS):
            break
        dropped += 1
    return paragraphs[dropped:]
