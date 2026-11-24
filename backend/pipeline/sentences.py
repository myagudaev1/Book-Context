"""Paragraph and sentence numbering (spec section 3.3).

Every sentence gets a stable ID like `P0412.S3` (paragraph 412, sentence 3).
Chapter starts and scene breaks are not sentences: they become inline markers
(`<<CHAPTER 7: title>>`, `<<BREAK>>`) on the paragraph that follows them.
"""

import re
from collections.abc import Iterable
from functools import lru_cache

import pysbd
from pysbd.languages import LANGUAGE_CODES

from backend.ingest.chapters import is_bare_numeral, is_scene_break
from backend.schemas import Chapter, NumberedBook, Paragraph, Section, Sentence

BREAK_MARKER = "<<BREAK>>"
MAX_MARKER_TITLE = 80

_ID_RE = re.compile(r"^P(\d+)\.S(\d+)$")
_INNER_BOUNDARY = re.compile(r"[.!?…。！？][\"'”’»)\]]*\s")
_FALLBACK_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def number_sentences(sections: list[Section], language: str = "en", chapters: bool = True) -> NumberedBook:
    """Number all paragraphs and sentences of the book in reading order.

    `chapters=False` is for books where no chapters were detected: the single
    section gets no marker and paragraphs have `chapter=None`.
    """
    texts: list[tuple[str, int | None, str | None]] = []  # paragraph text, chapter index, marker
    titles: dict[int, str | None] = {}
    for section in sections:
        chapter = len(titles) + 1 if chapters else None
        first, pending_break = True, False
        for text in section.paragraphs:
            if is_scene_break(text) or is_bare_numeral(text):
                pending_break = not first  # a break right under the chapter heading says nothing
                continue
            marker = BREAK_MARKER if pending_break else None
            if first and chapter is not None:
                marker = chapter_marker(chapter, section.title)
                titles[chapter] = section.title
            texts.append((text, chapter, marker))
            first, pending_break = False, False

    width = max(4, len(str(len(texts))))
    paragraphs = []
    for number, (text, chapter, marker) in enumerate(texts, start=1):
        pid = f"P{number:0{width}d}"
        sentences = [
            Sentence(id=f"{pid}.S{k}", text=sentence)
            for k, sentence in enumerate(split_sentences(text, language), start=1)
        ]
        paragraphs.append(Paragraph(id=pid, chapter=chapter, marker=marker, sentences=sentences))

    chapter_list = []
    for paragraph in paragraphs:
        if paragraph.chapter is not None and len(chapter_list) < paragraph.chapter:
            chapter_list.append(
                Chapter(
                    index=paragraph.chapter,
                    title=titles[paragraph.chapter],
                    first_sentence_id=paragraph.sentences[0].id,
                )
            )
    return NumberedBook(paragraphs=paragraphs, chapters=chapter_list)


def split_sentences(text: str, language: str = "en") -> list[str]:
    """Split one paragraph into sentences with pysbd. Always returns at least one."""
    text = text.strip()
    if not _INNER_BOUNDARY.search(text):
        return [text]  # no sentence end inside the paragraph: skip the slow splitter
    try:
        parts = _segmenter(language).segment(text)
    except Exception:  # pysbd has rare crashes on unusual punctuation
        parts = _FALLBACK_SPLIT.split(text)
    sentences: list[str] = []
    spaced = False  # was there whitespace between the previous part and this one?
    for raw in parts:
        part = raw.strip()
        if not part:
            continue
        if sentences and not any(char.isalnum() for char in part):
            # a stray closing quote or dash goes back to its sentence
            sentences[-1] += (" " if spaced or raw[0].isspace() else "") + part
        else:
            sentences.append(part)
        spaced = raw[-1].isspace()
    return sentences or [text]


@lru_cache(maxsize=4)
def _segmenter(language: str) -> pysbd.Segmenter:
    code = language.lower() if language.lower() in LANGUAGE_CODES else "en"
    return pysbd.Segmenter(language=code, clean=False)


def chapter_marker(index: int, title: str | None) -> str:
    if not title:
        return f"<<CHAPTER {index}>>"
    clean = " ".join(title.replace("<", " ").replace(">", " ").split())[:MAX_MARKER_TITLE]
    return f"<<CHAPTER {index}: {clean}>>"


def sentence_key(sentence_id: str) -> tuple[int, int]:
    """(paragraph number, sentence number), both 1-based. Use it to compare or sort IDs."""
    match = _ID_RE.match(sentence_id)
    if not match:
        raise ValueError(f"Not a sentence ID: {sentence_id!r}")
    return int(match.group(1)), int(match.group(2))


def render_paragraph(paragraph: Paragraph, first: int = 0, last: int | None = None) -> str:
    """Text shown to the model: an optional marker line, then one `[ID] sentence` per line."""
    lines = [paragraph.marker] if paragraph.marker and first == 0 else []
    lines += [f"[{sentence.id}] {sentence.text}" for sentence in paragraph.sentences[first:last]]
    return "\n".join(lines)


def render(paragraphs: Iterable[Paragraph]) -> str:
    return "\n\n".join(render_paragraph(paragraph) for paragraph in paragraphs)


def render_range(book: NumberedBook, start: str, end: str) -> str:
    """Render the sentences from `start` to `end` (inclusive), which may cut paragraphs."""
    (first_p, first_s), (last_p, last_s) = sentence_key(start), sentence_key(end)
    blocks = []
    for number in range(first_p, last_p + 1):
        paragraph = book.paragraphs[number - 1]
        blocks.append(
            render_paragraph(
                paragraph,
                first=first_s - 1 if number == first_p else 0,
                last=last_s if number == last_p else None,
            )
        )
    return "\n\n".join(blocks)
