"""Pydantic models for every data structure that crosses a module boundary.

Phase 1 covers ingest, profile, sentence numbering and chunking. Segment,
storyline and trailer models are added in later phases.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# ---------- ingest ----------

DetectionMethod = Literal["epub_toc", "epub_spine", "heading_regex", "scene_breaks", "none"]


class RawParagraph(BaseModel):
    text: str
    heading: bool = False  # came from an <h1>..<h6> tag (EPUB only)


class TocEntry(BaseModel):
    title: str
    para_index: int  # index into RawBook.paragraphs where the entry starts


class RawBook(BaseModel):
    """Output of the EPUB / TXT readers: ordered paragraphs plus metadata."""

    title: str
    author: str | None = None
    language_hint: str | None = None  # from file metadata; often unreliable
    source_format: Literal["epub", "txt"]
    paragraphs: list[RawParagraph]
    toc: list[TocEntry] = []  # EPUB only
    doc_starts: list[int] = []  # EPUB only: paragraph index where each spine document starts


class Section(BaseModel):
    """A chapter-level piece of the book. Chapters are metadata only."""

    title: str | None = None
    paragraphs: list[str]

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


class RemovedSection(BaseModel):
    title: str | None
    words: int
    reason: Literal["title_rule", "llm"]
    label: str | None = None  # what the LLM called it, e.g. "copyright page"


class FrontMatterVerdict(BaseModel):
    """Answer of the cheap LLM yes/no check."""

    is_matter: bool
    label: str = Field(default="", description="1 to 3 words naming what the section is")


class IngestResult(BaseModel):
    sha256: str
    source_format: Literal["epub", "txt"]
    title: str
    author: str | None = None
    language_hint: str | None = None
    detection_method: DetectionMethod
    sections: list[Section]
    removed: list[RemovedSection]
    llm_check: Literal["done", "skipped", "failed"]
    word_count: int


# ---------- profile ----------

ProfileName = Literal["narrative_fiction", "memoir", "expository", "collection", "play"]
Pov = Literal["first_person", "second_person", "third_person", "mixed", "none"]


class Profile(BaseModel):
    profile: ProfileName
    genre: str = Field(max_length=60)
    pov: Pov
    language: str = Field(description="ISO 639-1 code of the book text, e.g. en, ru")
    confidence: float = Field(ge=0, le=1)

    @field_validator("language")
    @classmethod
    def _two_letter_code(cls, value: str) -> str:
        code = value.strip().lower().replace("_", "-").split("-")[0]
        if len(code) != 2 or not code.isalpha():
            raise ValueError("language must be an ISO 639-1 code such as 'en'")
        return code


# ---------- numbered sentences ----------


class Sentence(BaseModel):
    id: str  # e.g. P0412.S3
    text: str


class Paragraph(BaseModel):
    id: str  # e.g. P0412
    chapter: int | None = None  # 1-based chapter index, None if the book has no chapters
    marker: str | None = None  # inline marker printed before the paragraph: <<CHAPTER 7: title>> or <<BREAK>>
    sentences: list[Sentence]


class Chapter(BaseModel):
    index: int
    title: str | None = None
    first_sentence_id: str


class SentenceInfo(BaseModel):
    """One entry of sentences.json."""

    text: str
    chapter: int | None = None


class NumberedBook(BaseModel):
    paragraphs: list[Paragraph]
    chapters: list[Chapter]

    @property
    def sentence_count(self) -> int:
        return sum(len(p.sentences) for p in self.paragraphs)

    def lookup(self) -> dict[str, SentenceInfo]:
        """Sentence ID to text and chapter, in reading order."""
        return {
            s.id: SentenceInfo(text=s.text, chapter=p.chapter)
            for p in self.paragraphs
            for s in p.sentences
        }


# ---------- chunks ----------


class CarryOver(BaseModel):
    """Read-only context from the previous chunk: the sentences right before it."""

    start: str | None = None  # first context sentence ID; None for the first chunk
    end: str | None = None  # last context sentence ID (the one right before the chunk)
    paragraph_count: int = 0  # how many paragraphs the context covers (2 to 3 when they fit)
    tokens: int = 0
    open_segment_summary: str | None = None  # filled in Phase 2 during extraction


class Chunk(BaseModel):
    index: int  # 1-based
    id: str  # e.g. c07, the prefix of segment local IDs
    start: str  # first sentence ID
    end: str  # last sentence ID
    first_paragraph: int  # index into NumberedBook.paragraphs, inclusive
    last_paragraph: int  # inclusive
    tokens: int  # body only; tokens + carry_over.tokens <= chunk_tokens
    # IDs of paragraphs that are only partly in this chunk: they were longer than
    # one chunk and were cut at a sentence boundary.
    split_paragraphs: list[str] = []
    oversize: bool = False  # holds a single sentence longer than the budget (cannot be cut)
    carry_over: CarryOver = CarryOver()
