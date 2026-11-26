"""Pydantic models for every data structure that crosses a module boundary.

Phases 1 to 3: ingest, profile, sentence numbering, chunking, segment
extraction, character merge, storylines, trailer and the final book.json.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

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


Emotion = Literal[
    "joy", "trust", "fear", "surprise", "sadness", "disgust",
    "anger", "anticipation", "suspense", "curiosity", "inspiration", "amusement",
]  # fmt: skip
NarrativeMode = Literal["scene", "summary", "description", "reflection"]
SegmentKind = Literal[
    "scene", "flashback", "flash_forward", "dream", "letter", "story_within_story",
    "anecdote", "lesson", "argument", "example",
]  # fmt: skip
TimeFrame = Literal["present", "past", "future", "imagined"]
CharacterType = Literal["character", "real_person", "author", "narrator", "persona", "group", "animal"]
Presence = Literal["on_scene", "mentioned", "remote"]
CharacterRole = Literal["main", "supporting"]

MAX_SEGMENT_DEPTH = 3


class SegmentCharacter(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    aliases_seen: list[str] = []
    type: CharacterType = "character"
    presence: Presence
    role: CharacterRole = "supporting"
    emotion: Emotion | None = None


class EmotionalLevel(BaseModel):
    intensity: int = Field(ge=1, le=10)
    valence: int = Field(ge=-5, le=5)
    dominant_emotion: Emotion


class ReaderFeeling(BaseModel):
    primary: Emotion
    secondary: Emotion | None = None
    why: str = Field(max_length=300)


class ExtractedSegment(BaseModel):
    """One segment as returned by the extraction model, before validation."""

    local_id: str
    start: str
    end: str
    parent_local_id: str | None = None
    continues_previous: bool = False
    narrative_mode: NarrativeMode
    kind: SegmentKind
    time_frame: TimeFrame = "present"
    narrator: str = Field(default="omniscient", min_length=1, max_length=80)
    narrative_level: int = Field(default=0, ge=0, le=2)
    location: str | None = Field(default=None, max_length=120)
    title: str = Field(max_length=120)
    summary: str = Field(max_length=400)
    characters: list[SegmentCharacter] = []
    emotional_level: EmotionalLevel
    reader_feeling: ReaderFeeling
    evidence_quote: str = Field(max_length=200)
    storyline_hint: str = Field(default="", max_length=120)
    confidence: float = Field(ge=0, le=1)


class ChunkExtraction(BaseModel):
    """The whole reply for one chunk."""

    segments: list[ExtractedSegment]


class SlimCharacter(BaseModel):
    """A character as returned by the slim extraction (engine gemini_hybrid)."""

    name: str = Field(min_length=1, max_length=80)
    aliases_seen: list[str] = []
    type: CharacterType = "character"


class SlimSegment(BaseModel):
    """One segment from `extract_v4`: boundaries and words only. The labels
    (emotions, mode, kind, time frame, presence, quote) come from the label stage."""

    local_id: str
    start: str
    end: str
    parent_local_id: str | None = None
    continues_previous: bool = False
    narrator: str = Field(default="omniscient", min_length=1, max_length=80)
    narrative_level: int = Field(default=0, ge=0, le=2)
    location: str | None = Field(default=None, max_length=120)
    title: str = Field(max_length=120)
    summary: str = Field(max_length=400)
    characters: list[SlimCharacter] = []
    storyline_hint: str = Field(default="", max_length=120)

    def to_extracted(self) -> ExtractedSegment:
        """Full shape with neutral placeholder labels, so the same validation
        and joining code serves both engines. `labelled` stays False until the
        label stage has replaced the placeholders."""
        return ExtractedSegment(
            **self.model_dump(exclude={"characters"}),
            narrative_mode="scene",
            kind="scene",
            time_frame="present",
            characters=[
                SegmentCharacter(**c.model_dump(), presence="on_scene", role="supporting") for c in self.characters
            ],
            emotional_level=EmotionalLevel(intensity=1, valence=0, dominant_emotion="curiosity"),
            reader_feeling=ReaderFeeling(primary="curiosity", why=""),
            evidence_quote="",
            confidence=0.5,
        )


class SlimChunkExtraction(BaseModel):
    segments: list[SlimSegment]

    def to_extraction(self) -> ChunkExtraction:
        return ChunkExtraction(segments=[segment.to_extracted() for segment in self.segments])


class SegmentDecision(BaseModel):
    """Top probabilities of a segment's Decision labels (engine gemini_hybrid).
    For evaluation only; the frontend ignores it."""

    source: Literal["decision", "haiku_fallback", "unlabelled"] = "decision"
    intensity: float | None = None  # probability of the chosen level
    intensity_score: float | None = None  # raw probability-weighted score, 1 to 10
    valence: float | None = None
    valence_score: float | None = None  # raw score, -5 to +5
    dominant_emotion: float | None = None
    reader_feeling: float | None = None
    reader_feeling_second: float | None = None
    narrative_mode: float | None = None
    kind: float | None = None
    time_frame: float | None = None
    evidence: float | None = None


class Segment(BaseModel):
    """A validated segment with a book-wide ID (`c07-03`). Characters still
    carry local names; the merge phase maps them to global character IDs."""

    id: str
    chunk_id: str
    start: str
    end: str
    position_start: float = Field(ge=0, le=1)  # word offset in the book, 0 to 1
    position_end: float = Field(ge=0, le=1)
    parent_id: str | None = None
    narrative_mode: NarrativeMode
    kind: SegmentKind
    time_frame: TimeFrame
    narrator: str = "omniscient"
    narrative_level: int = Field(default=0, ge=0, le=2)
    synthetic: bool = False  # built by code (a frame container), not extracted
    location: str | None = None
    title: str
    summary: str
    characters: list[SegmentCharacter] = []
    emotional_level: EmotionalLevel
    reader_feeling: ReaderFeeling
    evidence_quote: str
    storyline_hint: str = ""
    confidence: float = Field(ge=0, le=1)
    quote_found: bool = True
    continues_previous: bool = False  # still unjoined: the previous chunk failed or did not match
    joined_from: list[str] = []  # chunk-crossing pieces merged into this segment
    decision: SegmentDecision | None = None  # gemini_hybrid only: label probabilities
    # words lazy: `title` is a snippet of the evidence sentence and `summary` and
    # `reader_feeling.why` are placeholders until GET /books/{id}/segments/{sid}/words writes them.
    words_pending: bool = False


class BookExtraction(BaseModel):
    """Output of extract + validate + join for the whole book."""

    segments: list[Segment]
    failed_chunks: list[str] = []
    dropped_segments: int = 0  # returned by the model but rejected by validation
    quote_match_rate: float = 1.0

    @property
    def nested_count(self) -> int:
        """Segments nested inside a real extracted segment (frame children excluded)."""
        frames = {s.id for s in self.segments if s.synthetic}
        return sum(1 for s in self.segments if s.parent_id and s.parent_id not in frames)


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


# ---------- character merge (spec section 3.7) ----------


class MergedCharacter(BaseModel):
    """One global character as returned by the merge model."""

    name: str = Field(min_length=1, max_length=80)
    aliases: list[str] = []
    type: CharacterType
    description: str = Field(default="", max_length=400)
    locals: list[str] = Field(description="keys of the local entries (L001, ...) that are this character")


class MergeReply(BaseModel):
    characters: list[MergedCharacter]


class Character(BaseModel):
    """A global character of book.json."""

    id: str  # ch001, ordered by segment_count
    name: str
    aliases: list[str] = []
    type: CharacterType
    description: str = ""
    segment_count: int = 0


class SegmentCharacterRef(BaseModel):
    """A character inside a final segment: global id plus the local facts."""

    id: str  # global character id
    name: str  # the name the segment used
    presence: Presence
    role: CharacterRole = "supporting"
    emotion: Emotion | None = None


# ---------- storylines (spec section 3.8) ----------


class StorylineDraft(BaseModel):
    key: str = Field(description="short key used in assignments, e.g. S1")
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=400)


class StorylineAssignment(BaseModel):
    segment_id: str
    primary: str
    secondary: str | None = None


class StorylineReply(BaseModel):
    storylines: list[StorylineDraft]
    assignments: list[StorylineAssignment]


class Storyline(BaseModel):
    id: str  # st01, in order of first appearance
    name: str
    description: str = ""
    segment_ids: list[str] = []  # segments with this storyline as primary, reading order


# ---------- trailer (spec section 6) ----------


class Shot(BaseModel):
    timecode_start: float = Field(ge=0, le=30)
    timecode_end: float = Field(ge=0, le=30)
    visual: str
    voiceover: str = ""
    music_sfx: str = ""
    on_screen_text: str = ""
    source_segment_id: str | None = None
    video_prompt: str


class TrailerScript(BaseModel):
    logline: str
    shots: list[Shot]


class Trailer(TrailerScript):
    selected_segment_ids: list[str] = []  # chosen by code before generation
    warnings: list[str] = []  # checks still failing after the one regeneration (book is kept)


# ---------- book.json (spec section 5) ----------


class BookSegment(Segment):
    characters: list[SegmentCharacterRef] = []  # type: ignore[assignment]
    storyline_id: str | None = None
    secondary_storyline_id: str | None = None


class BookMeta(BaseModel):
    title: str
    author: str | None = None
    language: str
    word_count: int
    chapters: list[Chapter] = []


class BookProfile(BaseModel):
    profile: ProfileName
    genre: str
    pov: Pov
    confidence: float
    overridden: bool = False


class ArcPoint(BaseModel):
    segment_id: str
    position: float  # segment midpoint, 0 to 1
    intensity: int
    valence: int


class BookStats(BaseModel):
    segments: int
    nested_segments: int
    failed_chunks: list[str] = []
    quote_match_rate: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    seconds_by_stage: dict[str, float] = {}
    # Work that ran next to the stages above (hybrid engine: the "why" sentences).
    # Not part of the total: its time overlaps merging, storylines and trailer.
    background_seconds: dict[str, float] = {}
    calls: int = 0  # provider calls of the run (0 in results saved before this field existed)
    cost_by_stage: dict[str, float] = {}  # call-log stage -> USD (empty in older results)
    calls_by_stage: dict[str, int] = {}
    # engine gemini_hybrid only
    decision_calls: int = 0
    fallbacks: dict[str, int] = {}  # stage -> Decision steps replaced by the Claude path
    unlabelled_segments: int = 0  # Decision and Haiku labelling both failed
    storyline_stretches: dict[str, int] = {}  # storyline id -> separate stretches in reading order
    # segmenter decision only: why the whole book went to the Haiku segmenter instead (None: it did not)
    segmenter_fallback: str | None = None
    # gemini_hybrid: stage -> [start, end] in seconds from the start of the run, background work included
    timeline: dict[str, list[float]] = {}
    # words lazy: the on-demand calls made since the run (GET .../words), not part of cost_usd above
    words_on_demand_calls: int = 0
    words_on_demand_cost_usd: float = 0.0


class BookVersions(BaseModel):
    prompt_versions: dict[str, str]
    models: dict[str, str]
    engine: Literal["claude", "gemini_hybrid"] = "claude"


class Book(BaseModel):
    meta: BookMeta
    profile: BookProfile
    characters: list[Character]
    segments: list[BookSegment]
    storylines: list[Storyline]
    arc: list[ArcPoint]
    trailer: Trailer
    stats: BookStats
    versions: BookVersions
    # Every repair validate_book made and every quality check that still fails
    # (trailer, storyline count). The book is usable; the UI shows these.
    warnings: list[str] = []


# ---------- Gemini Decisions API (engine gemini_hybrid) ----------

DecisionKind = Literal["yes_no", "choice", "score"]
MAX_DECISION_QUESTIONS = 1000  # per API request
MIN_DECISION_OPTIONS, MAX_DECISION_OPTIONS = 2, 255


class DecisionQuestion(BaseModel):
    """One closed question about the shared input.

    The model sees neither the key nor the other questions, so `text` must be
    self-contained. A choice always spreads probability over its options, so it
    must either name a `catch_all` option or be declared `exhaustive`.
    """

    key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    kind: DecisionKind
    text: str = Field(min_length=1)
    options: dict[str, str] = {}  # choice: option id -> description ("" if self-explanatory)
    levels: list[str] = []  # score: descriptions, lowest to highest
    catch_all: str | None = None  # choice: the option meaning "none of these"
    exhaustive: bool = False  # choice: the options cover every case, no catch-all needed

    @model_validator(mode="after")
    def _check_shape(self) -> "DecisionQuestion":
        if self.kind == "choice":
            if not MIN_DECISION_OPTIONS <= len(self.options) <= MAX_DECISION_OPTIONS:
                raise ValueError(f"{self.key}: a choice needs 2 to 255 options, got {len(self.options)}")
            for option in self.options:
                if not option or option != option.strip() or len(option) > 128:
                    raise ValueError(f"{self.key}: bad option id {option!r}")
            if self.catch_all is None and not self.exhaustive:
                raise ValueError(f"{self.key}: a choice needs a catch_all option or exhaustive=True")
            if self.catch_all is not None and self.catch_all not in self.options:
                raise ValueError(f"{self.key}: catch_all {self.catch_all!r} is not one of the options")
        elif self.kind == "score":
            if not MIN_DECISION_OPTIONS <= len(self.levels) <= MAX_DECISION_OPTIONS:
                raise ValueError(f"{self.key}: a score needs 2 to 255 levels, got {len(self.levels)}")
            if any(not level.strip() for level in self.levels):
                raise ValueError(f"{self.key}: score levels must be non-empty")
        if self.kind != "choice" and self.options:
            raise ValueError(f"{self.key}: only a choice has options")
        if self.kind != "score" and self.levels:
            raise ValueError(f"{self.key}: only a score has levels")
        return self


class DecisionAnswer(BaseModel):
    """Answer to one question.

    `probabilities`: yes_no -> {"yes", "no"}; choice -> per option id;
    score -> per level index ("0" is the lowest level).
    """

    kind: DecisionKind
    probabilities: dict[str, float]
    top: str
    top_probability: float
    score: float | None = None  # score only: probability-weighted level index, from 0

    @property
    def p_yes(self) -> float:
        return self.probabilities["yes"]

    def ranked(self) -> list[tuple[str, float]]:
        """Options by descending probability (ties: alphabetical, like the API)."""
        return sorted(self.probabilities.items(), key=lambda item: (-item[1], item[0]))


class DecisionResult(BaseModel):
    answers: dict[str, DecisionAnswer]
    input_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0  # API requests made (more than 1 if the questions were split)
