"""Per-segment labels with the Decisions API (engine gemini_hybrid, spec section 3.1).

Runs between the two halves of validation: after the per-chunk checks and
chunk-border joins, before sibling merging and frame building. One Decision
call per segment, all in parallel, fills in everything the slim extraction
left as a placeholder: emotional level, reader feeling, narrative mode, kind,
time frame, each character's presence / role / emotion, and the evidence
sentence. A segment whose call is blocked or fails gets one Haiku call
(`label_segment_v1`) instead. The reader-feeling "why" sentence stays
generative: one Haiku call per 25 segments (`reader_why_v1`).

A parent segment is labelled on its own sentences only: each segment nested
in it (a letter, flashback, dream or told story) is replaced by one
bracketed placeholder line, so the parent's kind, emotions, reader feeling
and evidence quote describe the parent and not the passage inside it.
"""

import asyncio
from typing import Callable, Literal, TypeVar, get_args

from pydantic import BaseModel, Field

from backend import llm
from backend.config import active_words, claude_concurrency, decision_templates, render_prompt, threshold
from backend.pipeline.decisions import build_question
from backend.pipeline.validate import Index
from backend.schemas import (
    CharacterRole,
    DecisionAnswer,
    DecisionQuestion,
    Emotion,
    EmotionalLevel,
    NarrativeMode,
    ProfileName,
    ReaderFeeling,
    Segment,
    SegmentCharacter,
    SegmentDecision,
    SegmentKind,
    Sentence,
    TimeFrame,
)

PROMPT = "decision_segment"
MAX_QUOTE_WORDS = 19  # evidence quotes stay under 20 words
MIN_QUOTE_WORDS = 8  # a long sentence is cut at a clause end only if this much is left
MAX_EVIDENCE_OPTIONS = 255  # API limit on choice options
EVIDENCE_SAMPLE = 200  # options kept when a segment has more sentences than the limit
MIN_EVIDENCE_WORDS = 5
WHY_BATCH = 25
ABSENT = "absent"
NO_EMOTION = "no_clear_emotion"
EMOTIONS: tuple[str, ...] = get_args(Emotion)
CONFIDENCE_FIELDS = ("dominant_emotion", "reader_feeling", "narrative_mode", "kind", "time_frame")

Progress = Callable[[int, int], None]  # (segments done, segments total)
Line = Sentence | str  # a sentence of the segment, or the placeholder of a nested passage


class LabelStats(BaseModel):
    labelled: int = 0  # by the Decisions API
    fallbacks: int = 0  # by the Haiku fallback
    unlabelled: int = 0  # both failed: placeholders kept
    why_failed: int = 0  # segments whose "why" batch failed


# ---------- questions ----------


def passage_lines(index: Index, segment: Segment, children: list[Segment]) -> list[Line]:
    """The segment's sentences in reading order, with the sentences of each
    nested child replaced by one placeholder line at the child's place. A
    segment that would keep no sentence of its own keeps all of them."""
    a, b = index.position[segment.start], index.position[segment.end]
    first_of: dict[int, Segment] = {}  # first hidden position -> the child hidden there
    hidden: set[int] = set()
    for child in sorted(children, key=lambda c: index.position[c.start]):
        c0, c1 = max(a, index.position[child.start]), min(b, index.position[child.end])
        if c0 > c1 or c0 in hidden:
            continue
        first_of[c0] = child
        hidden.update(range(c0, c1 + 1))
    if len(hidden) >= b - a + 1:
        return list(index.sentences[a : b + 1])
    lines: list[Line] = []
    for i in range(a, b + 1):
        if i in first_of:
            lines.append(placeholder(first_of[i]))
        if i not in hidden:
            lines.append(index.sentences[i])
    return lines


def placeholder(child: Segment) -> str:
    """The one line that stands for a nested passage (wording in the prompt file)."""
    texts = decision_templates(PROMPT)["nested_placeholders"]
    return str(texts.get(child.kind) or texts["default"])


def own_sentences(lines: list[Line]) -> list[Sentence]:
    return [line for line in lines if isinstance(line, Sentence)]


def segment_input(book_title: str, segment: Segment, lines: list[Line]) -> str:
    """The passage with its sentences numbered from 1. Measured on the API: a
    book-wide ID such as P0412.S3 costs about 9 tokens every time it appears
    (once here, once more as an evidence option), a short number about 3.
    Placeholders of nested passages get no number, so the numbers (and the
    evidence options) are the segment's own sentences only."""
    rendered, n = [], 0
    for line in lines:
        if isinstance(line, str):
            rendered.append(line)
        else:
            n += 1
            rendered.append(f"[{n}] {line.text}")
    note = ""
    if any(isinstance(line, str) for line in lines):
        note = str(decision_templates(PROMPT)["nested_note"]["text"]).strip() + "\n\n"
    return (
        f"Book title: {book_title}\nPassage: {where(segment)}\n\n{note}"
        f"The passage, each sentence prefixed with its number in brackets:\n" + "\n".join(rendered)
    )


def where(segment: Segment) -> str:
    """How questions name the segment: ID and position, never the title. The
    title is written by Haiku and differs between runs, and anything in a
    question moves the probabilities."""
    return f"segment {segment.id} at {round(segment.position_start * 100)}%"


def describe(character: SegmentCharacter) -> str:
    """How a question names a character, so it stands on its own."""
    if character.type == "narrator" and character.name.strip().lower() in ("narrator", "the narrator"):
        return 'the unnamed first-person narrator of the passage (the "I" who tells it)'
    kind = {
        "narrator": "the narrator",
        "group": "the group",
        "animal": "the animal",
        "persona": "the figure",
        "author": "the author",
    }.get(character.type, "")
    aliases = [a for a in character.aliases_seen if a.strip() and a.strip().lower() != character.name.lower()][:2]
    also = f" ({', '.join(repr(a) for a in aliases)})" if aliases else ""
    return f"{kind} '{character.name}'{also}".strip()


def evidence_options(sentences: list[Sentence]) -> dict[str, str]:
    """Option id = the sentence's number in the shared input, with an empty
    description: the text is already in the shared input, and repeating it (or
    even "sentence P0412.S3") costs about as many tokens as the passage itself.
    Sentences under 5 words ("Yes.", "He nodded.") are never offered when at
    least two longer ones exist: they make poor quotes and each option costs
    tokens. Still over the option limit: sample evenly to 200."""
    numbered = list(enumerate(sentences, start=1))
    longer = [(n, s) for n, s in numbered if len(s.text.split()) >= MIN_EVIDENCE_WORDS]
    numbered = longer if len(longer) >= 2 else numbered
    if len(numbered) > MAX_EVIDENCE_OPTIONS:
        step = len(numbered) / EVIDENCE_SAMPLE
        numbered = [numbered[int(i * step)] for i in range(EVIDENCE_SAMPLE)]
    return {str(n): "" for n, _ in numbered}


def segment_questions(segment: Segment, sentences: list[Sentence], profile: ProfileName) -> list[DecisionQuestion]:
    templates = decision_templates(PROMPT)
    emotions = {str(k): str(v) for k, v in templates["emotions"].items()}
    bare_emotions = dict.fromkeys(emotions, "")  # per character: the names are enough
    kinds = list(templates["kinds_by_profile"][profile])
    title = where(segment)  # fills {{where}} in every question
    intensity = "intensity_expository" if profile == "expository" else "intensity_fiction"
    questions = [
        build_question(PROMPT, intensity, "intensity", where=title),
        build_question(PROMPT, "valence", "valence", where=title),
        build_question(PROMPT, "dominant_emotion", "dominant_emotion", options=bare_emotions, where=title),
        build_question(PROMPT, "reader_feeling", "reader_feeling", options=emotions, where=title),
        build_question(PROMPT, "narrative_mode", "narrative_mode", where=title),
        build_question(PROMPT, "kind", "kind", only=kinds, where=title),
        build_question(PROMPT, "time_frame", "time_frame", where=title),
    ]
    for n, character in enumerate(segment.characters):
        who = describe(character)
        questions += [
            build_question(PROMPT, "presence", f"c{n}_presence", who=who, where=title),
            build_question(PROMPT, "role", f"c{n}_role", who=who, where=title),
            build_question(PROMPT, "character_emotion", f"c{n}_emotion", options=bare_emotions, who=who, where=title),
        ]
    tellers = teller_options(segment)
    if tellers:  # words lazy: no describe step names the narrator, Decision picks the teller
        questions.append(build_question(PROMPT, "teller", "teller", options=tellers, where=title))
    options = evidence_options(sentences)
    if len(options) >= 2:  # a choice needs two options; one sentence is its own evidence
        questions.append(build_question(PROMPT, "evidence", "evidence", options=options, where=title))
    return questions


def teller_options(segment: Segment) -> dict[str, str]:
    """Words lazy only: the candidates of type narrator as options n0, n1, ...
    (by their index in `segment.characters`). Empty otherwise."""
    if active_words() != "lazy":
        return {}
    return {f"n{n}": c.name for n, c in enumerate(segment.characters) if c.type == "narrator"}


# ---------- answers -> labels ----------


def quote_from(text: str) -> str:
    """The sentence, or its first 19 words if it is longer. A long sentence
    is cut at the last comma, semicolon, colon or dash inside those 19 words
    when that keeps at least 8 of them, so the quote ends on a clause and not
    in the middle of one (seen in the UI: most quotes of a 19th-century novel
    stopped mid-phrase)."""
    words = text.split()
    if len(words) <= MAX_QUOTE_WORDS:
        return text.strip()
    window = words[:MAX_QUOTE_WORDS]
    for n in range(len(window), MIN_QUOTE_WORDS - 1, -1):
        if window[n - 1][-1] in ",;:—–":
            return " ".join(window[:n]).rstrip(",;:—– ")
    return " ".join(window)


def apply_answers(segment: Segment, sentences: list[Sentence], answers: dict[str, DecisionAnswer]) -> Segment:
    """The rules of the label table: round scores, argmax choices, second
    reader feeling above the threshold, drop absent characters."""
    intensity, valence = answers["intensity"], answers["valence"]
    reader = answers["reader_feeling"].ranked()
    second_name, second_p = reader[1]
    characters = []
    for n, character in enumerate(segment.characters):
        presence = answers[f"c{n}_presence"].top
        if presence == ABSENT:
            continue
        emotion = answers[f"c{n}_emotion"].top
        characters.append(
            character.model_copy(
                update={
                    "presence": presence,
                    "role": answers[f"c{n}_role"].top,
                    "emotion": emotion if presence in ("on_scene", "remote") and emotion != NO_EMOTION else None,
                }
            )
        )
    narrator = segment.narrator
    teller = answers.get("teller")
    if teller is not None and teller.top.startswith("n") and teller.top[1:].isdigit():
        narrator = segment.characters[int(teller.top[1:])].name
    evidence = answers.get("evidence")
    chosen = sentences[int(evidence.top) - 1].text if evidence else sentences[0].text
    decision = SegmentDecision(
        source="decision",
        intensity=round(intensity.top_probability, 3),
        intensity_score=round(intensity.score + 1, 3),
        valence=round(valence.top_probability, 3),
        valence_score=round(valence.score - 5, 3),
        dominant_emotion=round(answers["dominant_emotion"].top_probability, 3),
        reader_feeling=round(reader[0][1], 3),
        reader_feeling_second=round(second_p, 3),
        narrative_mode=round(answers["narrative_mode"].top_probability, 3),
        kind=round(answers["kind"].top_probability, 3),
        time_frame=round(answers["time_frame"].top_probability, 3),
        evidence=round(evidence.top_probability, 3) if evidence else 1.0,
    )
    return segment.model_copy(
        update={
            "narrative_mode": answers["narrative_mode"].top,
            "kind": answers["kind"].top,
            "time_frame": answers["time_frame"].top,
            "narrator": narrator,
            "characters": characters,
            "emotional_level": EmotionalLevel(
                intensity=min(10, max(1, round(intensity.score) + 1)),
                valence=min(5, max(-5, round(valence.score) - 5)),
                dominant_emotion=answers["dominant_emotion"].top,
            ),
            "reader_feeling": ReaderFeeling(
                primary=reader[0][0],
                # A clear second feeling, or a near tie with the first: then the
                # order of the two is noise and both are kept.
                secondary=second_name
                if second_p > threshold("secondary") or reader[0][1] - second_p <= threshold("near_tie")
                else None,
                why="",
            ),
            "evidence_quote": quote_from(chosen),
            "quote_found": True,  # the quote is a sentence of the segment
            "confidence": round(sum(getattr(decision, f) for f in CONFIDENCE_FIELDS) / len(CONFIDENCE_FIELDS), 2),
            "decision": decision,
        }
    )


# ---------- Haiku fallback ----------


class FallbackCharacter(BaseModel):
    name: str
    presence: Literal["on_scene", "mentioned", "remote", "absent"]
    role: CharacterRole = "supporting"
    emotion: Emotion | None = None


class FallbackLabels(BaseModel):
    """Reply of `label_segment_v1`: the same fields as the Decision questions."""

    narrative_mode: NarrativeMode
    kind: SegmentKind
    time_frame: TimeFrame
    intensity: int = Field(ge=1, le=10)
    valence: int = Field(ge=-5, le=5)
    dominant_emotion: Emotion
    reader_primary: Emotion
    reader_secondary: Emotion | None = None
    characters: list[FallbackCharacter] = []
    evidence_sentence_id: str


FALLBACK_ANCHORS = {
    "fiction": "1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge. 7 = strong. 10 = extreme.",
    "expository": "1 = neutral definition or instruction. 5 = a vivid personal story or a strong opinion. "
    "10 = a personal crisis or a provocative core claim.",
}


async def label_with_haiku(
    book_title: str, segment: Segment, lines: list[Line], profile: ProfileName
) -> Segment:
    """`lines` as from `passage_lines`: placeholders of nested passages stay
    in the text, and the evidence comes from the segment's own sentences."""
    sentences = own_sentences(lines)
    kinds = list(decision_templates(PROMPT)["kinds_by_profile"][profile])
    messages = render_prompt(
        "label_segment",
        kinds=", ".join(f"`{k}`" for k in kinds),
        anchors=FALLBACK_ANCHORS["expository" if profile == "expository" else "fiction"],
        book_title=book_title,
        title=segment.title,
        characters=", ".join(c.name for c in segment.characters) or "(none)",
        text="\n".join(line if isinstance(line, str) else f"[{line.id}] {line.text}" for line in lines),
    )
    labels = await llm.call("label", "cheap", messages, FallbackLabels)
    found = {c.name.strip().lower(): c for c in labels.characters}
    characters = []
    for character in segment.characters:
        label = found.get(character.name.strip().lower())
        if label is None:
            characters.append(character.model_copy(update={"presence": "mentioned"}))
        elif label.presence != ABSENT:
            emotion = label.emotion if label.presence in ("on_scene", "remote") else None
            characters.append(
                character.model_copy(update={"presence": label.presence, "role": label.role, "emotion": emotion})
            )
    by_id = {s.id: s.text for s in sentences}
    secondary = labels.reader_secondary if labels.reader_secondary != labels.reader_primary else None
    return segment.model_copy(
        update={
            "narrative_mode": labels.narrative_mode,
            "kind": labels.kind if labels.kind in kinds else kinds[0],
            "time_frame": labels.time_frame,
            "characters": characters,
            "emotional_level": EmotionalLevel(
                intensity=labels.intensity, valence=labels.valence, dominant_emotion=labels.dominant_emotion
            ),
            "reader_feeling": ReaderFeeling(primary=labels.reader_primary, secondary=secondary, why=""),
            "evidence_quote": quote_from(by_id.get(labels.evidence_sentence_id, sentences[0].text)),
            "quote_found": True,
            "confidence": 0.6,
            "decision": SegmentDecision(source="haiku_fallback"),
        }
    )


# ---------- the stage ----------


async def label_segments(
    index: Index,
    segments: list[Segment],
    profile: ProfileName,
    book_title: str,
    on_progress: Progress | None = None,
) -> tuple[list[Segment], LabelStats]:
    """Label every segment, in parallel. Never raises for a single segment.
    A segment's nested children must be in `segments` too (the describe
    batches keep each top-level context with everything nested in it), so a
    parent is labelled without their sentences."""
    stats = LabelStats()
    children: dict[str, list[Segment]] = {}
    for s in segments:
        if s.parent_id:
            children.setdefault(s.parent_id, []).append(s)
    haiku = asyncio.Semaphore(claude_concurrency())
    done = 0

    async def one(segment: Segment) -> Segment:
        nonlocal done
        lines = passage_lines(index, segment, children.get(segment.id, []))
        sentences = own_sentences(lines)
        try:
            try:
                result = await llm.decide(
                    "label",
                    segment_input(book_title, segment, lines),
                    segment_questions(segment, sentences, profile),
                )
                stats.labelled += 1
                return apply_answers(segment, sentences, result.answers)
            except llm.LLMError:  # DecisionBlocked or an API failure: one Haiku call instead
                llm.note_fallback("label")
                try:
                    async with haiku:
                        labelled = await label_with_haiku(book_title, segment, lines, profile)
                    stats.fallbacks += 1
                    return labelled
                except llm.LLMError:
                    stats.unlabelled += 1
                    return segment.model_copy(
                        update={"confidence": 0.1, "decision": SegmentDecision(source="unlabelled")}
                    )
        finally:
            done += 1
            if on_progress:
                on_progress(done, len(segments))

    labelled = await asyncio.gather(*(one(segment) for segment in segments))
    return list(labelled), stats


# ---------- the "why" sentence ----------


class WhyItem(BaseModel):
    id: str
    why: str = Field(max_length=300)


class WhyReply(BaseModel):
    items: list[WhyItem]


def default_why(segment: Segment) -> str:
    return f"The passage leaves the reader with a sense of {segment.reader_feeling.primary}."


async def add_whys(
    segments: list[Segment], book_title: str, profile: ProfileName, stats: LabelStats | None = None
) -> list[Segment]:
    """`write_whys` then `apply_whys`, for callers that do not need them apart."""
    return apply_whys(segments, await write_whys(segments, book_title, profile, stats))


async def write_whys(
    segments: list[Segment], book_title: str, profile: ProfileName, stats: LabelStats | None = None
) -> dict[str, str]:
    """One Haiku call per 25 segments writes each reader feeling's `why`.
    Returns segment id -> sentence. Needs only the labelled segments, so the
    pipeline runs it as a background task next to merge, storylines and trailer."""
    semaphore = asyncio.Semaphore(claude_concurrency())
    batches = [segments[i : i + WHY_BATCH] for i in range(0, len(segments), WHY_BATCH)]

    async def one(batch: list[Segment]) -> dict[str, str]:
        passages = "\n".join(
            f"- id: {s.id} | title: {s.title} | summary: {s.summary} | quote: \"{s.evidence_quote}\" | "
            f"reader feels: {s.reader_feeling.primary}"
            + (f" (also {s.reader_feeling.secondary})" if s.reader_feeling.secondary else "")
            for s in batch
        )
        messages = render_prompt("reader_why", book_title=book_title, profile=profile, passages=passages)
        try:
            async with semaphore:
                reply = await llm.call("why", "cheap", messages, WhyReply)
        except llm.LLMError:
            if stats is not None:
                stats.why_failed += len(batch)
            return {}
        return {item.id: " ".join(item.why.split()) for item in reply.items if item.why.strip()}

    whys: dict[str, str] = {}
    for result in await asyncio.gather(*(one(batch) for batch in batches)):
        whys.update(result)
    return whys


S = TypeVar("S", bound=Segment)


def apply_whys(segments: list[S], whys: dict[str, str]) -> list[S]:
    """Set every reader feeling's `why`. A synthetic frame (built by code after
    labelling) takes the sentence of the most intense segment inside it that
    shares its reader feeling; a segment without a sentence gets a plain default."""
    children: dict[str, list[S]] = {}
    for s in segments:
        if s.parent_id:
            children.setdefault(s.parent_id, []).append(s)

    def inside(frame: S) -> list[S]:
        found, stack = [], list(children.get(frame.id, []))
        while stack:
            s = stack.pop(0)
            stack.extend(children.get(s.id, []))
            if not s.synthetic:
                found.append(s)
        return found

    def why_for(s: S) -> str:
        if not s.synthetic:
            return whys.get(s.id) or default_why(s)
        real = [c for c in inside(s) if whys.get(c.id)]
        same = [c for c in real if c.reader_feeling.primary == s.reader_feeling.primary] or real
        if not same:
            return default_why(s)
        return whys[max(same, key=lambda c: c.emotional_level.intensity).id]

    return [
        s.model_copy(update={"reader_feeling": s.reader_feeling.model_copy(update={"why": why_for(s)})})
        for s in segments
    ]
