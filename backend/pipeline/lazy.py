"""Words lazy (engine gemini_hybrid, segmenter decision): the main run writes
no words per context.

- Names: one Haiku call per chunk (`names_v1`) returns only the people in it
  (name, aliases, type). It runs at the same time as the decision segmenter.
- Candidates: a context's candidate characters are the names whose name or
  alias appears in the context's own text (code match, below), plus a
  first-person narrator the names call found in an overlapping chunk when the
  context speaks in the first person. Decision then decides presence, role,
  emotion and, for narrator candidates, who tells the passage.
- Placeholders: after labelling, a context's title is a snippet of its
  evidence sentence (at most 8 words), its summary is empty and its reader
  "why" is a plain default; `words_pending` marks all three. One Haiku call
  writes them when a user first opens the context (`backend.pipeline.words`).
- Text helpers: a context's own text (nested passages replaced by one
  placeholder line), and the 300-word cut the trailer uses.
"""

import asyncio
import re
from collections import Counter
from dataclasses import dataclass, field

from pydantic import BaseModel

from backend import llm
from backend.config import claude_concurrency, load_config, render_prompt
from backend.pipeline.chunk import make_chunks
from backend.pipeline.label import default_why, placeholder
from backend.pipeline.merge import normalize
from backend.pipeline.sentences import sentence_key
from backend.schemas import NumberedBook, ProfileName, Segment, SlimCharacter

SNIPPET_WORDS = 8  # placeholder title: the first words of the evidence sentence
MAX_CANDIDATES = 20  # per context; each candidate costs three or four Decision questions
TRAILER_WORDS = 300  # text per selected context sent to the trailer writer and guards
NOT_NAMES = {"narrator", "the narrator", "i", "me", "my", "he", "she", "him", "her", "they", "them", "you", "we", "it"}
FIRST_PERSON = re.compile(r"(?<!\w)(?:I|[Mm]e|[Mm]y|[Mm]yself)(?!\w)")
SNIPPET_TRIM = " ,;:.!?—–-\"'“”‘’()[]"


# ---------- names per chunk ----------


class NamesReply(BaseModel):
    characters: list[SlimCharacter] = []


@dataclass
class ChunkNames:
    chunk_id: str
    start: str  # first sentence ID of the chunk
    end: str  # last sentence ID
    names: list[SlimCharacter] = field(default_factory=list)
    failed: bool = False


def plain_text(book: NumberedBook, start: str, end: str) -> str:
    """The sentences start..end as plain paragraphs, chapter markers kept, no
    sentence IDs: the names call needs no IDs, and each costs about 9 tokens."""
    (first_p, first_s), (last_p, last_s) = sentence_key(start), sentence_key(end)
    blocks = []
    for number in range(first_p, last_p + 1):
        paragraph = book.paragraphs[number - 1]
        a = first_s - 1 if number == first_p else 0
        b = last_s if number == last_p else None
        text = " ".join(s.text for s in paragraph.sentences[a:b])
        blocks.append(f"{paragraph.marker}\n{text}" if paragraph.marker and a == 0 else text)
    return "\n\n".join(blocks)


async def find_names(book: NumberedBook, title: str, profile: ProfileName) -> list[ChunkNames]:
    """One Haiku call per chunk (`hybrid_chunk_tokens`), all in parallel. A
    failed chunk keeps an empty list and `failed`; it never fails the run."""
    chunks = await asyncio.to_thread(make_chunks, book, load_config().hybrid_chunk_tokens)
    semaphore = asyncio.Semaphore(claude_concurrency())

    async def one(chunk) -> ChunkNames:
        found = ChunkNames(chunk.id, chunk.start, chunk.end)
        messages = render_prompt("names", title=title, profile=profile, text=plain_text(book, chunk.start, chunk.end))
        try:
            async with semaphore:
                reply = await llm.call("names", "cheap", messages, NamesReply)
        except llm.LLMError:
            found.failed = True
            return found
        found.names = reply.characters
        return found

    return list(await asyncio.gather(*(one(chunk) for chunk in chunks)))


# ---------- candidates per context (code match) ----------


@dataclass
class PoolEntry:
    name: str
    aliases: dict[str, str] = field(default_factory=dict)  # normalized -> as written
    types: Counter = field(default_factory=Counter)
    names: Counter = field(default_factory=Counter)

    @property
    def type(self) -> str:
        return self.types.most_common(1)[0][0]


def name_pool(found: list[ChunkNames]) -> dict[str, PoolEntry]:
    """Every name of the book once (keyed by normalized name), with all
    aliases and the type most chunks gave it. The character merge joins
    different names of one person later."""
    pool: dict[str, PoolEntry] = {}
    for chunk in found:
        for c in chunk.names:
            key = normalize(c.name)
            if not key:
                continue
            entry = pool.setdefault(key, PoolEntry(name=c.name))
            entry.names[c.name] += 1
            entry.types[c.type] += 1
            for alias in c.aliases_seen:
                if normalize(alias) and normalize(alias) != key:
                    entry.aliases.setdefault(normalize(alias), alias.strip())
    for entry in pool.values():
        entry.name = entry.names.most_common(1)[0][0]
    return pool


def term_pattern(term: str) -> re.Pattern | None:
    """A whole-word pattern for a name or alias. A capitalized name matches
    case-sensitively ("Will" is not "will"); a description ("the creature")
    matches in any case, so it is found at the start of a sentence too."""
    term = " ".join(term.split())
    if len(term) < 2 or normalize(term) in NOT_NAMES:
        return None
    flags = 0 if term[0].isupper() else re.IGNORECASE
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", flags)


@dataclass
class Matcher:
    key: str
    entry: PoolEntry
    patterns: list[tuple[str, re.Pattern]]  # (term as written, pattern); the name first


def matchers(pool: dict[str, PoolEntry]) -> list[Matcher]:
    out = []
    for key, entry in pool.items():
        terms = [entry.name, *entry.aliases.values()]
        patterns = [(t, p) for t in dict.fromkeys(terms) if (p := term_pattern(t)) is not None]
        out.append(Matcher(key, entry, patterns))
    return out


def own_positions(order: dict[str, int], row_start: str, row_end: str, children: list[tuple[str, str]]) -> list[int]:
    """Positions of a context's own sentences: its range without the ranges of
    the contexts nested in it."""
    a, b = order[row_start], order[row_end]
    hidden: set[int] = set()
    for c0, c1 in children:
        hidden.update(range(max(a, order[c0]), min(b, order[c1]) + 1))
    own = [i for i in range(a, b + 1) if i not in hidden]
    return own or list(range(a, b + 1))


def candidates(
    sentence_ids: list[str], sentence_texts: list[str], rows: list[dict], found: list[ChunkNames]
) -> dict[str, list[SlimCharacter]]:
    """Context ID -> candidate characters, most often named first, at most
    MAX_CANDIDATES. `rows` are the segmenter's context rows (id, start, end,
    parent_id). A narrator the names call found in a chunk overlapping the
    context is a candidate whenever the context's own text says "I", "me" or
    "my", even if their name does not appear there."""
    order = {sid: i for i, sid in enumerate(sentence_ids)}
    pool = name_pool(found)
    match = matchers(pool)
    narrators = [
        (order[chunk.start], order[chunk.end], normalize(c.name))
        for chunk in found
        for c in chunk.names
        if c.type == "narrator" and normalize(c.name) in pool
    ]
    children: dict[str, list[tuple[str, str]]] = {}
    for row in rows:
        if row["parent_id"]:
            children.setdefault(row["parent_id"], []).append((row["start"], row["end"]))
    out: dict[str, list[SlimCharacter]] = {}
    for row in rows:
        own = own_positions(order, row["start"], row["end"], children.get(row["id"], []))
        text = " ".join(sentence_texts[i] for i in own)
        scores: dict[str, int] = {}
        seen_as: dict[str, list[str]] = {}
        for m in match:
            for term, pattern in m.patterns:
                hits = len(pattern.findall(text))
                if hits:
                    scores[m.key] = scores.get(m.key, 0) + hits
                    seen_as.setdefault(m.key, []).append(term)
        if FIRST_PERSON.search(text):
            lo, hi = own[0], own[-1]
            for c0, c1, key in narrators:
                if c0 <= hi and lo <= c1:
                    scores[key] = scores.get(key, 0) + 1000  # the teller of the passage is always kept
        ranked = sorted(scores, key=lambda k: (-scores[k], k))[:MAX_CANDIDATES]
        out[row["id"]] = [
            SlimCharacter(
                name=pool[k].name,
                aliases_seen=[t for t in seen_as.get(k, []) if t != pool[k].name][:4],
                type=pool[k].type,
            )
            for k in ranked
        ]
    return out


# ---------- placeholders ----------


def snippet(quote: str, words: int = SNIPPET_WORDS) -> str:
    """The first `words` words of the evidence sentence, with an ellipsis if cut."""
    parts = quote.split()
    text = " ".join(parts[:words]).strip(SNIPPET_TRIM)
    if not text:
        return ""
    return text + ("…" if len(parts) > words else "")


def with_placeholders(segment: Segment) -> Segment:
    """A labelled context before its words exist: evidence snippet as title,
    no summary, the default reader "why", `words_pending`."""
    return segment.model_copy(
        update={
            "title": snippet(segment.evidence_quote) or f"Context {segment.id}",
            "summary": "",
            "location": None,
            "reader_feeling": segment.reader_feeling.model_copy(update={"why": default_why(segment)}),
            "words_pending": True,
        }
    )


# ---------- text of a context ----------


def own_units(
    order: dict[str, int], sentence_texts: list[str], segment: Segment, children: list[Segment]
) -> list[str]:
    """The context's sentences in reading order, each nested passage replaced
    by one placeholder line at its place (the label stage's wording)."""
    a, b = order[segment.start], order[segment.end]
    first_of: dict[int, Segment] = {}
    hidden: set[int] = set()
    for child in sorted(children, key=lambda c: order[c.start]):
        c0, c1 = max(a, order[child.start]), min(b, order[child.end])
        if c0 > c1 or c0 in hidden:
            continue
        first_of[c0] = child
        hidden.update(range(c0, c1 + 1))
    if len(hidden) >= b - a + 1:
        return list(sentence_texts[a : b + 1])
    units: list[str] = []
    for i in range(a, b + 1):
        if i in first_of:
            units.append(placeholder(first_of[i]))
        if i not in hidden:
            units.append(sentence_texts[i])
    return units


def context_units(sentence_ids: list[str], sentence_texts: list[str], segments: list[Segment]) -> dict[str, list[str]]:
    """Segment ID -> own sentences (see `own_units`), for every real (not synthetic) segment."""
    order = {sid: i for i, sid in enumerate(sentence_ids)}
    children: dict[str, list[Segment]] = {}
    for s in segments:
        if s.parent_id:
            children.setdefault(s.parent_id, []).append(s)
    return {
        s.id: own_units(order, sentence_texts, s, children.get(s.id, []))
        for s in segments
        if not s.synthetic
    }


def join_units(units: list[str]) -> str:
    return " ".join(units)


def cut_words(units: list[str], limit: int = TRAILER_WORDS) -> str:
    """At most `limit` words, cut at a sentence end. A first sentence longer
    than the limit is cut at the limit."""
    kept: list[str] = []
    used = 0
    for unit in units:
        n = len(unit.split())
        if used + n > limit:
            break
        kept.append(unit)
        used += n
    if not kept and units:
        return " ".join(units[0].split()[:limit])
    return join_units(kept)
