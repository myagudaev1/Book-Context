"""Front and back matter removal (spec section 3.1).

Three steps, cheapest first:
1. Project Gutenberg header and footer (marker lines).
2. Title rules ("Copyright", "About the Author", "Excerpt from ...").
3. A cheap LLM yes/no check on the first and last 3 remaining sections.
"""

import asyncio
import re
from typing import Literal

from backend import llm
from backend.config import active_engine, render_prompt, threshold
from backend.pipeline.decisions import build_question
from backend.schemas import FrontMatterVerdict, RawBook, RemovedSection, Section, TocEntry

LlmCheck = Literal["done", "skipped", "failed"]

CHECK_SECTIONS = 3  # how many sections the LLM looks at on each side
EXCERPT_WORDS = 250
MAX_CHECKED_SHARE = 1 / 3  # a section holding more of the book than this is never matter
BACK_ZONE = 0.6  # "Notes" or "Index" only count as matter in the back of the book
IMPLIED_TITLE_WORDS = 8

def clean_title(title: str) -> str:
    """Tidy title metadata for display; words and letter case are kept.
    "Frankenstein_Lost Souls_A Novel" (a colon some tools save as "_")
    becomes "Frankenstein: Lost Souls: A Novel"; "Startup( Based on x)"
    becomes "Startup (Based on x)"; "A--B" becomes "A — B"."""
    title = " ".join(title.split())
    title = re.sub(r"(?<=\w)\s*_+\s*(?=\w)", ": ", title).replace("_", " ")
    title = re.sub(r"\s*--+\s*", " — ", title)
    title = re.sub(r"\s*\(\s*", " (", title)
    title = re.sub(r"\s+\)", ")", title)
    return " ".join(title.split()).strip(" :") or title


_PG_START = re.compile(r"^\W*start of (?:the|this) project gutenberg|^\W*end\W*the small print", re.I)
_PG_END = re.compile(r"^\W*end of (?:the |this )?project gutenberg", re.I)

_MATTER_EXACT = {
    "cover", "cover page", "back cover", "title", "title page", "half title", "half title page",
    "copyright", "copyright page", "copyright notice", "legal notice", "license", "imprint", "colophon",
    "contents", "table of contents", "toc", "dedication", "epigraph", "frontispiece",
    "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement",
    "about", "about the author", "about the authors", "about the publisher", "about the type",
    "also by", "by the same author", "other books", "praise", "newsletter",
    "list of illustrations", "illustrations", "transcribers note", "transcribers notes",
    "advertisement", "advertisements", "fb2 document info", "document info",
}  # fmt: skip
_MATTER_PREFIX = (
    "also by ", "books by ", "other books by ", "other titles by ", "more from ", "more by ",
    "praise for ", "about the author", "by the same author", "connect with ",
    "excerpt from", "an excerpt from", "preview of", "a preview of", "sneak peek", "sneak preview",
    "copyright ", "sign up ", "table of contents", "further reading",
    "project gutenberg", "the project gutenberg", "the full project gutenberg",
)  # fmt: skip
_MATTER_BACK = {
    "notes", "endnotes", "footnotes", "index", "bibliography", "references", "glossary", "sources",
    "credits", "permissions", "reading group guide", "discussion questions",
}  # fmt: skip


# ---------- 1. Project Gutenberg ----------


def gutenberg_bounds(texts: list[str]) -> tuple[int, int]:
    """Slice [start, end) of the paragraphs between the Gutenberg START and END marker lines."""
    total = len(texts)
    start, end = 0, total
    for index in range(min(total, max(80, total // 5))):  # the header is always near the top
        if _PG_START.search(texts[index][:200]):
            start = index + 1
    for index in range(start, total):
        if _PG_END.search(texts[index][:200]):
            end = index
            break
    return (start, end) if end > start else (0, total)


def strip_gutenberg(raw: RawBook) -> RawBook:
    """Drop the Gutenberg header and footer (licence) and shift TOC positions to match."""
    total = len(raw.paragraphs)
    start, end = gutenberg_bounds([p.text for p in raw.paragraphs])
    if (start, end) == (0, total):
        return raw
    kept = end - start
    return raw.model_copy(
        update={
            "paragraphs": raw.paragraphs[start:end],
            "toc": [
                TocEntry(title=entry.title, para_index=entry.para_index - start)
                for entry in raw.toc
                if start <= entry.para_index < end
            ],
            "doc_starts": sorted({min(max(doc - start, 0), kept) for doc in raw.doc_starts} - {kept}),
        }
    )


# ---------- 2. title rules ----------


def is_matter_title(title: str | None, position: float) -> bool:
    """True if a section title names front or back matter. `position` is 0 to 1 in the book."""
    if not title:
        return False
    key = re.sub(r"[^\w\s]", "", title.lower().replace("’", "'").replace("'", ""))
    key = " ".join(key.split())
    if key in _MATTER_EXACT or key.startswith(_MATTER_PREFIX):
        return True
    return key in _MATTER_BACK and position >= BACK_ZONE


def _rule_title(section: Section) -> str | None:
    """The section title, or for untitled sections a short first line standing in for it."""
    if section.title:
        return section.title
    if section.paragraphs and len(section.paragraphs[0].split()) <= IMPLIED_TITLE_WORDS:
        return section.paragraphs[0]
    return None


# ---------- 3. LLM check + the public entry point ----------


async def remove_matter(
    book_title: str, sections: list[Section], use_llm: bool = True
) -> tuple[list[Section], list[RemovedSection], LlmCheck]:
    """Drop front and back matter. Never removes every section."""
    total = sum(section.words for section in sections) or 1
    removed: dict[int, RemovedSection] = {}
    offset = 0
    for index, section in enumerate(sections):
        title = _rule_title(section)
        if is_matter_title(title, offset / total):
            removed[index] = RemovedSection(title=title, words=section.words, reason="title_rule")
        offset += section.words
    if len(removed) == len(sections):
        removed = {}  # the rules would delete the whole book: do not trust them

    status: LlmCheck = "skipped"
    if use_llm:
        kept = [index for index in range(len(sections)) if index not in removed]
        verdicts, status = await _llm_check(book_title, sections, kept)
        if len(verdicts) < len(kept):
            for index, verdict in verdicts.items():
                removed[index] = RemovedSection(
                    title=sections[index].title,
                    words=sections[index].words,
                    reason="llm",
                    label=verdict.label.strip()[:40] or None,
                )

    remaining = [section for index, section in enumerate(sections) if index not in removed]
    return remaining, [removed[index] for index in sorted(removed)], status


async def _llm_check(
    book_title: str, sections: list[Section], kept: list[int]
) -> tuple[dict[int, FrontMatterVerdict], LlmCheck]:
    """Ask about the first and last sections. Returns the ones judged to be matter."""
    if len(kept) < 2:
        return {}, "done"  # one section: nothing to cut off
    total = sum(sections[index].words for index in kept) or 1
    edge = [*kept[:CHECK_SECTIONS], *kept[-CHECK_SECTIONS:]]
    candidates = [
        index for index in dict.fromkeys(edge) if sections[index].words / total <= MAX_CHECKED_SHARE
    ]
    if candidates and active_engine() == "gemini_hybrid":
        try:
            return await _decision_check(book_title, sections, kept, candidates), "done"
        except llm.LLMError:
            llm.note_fallback("front_matter")  # safety block or API failure: ask Haiku instead
    answers = await asyncio.gather(
        *(_ask(book_title, sections[index], kept.index(index) + 1, len(kept)) for index in candidates),
        return_exceptions=True,
    )
    matter: dict[int, FrontMatterVerdict] = {}
    failed = False
    for index, answer in zip(candidates, answers):
        if isinstance(answer, llm.LLMError):
            failed = True  # keep the section: losing book text is worse than keeping a title page
        elif isinstance(answer, BaseException):
            raise answer
        elif answer.is_matter:
            matter[index] = answer
    return matter, "failed" if failed else "done"


async def _decision_check(
    book_title: str, sections: list[Section], kept: list[int], candidates: list[int]
) -> dict[int, FrontMatterVerdict]:
    """One Decision call: every candidate excerpt in the shared input, one yes/no per section."""
    parts = [f"Book title: {book_title}", "Excerpts from sections at the two ends of the uploaded book file:"]
    questions = []
    for n, index in enumerate(candidates, start=1):
        section = sections[index]
        number = kept.index(index) + 1
        side = "near the start" if number <= CHECK_SECTIONS else "near the end"
        parts.append(
            f"=== Section S{n} (section {number} of {len(kept)}, {side} of the file; "
            f"title: {section.title or 'none'}; {section.words} words) ===\n{_excerpt(section)}"
        )
        questions.append(build_question("decision_front_matter", "is_matter", f"S{n}", label=f"S{n}"))
    result = await llm.decide("front_matter", "\n\n".join(parts), questions)
    cutoff = threshold("front_matter")
    return {
        index: FrontMatterVerdict(is_matter=True, label="")
        for n, index in enumerate(candidates, start=1)
        if result.answers[f"S{n}"].p_yes > cutoff
    }


def _excerpt(section: Section) -> str:
    return " ".join("\n".join(section.paragraphs).split(" ")[:EXCERPT_WORDS])


async def _ask(book_title: str, section: Section, number: int, count: int) -> FrontMatterVerdict:
    side = "near the start" if number <= CHECK_SECTIONS else "near the end"
    words = "\n".join(section.paragraphs).split(" ")
    messages = render_prompt(
        "front_matter",
        book_title=book_title,
        position=f"section {number} of {count} ({side} of the file)",
        section_title=section.title or "(none)",
        word_count=str(section.words),
        excerpt=" ".join(words[:EXCERPT_WORDS]),
    )
    return await llm.call("front_matter", "cheap", messages, FrontMatterVerdict)
