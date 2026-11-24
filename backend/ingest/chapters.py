"""Chapter detection fallback chain (spec section 3.1).

1. epub_toc       the EPUB table of contents
2. epub_spine     one section per spine document
3. heading_regex  "Chapter 12", "CHAPTER XII", "Part Two", "Lesson 3", "Глава 3",
                  or a number / roman numeral alone on a line
4. scene_breaks   "***", "* * *", "#"
5. none           the whole book is one section

Chapters are metadata only, so every level keeps all the text and only decides
where the cuts are. Heading paragraphs move out of the text into the section title.
"""

import re

from backend.ingest.cleanup import is_matter_title
from backend.schemas import DetectionMethod, RawBook, RawParagraph, Section

MAX_HEADING_WORDS = 15
MAX_SUBTITLE_WORDS = 10
MAX_TITLE_CHARS = 120
BIG_BOOK_WORDS = 20_000
MAX_SECTION_SHARE = 0.8  # a "chapter" holding more of a big book than this means the level failed

_NUM_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    "sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    "hundred|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    "last|final"
)
_NUMBER = (
    rf"(?:\d{{1,4}}|[ivxlcdm]+|(?:{_NUM_WORDS})(?:[\s-](?:{_NUM_WORDS}))?"
    r"|[а-яё]+(?:ая|ья|ое|ье|ий|ый|ой))"
)
_KEYWORDS = (
    r"chapter|chap\.?|part|book|volume|lesson|act|scene|section|letter|stave|canto|adventure|episode"
    r"|глава|часть|книга|том|урок|действие|сцена|письмо"
)
_NAMED = (
    r"prologue|epilogue|introduction|preface|foreword|afterword|interlude|conclusion|postscript"
    r"|пролог|эпилог|предисловие|послесловие|введение|заключение"
)
_TAIL = r"(?P<sep>\s*[.:)\-–—]+)?\s*(?P<rest>.*)$"
_KEYWORD_RE = re.compile(rf"^(?P<kw>{_KEYWORDS})\s+(?P<num>{_NUMBER})(?![\w'’]){_TAIL}", re.I)
_NAMED_RE = re.compile(rf"^(?:{_NAMED})(?![\w'’]){_TAIL}", re.I)
_PART_RE = re.compile(r"^(part|book|volume|act|часть|книга|том|действие)\b", re.I)
_NUMERAL_RE = re.compile(r"^(\d{1,3}|[IVXLCDM]+|[ivxlcdm]+)[.)]?$")
_ROMAN_RE = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$", re.I)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_SCENE_BREAK_RE = re.compile(r"^(#+|\*+|[•·~_=+\-–—⁂✦❦☙◆◇]{3,}|⁂)$")
_TERMINAL = ".!?…,;:\"'”’»)"
_OPENING = "\"'“‘«(—–-"


# ---------- public helpers (also used by sentence numbering) ----------


def is_scene_break(text: str) -> bool:
    """A paragraph that is only a break marker: `***`, `* * *`, `#`, `---`."""
    return bool(_SCENE_BREAK_RE.match(text.replace(" ", "")))


def is_bare_numeral(text: str) -> bool:
    """A number or roman numeral alone in a paragraph: `3`, `IV.`, `12)`."""
    return _numeral_value(text) is not None


def heading_kind(text: str) -> str | None:
    """`keyword` (Chapter 3), `named` (Prologue), `numeral` (IV) or None."""
    text = text.strip()
    words = len(text.split())
    if not text or words > MAX_HEADING_WORDS:
        return None
    if _numeral_value(text) is not None:
        return "numeral"
    match = _KEYWORD_RE.match(text)
    if match and _valid_number(match["num"]) and _valid_rest(match["rest"], bool(match["sep"])):
        return "keyword"
    match = _NAMED_RE.match(text)
    if match and words <= 8 and _valid_rest(match["rest"], bool(match["sep"])):
        return "named"
    return None


def detect_sections(raw: RawBook) -> tuple[list[Section], DetectionMethod]:
    """Run the fallback chain and return the sections plus the level that worked."""
    levels: list[tuple[DetectionMethod, object]] = [
        ("epub_toc", _from_toc),
        ("epub_spine", _from_spine),
        ("heading_regex", _from_headings),
        ("scene_breaks", _from_scene_breaks),
    ]
    for method, finder in levels:
        sections = finder(raw)  # type: ignore[operator]
        if sections:
            return sections, method
    return [Section(title=None, paragraphs=[p.text for p in raw.paragraphs])], "none"


# ---------- the four levels ----------


def _from_toc(raw: RawBook) -> list[Section] | None:
    total = len(raw.paragraphs)
    # At the same position a later entry wins: a child ("Chapter 1") over its parent ("Part One").
    cuts = {entry.para_index: entry.title for entry in raw.toc if 0 <= entry.para_index < total}
    if len(cuts) < 2:
        return None
    # Matter pages the TOC does not list ("Contents", "About") still get their own
    # section so the title rules can drop them instead of polluting a chapter.
    for index, paragraph in enumerate(raw.paragraphs):
        if paragraph.heading and index not in cuts and is_matter_title(paragraph.text, index / total):
            cuts[index] = paragraph.text
    sections = _build(raw.paragraphs, sorted(cuts.items()), heading_at_cut=False)
    return sections if _usable(sections) else None


def _from_spine(raw: RawBook) -> list[Section] | None:
    total = len(raw.paragraphs)
    starts = sorted({start for start in raw.doc_starts if 0 <= start < total})
    if len(starts) < 3:
        return None
    ends = starts[1:] + [total]
    cuts = [(start, _doc_title(raw.paragraphs[start:end])) for start, end in zip(starts, ends)]
    sections = _build(raw.paragraphs, cuts, heading_at_cut=False)
    return sections if len(sections) >= 3 and _usable(sections) else None


def _from_headings(raw: RawBook) -> list[Section] | None:
    kinds = [heading_kind(p.text) for p in raw.paragraphs]
    keyword = [i for i, kind in enumerate(kinds) if kind == "keyword"]
    named = [i for i, kind in enumerate(kinds) if kind == "named"]
    numeral = [i for i, kind in enumerate(kinds) if kind == "numeral"]
    if len(keyword) >= 2:
        indexes = sorted(keyword + named)
    elif len(numeral) >= 3 and _sequential([_numeral_value(raw.paragraphs[i].text) or 0 for i in numeral]):
        indexes = sorted(numeral + named)  # bare numbers are weak evidence: need a run of them
    else:
        return None
    cuts = [(i, _clean_title(raw.paragraphs[i].text)) for i in indexes]
    sections = _build(raw.paragraphs, cuts, heading_at_cut=True)
    return sections if len(sections) >= 2 else None


def _from_scene_breaks(raw: RawBook) -> list[Section] | None:
    sections: list[Section] = []
    current: list[str] = []
    for paragraph in raw.paragraphs:
        if is_scene_break(paragraph.text):
            if current:
                sections.append(Section(paragraphs=current))
            current = []
        else:
            current.append(paragraph.text)
    if current:
        sections.append(Section(paragraphs=current))
    return sections if len(sections) >= 2 else None


# ---------- shared building blocks ----------


def _build(
    paragraphs: list[RawParagraph], cuts: list[tuple[int, str | None]], heading_at_cut: bool
) -> list[Section]:
    """Cut `paragraphs` at the given (index, title) points. Text before the first cut is kept untitled."""
    sections: list[Section] = []
    if cuts[0][0] > 0:
        sections.append(Section(paragraphs=[p.text for p in paragraphs[: cuts[0][0]]]))
    ends = [index for index, _ in cuts[1:]] + [len(paragraphs)]
    for (start, title), end in zip(cuts, ends):
        body = paragraphs[start:end]
        if heading_at_cut:
            body = body[1:]
        else:
            title, body = _strip_heading(title, body)
        title, body = _absorb_subtitle(title, body)
        sections.append(Section(title=title, paragraphs=[p.text for p in body]))
    return _drop_empty(sections)


def _strip_heading(title: str | None, body: list[RawParagraph]) -> tuple[str | None, list[RawParagraph]]:
    """Remove the heading paragraphs that open an EPUB section; extra heading text joins the title."""
    stripped = 0
    while body and stripped < 3 and len(body[0].text.split()) <= MAX_HEADING_WORDS:
        text = body[0].text
        if title and _same_title(text, title) and len(_words(text)) <= len(_words(title)) + 4:
            pass
        elif body[0].heading:
            title = _clean_title(f"{title}: {text}" if title else text)
        else:
            break
        body = body[1:]
        stripped += 1
    return title, body


def _absorb_subtitle(title: str | None, body: list[RawParagraph]) -> tuple[str | None, list[RawParagraph]]:
    """`CHAPTER ONE` followed by a short title line becomes `CHAPTER ONE: Rich Dad, Poor Dad`."""
    if not title or len(body) < 2 or not _is_generic(title):
        return title, body
    first = body[0].text
    if _title_like(first, MAX_SUBTITLE_WORDS) and heading_kind(first) != "numeral":
        return _clean_title(f"{title}: {first}"), body[1:]
    return title, body


def _drop_empty(sections: list[Section]) -> list[Section]:
    """Drop sections with no text (image pages, TOC lines). A bare `Part One` joins the next title."""
    kept: list[Section] = []
    part: str | None = None
    for section in sections:
        if all(is_scene_break(p) for p in section.paragraphs):
            part = section.title if section.title and _PART_RE.match(section.title) else None
            continue
        if part and section.title and not _PART_RE.match(section.title):
            section = Section(title=_clean_title(f"{part}: {section.title}"), paragraphs=section.paragraphs)
        part = None
        kept.append(section)
    return kept


def _usable(sections: list[Section]) -> bool:
    """False if the level found fewer than 2 sections or left a big book in one piece."""
    if len(sections) < 2:
        return False
    words = [section.words for section in sections]
    total = sum(words)
    return total < BIG_BOOK_WORDS or max(words) / total <= MAX_SECTION_SHARE


def _doc_title(paragraphs: list[RawParagraph]) -> str | None:
    """Title of a spine document: its leading heading tags, else a heading-like first line."""
    heads = []
    for paragraph in paragraphs[:2]:
        if not paragraph.heading or len(paragraph.text.split()) > MAX_HEADING_WORDS:
            break
        heads.append(paragraph.text)
    if heads:
        return _clean_title(": ".join(heads))
    first = paragraphs[0].text
    if heading_kind(first) or (len(paragraphs) >= 3 and _title_like(first, 8)):
        return _clean_title(first)
    return None


# ---------- small text predicates ----------


def _numeral_value(text: str) -> int | None:
    match = _NUMERAL_RE.match(text.strip())
    if not match:
        return None
    token = match.group(1)
    if token.isdigit():
        return int(token)
    return _roman_value(token)


def _roman_value(token: str) -> int | None:
    if not token or not _ROMAN_RE.match(token):
        return None
    total, highest = 0, 0
    for char in reversed(token.lower()):
        value = _ROMAN_VALUES[char]
        total += value if value >= highest else -value
        highest = max(highest, value)
    return total


def _valid_number(token: str) -> bool:
    if re.fullmatch(r"[ivxlcdm]+", token, re.I):
        return _roman_value(token) is not None
    return True


def _valid_rest(rest: str, has_separator: bool) -> bool:
    """Guards against sentences such as `Part one of the plan was simple.`"""
    rest = rest.strip()
    if not rest:
        return True
    if len(rest) > 80 or rest[0].islower():
        return False
    return has_separator or rest[-1] not in ".,;?!"


def _sequential(values: list[int]) -> bool:
    """Mostly 1, 2, 3 ... (restarts at 1 allowed, e.g. per part)."""
    pairs = list(zip(values, values[1:]))
    good = sum(1 for a, b in pairs if b == a + 1 or b == 1)
    return bool(pairs) and good / len(pairs) >= 0.7


def _is_generic(title: str) -> bool:
    """A title that names no content: `Chapter 3`, `IV`, `Introduction`."""
    if _numeral_value(title) is not None:
        return True
    match = _KEYWORD_RE.match(title) or _NAMED_RE.match(title)
    return bool(match) and not match["rest"].strip()


def _title_like(text: str, max_words: int) -> bool:
    text = text.strip()
    if not text or len(text.split()) > max_words or is_scene_break(text):
        return False
    return text[-1] not in _TERMINAL and text[0] not in _OPENING and not text[0].islower()


def _same_title(text: str, title: str) -> bool:
    """One is a word-for-word part of the other (`chapter 1` vs `Chapter 1: Home`)."""
    a, b = _words(text), _words(title)
    if not a or not b:
        return False
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _clean_title(text: str) -> str:
    return " ".join(text.split()).rstrip(" .:—–-")[:MAX_TITLE_CHARS]
