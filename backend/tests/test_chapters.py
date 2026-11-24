"""Chapter detection: every level of the fallback chain on small synthetic books."""

from backend.ingest.chapters import detect_sections, heading_kind, is_scene_break
from backend.schemas import TocEntry
from backend.tests.conftest import make_raw

BODY = "Something happened here. Then something else happened after that."


def paragraphs_with_headings(headings: list[str], per_chapter: int = 3) -> list[str]:
    out = []
    for heading in headings:
        out.append(heading)
        out.extend([f"{BODY} ({heading}, paragraph {i}.)" for i in range(per_chapter)])
    return out


def test_epub_toc_level():
    texts = paragraphs_with_headings(["One", "Two", "Three"])
    raw = make_raw(texts, source_format="epub", toc=[
        TocEntry(title="One", para_index=0),
        TocEntry(title="Two", para_index=4),
        TocEntry(title="Three", para_index=8),
    ])
    sections, method = detect_sections(raw)
    assert method == "epub_toc"
    assert [s.title for s in sections] == ["One", "Two", "Three"]
    assert all(len(s.paragraphs) == 3 for s in sections)  # heading absorbed into the title


def test_epub_spine_level_when_no_toc():
    texts = paragraphs_with_headings(["One", "Two", "Three"])
    raw = make_raw(texts, source_format="epub", doc_starts=[0, 4, 8])
    sections, method = detect_sections(raw)
    assert method == "epub_spine"
    assert len(sections) == 3


def test_heading_regex_level():
    texts = paragraphs_with_headings(["Chapter 1", "Chapter 2: The Return", "CHAPTER III"])
    sections, method = detect_sections(make_raw(texts))
    assert method == "heading_regex"
    assert len(sections) == 3
    assert sections[1].title == "Chapter 2: The Return"


def test_heading_regex_russian():
    texts = paragraphs_with_headings(["Глава 1", "Глава 2"])
    sections, method = detect_sections(make_raw(texts))
    assert method == "heading_regex"
    assert len(sections) == 2


def test_heading_regex_bare_roman_numerals_need_a_run():
    texts = paragraphs_with_headings(["I.", "II.", "III.", "IV."])
    sections, method = detect_sections(make_raw(texts))
    assert method == "heading_regex"
    assert len(sections) == 4


def test_sentence_starting_with_part_is_not_a_heading():
    assert heading_kind("Part one of the plan was simple.") is None
    assert heading_kind("Chapter 3") == "keyword"
    assert heading_kind("Prologue") == "named"


def test_scene_break_level():
    texts = [BODY, BODY, "* * *", BODY, "***", BODY, BODY]
    sections, method = detect_sections(make_raw(texts))
    assert method == "scene_breaks"
    assert len(sections) == 3
    assert not any(is_scene_break(p) for s in sections for p in s.paragraphs)


def test_no_structure_falls_through_to_none():
    sections, method = detect_sections(make_raw([BODY] * 6))
    assert method == "none"
    assert len(sections) == 1
    assert len(sections[0].paragraphs) == 6
