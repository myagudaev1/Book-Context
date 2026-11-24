"""Sentence numbering: stable unique IDs, chapter markers, rendering."""

from backend.pipeline.sentences import number_sentences, render_range, sentence_key, split_sentences
from backend.schemas import Section

SECTIONS = [
    Section(title="Chapter 1", paragraphs=[
        'He opened the door. "Who is there?" she asked.',
        "Nobody answered.",
    ]),
    Section(title="Chapter 2", paragraphs=[
        "* * *",
        "Three years passed. Everything changed. Mr. Brown moved to St. Petersburg.",
    ]),
]


def test_ids_are_unique_and_ordered():
    book = number_sentences(SECTIONS)
    ids = [s.id for p in book.paragraphs for s in p.sentences]
    assert len(ids) == len(set(ids)) == book.sentence_count
    keys = [sentence_key(i) for i in ids]
    assert keys == sorted(keys)
    assert ids[0] == "P0001.S1"


def test_ids_are_stable_across_runs():
    first = number_sentences(SECTIONS)
    second = number_sentences(SECTIONS)
    assert [p.model_dump() for p in first.paragraphs] == [p.model_dump() for p in second.paragraphs]


def test_chapter_markers_and_metadata():
    book = number_sentences(SECTIONS)
    assert book.paragraphs[0].marker == "<<CHAPTER 1: Chapter 1>>"
    assert book.paragraphs[2].marker == "<<CHAPTER 2: Chapter 2>>"
    assert [c.index for c in book.chapters] == [1, 2]
    assert book.chapters[1].first_sentence_id == book.paragraphs[2].sentences[0].id
    assert all(p.chapter in (1, 2) for p in book.paragraphs)
    # the scene-break paragraph is not a sentence
    assert all("* * *" not in s.text for p in book.paragraphs for s in p.sentences)


def test_no_chapters_mode():
    book = number_sentences([Section(paragraphs=["One sentence here.", "Another one there."])], chapters=False)
    assert book.chapters == []
    assert all(p.chapter is None and p.marker is None for p in book.paragraphs)


def test_split_sentences_handles_abbreviations():
    parts = split_sentences("Mr. Brown moved to St. Petersburg. He was happy there.")
    assert parts == ["Mr. Brown moved to St. Petersburg.", "He was happy there."]


def test_lookup_maps_every_id():
    book = number_sentences(SECTIONS)
    lookup = book.lookup()
    assert len(lookup) == book.sentence_count
    assert lookup["P0001.S1"].text == "He opened the door."
    assert lookup["P0001.S1"].chapter == 1


def test_render_range_cuts_inside_paragraphs():
    book = number_sentences(SECTIONS)
    text = render_range(book, "P0001.S2", "P0002.S1")
    assert "[P0001.S2]" in text and "[P0002.S1]" in text
    assert "[P0001.S1]" not in text
