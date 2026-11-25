"""Label sheets, label import, and the boundary metrics."""

import pytest

from backend import labels


SENTENCES = {f"P{p:04d}.S{s}": {"text": f"Sentence {p}-{s}.", "chapter": 1} for p in range(1, 4) for s in range(1, 4)}


def test_sheet_round_trip(tmp_path):
    sheet = tmp_path / "book_sheet.md"
    labels.write_sheet(sheet, "A Book", "abc123", "x_sentences.json", SENTENCES)
    text = sheet.read_text()
    assert "[ ] P0002.S1  Sentence 2-1." in text and "## P0002  (chapter 1)" in text
    text = text.replace("[ ] P0002.S1", "[S] P0002.S1").replace("[ ] P0002.S3", "[sb] P0002.S3").replace(
        "[ ] P0003.S1", "[E] P0003.S1")
    sheet.write_text(text)
    gold = labels.read_sheet(sheet, list(SENTENCES))
    assert gold == {
        "sha": "abc123", "numbering": "x_sentences.json",
        "starts": ["P0002.S1", "P0002.S3"], "embed_begin": ["P0002.S3"], "embed_end": ["P0003.S1"],
    }
    order = {sid: i for i, sid in enumerate(SENTENCES)}
    assert labels.gold_boundaries(gold, order) == {3, 5, 7}  # 7: the sentence after the embedded end


def test_sheet_rejects_unknown_marks_and_ids(tmp_path):
    sheet = tmp_path / "s.md"
    sheet.write_text("[X] P0001.S2  text\n")
    with pytest.raises(ValueError, match="unknown mark"):
        labels.read_sheet(sheet, list(SENTENCES))
    sheet.write_text("[S] P0009.S9  text\n")
    with pytest.raises(ValueError, match="unknown sentence ID"):
        labels.read_sheet(sheet, list(SENTENCES))


def test_segment_boundaries_include_the_resume_after_a_nested_segment():
    order = {sid: i for i, sid in enumerate(SENTENCES)}
    segments = [
        {"start": "P0001.S1", "end": "P0003.S3"},
        {"start": "P0002.S1", "end": "P0002.S2", "parent_id": "a"},
        {"start": "P0001.S1", "end": "P0003.S3", "synthetic": True},
    ]
    assert labels.segment_boundaries(segments, order) == {3, 5}


def test_scores():
    gold = {10, 30, 50}
    perfect = labels.score(gold, gold, 60)
    assert (perfect.precision, perfect.recall, perfect.f1, perfect.pk, perfect.windowdiff) == (1, 1, 1, 0, 0)
    near = labels.score({11, 32, 70 - 15}, gold, 60)  # 11 and 32 within 2; 55 is 5 away
    assert (near.precision, near.recall) == (round(2 / 3, 4), round(2 / 3, 4))
    assert near.pk > 0 and near.windowdiff >= near.pk
    assert labels.score(set(), gold, 60).recall == 0
    assert labels.match_within({10, 11}, {10}) == 1  # one-to-one


def test_identical_share_and_text_mapping():
    assert labels.identical_share({1, 2, 3}, {2, 3, 4}) == 0.5
    source = {"A1": {"text": "x"}, "A2": {"text": "y"}, "A3": {"text": "x"}}
    target = {"B0": {"text": "front"}, "B1": {"text": "x"}, "B2": {"text": "y"}, "B3": {"text": "x"}}
    assert labels.map_by_text(["A1", "A3"], source, target) == ["B1", "B3"]
