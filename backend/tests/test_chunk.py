"""Chunking invariants: paragraph boundaries, token budget, carry-over context."""

from backend.pipeline.chunk import chunk_text, make_chunks
from backend.pipeline.sentences import number_sentences, sentence_key
from backend.schemas import Section

LIMIT = 200


def make_book(paragraphs: list[str]):
    return number_sentences([Section(title="Chapter 1", paragraphs=paragraphs)])


def test_chunks_cover_the_whole_book_in_order():
    book = make_book(["This is a sentence. Here is another. One more follows."] * 30)
    chunks = make_chunks(book, chunk_tokens=LIMIT)
    assert len(chunks) > 1
    assert chunks[0].start == book.paragraphs[0].sentences[0].id
    assert chunks[-1].end == book.paragraphs[-1].sentences[-1].id
    for previous, current in zip(chunks, chunks[1:]):
        p, s = sentence_key(previous.end)
        next_p, next_s = sentence_key(current.start)
        assert (next_p, next_s) in ((p, s + 1), (p + 1, 1))  # no gap, no overlap


def test_chunks_do_not_split_paragraphs_and_stay_under_the_limit():
    book = make_book(["This is a sentence. Here is another. One more follows."] * 30)
    chunks = make_chunks(book, chunk_tokens=LIMIT)
    for chunk in chunks:
        assert chunk.split_paragraphs == []
        assert not chunk.oversize
        assert chunk.tokens + chunk.carry_over.tokens <= LIMIT
        # starts and ends exactly on paragraph boundaries
        assert sentence_key(chunk.start)[1] == 1
        p, s = sentence_key(chunk.end)
        assert s == len(book.paragraphs[p - 1].sentences)


def test_carry_over_precedes_the_chunk():
    book = make_book(["This is a sentence. Here is another. One more follows."] * 30)
    chunks = make_chunks(book, chunk_tokens=LIMIT)
    assert chunks[0].carry_over.start is None
    for chunk in chunks[1:]:
        carry = chunk.carry_over
        assert carry.start is not None and carry.end is not None
        assert sentence_key(carry.end) < sentence_key(chunk.start)
        assert 1 <= carry.paragraph_count <= 3
        context, body = chunk_text(book, chunk)
        assert context and body
        assert f"[{chunk.start}]" in body and f"[{carry.start}]" in context


def test_giant_paragraph_is_split_at_sentence_boundaries_only():
    many_sentences = " ".join(f"Sentence number {n} fills some space in the text." for n in range(80))
    book = make_book(["A short opening paragraph.", many_sentences, "A short closing paragraph."])
    chunks = make_chunks(book, chunk_tokens=LIMIT)
    giant_id = book.paragraphs[1].id
    split_in = [c for c in chunks if giant_id in c.split_paragraphs]
    assert len(split_in) > 1  # the paragraph spans several chunks
    # every cut is at a sentence boundary: the pieces tile the paragraph exactly
    pieces = []
    for chunk in chunks:
        for number in range(sentence_key(chunk.start)[0], sentence_key(chunk.end)[0] + 1):
            if book.paragraphs[number - 1].id == giant_id:
                first = sentence_key(chunk.start)[1] if sentence_key(chunk.start)[0] == number else 1
                last = (
                    sentence_key(chunk.end)[1]
                    if sentence_key(chunk.end)[0] == number
                    else len(book.paragraphs[number - 1].sentences)
                )
                pieces.append((first, last))
    assert pieces[0][0] == 1
    assert pieces[-1][1] == len(book.paragraphs[1].sentences)
    for (_, last), (first, _) in zip(pieces, pieces[1:]):
        assert first == last + 1


def test_book_without_chapters_still_chunks():
    book = number_sentences(
        [Section(paragraphs=["Plain text with no headings at all. It just keeps going."] * 20)],
        chapters=False,
    )
    chunks = make_chunks(book, chunk_tokens=LIMIT)
    assert len(chunks) >= 2
    assert chunks[0].start == "P0001.S1"
