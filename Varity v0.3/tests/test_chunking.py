"""Unit tests for the long-document chunking strategy."""

from __future__ import annotations

from varity.strategies.chunking import chunk_text, should_chunk


def test_should_chunk_false_for_short_text() -> None:
    assert should_chunk("A short sentence.", threshold_tokens=800) is False


def test_should_chunk_false_for_empty_text() -> None:
    assert should_chunk("", threshold_tokens=10) is False


def test_should_chunk_true_for_long_text() -> None:
    long_text = "This is a sentence about facts. " * 500
    assert should_chunk(long_text, threshold_tokens=800) is True


def test_chunk_text_single_chunk_for_short_input() -> None:
    text = "Paragraph one.\n\nParagraph two."
    chunks = chunk_text(text, chunk_tokens=500, overlap_tokens=50)
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].start == 0 and chunks[0].end == len(text)


def test_chunk_text_splits_long_paragraphs() -> None:
    paragraphs = [f"Paragraph {i} contains several factual words about topic {i}." for i in range(80)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    # Chunk indices are sequential and char ranges stay within the document.
    for i, c in enumerate(chunks):
        assert c.index == i
        assert 0 <= c.start < c.end <= len(text)
        assert text[c.start : c.end] == c.text


def test_chunk_text_covers_entire_document() -> None:
    """Every character of the source document is reachable from at least one chunk."""
    paragraphs = [f"Fact number {i} is true and specific." for i in range(60)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_tokens=80, overlap_tokens=15)
    covered = [False] * len(text)
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = True
    assert all(covered), "chunk_text left a gap in document coverage"


def test_chunk_text_consecutive_chunks_overlap() -> None:
    paragraphs = [f"Sentence {i} states a fact." for i in range(60)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_tokens=60, overlap_tokens=20)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end  # overlapping or touching, never a gap


def test_chunk_text_splits_single_long_paragraph_on_sentences() -> None:
    """A document with no blank-line breaks still gets split, via sentence boundaries."""
    text = " ".join(f"This is sentence number {i}." for i in range(400))
    chunks = chunk_text(text, chunk_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1


def test_chunk_text_empty_input_returns_no_chunks() -> None:
    assert chunk_text("", chunk_tokens=500, overlap_tokens=50) == []


def test_chunk_text_splits_text_with_no_sentence_or_paragraph_boundaries() -> None:
    """A long comma-separated list (no '.', '!', '?', no blank lines) must
    still be subdivided — otherwise it silently defeats the per-chunk
    max_claims ceiling chunking exists to enforce."""
    text = ", ".join(f"item number {i}" for i in range(400))
    chunks = chunk_text(text, chunk_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    for c in chunks:
        assert 0 <= c.start < c.end <= len(text)
        assert text[c.start : c.end] == c.text
