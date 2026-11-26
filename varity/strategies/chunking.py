"""Chunking strategy for long documents.

Why this exists: ``ClaimDecomposer`` makes one LLM call per response and
``VarityConfig.max_claims`` silently truncates the result (see
``claim_decompose.py``'s ``_parse``). On a short, single-claim response that
ceiling is never hit. On a multi-paragraph document with dozens of factual
claims, it is hit every time, and nothing in ``CheckResult`` signals the lost
coverage. Splitting long input into overlapping chunks and decomposing each
one separately removes that ceiling without changing behavior for the short
responses the rest of the pipeline was already tuned on.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from varity.utils import count_tokens

# Paragraph boundaries first, then sentence boundaries, so a chunk cut never
# lands mid-sentence if a cleaner break is available nearby.
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class Chunk(BaseModel):
    """One window of a long response, with its character offsets into the original text."""

    index: int
    text: str
    start: int
    end: int


def should_chunk(text: str, threshold_tokens: int, model: str = "gpt-4o-mini") -> bool:
    """Return True when *text* is long enough that it should be split before decomposition.

    Args:
        text: The response text.
        threshold_tokens: Token count above which chunking kicks in.
        model: Model name passed through to :func:`~varity.utils.count_tokens`.

    Returns:
        True if ``count_tokens(text) > threshold_tokens``.
    """
    if not text.strip():
        return False
    return count_tokens(text, model) > threshold_tokens


def chunk_text(
    text: str,
    chunk_tokens: int,
    overlap_tokens: int,
    model: str = "gpt-4o-mini",
) -> list[Chunk]:
    """Split *text* into overlapping chunks of roughly *chunk_tokens* each.

    Splits on paragraph boundaries where possible, falling back to sentence
    boundaries for a single oversized paragraph, so claims are rarely cut
    mid-sentence. Each chunk overlaps the previous one by approximately
    *overlap_tokens* so a claim straddling a boundary still appears whole in
    at least one chunk.

    Args:
        text: The response text to split.
        chunk_tokens: Target token count per chunk.
        overlap_tokens: Approximate token overlap between consecutive chunks.
        model: Model name passed through to :func:`~varity.utils.count_tokens`.

    Returns:
        List of :class:`Chunk`, each with char offsets into *text*. A single
        chunk covering the whole text if it never exceeds *chunk_tokens*.
    """
    units = _split_into_units(text, chunk_tokens, model)
    if not units:
        return []

    chunks: list[Chunk] = []
    cur_start = units[0][0]
    cur_end = units[0][1]
    cur_tokens = count_tokens(text[cur_start:cur_end], model)

    i = 1
    while i < len(units):
        u_start, u_end = units[i]
        u_tokens = count_tokens(text[u_start:u_end], model)

        if cur_tokens + u_tokens > chunk_tokens and cur_tokens > 0:
            chunks.append(
                Chunk(index=len(chunks), text=text[cur_start:cur_end], start=cur_start, end=cur_end)
            )
            new_start = _back_up_for_overlap(text, units, i, overlap_tokens, model)
            cur_start = new_start
            cur_end = u_end
            cur_tokens = count_tokens(text[cur_start:cur_end], model)
        else:
            cur_end = u_end
            cur_tokens += u_tokens
        i += 1

    chunks.append(Chunk(index=len(chunks), text=text[cur_start:cur_end], start=cur_start, end=cur_end))
    return chunks


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _split_into_units(
    text: str, chunk_tokens: int, model: str
) -> list[tuple[int, int]]:
    """Split *text* into (start, end) spans on paragraph, sentence, or raw-character boundaries.

    Falls back progressively: paragraph breaks, then sentence breaks within a
    single oversized paragraph, then fixed-size character windows for a span
    that still has neither (e.g. a long comma-separated list, or text with no
    ``.!?`` at all) — without this last resort, such a span would be returned
    whole and silently defeat the per-chunk ``max_claims`` ceiling this module
    exists to enforce.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _PARAGRAPH_SPLIT.finditer(text):
        if match.start() > pos:
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(text):
        spans.append((pos, len(text)))

    # A single paragraph longer than the whole document (no blank-line breaks
    # at all) still needs to split on sentences, or chunk_text would never
    # subdivide it.
    if len(spans) <= 1 and spans:
        start, end = spans[0]
        sentence_spans: list[tuple[int, int]] = []
        s_pos = start
        for match in _SENTENCE_SPLIT.finditer(text, start, end):
            sentence_spans.append((s_pos, match.start()))
            s_pos = match.end()
        if s_pos < end:
            sentence_spans.append((s_pos, end))
        if len(sentence_spans) > 1:
            return sentence_spans

        # No sentence boundary either (no '.', '!', or '?' anywhere): carve
        # fixed-size character windows so the span still gets subdivided.
        if count_tokens(text[start:end], model) > chunk_tokens:
            return _hard_split(text, start, end, chunk_tokens, model)

    return spans


def _hard_split(
    text: str, start: int, end: int, chunk_tokens: int, model: str
) -> list[tuple[int, int]]:
    """Carve [start, end) into fixed-size character windows of ~chunk_tokens each.

    Last-resort split for text with no paragraph or sentence boundaries at
    all. Window size is estimated from the span's actual chars-per-token
    ratio rather than a hardcoded constant, so it adapts to the text instead
    of assuming English-prose token density.
    """
    total_tokens = count_tokens(text[start:end], model)
    chars_per_token = (end - start) / total_tokens if total_tokens else 4.0
    window_chars = max(1, int(chunk_tokens * chars_per_token))

    spans: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        window_end = min(pos + window_chars, end)
        spans.append((pos, window_end))
        pos = window_end
    return spans


def _back_up_for_overlap(
    text: str,
    units: list[tuple[int, int]],
    next_index: int,
    overlap_tokens: int,
    model: str,
) -> int:
    """Find a start offset before *units[next_index]* covering ~overlap_tokens of prior context."""
    if overlap_tokens <= 0:
        return units[next_index][0]

    j = next_index - 1
    acc_tokens = 0
    start = units[next_index][0]
    while j >= 0:
        span_tokens = count_tokens(text[units[j][0] : units[j][1]], model)
        if acc_tokens + span_tokens > overlap_tokens:
            break
        acc_tokens += span_tokens
        start = units[j][0]
        j -= 1
    return start
