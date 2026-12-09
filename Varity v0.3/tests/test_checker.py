"""Unit tests for RecursiveChecker and the public Varity API."""

from __future__ import annotations

import json

import pytest

from varity import Varity, VarityConfig
from varity.checker import RecursiveChecker
from varity.models import CheckResult, Claim
from varity.providers.base import BaseLLMProvider
from varity.strategies.chunking import Chunk


# ---------------------------------------------------------------------------
# MockProvider
# ---------------------------------------------------------------------------

class _MultiResponseProvider(BaseLLMProvider):
    """Returns different JSON payloads in sequence, then repeats the last."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(api_key="mock", model="mock")
        self._responses = responses
        self._index = 0

    async def complete(self, prompt: str, system: str = "") -> str:
        resp = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return resp


def _decompose_payload(n: int = 2) -> str:
    claims = [
        {"text": f"Claim {i}.", "claim_type": "factual", "source_span": [0, 8]}
        for i in range(n)
    ]
    return json.dumps({"claims": claims})


def _verify_payload(verdict: str = "supported") -> str:
    return json.dumps({"verdict": verdict, "reasoning": "OK.", "confidence_delta": 0.1})


def _make_provider(n_claims: int = 2, verdict: str = "supported") -> _MultiResponseProvider:
    """Build a provider that returns decompose JSON first, then verify/cross JSONs."""
    responses = [_decompose_payload(n_claims)]
    # n_claims × (depth+1 verify steps) + n_claims cross-check steps
    for _ in range(n_claims * 10):
        responses.append(_verify_payload(verdict))
    return _MultiResponseProvider(responses)


# ===========================================================================
# RecursiveChecker
# ===========================================================================

@pytest.mark.asyncio
async def test_checker_returns_check_result() -> None:
    provider = _make_provider(n_claims=2)
    checker = RecursiveChecker(provider, VarityConfig(depth=1, strategy="quick"))
    result = await checker.run("Some LLM response text.")
    assert isinstance(result, CheckResult)
    assert result.original_response == "Some LLM response text."


@pytest.mark.asyncio
async def test_checker_claims_populated() -> None:
    provider = _make_provider(n_claims=3)
    checker = RecursiveChecker(provider, VarityConfig(depth=1, strategy="quick"))
    result = await checker.run("text")
    assert len(result.claims) == 3


@pytest.mark.asyncio
async def test_checker_empty_decompose_returns_empty_result() -> None:
    provider = _MultiResponseProvider([json.dumps({"claims": []})])
    checker = RecursiveChecker(provider)
    result = await checker.run("text")
    assert result.claims == []
    assert result.overall_confidence == 1.0
    assert result.vss_score == 1.0


@pytest.mark.asyncio
async def test_checker_supported_claims_not_flagged() -> None:
    provider = _make_provider(n_claims=2, verdict="supported")
    checker = RecursiveChecker(provider, VarityConfig(depth=1, confidence_threshold=0.3))
    result = await checker.run("text")
    assert all(not c.flagged for c in result.claims)


@pytest.mark.asyncio
async def test_checker_contradicted_claims_flagged() -> None:
    provider = _make_provider(n_claims=2, verdict="contradicted")
    checker = RecursiveChecker(provider, VarityConfig(depth=1, confidence_threshold=0.5))
    result = await checker.run("text")
    assert all(c.flagged for c in result.claims)


@pytest.mark.asyncio
async def test_checker_duration_ms_positive() -> None:
    provider = _make_provider(n_claims=1)
    checker = RecursiveChecker(provider, VarityConfig(depth=0, strategy="quick"))
    result = await checker.run("text")
    assert result.duration_ms >= 0


@pytest.mark.asyncio
async def test_checker_corrected_response_generated_when_flagged() -> None:
    responses = [_decompose_payload(1)]
    for _ in range(20):
        responses.append(_verify_payload("contradicted"))
    responses.append("Corrected response text.")
    provider = _MultiResponseProvider(responses)

    checker = RecursiveChecker(
        provider,
        VarityConfig(depth=1, confidence_threshold=0.9, strategy="quick"),
    )
    result = await checker.run("text")
    if result.flagged_claims:
        assert result.corrected_response is not None


@pytest.mark.asyncio
async def test_checker_no_correction_when_nothing_flagged() -> None:
    provider = _make_provider(n_claims=2, verdict="supported")
    checker = RecursiveChecker(
        provider, VarityConfig(depth=1, confidence_threshold=0.0, strategy="quick")
    )
    result = await checker.run("text")
    assert result.corrected_response is None


@pytest.mark.asyncio
async def test_checker_verification_chain_not_empty() -> None:
    provider = _make_provider(n_claims=2)
    checker = RecursiveChecker(provider, VarityConfig(depth=1, strategy="quick"))
    result = await checker.run("text")
    assert len(result.verification_chain) > 0


# ===========================================================================
# Varity public API
# ===========================================================================

@pytest.mark.asyncio
async def test_varity_acheck_returns_check_result() -> None:
    provider = _make_provider(n_claims=1)
    varity = Varity(provider=provider, config=VarityConfig(depth=0, strategy="quick"))
    result = await varity.acheck("Hello world.")
    assert isinstance(result, CheckResult)


def test_varity_check_sync_runs() -> None:
    """check() must run without an existing event loop."""
    provider = _make_provider(n_claims=1)
    varity = Varity(provider=provider, config=VarityConfig(depth=0, strategy="quick"))
    result = varity.check("Hello world.")
    assert isinstance(result, CheckResult)


def test_varity_default_config() -> None:
    """Varity uses VarityConfig defaults when config is omitted."""
    from varity.providers.anthropic import AnthropicProvider
    provider = AnthropicProvider(api_key="test-key")
    varity = Varity(provider=provider)
    assert varity._checker._config.depth == 2


@pytest.mark.asyncio
async def test_varity_check_raises_in_running_loop() -> None:
    """check() raises RuntimeError when called inside a running event loop."""
    import pytest
    provider = _make_provider(n_claims=1)
    varity = Varity(provider=provider, config=VarityConfig(depth=0, strategy="quick"))
    with pytest.raises(RuntimeError, match="running event loop"):
        varity.check("Hello world.")


@pytest.mark.asyncio
async def test_token_usage_populated() -> None:
    """token_usage dict should have prompt/completion/total keys after a run."""
    provider = _make_provider(n_claims=2)
    checker = RecursiveChecker(provider, VarityConfig(depth=1, strategy="quick"))
    result = await checker.run("Some response text with claims.")
    assert "prompt_tokens" in result.token_usage
    assert "completion_tokens" in result.token_usage
    assert "total_tokens" in result.token_usage
    assert result.token_usage["total_tokens"] > 0
    assert (
        result.token_usage["total_tokens"]
        == result.token_usage["prompt_tokens"] + result.token_usage["completion_tokens"]
    )


# ===========================================================================
# Long-document chunking (v0.3.0)
# ===========================================================================

@pytest.mark.asyncio
async def test_long_document_is_chunked_and_not_capped_at_max_claims() -> None:
    """A long response with a low chunk threshold decomposes per-chunk, not globally."""
    text = "\n\n".join(f"Paragraph {i} states fact {i} about the topic." for i in range(40))
    # Force chunking on this input: threshold well below its real token count.
    config = VarityConfig(
        depth=0,
        strategy="quick",
        max_claims=1,  # per-chunk cap — would cap the whole doc at 1 claim pre-v0.3
        chunk_threshold_tokens=100,
        chunk_size_tokens=50,
        chunk_overlap_tokens=5,
    )

    # One decompose-shaped response per chunk (max_claims=1 each), then plenty
    # of verify-shaped responses for whatever claims result.
    responses = [_decompose_payload(1) for _ in range(20)]
    responses += [_verify_payload("supported") for _ in range(100)]
    provider = _MultiResponseProvider(responses)

    checker = RecursiveChecker(provider, config)
    result = await checker.run(text)

    # With max_claims=1 applied per chunk instead of globally, a multi-chunk
    # document must be able to exceed the old global cap.
    assert len(result.claims) > 1
    assert len(result.section_risks) > 0


def _claim_at(text: str, start: int, end: int, risk: float = 0.0, flagged: bool = False) -> Claim:
    c = Claim(text=text, claim_type="factual", source_span=(start, end))
    c.risk = risk
    c.flagged = flagged
    return c


def test_dedupe_overlapping_claims_drops_near_identical_overlap_duplicate() -> None:
    """A claim decomposed twice from a chunk-overlap region must be merged, not double-counted."""
    kept = RecursiveChecker._dedupe_overlapping_claims(
        [
            _claim_at("Marie Curie discovered radium.", 100, 131),
            _claim_at("Marie Curie discovered radium", 102, 132),  # same sentence, 2nd chunk's call
            _claim_at("Marie Curie also discovered polonium.", 200, 238),  # distinct, no overlap
        ]
    )
    assert len(kept) == 2
    assert kept[0].text == "Marie Curie discovered radium."
    assert kept[1].text == "Marie Curie also discovered polonium."


def test_dedupe_overlapping_claims_keeps_distinct_non_overlapping_claims() -> None:
    kept = RecursiveChecker._dedupe_overlapping_claims(
        [_claim_at("Fact one.", 0, 9), _claim_at("Fact two.", 50, 59)]
    )
    assert len(kept) == 2


def test_compute_section_risks_does_not_double_count_claim_in_overlap_region() -> None:
    """A claim whose span starts inside the overlap between two chunks must
    be assigned to exactly one section, not counted toward both."""
    chunks = [
        Chunk(index=0, text="a", start=0, end=120),
        Chunk(index=1, text="b", start=100, end=220),  # overlaps chunk 0 by [100,120)
    ]
    # This claim's start (110) falls inside BOTH chunk ranges.
    overlap_claim = _claim_at("Shared claim.", 110, 125, risk=1.0, flagged=True)
    sections = RecursiveChecker._compute_section_risks(chunks, [overlap_claim])

    total_claim_ids = sections[0].claim_ids + sections[1].claim_ids
    assert total_claim_ids.count(overlap_claim.claim_id) == 1


@pytest.mark.asyncio
async def test_short_response_has_no_section_risks() -> None:
    """Short text never triggers chunking; section_risks stays empty (no behavior change)."""
    provider = _make_provider(n_claims=2)
    checker = RecursiveChecker(provider, VarityConfig(depth=1, strategy="quick"))
    result = await checker.run("Some short response text.")
    assert result.section_risks == []


@pytest.mark.asyncio
async def test_empty_response_token_usage_zero() -> None:
    """Empty response produces zero token_usage."""
    provider = _MultiResponseProvider([json.dumps({"claims": []})])
    checker = RecursiveChecker(provider)
    result = await checker.run("")
    assert result.token_usage.get("total_tokens") == 0
