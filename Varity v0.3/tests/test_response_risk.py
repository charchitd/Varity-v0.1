"""Tests for the v0.2.1 response-level risk rule (mock providers only)."""

from __future__ import annotations

import json

import pytest

import varity
from varity import VarityConfig
from varity.checker import RecursiveChecker
from varity.models import Claim, VerificationStep
from varity.providers.base import BaseLLMProvider
from varity.strategies.response_risk import (
    calibrate_threshold,
    claim_risk,
    response_risk,
    review_queue,
)


def _claim(text: str, confidence: float = 0.5) -> Claim:
    return Claim(text=text, claim_type="factual", source_span=(0, 1), confidence=confidence)


def _step(claim: Claim, depth: int, verdict: str) -> VerificationStep:
    return VerificationStep(
        claim_id=claim.claim_id, depth=depth, claim_text=claim.text, verdict=verdict, reasoning=""  # type: ignore[arg-type]
    )


def test_version_bumped() -> None:
    assert varity.__version__ == "0.3.0"


def test_claim_risk_uses_depth0_and_cross_only() -> None:
    c = _claim("a")
    steps = [_step(c, 0, "supported"), _step(c, 1, "contradicted"), _step(c, 2, "contradicted")]
    assert claim_risk(steps) == 0.0  # deeper steps are not independent votes
    assert claim_risk(steps + [_step(c, -1, "uncertain")]) == 0.5
    assert claim_risk([]) is None


def test_response_risk_is_fraction_and_length_stable() -> None:
    def build(n: int, bad: int) -> float:
        claims = [_claim(f"c{i}") for i in range(n)]
        steps = [_step(claims[i], 0, "contradicted" if i < bad else "supported") for i in range(n)]
        return response_risk(claims, steps)[1]

    assert build(5, 1) == pytest.approx(build(20, 4))  # same 20% at any length
    assert build(10, 0) == 0.0


def test_response_risk_skips_unscored_claims() -> None:
    claim_a, claim_b = _claim("a"), _claim("b")
    claims = [claim_a, claim_b]
    scored, risk = response_risk(claims, [_step(claim_a, 0, "contradicted")])
    assert risk == 1.0 and scored[0].risk == 1.0 and scored[1].risk == 0.0
    assert response_risk(claims, [])[1] == 0.0


def test_response_risk_distinguishes_claims_with_identical_text() -> None:
    """Regression test: claims sharing text must not have their votes merged."""
    claim_a = _claim("duplicate text")
    claim_b = _claim("duplicate text")
    assert claim_a.claim_id != claim_b.claim_id
    steps = [_step(claim_a, 0, "contradicted"), _step(claim_b, 0, "supported")]
    scored, risk = response_risk([claim_a, claim_b], steps)
    by_id = {c.claim_id: c for c in scored}
    assert by_id[claim_a.claim_id].risk == 1.0
    assert by_id[claim_b.claim_id].risk == 0.0
    assert risk == pytest.approx(0.5)


def test_review_queue_orders_by_risk_then_confidence() -> None:
    cs = [_claim("lo", 0.9).model_copy(update={"risk": 0.5}), _claim("hi", 0.8).model_copy(update={"risk": 1.0}),
          _claim("tie", 0.2).model_copy(update={"risk": 0.5}), _claim("ok").model_copy(update={"risk": 0.0})]
    assert [c.text for c in review_queue(cs)] == ["hi", "tie", "lo"]


def test_calibrate_threshold_separates_and_validates() -> None:
    risks = [0.05, 0.1, 0.15, 0.2, 0.5, 0.6, 0.7, 0.8]
    bad = [False] * 4 + [True] * 4
    assert calibrate_threshold(risks, bad) == 0.5
    with pytest.raises(ValueError):
        calibrate_threshold([0.1, 0.2], [True, True])
    with pytest.raises(ValueError):
        calibrate_threshold([0.1], [True, False])


class _Provider(BaseLLMProvider):
    def __init__(self, verdict: str, n_claims: int = 4) -> None:
        super().__init__(api_key="mock", model="mock")
        self._verdict = verdict
        self._n = n_claims

    async def complete(self, prompt: str, system: str = "") -> str:
        if "atomic" in prompt.lower() or "claims" in prompt.lower() and "verdict" not in prompt.lower():
            claims = [{"text": f"Claim {i}.", "claim_type": "factual", "source_span": [0, 8]} for i in range(self._n)]
            return json.dumps({"claims": claims})
        return json.dumps({"verdict": self._verdict, "reasoning": "r", "confidence_delta": 0.0})


@pytest.mark.asyncio
async def test_checker_response_risk_and_threshold() -> None:
    cfg = VarityConfig(depth=1, strategy="quick", response_threshold=0.5)
    res = await RecursiveChecker(_Provider("supported"), cfg).run("text")
    assert res.response_risk == 0.0 and res.response_flagged is False
    cfg_bad = VarityConfig(depth=1, strategy="quick", response_threshold=0.5)
    res_bad = await RecursiveChecker(_Provider("contradicted"), cfg_bad).run("text")
    assert res_bad.response_risk == 1.0 and res_bad.response_flagged is True and res_bad.review_queue


@pytest.mark.asyncio
async def test_uncalibrated_default_gives_no_binary_verdict_and_cross_provider_is_used() -> None:
    main, cross = _Provider("supported"), _Provider("contradicted")
    res = await RecursiveChecker(main, VarityConfig(depth=1, strategy="quick"), cross_provider=cross).run("text")
    assert res.response_flagged is None
    assert res.response_risk == pytest.approx(0.5)  # self says supported, independent cross-check says contradicted
