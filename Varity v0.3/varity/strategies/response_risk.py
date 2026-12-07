"""Response-level risk: the fraction of claims that independent verifiers do not support.

Why this replaces "flag the response if any claim is flagged": measured on long-form passages (about 17 claims each),
the any-flag rule flagged 80-98% of correct passages, and its false-flag rate grows with the number of claims checked
(roughly 1 - (1 - p)^n). The *fraction* of claims flagged does not depend on length, and with a threshold calibrated on
labelled examples it cut false flags to about 25% (see ``benchmark_v0.2.1/``).
"""

from __future__ import annotations

from varity.models import Claim, VerificationStep


def claim_votes(steps: list[VerificationStep]) -> list[bool]:
    """Unsupported votes for one claim: the first self-verify verdict plus the cross-check verdict, if any.

    Only the depth-0 verdict and the cross-check (depth -1) are used. Deeper re-examinations see the earlier verdict
    and are not independent, and measured re-asks of the same model agree 81-95% of the time.

    Args:
        steps: All verification steps recorded for a single claim.

    Returns:
        One boolean per vote, True when the verifier did not return ``supported``.
    """
    votes = [s.verdict != "supported" for s in steps if s.depth in (0, -1)]
    return votes


def claim_risk(steps: list[VerificationStep]) -> float | None:
    """Share of unsupported votes for a claim, or None when the claim has no usable vote."""
    votes = claim_votes(steps)
    return sum(votes) / len(votes) if votes else None


def response_risk(claims: list[Claim], steps: list[VerificationStep]) -> tuple[list[Claim], float]:
    """Score every claim and the response as the mean claim risk.

    Args:
        claims: Claims from the decomposition stage.
        steps: All verification steps (self-verify and cross-check) for the response.

    Returns:
        Tuple of (claims with ``risk`` set, response risk in [0, 1]). Claims without any vote keep ``risk=0.0`` and are
        excluded from the mean. The response risk is 0.0 when no claim has a vote.
    """
    # Keyed by claim_id, not claim_text — see confidence.py for why text is
    # not a safe join key once documents can contain repeated phrasing.
    by_claim: dict[str, list[VerificationStep]] = {}
    for step in steps:
        by_claim.setdefault(step.claim_id, []).append(step)
    scored: list[Claim] = []
    risks: list[float] = []
    for claim in claims:
        r = claim_risk(by_claim.get(claim.claim_id, []))
        if r is None:
            scored.append(claim)
            continue
        risks.append(r)
        scored.append(claim.model_copy(update={"risk": round(r, 4)}))
    return scored, (sum(risks) / len(risks) if risks else 0.0)


def review_queue(claims: list[Claim]) -> list[Claim]:
    """Claims a human should look at first: highest risk first, then lowest confidence. Zero-risk claims are omitted."""
    risky = [c for c in claims if c.risk > 0]
    return sorted(risky, key=lambda c: (-c.risk, c.confidence))


def calibrate_threshold(risks: list[float], is_bad: list[bool]) -> float:
    """Pick the response-risk threshold that maximises Youden's J (recall minus false-flag rate) on labelled data.

    Thresholds are model-specific (a stricter or more talkative verifier flags more claims), so calibrate on a few dozen
    labelled responses from the model you actually use.

    Args:
        risks: Response risk per labelled response.
        is_bad: True where the response contains a hallucination.

    Returns:
        The threshold; a response is flagged when ``risk >= threshold``.

    Raises:
        ValueError: If the inputs differ in length or one class is missing.
    """
    if len(risks) != len(is_bad):
        raise ValueError("risks and is_bad must have the same length")
    pos = [r for r, b in zip(risks, is_bad) if b]
    neg = [r for r, b in zip(risks, is_bad) if not b]
    if not pos or not neg:
        raise ValueError("calibration needs at least one hallucinated and one correct response")
    best_j, best_t = float("-inf"), 0.0
    for t in sorted(set(risks)):
        j = sum(r >= t for r in pos) / len(pos) - sum(r >= t for r in neg) / len(neg)
        if j > best_j:
            best_j, best_t = j, t
    return best_t
