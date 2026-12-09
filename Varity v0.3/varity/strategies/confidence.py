"""Confidence aggregation and Verdict Stability Score (VSS) computation."""

from __future__ import annotations

import logging

from varity.models import Claim, VerificationStep

logger = logging.getLogger(__name__)

# Baseline confidence by initial verdict
_VERDICT_PRIOR: dict[str, float] = {
    "supported": 0.75,
    "contradicted": 0.15,
    "uncertain": 0.45,
}
# Weight of each subsequent depth update
_DEPTH_UPDATE_WEIGHT = 0.25
# Weight of cross-check delta (depth == -1 steps handled separately)
_CROSS_CHECK_WEIGHT = 0.20


class ConfidenceAggregator:
    """Computes per-claim confidence scores and the Verdict Stability Score (VSS).

    Dual-signal flagging
    --------------------
    A claim is flagged when EITHER signal triggers:

    1. ``confidence < confidence_threshold``
       Catches claims the LLM consistently rates as wrong/uncertain regardless
       of how stable that verdict is.  Handles "confidently wrong" claims where
       the model never wavers but is still incorrect.

    2. ``vss < vss_threshold``
       Catches claims the LLM is *unstable* about — verdict flips across
       recursive depths signal genuine uncertainty even if the final confidence
       is moderate.

    Using both independently eliminates the blind spot of relying on either
    signal alone.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        vss_threshold: float = 0.5,
    ) -> None:
        """Initialise the aggregator.

        Args:
            confidence_threshold: Claims with confidence below this are flagged.
            vss_threshold: Claims with VSS below this are flagged (independently
                of confidence).
        """
        self._conf_threshold = confidence_threshold
        self._vss_threshold = vss_threshold

    def aggregate(
        self,
        claims: list[Claim],
        verification_chain: list[VerificationStep],
        cross_check_steps: list[VerificationStep] | None = None,
    ) -> tuple[list[Claim], float, float]:
        """Score all claims and compute overall metrics.

        Args:
            claims: Claims from the decomposition stage.
            verification_chain: All self-verify VerificationStep objects
                (depths 0..N for every claim).
            cross_check_steps: Cross-check steps (depth == -1), optional.

        Returns:
            Tuple of:
            - Updated list of claims (with confidence, vss_score, flip_count,
              flagged, and flag_reason set).
            - overall_confidence (float in [0, 1]).
            - vss_score (float in [0, 1], average across claims).
        """
        # Build lookup: claim_id → list of depth-sorted self-verify steps.
        # Keyed by claim_id, not claim_text: a long document can contain two
        # distinct claims with identical or near-identical text (a repeated
        # name or date), and keying by text would silently merge their
        # verification steps together.
        self_steps: dict[str, list[VerificationStep]] = {}
        for step in verification_chain:
            if step.depth >= 0:
                self_steps.setdefault(step.claim_id, []).append(step)
        for steps in self_steps.values():
            steps.sort(key=lambda s: s.depth)

        # Build lookup: claim_id → cross-check step
        cross_map: dict[str, VerificationStep] = {}
        for step in (cross_check_steps or []):
            cross_map[step.claim_id] = step

        updated: list[Claim] = []
        for claim in claims:
            steps = self_steps.get(claim.claim_id, [])
            cross = cross_map.get(claim.claim_id)
            scored = self._score_claim(claim, steps, cross)
            updated.append(scored)

        if not updated:
            return [], 0.0, 1.0

        overall_conf = sum(c.confidence for c in updated) / len(updated)
        overall_vss = sum(c.vss_score for c in updated) / len(updated)

        return updated, round(overall_conf, 4), round(overall_vss, 4)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_claim(
        self,
        claim: Claim,
        steps: list[VerificationStep],
        cross: VerificationStep | None,
    ) -> Claim:
        """Compute confidence, VSS, and dual-signal flag for a single claim.

        Flagging logic:
            flagged = (confidence < conf_threshold) OR (vss < vss_threshold)
            flag_reason = "confidence" | "vss" | "both" | "no_data"

        Args:
            claim: The claim to score.
            steps: Self-verify steps at depths 0..N (sorted).
            cross: Optional cross-check step (depth=-1).

        Returns:
            Claim with updated confidence, vss_score, flip_count, flagged,
            and verification_notes.
        """
        if not steps:
            return claim.model_copy(
                update={
                    "confidence": 0.35,
                    "vss_score": 0.5,
                    "flip_count": 0,
                    "flagged": True,
                    "verification_notes": "no_data: no verification steps available.",
                }
            )

        # Bayesian-style confidence update
        confidence = _VERDICT_PRIOR[steps[0].verdict]
        prev_verdict = steps[0].verdict
        flip_count = 0

        for step in steps[1:]:
            if step.verdict != prev_verdict:
                flip_count += 1
            prev_verdict = step.verdict
            confidence = _clamp(
                confidence + step.confidence_delta * _DEPTH_UPDATE_WEIGHT
            )

        # Apply cross-check nudge
        if cross is not None:
            if cross.verdict != prev_verdict:
                flip_count += 1
            confidence = _clamp(
                confidence + cross.confidence_delta * _CROSS_CHECK_WEIGHT
            )

        # VSS: 1 - (flips / max_possible_flips)
        max_flips = len(steps) - 1 + (1 if cross else 0)
        vss = 1.0 - (flip_count / max_flips) if max_flips > 0 else 1.0

        # Penalise confidence proportionally to instability
        confidence = _clamp(confidence * (0.5 + 0.5 * vss))

        # ------------------------------------------------------------------
        # Dual-signal flagging
        # ------------------------------------------------------------------
        conf_triggered = confidence < self._conf_threshold
        vss_triggered = vss < self._vss_threshold

        flagged = conf_triggered or vss_triggered

        if conf_triggered and vss_triggered:
            flag_reason = "both"
        elif conf_triggered:
            flag_reason = "confidence"
        elif vss_triggered:
            flag_reason = "vss"
        else:
            flag_reason = ""

        notes_parts = [
            f"depth={len(steps) - 1}",
            f"flips={flip_count}",
            f"vss={vss:.2f}",
        ]
        if cross:
            notes_parts.append(f"cross={cross.verdict}")
        if flag_reason:
            notes_parts.append(f"flag={flag_reason}")

        return claim.model_copy(
            update={
                "confidence": round(confidence, 4),
                "vss_score": round(vss, 4),
                "flip_count": flip_count,
                "flagged": flagged,
                "verification_notes": ", ".join(notes_parts),
            }
        )


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
