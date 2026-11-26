"""RecursiveChecker: main pipeline orchestrator for Varity."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging

from varity.exceptions import DecompositionError, QuotaExceededError
from varity.models import CheckResult, Claim, SectionRisk, VarityConfig, VerificationStep
from varity.prompts import (
    CORRECT_SYSTEM,
    CORRECT_USER,
    CROSS_CHECK_SYSTEM,
    CROSS_CHECK_USER,
    DECOMPOSE_SYSTEM,
    DECOMPOSE_USER,
    VERIFY_SYSTEM,
    VERIFY_USER,
)
from varity.providers.base import BaseLLMProvider
from varity.strategies.chunking import Chunk, chunk_text, should_chunk
from varity.strategies.claim_decompose import ClaimDecomposer
from varity.strategies.confidence import ConfidenceAggregator
from varity.strategies.cross_check import CrossChecker
from varity.strategies.response_risk import response_risk, review_queue
from varity.strategies.self_verify import SelfVerifier
from varity.utils import count_tokens, now_ms

logger = logging.getLogger(__name__)


class RecursiveChecker:
    """Orchestrates the full five-stage Varity verification pipeline.

    Stages (run in order):
    1. :class:`~varity.strategies.claim_decompose.ClaimDecomposer`
    2. :class:`~varity.strategies.self_verify.SelfVerifier`
    3. :class:`~varity.strategies.cross_check.CrossChecker`
    4. :class:`~varity.strategies.confidence.ConfidenceAggregator`
    5. Correction generator (inline, uses the provider)

    Responses at or below ``config.chunk_threshold_tokens`` run Stage 1 as a
    single decomposition call, identically to pre-0.3.0 behavior. Longer
    responses are split by :mod:`varity.strategies.chunking` and decomposed
    per chunk instead, so ``max_claims`` caps coverage per chunk rather than
    silently truncating the whole document. ``CheckResult.section_risks``
    is populated only in the chunked case.
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        config: VarityConfig | None = None,
        cross_provider: BaseLLMProvider | None = None,
    ) -> None:
        """Initialise the checker with a provider and optional config.

        Args:
            provider: LLM provider used for all pipeline stages.
            config: Optional :class:`~varity.models.VarityConfig`; defaults
                are used when omitted.
            cross_provider: Optional second provider for the cross-check stage.
                A different model gives a genuinely independent vote; the same
                model re-asked mostly repeats its own verdict.
        """
        self._provider = provider
        self._config = config or VarityConfig()
        self._decomposer = ClaimDecomposer(
            provider=provider,
            max_claims=self._config.max_claims,
        )
        self._verifier = SelfVerifier(
            provider=provider,
            depth=self._config.effective_depth,
        )
        self._cross_checker = CrossChecker(provider=cross_provider or provider)
        self._aggregator = ConfidenceAggregator(
            confidence_threshold=self._config.confidence_threshold,
            vss_threshold=self._config.vss_threshold,
        )

    async def run(self, response: str) -> CheckResult:
        """Execute the full verification pipeline on *response*.

        Graceful degradation: each stage that fails is logged and skipped;
        the pipeline always returns a :class:`~varity.models.CheckResult`.

        Args:
            response: The LLM response text to verify.

        Returns:
            :class:`~varity.models.CheckResult` with scores and optional
            corrected response.
        """
        start_ms = now_ms()

        # ------------------------------------------------------------------
        # Stage 1 — Decompose
        # ------------------------------------------------------------------
        chunks: list[Chunk] = []
        try:
            if should_chunk(response, self._config.chunk_threshold_tokens, self._provider.model):
                chunks = chunk_text(
                    response,
                    self._config.chunk_size_tokens,
                    self._config.chunk_overlap_tokens,
                    self._provider.model,
                )
                claims = await self._decompose_chunks(chunks)
            else:
                claims = await self._decomposer.decompose(response)
        except QuotaExceededError:
            raise
        except DecompositionError as exc:
            logger.error("Stage 1 (decompose) failed: %s", exc)
            claims = []

        logger.debug(
            "Stage 1 complete: %d claims across %d chunk(s)", len(claims), len(chunks) or 1
        )

        if not claims:
            return self._empty_result(response, now_ms() - start_ms)

        # ------------------------------------------------------------------
        # Stage 2 — Self-verify (parallel per claim)
        # ------------------------------------------------------------------
        try:
            claims, verification_chain = await self._verifier.verify_all(claims)
        except QuotaExceededError:
            raise
        except Exception as exc:
            logger.error("Stage 2 (self-verify) failed: %s", exc)
            verification_chain = []

        logger.debug("Stage 2 complete: %d verification steps", len(verification_chain))

        # ------------------------------------------------------------------
        # Stage 3 — Cross-check (parallel per claim)
        # ------------------------------------------------------------------
        try:
            claims, cross_steps = await self._cross_checker.check_all(claims)
        except QuotaExceededError:
            raise
        except Exception as exc:
            logger.error("Stage 3 (cross-check) failed: %s", exc)
            cross_steps = []


        logger.debug("Stage 3 complete: %d cross-check steps", len(cross_steps))

        # ------------------------------------------------------------------
        # Stage 4 — Aggregate confidence + VSS
        # ------------------------------------------------------------------
        try:
            claims, overall_confidence, vss_score = self._aggregator.aggregate(
                claims=claims,
                verification_chain=verification_chain,
                cross_check_steps=cross_steps,
            )
        except Exception as exc:
            logger.error("Stage 4 (confidence) failed: %s", exc)
            overall_confidence = 0.5
            vss_score = 0.5

        try:
            claims, resp_risk = response_risk(claims, list(verification_chain) + list(cross_steps))
        except Exception as exc:
            logger.error("Response-risk stage failed: %s", exc)
            resp_risk = 0.0
        threshold = self._config.response_threshold
        resp_flagged = None if threshold is None else resp_risk >= threshold
        flagged = [c for c in claims if c.flagged]

        section_risks = self._compute_section_risks(chunks, claims) if chunks else []
        logger.debug(
            "Stage 4 complete: overall_confidence=%.3f vss=%.3f flagged=%d",
            overall_confidence,
            vss_score,
            len(flagged),
        )

        # ------------------------------------------------------------------
        # Stage 5 — Correction generator
        # ------------------------------------------------------------------
        corrected_response: str | None = None
        if flagged:
            try:
                corrected_response = await self._generate_correction(response, flagged)
            except Exception as exc:
                logger.warning("Stage 5 (correction) failed: %s", exc)

        all_steps = list(verification_chain) + list(cross_steps)
        token_usage = self._estimate_token_usage(
            response=response,
            claims=claims,
            verification_chain=all_steps,
            corrected_response=corrected_response,
        )

        return CheckResult(
            original_response=response,
            claims=claims,
            flagged_claims=flagged,
            overall_confidence=overall_confidence,
            vss_score=vss_score,
            corrected_response=corrected_response,
            verification_chain=all_steps,
            token_usage=token_usage,
            duration_ms=now_ms() - start_ms,
            response_risk=round(resp_risk, 4),
            response_flagged=resp_flagged,
            review_queue=review_queue(claims),
            section_risks=section_risks,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _decompose_chunks(self, chunks: list[Chunk]) -> list[Claim]:
        """Decompose each chunk of a long response in parallel and concatenate the results.

        Unlike a single whole-document decomposition, ``max_claims`` applies
        per chunk here, so a long document's claim coverage is no longer
        silently capped at one global ceiling.

        Args:
            chunks: Chunks produced by :func:`~varity.strategies.chunking.chunk_text`.

        Returns:
            Flat list of :class:`~varity.models.Claim` across all chunks, with
            ``source_span`` already shifted into document coordinates.
        """
        results = await asyncio.gather(
            *(self._decomposer.decompose_chunk(c.text, c.start) for c in chunks),
            return_exceptions=True,
        )
        claims: list[Claim] = []
        for chunk, result in zip(chunks, results):
            if isinstance(result, BaseException):
                logger.warning("Chunk %d decomposition failed — %s", chunk.index, result)
                continue
            claims.extend(result)
        return self._dedupe_overlapping_claims(claims)

    @staticmethod
    def _dedupe_overlapping_claims(claims: list[Claim]) -> list[Claim]:
        """Drop near-duplicate claims decomposed twice from chunk overlap regions.

        Consecutive chunks deliberately overlap (``chunking.chunk_text``) so a
        claim straddling a boundary is never cut in half. That means a claim
        whose sentence sits inside the shared region gets decomposed once per
        chunk that covers it — two ``Claim``s with distinct ``claim_id``s, near-
        identical text, and overlapping ``source_span``s. Left unmerged, that
        single real-world claim is double-counted in every downstream mean
        (confidence, VSS, response_risk) and in two sections' risk at once.

        Claims are kept in source order; among a group of overlapping,
        near-identical claims, the first one encountered is kept.
        """
        kept: list[Claim] = []
        for claim in sorted(claims, key=lambda c: c.source_span[0]):
            normalized = " ".join(claim.text.lower().split())
            is_duplicate = False
            for existing in kept:
                spans_overlap = (
                    claim.source_span[0] < existing.source_span[1]
                    and claim.source_span[1] > existing.source_span[0]
                )
                if not spans_overlap:
                    continue
                existing_normalized = " ".join(existing.text.lower().split())
                similarity = difflib.SequenceMatcher(None, normalized, existing_normalized).ratio()
                if similarity >= 0.85:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(claim)
        return kept

    @staticmethod
    def _compute_section_risks(chunks: list[Chunk], claims: list[Claim]) -> list[SectionRisk]:
        """Group already-scored claims by the chunk their source_span falls in.

        Args:
            chunks: Chunks the response was split into.
            claims: Claims after Stage 4 scoring (``risk`` and ``flagged`` set).

        Returns:
            One :class:`~varity.models.SectionRisk` per chunk, mean claim risk
            and OR-of-flags for that chunk. Chunks with no claims get risk 0.0.

        Note:
            Chunks overlap by design (``chunking.chunk_text``), so a claim's
            start can fall inside two consecutive chunks' ranges. Each claim
            is assigned to exactly one section — the latest chunk whose start
            is at or before the claim's start — so it is never double-counted
            across two sections' risk means.
        """
        sorted_chunks = sorted(chunks, key=lambda c: c.start)
        owner: dict[int, list[Claim]] = {chunk.index: [] for chunk in chunks}
        for claim in claims:
            pos = claim.source_span[0]
            owning = sorted_chunks[0]
            for chunk in sorted_chunks:
                if chunk.start <= pos:
                    owning = chunk
                else:
                    break
            owner[owning.index].append(claim)

        sections: list[SectionRisk] = []
        for chunk in chunks:
            in_chunk = owner[chunk.index]
            risk = sum(c.risk for c in in_chunk) / len(in_chunk) if in_chunk else 0.0
            sections.append(
                SectionRisk(
                    chunk_index=chunk.index,
                    char_range=(chunk.start, chunk.end),
                    risk=round(risk, 4),
                    claim_ids=[c.claim_id for c in in_chunk],
                    flagged=any(c.flagged for c in in_chunk),
                )
            )
        return sections

    async def _generate_correction(
        self, original_response: str, flagged_claims: list[Claim]
    ) -> str:
        """Ask the LLM to rewrite *original_response* correcting flagged claims.

        Args:
            original_response: The original LLM response text.
            flagged_claims: Claims that were flagged as uncertain/contradicted.

        Returns:
            Corrected response string.

        Raises:
            Exception: Propagated from the provider on network failure.
        """
        flagged_str = "\n".join(
            f"- [{c.claim_type}] {c.text} (confidence={c.confidence:.2f}, vss={c.vss_score:.2f})"
            for c in flagged_claims
        )
        prompt = CORRECT_USER.format(
            original_response=original_response,
            flagged_claims=flagged_str,
        )
        return await self._provider.complete(prompt, system=CORRECT_SYSTEM)

    def _estimate_token_usage(
        self,
        response: str,
        claims: list[Claim],
        verification_chain: list[VerificationStep],
        corrected_response: str | None,
    ) -> dict[str, int]:
        """Estimate token usage across all pipeline stages.

        Uses tiktoken to count tokens from reconstructed prompts and known
        completion text.  This is an estimate — actual billed tokens may differ
        slightly depending on provider-side formatting.

        Args:
            response: Original LLM response text.
            claims: Decomposed claims.
            verification_chain: All VerificationStep objects (self-verify + cross-check).
            corrected_response: Generated correction, or None.

        Returns:
            Dict with ``prompt_tokens``, ``completion_tokens``, ``total_tokens``.
        """
        model = self._provider.model
        prompt_tokens = 0
        completion_tokens = 0

        # Stage 1 — Decompose
        decompose_prompt = DECOMPOSE_USER.format(
            max_claims=self._config.max_claims, response=response
        )
        prompt_tokens += count_tokens(DECOMPOSE_SYSTEM + decompose_prompt, model)
        claims_json = json.dumps(
            [{"text": c.text, "claim_type": c.claim_type} for c in claims]
        )
        completion_tokens += count_tokens(claims_json, model)

        # Stage 2 — Self-verify (depth >= 0)
        for step in verification_chain:
            if step.depth >= 0:
                verify_prompt = VERIFY_USER.format(
                    depth=step.depth,
                    claim_text=step.claim_text,
                    previous_verdicts="",
                )
                prompt_tokens += count_tokens(VERIFY_SYSTEM + verify_prompt, model)
                completion_tokens += count_tokens(step.reasoning, model)

        # Stage 3 — Cross-check (depth == -1)
        for step in verification_chain:
            if step.depth == -1:
                cross_prompt = CROSS_CHECK_USER.format(claim_text=step.claim_text)
                prompt_tokens += count_tokens(CROSS_CHECK_SYSTEM + cross_prompt, model)
                completion_tokens += count_tokens(step.reasoning, model)

        # Stage 5 — Correction
        if corrected_response:
            correct_prompt = CORRECT_USER.format(
                original_response=response,
                flagged_claims="",
            )
            prompt_tokens += count_tokens(CORRECT_SYSTEM + correct_prompt, model)
            completion_tokens += count_tokens(corrected_response, model)

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    @staticmethod
    def _empty_result(response: str, duration_ms: int) -> CheckResult:
        """Return an empty CheckResult when decomposition produced no claims.

        Args:
            response: The original response text.
            duration_ms: Elapsed time in milliseconds.

        Returns:
            :class:`~varity.models.CheckResult` with zero claims.
        """
        return CheckResult(
            original_response=response,
            claims=[],
            flagged_claims=[],
            overall_confidence=1.0,
            vss_score=1.0,
            corrected_response=None,
            verification_chain=[],
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            duration_ms=duration_ms,
        )
