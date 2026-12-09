"""Pydantic v2 data models for Varity."""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field


def _new_claim_id() -> str:
    return uuid.uuid4().hex


class Claim(BaseModel):
    """A single atomic claim extracted from an LLM response."""

    claim_id: str = Field(default_factory=_new_claim_id)
    text: str
    claim_type: Literal["factual", "temporal", "numerical", "causal", "opinion"]
    source_span: tuple[int, int]
    confidence: float = 0.0
    flagged: bool = False
    verification_notes: str = ""
    vss_score: float = Field(default=1.0, ge=0.0, le=1.0)
    flip_count: int = 0
    risk: float = Field(default=0.0, ge=0.0, le=1.0)


class VerificationStep(BaseModel):
    """A single step in the recursive verification chain.

    ``claim_id`` is the join key back to the :class:`Claim` this step belongs
    to. ``claim_text`` is kept for display/logging only — two distinct claims
    in a long document can share identical or near-identical text (a repeated
    name or date), so text must never be used to join steps back to claims.
    """

    claim_id: str = ""
    depth: int
    claim_text: str
    verdict: Literal["supported", "contradicted", "uncertain"]
    reasoning: str
    confidence_delta: float = Field(default=0.0, ge=-1.0, le=1.0)


class SectionRisk(BaseModel):
    """Risk summary for one chunk of a long document.

    Empty on responses short enough that chunking never ran (see
    :mod:`varity.strategies.chunking`), so this has no effect on the existing
    short-text behavior.
    """

    chunk_index: int
    char_range: tuple[int, int]
    risk: float = Field(default=0.0, ge=0.0, le=1.0)
    claim_ids: list[str] = Field(default_factory=list)
    flagged: bool = False


class CheckResult(BaseModel):
    """The full output of a Varity check run."""

    original_response: str
    claims: list[Claim]
    flagged_claims: list[Claim]
    overall_confidence: float = Field(ge=0.0, le=1.0)
    vss_score: float = Field(ge=0.0, le=1.0)
    corrected_response: Optional[str] = None
    verification_chain: list[VerificationStep]
    token_usage: dict[str, int] = Field(default_factory=dict)
    duration_ms: int
    response_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    response_flagged: Optional[bool] = None
    review_queue: list[Claim] = Field(default_factory=list)
    section_risks: list[SectionRisk] = Field(default_factory=list)


class VarityConfig(BaseModel):
    """Configuration for a Varity check run."""

    depth: int = Field(default=2, ge=0, le=5)
    strategy: Literal["quick", "full", "paranoid"] = "full"
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vss_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_claims: int = Field(default=20, ge=1, le=100)
    timeout: int = Field(default=30, ge=5, le=300)
    response_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # ------------------------------------------------------------------
    # Long-document chunking (v0.3.0)
    # ------------------------------------------------------------------
    # Responses at or below chunk_threshold_tokens run exactly as before
    # (single decomposition call, max_claims is a global cap). Above the
    # threshold, the response is split into overlapping chunks and
    # max_claims becomes a *per-chunk* cap instead of a global one — this
    # is what removes the silent claim-truncation on long documents.
    chunk_threshold_tokens: int = Field(default=800, ge=100, le=10_000)
    chunk_size_tokens: int = Field(default=500, ge=50, le=5_000)
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=1_000)

    @property
    def effective_depth(self) -> int:
        """Map strategy to verification depth."""
        overrides = {"quick": 1, "full": self.depth, "paranoid": max(self.depth, 4)}
        return overrides[self.strategy]
