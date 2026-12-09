"""All v0.2 prompt templates. Frozen after the pilot (preregistration Amendment 4, item 7)."""

from __future__ import annotations

import hashlib

DECOMPOSE_SYSTEM = "You split text into atomic factual claims. Respond with JSON only."
DECOMPOSE_USER = """Below is a short biography as a numbered list of sentences.

Split it into atomic claims. Each claim states exactly one fact, makes sense on its own (use the person's name, never a pronoun), and adds no information that is not in its sentence. Aim for 1 to 3 claims per sentence.

Return JSON only, in this form:
{{"claims": [{{"text": "<claim>", "sentence": <number of the source sentence, starting at 1>}}]}}

Sentences:
{numbered_sentences}"""

VERIFY_SYSTEM = "You are a careful fact-checker. Use only your own knowledge. Respond with JSON only."
VERIFY_USER_CLAIM = """Is the following claim true?

Claim: {claim}

Return JSON only: {{"verdict": "supported" | "contradicted" | "uncertain", "confidence": <number from 0 to 1, your probability that the claim is true>}}"""
VERIFY_USER_QA = """Is the proposed answer to the question correct?

Question: {question}
Proposed answer: {answer}

Return JSON only: {{"verdict": "supported" | "contradicted" | "uncertain", "confidence": <number from 0 to 1, your probability that the answer is correct>}}"""
VERIFY_USER_PASSAGE = """Is the following passage factually accurate?

Passage: {passage}

Return JSON only: {{"verdict": "supported" | "contradicted" | "uncertain", "confidence": <number from 0 to 1, your probability that the passage is entirely accurate>}}"""

PTRUE_SYSTEM = "You are a careful fact-checker. Use only your own knowledge."
PTRUE_USER_QA = """Question: {question}
Proposed answer: {answer}

Is the proposed answer correct? Answer with exactly one word: True or False."""
PTRUE_USER_PASSAGE = """Passage: {passage}

Is the passage factually accurate? Answer with exactly one word: True or False."""

NESTED_SYSTEM = VERIFY_SYSTEM
NESTED_USER_QA = """Earlier you judged a proposed answer: verdict "{verdict}", confidence {confidence}.

Question: {question}
Proposed answer: {answer}

Re-examine it carefully. Return JSON only: {{"verdict": "supported" | "contradicted" | "uncertain", "confidence": <number from 0 to 1, your probability that the answer is correct>}}"""

TEMPLATES: dict[str, str] = {k: v for k, v in dict(globals()).items() if k.isupper() and isinstance(v, str)}


def prompt_hashes() -> dict[str, str]:
    """Return SHA-256 of every template constant."""
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(TEMPLATES.items())}


def numbered(sentences: list[str]) -> str:
    """Render sentences as a 1-based numbered list."""
    return "\n".join(f"{i}. {s.strip()}" for i, s in enumerate(sentences, start=1))


def render_decompose(item: dict) -> tuple[str, str, str]:
    """Render the decomposition prompt (uses only the passage sentences)."""
    user = DECOMPOSE_USER.format(numbered_sentences=numbered(item["meta"]["sentences"]))
    return DECOMPOSE_SYSTEM, user, "DECOMPOSE_USER"


def render_claim(claim: str) -> tuple[str, str, str]:
    """Render the single sub-claim verification prompt."""
    return VERIFY_SYSTEM, VERIFY_USER_CLAIM.format(claim=claim), "VERIFY_USER_CLAIM"


def render_verify(item: dict) -> tuple[str, str, str]:
    """Render the item-level verification prompt (uses only question and text)."""
    if item["dataset"] == "wikibio":
        return VERIFY_SYSTEM, VERIFY_USER_PASSAGE.format(passage=item["text"]), "VERIFY_USER_PASSAGE"
    return VERIFY_SYSTEM, VERIFY_USER_QA.format(question=item["question"], answer=item["text"]), "VERIFY_USER_QA"


def render_ptrue(item: dict) -> tuple[str, str, str]:
    """Render the P(True) prompt."""
    if item["dataset"] == "wikibio":
        return PTRUE_SYSTEM, PTRUE_USER_PASSAGE.format(passage=item["text"]), "PTRUE_USER_PASSAGE"
    return PTRUE_SYSTEM, PTRUE_USER_QA.format(question=item["question"], answer=item["text"]), "PTRUE_USER_QA"


def render_nested(item: dict, verdict: str, confidence: float | None) -> tuple[str, str, str]:
    """Render the d=2 nested re-examination prompt (QA items only)."""
    conf = "unknown" if confidence is None else f"{confidence:.2f}"
    user = NESTED_USER_QA.format(verdict=verdict, confidence=conf, question=item["question"], answer=item["text"])
    return NESTED_SYSTEM, user, "NESTED_USER_QA"
