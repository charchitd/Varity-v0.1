"""Parsing and scoring primitives. Pure functions, no I/O."""

from __future__ import annotations

import json
import math
import re
from collections import Counter

import numpy as np
from scipy.stats import rankdata

VERDICTS = ("supported", "contradicted", "uncertain")


def _json_object(text: str) -> object | None:
    m = re.search(r"\{.*\}", text.strip(), re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def parse_verdict(text: str) -> dict | None:
    """Parse a verifier reply; None if the verdict is missing or invalid. Missing confidence becomes None."""
    obj = _json_object(text)
    if not isinstance(obj, dict):
        return None
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        return None
    try:
        conf: float | None = min(1.0, max(0.0, float(obj.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    return {"verdict": verdict, "confidence": conf}


def parse_decomposition(text: str, n_sentences: int) -> list[dict] | None:
    """Parse decomposition JSON into claims with a validity flag on the 1-based sentence index.

    Exact duplicate claim texts are dropped. Returns None if the JSON or the claims list is unusable.
    """
    obj = _json_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        return None
    out: list[dict] = []
    seen: set[str] = set()
    for c in obj["claims"]:
        if not isinstance(c, dict) or not isinstance(c.get("text"), str) or not c["text"].strip():
            continue
        t = c["text"].strip()
        if t in seen:
            continue
        seen.add(t)
        s = c.get("sentence")
        valid = isinstance(s, int) and not isinstance(s, bool) and 1 <= s <= n_sentences
        out.append({"text": t, "sentence": s if valid else None, "valid": bool(valid)})
    return out or None


def ptrue_from_logprobs(top: list[dict] | None) -> float | None:
    """P(True) normalised over the True/False tokens; None if neither token is present."""
    if not top:
        return None
    lp: dict[str, float] = {}
    for e in top:
        tok = str(e.get("token", "")).strip().lower()
        if tok in ("true", "false"):
            lp[tok] = max(lp.get(tok, -1e9), float(e["logprob"]))
    if not lp:
        return None
    t, f = math.exp(lp.get("true", -1e9)), math.exp(lp.get("false", -1e9))
    return t / (t + f)


def vss_stats(verdicts: list[str]) -> dict:
    """VSS (modal share), 5-verdict entropy score and support rate. Modal ties resolve to the non-supported verdict."""
    n = len(verdicts)
    counts = Counter(verdicts)
    top = max(counts.values())
    modal_set = [v for v, c in counts.items() if c == top]
    modal = next((v for v in modal_set if v != "supported"), modal_set[0])
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {"vss": top / n, "modal": modal, "entropy": ent,
            "score": ent + 2.0 * (modal != "supported"), "n_supported": counts["supported"],
            "sc_yn": 1.0 - counts["supported"] / n}


def vss_decision(stats: dict) -> bool:
    """Flagged hallucinated iff modal verdict is not supported or VSS < 0.6."""
    return stats["modal"] != "supported" or stats["vss"] < 0.6


def flag_subclaim(verdict: str) -> bool:
    """A sub-claim is flagged iff its verdict is not 'supported'."""
    return verdict != "supported"


def flag_hard(verdict: str) -> bool:
    """Secondary flag definition: only an explicit 'contradicted' verdict flags (uncertain does not)."""
    return verdict == "contradicted"


def rule_any(flags: list[bool]) -> bool:
    return any(flags)


def rule_prop(flags: list[bool], tau: float) -> bool:
    return sum(flags) / len(flags) >= tau


def rule_mean(confs: list[float], theta: float = 0.5) -> bool:
    return float(np.mean(confs)) < theta


def f1_at_k(flags: list[bool], k: int = 5) -> float:
    """SAFE-style F1@K from supported (not flagged) and not-supported counts."""
    s = sum(1 for f in flags if not f)
    nf = len(flags) - s
    if s + nf == 0:
        return 0.0
    p = s / (s + nf)
    r = min(s / k, 1.0)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def rule_f1k(flags: list[bool], k: int = 5, thr: float = 0.8) -> bool:
    return f1_at_k(flags, k) < thr


def auroc(pos: list[float], neg: list[float]) -> float:
    """Tie-aware AUROC (ties count 0.5); higher score should mean positive (hallucinated)."""
    r = rankdata(list(pos) + list(neg))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tie_fraction(pos: list[float], neg: list[float]) -> float:
    """Fraction of positive-negative pairs with exactly equal scores."""
    p, q = np.asarray(pos), np.asarray(neg)
    return float(np.mean(p[:, None] == q[None, :]))


def tercile_edges(ns: list[int]) -> list[int]:
    """Upper edges of the first two bins (bin 1: n <= e1, bin 2: e1 < n <= e2, bin 3: n > e2)."""
    q1, q2 = np.quantile(ns, [1 / 3, 2 / 3])
    e1, e2 = int(math.floor(q1)), int(math.floor(q2))
    return [e1, max(e2, e1 + 1)]


def assign_bin(n: int, edges: list[int]) -> int:
    return 0 if n <= edges[0] else (1 if n <= edges[1] else 2)
