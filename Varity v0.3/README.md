# Varity v0.3 — Recursive Self-Checking for LLM Hallucination Reduction

[![PyPI](https://img.shields.io/pypi/v/varity.svg)](https://pypi.org/project/varity/)
[![Downloads](https://img.shields.io/pypi/dm/varity.svg)](https://pypi.org/project/varity/)

Varity is a Python library (`pip install varity`) that takes any LLM response, decomposes it
into atomic claims, recursively verifies each claim using the LLM itself, and returns
confidence scores with auto-corrections. Its novel contribution is the **Verdict Stability
Score (VSS)** — using verdict flips across recursive verification depths as a hallucination
signal.

This folder is the **current release line** (v0.3.0 → v0.3.2): a calibrated response-risk
score replacing the old any-flag rule, cross-model verification, and a chunked,
long-document architecture.

> Looking for the original pipeline and its diagnostic benchmarks? See
> [`../Varity v0.1/`](../Varity%20v0.1/README.md).

---

## Spec

### Pipeline
```
response text
   │
   ▼
ClaimDecomposer       → list of typed atomic Claims (chunked if input is long)
   │
   ▼
SelfVerifier           → verify each claim at recursion depth 0..N
   │
   ▼
CrossChecker            → independent second opinion (different prompt,
   │                       optionally a different provider via cross_provider)
   ▼
ConfidenceAggregator   → Bayesian scoring + VSS + calibrated response_risk
   │
   ▼
Correction generator   → rewrite flagged claims
```

### What changed since v0.1

| Area | v0.1 | v0.3 |
|---|---|---|
| Response-level flag | any-flag (any single claim fails ⇒ flag whole response) | calibrated `response_risk` score + `response_flagged` threshold |
| Cross-check | same provider only | optional independent `cross_provider` |
| Long documents | single decomposition pass, `max_claims` is a global cap | chunked decomposition (`chunking.py`), `max_claims` becomes per-chunk, overlap dedup, per-section risk |
| Claim identity | matched by text | stable `claim_id` (uuid4) — fixes silent merges of repeated text |
| `CheckResult` | `overall_confidence`, `vss_score`, `flagged_claims` | adds `response_risk`, `response_flagged`, `review_queue`, `section_risks` |

### Package layout
```
varity/
├── __init__.py            # Public API: Varity class, __version__ (0.3.2)
├── checker.py              # RecursiveChecker: main pipeline orchestrator
├── strategies/
│   ├── claim_decompose.py    # Response → list[Claim]
│   ├── chunking.py            # should_chunk() / chunk_text() for long input
│   ├── self_verify.py         # Recursive depth-N verification loop
│   ├── cross_check.py         # Independent second-opinion check
│   ├── confidence.py          # Bayesian scoring + VSS calculation
│   └── response_risk.py       # Calibrated response-level risk score
├── providers/
│   ├── base.py              # BaseLLMProvider ABC
│   ├── anthropic.py          # Claude via user's API key (httpx)
│   ├── openai.py              # GPT via user's API key (httpx)
│   └── gemini.py              # Gemini via user's API key (httpx)
├── models.py               # Pydantic v2: Claim, CheckResult, VerificationStep, VarityConfig, SectionRisk
├── prompts.py               # All prompt templates as string constants
├── exceptions.py            # VarityError, ProviderError, DecompositionError, etc.
├── cli.py                     # CLI entry point: varity check / varity demo / varity batch
└── utils.py                  # Retry decorator, token counter, cost estimator, logging
```

### API
```python
from varity import Varity, VarityConfig
from varity.providers import get_provider

provider = get_provider("anthropic", api_key="sk-ant-...")
cross = get_provider("openai", api_key="sk-...")       # optional, new in v0.3

varity = Varity(provider, cross_provider=cross)
result = varity.check("The Eiffel Tower was built in 1887.")

print(result.overall_confidence, result.vss_score)
print(result.response_risk, result.response_flagged)   # calibrated risk, new in v0.3
print(result.section_risks)                              # per-chunk breakdown on long input
```
- `Varity(provider, config=None, cross_provider=None)`.
- Sync `check()` / async `acheck()`.
- **BYOK** — you supply the API key directly to the provider; Varity never stores, logs,
  caches, or transmits it anywhere except the direct API call.

### Tech stack
Python ≥3.9 · Pydantic ≥2.0 · httpx ≥0.25 · tiktoken ≥0.5 — no provider SDKs, no heavy
frameworks.

### Commands
```bash
pip install -e ".[dev]"
pytest tests/ -v
ruff check varity/
mypy varity/ --strict
python -m build
python -m varity.cli demo
```

---

## Changelog
- **0.3.4** — Repo reorganized into version-scoped folders (`Varity v0.1/`, `Varity v0.3/`);
  CI/publish workflows updated for the new layout and a Python 3.9 runner that GitHub no
  longer supports was dropped from the test matrix; fixed a lint-config bug (a stray
  `ruff.toml` was silently overriding `pyproject.toml`'s rule selection) and the lint
  findings it uncovered. No functional changes.
- **0.3.3** — README/docs fixes: corrected `benchmarking/` casing in reproduction steps,
  fixed stale `Varity-v0.1` repo links in `docs/index.html` and `docs/medium_post.md`.
  No functional changes.
- **0.3.2** — Replaced the ASCII architecture diagram with a static SVG
  (`docs/assets/longdoc_architecture.svg`). README-only.
- **0.3.1** — README rewrite: "What's New" section for the v0.3.0 chunking architecture
  and long-document benchmark summary. README-only.
- **0.3.0** — Long-document chunked decomposition architecture: per-chunk claim
  verification with stable IDs, section-aware risk scoring, duplicate-claim removal
  across chunk overlaps, and a cross-provider verification path.

Full per-release notes: [`benchmarking/releases/`](benchmarking/releases/).

---

## Benchmarks

Full writeup and reproduction guide:
[`benchmarking/longdoc_chunking_results/PUBLISHABLE_RESULTS.md`](benchmarking/longdoc_chunking_results/PUBLISHABLE_RESULTS.md).
Supporting docs: [`LARGESCALE_DATASET.md`](benchmarking/longdoc_chunking_results/LARGESCALE_DATASET.md),
[`LONG_DOC_VALIDATION.md`](benchmarking/longdoc_chunking_results/LONG_DOC_VALIDATION.md),
[`LONG_DOC_STUDY.md`](benchmarking/longdoc_chunking_results/LONG_DOC_STUDY.md).

### What's actually novel
| Claim | Status |
|---|---|
| Chunking long input before processing | Not novel — standard technique (RAG, map-reduce). |
| Stable `claim_id` instead of text-matching | Not novel — bug fix. |
| Per-section risk scores | Not novel — product feature. |
| **LLM self-reported character spans are unreliable as a ground-truth matching key for claim decomposition** | **Novel, generalizable finding** — the strongest, most citable result here (see below). |
| **Chunked decomposition inside a recursive self-verification loop improves recall without precision loss**, at increasing significance as sample size grows | **Validated applied-systems result** — real, but an engineering finding, not a new algorithm. |

### The methodology finding
An early n=6 pilot matched decomposed claims to ground truth by **character-span overlap**
and found chunking *hurt* verification (McNemar p=0.0414, in the wrong direction). Direct
inspection showed 7 of 10 claims on a densely-packed document had self-reported spans
pointing at unrelated text — **the LLM's own offsets aren't reliable as ground truth.**
Switching to **text-similarity matching** (`difflib` ratio ≥ 0.55) reversed the result:
chunking helps, by roughly the same margin, in the opposite direction. This generalizes to
any benchmark that trusts model-reported spans/offsets as ground truth without independent
verification.

### Chunking benchmark results (`gpt-4o-mini`, `depth=1`, `strategy="quick"`, `max_claims=20`)

| Metric | n=40 docs / 647 units, chunk OFF → ON | n=80 docs / 1253 units, chunk OFF → ON |
|---|---|---|
| Coverage | 15% → 24% | 14% → 23% |
| Precision | 0.719 → 0.750 | 0.729 → 0.746 |
| Recall | 0.166 → 0.282 | 0.147 → 0.260 |
| **F1** | **0.270 → 0.409** | **0.245 → 0.385** |
| McNemar p | 0.0063 | **0.0004** |

**Meta-analysis (n=40 vs n=80):** F1 lift holds steady (+51% / +57% relative) while
significance tightens by over an order of magnitude as sample size grows — the signature of
a real effect, not a small-sample fluke. Precision is flat to slightly improved in both
cases, so the recall gain isn't a precision trade-off. Absolute recall is still low
(26–28%) even with chunking on — most hallucinated units are still missed; that's the next
ceiling to address.

### Honest limitations
- **Single model** (`gpt-4o-mini`) — not yet validated across providers.
- **No `max_claims`-only ablation.** Chunking both splits the input *and* removes the global
  20-claim cap (making it per-chunk). It hasn't been shown that chunking itself — not just
  the cap removal — drives the effect. This is the critical next experiment.
- Matching threshold (0.55) is a fixed hyperparameter, not swept.
- Point estimates with exact McNemar p-values only; no bootstrapped F1 confidence interval.
- Domain-pooled (qa/dialogue/summarization/general/biography), not domain-stratified.
- Both n=40 and n=80 cases draw from the same dataset — no held-out replication corpus used
  yet for this specific comparison.

### Reproduce
```bash
cd "Varity v0.3/benchmarking/longdoc_chunking_results"
python build_largescale_dataset.py     # rebuild dataset (already built at data/)
python -u run_largescale_batched.py    # resumable; CHECKPOINTS = [6, 20, 40, 60, 80]
```
Requires `OPENROUTER_API_KEY` in `.env` inside `benchmarking/longdoc_chunking_results/`. If any result row has
`num_claims == 0` in both conditions, it's a provider failure (rate limit/key cap) — purge
and re-run those `doc_id`s before trusting cumulative stats (see PUBLISHABLE_RESULTS.md §8).

### Release notes
Per-version changelogs and PyPI publish checklists: [`benchmarking/releases/`](benchmarking/releases/)
(`v0.3.0`, `v0.3.1`, `v0.3.2`).
