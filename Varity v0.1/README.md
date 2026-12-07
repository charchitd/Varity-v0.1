# Varity v0.1 — Recursive Self-Checking for LLM Hallucination Reduction

Varity is a Python library (`pip install varity`) that takes any LLM response, decomposes it
into atomic claims, recursively verifies each claim using the LLM itself, and returns
confidence scores with auto-corrections. Its novel contribution is the **Verdict Stability
Score (VSS)** — using verdict flips across recursive verification depths as a hallucination
signal.

This folder is the **v0.1 line** of the project: the original recursive-VSS pipeline and its
diagnostic benchmarking, before the v0.3 long-document rearchitecture. It is kept as a
snapshot of the `v0.1.1` release tag.

> Looking for the current release? See [`../Varity v0.3/`](../Varity%20v0.3/README.md).

---

## Spec

### Pipeline
```
response text
   │
   ▼
ClaimDecomposer      → list of typed atomic Claims
   │
   ▼
SelfVerifier          → verify each claim at recursion depth 0..N
   │
   ▼
CrossChecker          → independent second opinion (different prompt)
   │
   ▼
ConfidenceAggregator  → Bayesian scoring + VSS (verdict stability)
   │
   ▼
Correction generator  → rewrite flagged claims
```

**Verdict Stability Score (VSS):** the key metric is `flip_count` — how many times a claim's
verdict changes across recursion depths. High flip count ⇒ unstable ⇒ likely hallucinated.

### Package layout
```
varity/
├── __init__.py          # Public API: Varity class, __version__ (0.1.1)
├── checker.py            # RecursiveChecker: main pipeline orchestrator
├── strategies/
│   ├── claim_decompose.py   # Response → list[Claim]
│   ├── self_verify.py       # Recursive depth-N verification loop
│   ├── cross_check.py       # Independent second-opinion check
│   └── confidence.py        # Bayesian scoring + VSS calculation
├── providers/
│   ├── base.py            # BaseLLMProvider ABC
│   ├── anthropic.py        # Claude via user's API key (httpx)
│   ├── openai.py            # GPT via user's API key (httpx)
│   └── gemini.py            # Gemini via user's API key (httpx)
├── models.py             # Pydantic v2: Claim, CheckResult, VerificationStep, VarityConfig
├── prompts.py             # All prompt templates as string constants
├── exceptions.py          # VarityError, ProviderError, DecompositionError, etc.
├── cli.py                   # CLI entry point: varity check / varity demo / varity batch
└── utils.py                # Retry decorator, token counter, cost estimator, logging
```

### API
```python
from varity import Varity, VarityConfig
from varity.providers import get_provider

provider = get_provider("anthropic", api_key="sk-ant-...")
varity = Varity(provider)

result = varity.check("The Eiffel Tower was built in 1887.")
print(result.overall_confidence, result.vss_score)
```
- `Varity(provider, config=None)` — no `cross_provider` argument yet (added in v0.3).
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

## Benchmarks

All numbers below are sourced from files in [`benchmarking/`](benchmarking/); see
[`benchmarking/BENCHMARK_RESULTS.md`](benchmarking/BENCHMARK_RESULTS.md) for the full report
and [`benchmarking/varity_benchmark_strategy.md`](benchmarking/varity_benchmark_strategy.md)
for the original pre-run design (datasets, research questions, protocol).

### Headline findings (status: 2026-11-19)

| Question | Answer | Strength |
|---|---|---|
| Does "flag the response if any claim fails" work on long answers? | **No.** Flags 80–98% of correct 17-claim passages. | Strong (3 models) |
| Does the false-flag rate grow with claim count? | **Yes**, consistent with 1 − (1 − p)ⁿ compounding. | Moderate |
| Does a stricter "two calls must agree" flag fix it? | **No.** The two calls agree 81–95% of the time. | Solid |
| Is VSS the best detector? | **No.** P(True) matches or beats it in almost every cell. | Moderate |
| Does extra recursion depth help? | **No measurable gain** (42 / 41 / 41 true positives at d0/d1/d2). The original v0.1 depth effect did not replicate. | Weak (n=100) |
| Can self-checks see confident errors? | **No** — on confidently-wrong answers, detectors are at or below chance. | Moderate |

**The original v0.1 benchmark report (`Benchmarking/BENCHMARK_REPORT.md`, superseded) should
not be cited** — its tables show identical tiny-sample cells and a WikiBio loader bug that
labelled every passage factual. The results above are from the corrected v0.2/v0.2.1
diagnostic re-run, retained here because they characterize this v0.1 pipeline's actual
behavior before the v0.3 rearchitecture.

### What this led to
The any-flag aggregation rule and lack of depth benefit documented here are exactly what the
v0.2.1 library reform (`response_risk`, calibrated thresholds) was built to address — carried
forward into [Varity v0.3](../Varity%20v0.3/README.md), which replaced any-flag with a
calibrated response-risk score and later added chunked decomposition for long documents.

### Where things are
| Item | Location |
|---|---|
| Original (superseded) v0.1 report | `benchmarking/benchmark_v0.2/` → see `BENCHMARK_RESULTS.md` §1 |
| Diagnostic re-run design, preregistration, amendments | `benchmarking/benchmark_v0.2/preregistration.md`, `cost_estimate.md` |
| Diagnostic re-run raw traces, tables, figures | `benchmarking/benchmark_v0.2/results/`, `tables/`, `figures/` |
| Library reform (`response_risk`) validation | `benchmarking/benchmark_v0.2.1/validate.py`, `results.json` |
| Full consolidated report | `benchmarking/BENCHMARK_RESULTS.md` |
| Original benchmark strategy (pre-run design) | `benchmarking/varity_benchmark_strategy.md` |

**Reproduce:** `python -m v02.analysis` from inside `benchmarking/benchmark_v0.2` (see
`REPLICATION.md`); `python benchmarking/benchmark_v0.2.1/validate.py` for the offline
validation.

### Honest limitations
- Two models (gpt-4o-mini, Qwen3.6-35b) in the main run; one random seed.
- 56–61 passages per class — wide confidence intervals.
- HaluEval has a length shortcut (answer-length AUROC 0.96) — a possible confound.
- Dataset contamination cannot be ruled out.
- Multiple secondary tests were run with no multiplicity correction.
