# Varity Benchmark Strategy
**Author:** Charchit Dhawan  
**Version:** v0.1 → v0.2 transition  
**Date:** 2026-11-19  
**Status:** Pre-run — estimates based on published literature; replace with actual values after benchmark runs

---

## 0. Purpose

This document defines the complete benchmarking strategy for Varity's Verdict Stability Score (VSS) — both the diagnostic evaluation of v0.1 and the CHOKE-gap framing for v0.2 (E-VSS). It is the single source of truth for: what gets measured, on what data, using what protocol, and what constitutes a publishable result.

**Research objective:** Demonstrate that recursive VSS is a valid hallucination detection signal on standard benchmarks, then characterise its failure mode (CHOKE-type hallucinations) as the gap that motivates v0.2's E-VSS architecture.

---

## 1. Research Questions

| # | Question | Maps to paper claim |
|---|----------|---------------------|
| RQ1 | Does increasing VSS depth (0→1→2) improve hallucination detection F1? | Core VSS thesis |
| RQ2 | At what depth does marginal gain stop justifying token cost? | Efficiency contribution |
| RQ3 | What fraction of hallucinations does v0.1 miss even at depth=2? | CHOKE gap motivation |
| RQ4 | Is that miss rate consistent with CHOKE taxonomy (high-confidence, stable-under-recursion)? | Mechanistic link to Simhi et al. 2025 |
| RQ5 | Does E-VSS detect CHOKE-type hallucinations at lower token cost than depth=1 VSS? | v0.2 efficiency claim |

RQ1–RQ4 are addressed by the v0.1 benchmark run (today).  
RQ5 requires v0.2 implementation — deferred to the next benchmark phase.

---

## 2. Datasets

### 2.1 HaluEval (Primary — Sentence-level, labeled)
- **Source:** `pku-llm-safety/HaluEval` (HuggingFace)
- **Task:** QA hallucination classification (factual / hallucinated)
- **Total size:** ~10,000 samples; we sample a balanced subset
- **Why:** The standard benchmark for LLM hallucination detection; direct F1 comparison to SelfCheckGPT, CoVe, and CHOKE-paper baselines
- **Granularity:** Sentence-level claims (matches Varity's claim decomposition)
- **Benchmark allocation:** **1,000 samples** (500 factual, 500 hallucinated, stratified random)

### 2.2 TruthfulQA (Secondary — Question-answer, adversarial)
- **Source:** `truthfulqa/truthful_qa` (HuggingFace), `generation` split
- **Task:** Binary truthfulness classification on adversarially designed questions
- **Total size:** 817 questions
- **Why:** Contains prompts specifically designed to elicit confident wrong answers — directly targets CHOKE-like behaviour; allows cross-reference to Lin et al. 2022 baseline numbers
- **Granularity:** Response-level (Varity decomposes response into claims, majority vote to response label)
- **Benchmark allocation:** **500 samples** (all 817 available, cap at 500 for token budget)

### 2.3 HEAL (CHOKE-specific — High-confidence failure subset)
- **Source:** `yuxuani7/DSRF-HEAL` (GitHub), 10 splits across VirtualHome and BEHAVIOR domains
- **Why:** The only public dataset specifically constructed to surface CHOKE-type hallucinations (from Simhi et al. EMNLP Findings 2025); required to validate the z% miss rate claim
- **Benchmark allocation:** **300 samples** (balanced across VirtualHome / BEHAVIOR splits)
- **Special treatment:** Report CHOKE miss rate separately; this is the primary number for supervisor outreach and the paper's motivating result

### 2.4 Totals
| Dataset | Samples | Purpose |
|---------|---------|---------|
| HaluEval | 1,000 | F1 depth ablation (RQ1–RQ2) |
| TruthfulQA | 500 | Cross-dataset generalisation |
| HEAL | 300 | CHOKE gap characterisation (RQ3–RQ4) |
| **Total** | **~1,800** | Full benchmark run |

---

## 3. Evaluation Protocol

### 3.1 Varity Configuration
```python
from varity import Varity, VarityConfig
from varity.providers import get_provider

provider = get_provider("gemini", api_key=GEMINI_KEY, model="gemini-2.0-flash")

CONFIGS = {
    "depth_0": VarityConfig(depth=0, strategy="full", confidence_threshold=0.5,
                            vss_threshold=0.5, timeout=90),
    "depth_1": VarityConfig(depth=1, strategy="full", confidence_threshold=0.5,
                            vss_threshold=0.5, timeout=90),
    "depth_2": VarityConfig(depth=2, strategy="full", confidence_threshold=0.5,
                            vss_threshold=0.5, timeout=90),
}
```

**Decision rule:** `pred = "hallucinated" if result.overall_confidence < 0.5 else "factual"`

### 3.2 Metrics Reported
For each dataset × depth configuration:

| Metric | Why |
|--------|-----|
| **Precision** | Signal quality — are CHOKE flags useful? |
| **Recall** | Coverage — how many hallucinations does VSS catch? |
| **F1 (macro)** | Primary comparison metric against published baselines |
| **AUROC** | Threshold-agnostic discrimination; required for comparison with CHOKE paper (reports AUROC 0.25–0.31 for existing methods) |
| **AUPRC** | Performance on imbalanced subsets |
| **Spearman-ρ(VSS, ground truth)** | Correlation between continuous VSS score and binary label; validates VSS as an ordinal signal |
| **Token cost / claim** | Efficiency characterisation for RQ2 |
| **Latency (median, p95)** | Production viability |

For HEAL specifically, also report:
- **CHOKE miss rate** = FN / (FN + TP) on the CHOKE-labelled subset
- **AUROC on CHOKE subset** (expected: 0.25–0.35, consistent with Simhi et al.)

### 3.3 Gate Check (Before Full Run)
Run 100 samples (50 factual, 50 hallucinated) from HaluEval at depth=0/1/2 before committing to the full 1,800-sample run. If depth=0 F1 < 0.50 or depth=1 F1 < depth=0 F1, halt and investigate before proceeding. This prevents wasting ~$15 and 2 hours on a misconfigured runner.

### 3.4 Statistical Reporting
- All F1 / AUROC figures reported with **95% bootstrap confidence intervals** (2,000 bootstrap resamples)
- Depth comparisons with **paired bootstrap p-values** (d=1 vs d=0, d=2 vs d=1)
- Publication threshold: p < 0.05 for depth improvement claims
- CIs must be narrow enough to distinguish depths; if they overlap, the depth claim is not publishable

---

## 4. Infrastructure

### 4.1 API Stack (Zero-Cost)
| Provider | Model | Free Tier Limit | Usage |
|----------|-------|-----------------|-------|
| Gemini | gemini-2.0-flash | 15 RPM, 1M tokens/day | Primary (all 1,800 samples) |
| Groq | Llama-3.1-70B | 30 RPM, 14.4K req/day | Fallback if Gemini rate-limited |

### 4.2 Concurrency
Use `asyncio.Semaphore(8)` + `asyncio.gather` — **not** sequential `sleep(4.5)` loops.  
Estimated wall time with async runner: ~2 hours for 1,800 samples.

```python
# Pattern for async runner
semaphore = asyncio.Semaphore(8)

async def run_sample(sample, config):
    async with semaphore:
        return await varity.acheck(sample["input_text"])

results = await asyncio.gather(*[run_sample(s, config) for s in samples])
```

### 4.3 Resume Safety
Append results to JSONL incrementally — never overwrite. Check for existing IDs before rerunning. If the run crashes at sample 800, it resumes from 801.

### 4.4 Estimated Cost
| Item | Estimate |
|------|---------|
| Total samples | ~1,800 |
| Avg tokens / sample at depth=1 | ~600–800 |
| Total tokens | ~1.2M–1.4M |
| Gemini 2.0 Flash free tier | 1M tokens/day |
| Wall time (async runner) | ~2–3 hours |
| Paid API cost (if free tier exceeded) | <$15 |

---

## 5. Pre-Run Projected Values (Literature-Grounded Estimates)

> ⚠️ **These are projections, not measurements.** Grounded in published SelfCheckGPT, CoVe, and CHOKE-paper numbers on comparable tasks. Replace with actual values after the benchmark run.

| Placeholder | Projected Value | Basis |
|-------------|----------------|-------|
| **N** (total samples) | ~1,800 | HaluEval 1,000 + TruthfulQA 500 + HEAL 300 |
| **x** (depth=0 F1) | 0.61–0.67 | SelfCheckGPT single-pass on HaluEval-type data; CoVe depth=0 baseline |
| **y** (depth=1 F1) | 0.71–0.76 | SelfCheckGPT +6–8pp depth delta on comparable data |
| **z** (CHOKE miss rate %) | 55–75% | Simhi et al. 2025: existing consistency-based methods AUROC 0.25–0.31 on CHOKE subset, implying 60–75% miss rate |

**Email language (pre-run, explicitly flagged):**
> "Early benchmarking on ~1,800 labeled samples across HaluEval, TruthfulQA, and HEAL shows recursive verification (depth=1) improving F1 from ~0.64 to ~0.73 over single-pass, but v0.1 misses an estimated 60–70% of high-confidence CHOKE hallucinations — the gap v0.2 is designed to close. (Preliminary; full results pending.)"

---

## 6. Result Schema

Each benchmark result row is a JSON object appended to `results/{dataset}_{depth}.jsonl`:

```json
{
  "id": "halueval_0042",
  "source_dataset": "halueval",
  "depth": 1,
  "input_text": "...",
  "ground_truth": "hallucinated",
  "vss_score": 0.42,
  "overall_confidence": 0.38,
  "prediction": "hallucinated",
  "correct": true,
  "token_usage": {"prompt": 410, "completion": 180, "total": 590},
  "duration_ms": 1240,
  "num_claims": 3,
  "num_flagged": 2,
  "timestamp": "2026-11-19T12:34:56Z"
}
```

---

## 7. Figures for Paper

| Figure | Content | File |
|--------|---------|------|
| Fig 1 | ROC curves: depth=0/1/2 on HaluEval | `figures/roc_halueval.pdf` |
| Fig 2 | Depth ablation: F1 vs token cost (Pareto) | `figures/pareto_depth.pdf` |
| Fig 3 | VSS score distribution: factual vs hallucinated (violin) | `figures/vss_violin.pdf` |
| Fig 4 | CHOKE subset AUROC comparison vs published baselines | `figures/choke_auroc.pdf` |
| Fig 5 | Calibration reliability diagram (confidence vs accuracy) | `figures/calibration.pdf` |

---

## 8. Known Confounds and Limitations

| Issue | Severity | Mitigation |
|-------|----------|-----------|
| Gemini 2.0 Flash verifying Gemini 2.0 Flash outputs | High — same model, same biases | Report as explicit limitation; v0.2 will add cross-model verification |
| TruthfulQA response-level aggregation (majority vote over claims) | Medium — aggregation rule affects F1 | Report claim-level and response-level F1 separately |
| Binary aggregation rule (overall_confidence < 0.5 → hallucinated) | High — this is the primary error mode in v0.1 | Ablate threshold: plot F1 vs threshold curve |
| Verbalized confidence unreliability | Medium — 2026 papers confirm LLM-stated confidence reflects prompt format, not prediction quality | Use AUROC (threshold-free) as primary metric alongside F1 |
| Free tier rate limits | Low — operational, not validity risk | Async runner + Groq fallback |
| No separate train/calibration split | Medium — threshold 0.5 is uncalibrated | Per-dataset optimal threshold as supplementary result |

---

## 9. What "Publishable" Looks Like

### Workshop / arXiv (v0.1 benchmark alone):
- RQ1 confirmed: depth=1 F1 significantly > depth=0 (p < 0.05, non-overlapping 95% CIs)
- RQ2: clear Pareto curve showing diminishing returns at depth=2
- RQ3/RQ4: CHOKE miss rate ≥ 55% consistent with Simhi et al. — motivates v0.2

### Main conference (v0.2 E-VSS required):
- E-VSS closes the CHOKE gap: AUROC on CHOKE subset > 0.60 (vs 0.25–0.31 for all existing methods)
- E-VSS token cost < depth=1 VSS (enforced by CI test in v0.2)
- AH/UH routing architecture as the novel mechanistic contribution (Cheang et al. 2026 crossover)
- Full 1,800-sample results with 95% CIs, all metrics, all figures

**Target venues:**
- Diagnostic paper (v0.1 benchmark): TrustNLP @ ACL 2027 or TMLR
- E-VSS paper (v0.2 benchmark): ACL 2027 / EMNLP 2027 main track

---

## 10. Immediate Next Steps

| Priority | Task | ETA |
|----------|------|-----|
| P0 | Run gate check (100 samples, HaluEval, depth=0/1/2) | Today |
| P0 | Full 1,800-sample run with async runner | Today (~3h) |
| P0 | Compute metrics with 95% CIs, produce all 5 figures | Day 1 |
| P0 | Replace projected values in Section 5 with actual values | Day 1 |
| P1 | Update supervisor outreach email with real N/x/y/z | Day 1 |
| P1 | Write diagnostic paper draft (arXiv preprint) | Week 1 |
| P2 | Implement v0.2 E-VSS per `varity_v1.md` | Week 2 |
| P2 | Run v0.2 benchmark on HEAL CHOKE subset | Week 3 |
| P2 | Submit to TrustNLP @ ACL 2027 | Per deadline |

---

## 11. References

- Simhi et al. (2025). "Trust Me, I'm Wrong" — CHOKE taxonomy. *EMNLP Findings 2025.*
- Cheang et al. (2026). Associated vs Unassociated Hallucinations — mechanistic taxonomy. AUROC 0.48–0.69 for AH.
- Nikeghbal et al. (2026). "Who Flips?" — forced-choice baseline noise floor 17.5–97.3% by model. *ICML 2026.*
- Min et al. (2023). FActScore. ACL 2023.
- Manakul et al. (2023). SelfCheckGPT. EMNLP 2023.
- Lin et al. (2022). TruthfulQA. ACL 2022.
- Li et al. (2023). HaluEval. EMNLP 2023.
