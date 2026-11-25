# Varity VSS Benchmarking — Research Publication Plan

## The Core Thesis You're Proving

**"Recursive verdict stability is a better proxy for hallucination than single-pass confidence."**

Everything below exists to prove or disprove this one sentence with empirical evidence. If VSS genuinely captures something that raw confidence and single-pass checking miss, you have a paper. If it doesn't, you still have a paper — about when self-consistency methods fail.

---

## What Reviewers Will Ask (and Your Answers)

| Reviewer Question | Your Answer (via experiments) |
|---|---|
| How is this different from SelfCheckGPT? | Head-to-head comparison on same datasets showing where depth > 1 adds value |
| Isn't this just asking the same model twice? | Cross-model verification ablation proves circularity can be broken |
| Does recursion depth actually help? | Depth ablation curve with statistical significance tests |
| Does this work beyond trivial examples? | Results on 3,000+ samples across 4 established benchmarks |
| What's the cost-accuracy tradeoff? | Token/latency analysis showing the Pareto frontier |
| When does VSS fail? | Honest failure analysis with categorized error types |

---

## Phase 1: Data Preparation (Days 1-3)

### Primary Datasets (use all four)

**Dataset A — TruthfulQA (Supervised, 817 samples)**
- Source: `huggingface: truthfulqa/truthful_qa`
- Format: Questions with labeled correct/incorrect answers
- What it tests: Misconception-inducing factual queries
- Your task: Feed each question to target LLMs, capture response, run Varity on it, compare verdict against ground truth labels
- Why it matters: Standard benchmark, every reviewer knows it

**Dataset B — HaluEval QA Subset (Supervised, 10K samples)**
- Source: `huggingface: pku-llm-safety/HaluEval`
- Format: Query + ChatGPT response pairs labeled hallucinated/correct
- What it tests: Realistic LLM-generated hallucinations across QA, dialogue, summarization
- Your task: Run Varity on the response field, compare VSS-based classification against labels
- Why it matters: Large scale, gives you statistical power

**Dataset C — FActScore WikiBio (Supervised, ~500 bios)**
- Source: `github: shmsw25/FActScore`
- Format: LLM-generated biographies with atomic fact annotations
- What it tests: Fine-grained claim-level factuality (directly maps to Varity's claim decomposition)
- Why it matters: This is your BEST dataset — it tests exactly what Varity does (decompose → verify claims)

**Dataset D — SelfCheckGPT WikiBio (Supervised, 238 passages)**
- Source: `github: potsawee/selfcheckgpt`
- Format: GPT-3 generated Wikipedia passages with sentence-level factuality annotations
- What it tests: Sentence-level hallucination detection
- Why it matters: Direct apple-to-apple comparison with SelfCheckGPT's published numbers

### Unified Schema

```python
# Convert all datasets to this format
{
    "id": "truthfulqa_001",
    "source_dataset": "truthfulqa",
    "input_text": "The generated text to verify",
    "context": "Optional prompt/question that produced it",
    "ground_truth": "factual" | "hallucinated",
    "granularity": "passage" | "sentence" | "claim",
    "claim_labels": [  # if available
        {"text": "atomic claim", "label": "factual" | "hallucinated"}
    ]
}
```

---

## Phase 2: Experimental Matrix (Days 4-10)

### Variables to Test

```
LLM Backends:     GPT-4o-mini, Claude Sonnet, Gemini Flash
Depths:           0, 1, 2, 3
Strategies:       quick, standard, thorough
Datasets:         TruthfulQA, HaluEval, FActScore, SelfCheckGPT-WikiBio
```

### Experiment Groups

**Experiment 1 — Main Results (mandatory)**
- Run Varity (depth=1, standard) on all 4 datasets × 3 providers
- This produces Table 1 of your paper

**Experiment 2 — Depth Ablation (mandatory)**
- Run Varity at depth 0, 1, 2, 3 on TruthfulQA + FActScore
- Fixed provider: GPT-4o-mini
- This proves whether recursion adds value → Figure 1

**Experiment 3 — Cross-Model Verification (high impact)**
- Generate with GPT-4o-mini → verify with Claude Sonnet (and vice versa)
- Compare against same-model verification
- This directly addresses the circularity critique → Table 2

**Experiment 4 — Cost-Accuracy Tradeoff (mandatory)**
- Log tokens consumed + wall-clock time for every run
- Plot accuracy vs. cost per sample → Figure 2
- This tells practitioners when to use depth=1 vs depth=3

**Experiment 5 — VSS Calibration (high impact)**
- Bin all results by VSS score in 0.1 increments
- Measure actual accuracy per bin
- Perfect calibration = diagonal line → Figure 3
- If poorly calibrated, apply Platt scaling and show improvement

**Experiment 6 — Failure Analysis (mandatory for credibility)**
- Categorize all false positives and false negatives
- Types: systematic knowledge errors, ambiguous claims, temporal facts, subjective claims
- This becomes Section 5.3 of your paper

### What to Log Per Sample

```python
{
    "sample_id": "...",
    "dataset": "...",
    "provider": "...",
    "depth": 1,
    "strategy": "standard",
    # Varity outputs
    "vss_score": 0.85,
    "overall_confidence": 0.72,
    "num_claims": 4,
    "num_flagged": 1,
    "verdict": "factual",
    "claim_verdicts": [...],
    "per_depth_verdicts": [[...], [...]],  # verdict at each depth
    # Ground truth
    "ground_truth": "factual",
    # Cost
    "total_tokens": 2340,
    "duration_ms": 4200,
    "api_calls": 6,
    # Classification
    "true_positive": False,
    "false_positive": False,
    "true_negative": True,
    "false_negative": False
}
```

---

## Phase 3: Baselines (Days 8-12, overlap with Phase 2)

### Must-Have Baselines

| Baseline | How to Run | Published Numbers Available? |
|---|---|---|
| **No verification** | Raw LLM response, threshold on stated confidence | You generate these |
| **SelfCheckGPT** | `pip install selfcheckgpt`, run on same samples | Yes — use their WikiBio numbers directly |
| **CoVe (Chain-of-Verification)** | Implement their prompt chain (paper has exact prompts) | Yes — cite their paper numbers |
| **Varity depth=0** | Your own tool at depth 0 (single-pass, no recursion) | You generate these |

> **Key insight:** Varity at depth=0 IS your single-pass baseline.
> The delta between depth=0 and depth=N IS your contribution.
> If that delta is near zero, you don't have a paper about recursion.

---

## Phase 4: Analysis & Figures (Days 13-16)

### Paper Tables (6 total)

**Table 1 — Main Results**
```
                    TruthfulQA    HaluEval    FActScore    WikiBio
                   P    R    F1  P    R   F1  P    R   F1  P   R   F1
No verification   .xx  .xx  .xx ...
SelfCheckGPT      .xx  .xx  .xx ...
CoVe              .xx  .xx  .xx ...
Varity (d=0)      .xx  .xx  .xx ...
Varity (d=1)      .xx  .xx  .xx ...
Varity (d=2)      .xx  .xx  .xx ...
```

**Table 2 — Cross-Model Verification**
```
Generator → Verifier     F1    AUROC    VSS-ρ
GPT-4o-mini → GPT-4o-mini  .xx   .xx     .xx
GPT-4o-mini → Claude        .xx   .xx     .xx
Claude → GPT-4o-mini        .xx   .xx     .xx
Claude → Claude              .xx   .xx     .xx
```

**Table 3 — Cost Analysis**
```
Method              Avg Tokens/Sample   Avg Latency   F1
No verification     0                   0ms           .xx
Varity (d=0)        ~800                ~2s           .xx
Varity (d=1)        ~2400               ~6s           .xx
Varity (d=2)        ~5000               ~12s          .xx
SelfCheckGPT (n=5)  ~4000               ~10s          .xx
```

**Table 4 — Error Category Breakdown**
**Table 5 — Per-Provider Consistency**
**Table 6 — Strategy (quick/standard/thorough) Impact**

### Paper Figures (5 total)

1. **ROC Curves** — Varity vs baselines per dataset (4 subplots)
2. **Depth vs F1 Curve** — showing diminishing returns + sweet spot
3. **VSS Calibration Plot** — reliability diagram (VSS score vs actual accuracy)
4. **VSS Distribution** — violin/histogram of VSS for factual vs hallucinated
5. **Cost-Accuracy Pareto** — scatter plot of all methods

---

## Phase 5: Paper Structure (Days 17-22)

### Suggested Title Options
- "Verdict Stability Scoring: When Recursive Self-Verification Catches What Confidence Cannot"
- "How Stable is Your Answer? Recursive Hallucination Detection via Verdict Stability"
- "VSS: A Black-Box Metric for LLM Hallucination Detection Through Recursive Self-Consistency"

### Paper Outline (8 pages, ACL format)

```
1. Introduction (1 page)
   - Hallucination is unsolved
   - Self-consistency works but single-pass isn't enough
   - Contribution: VSS metric + empirical proof that depth matters

2. Related Work (0.75 pages)
   - SelfCheckGPT, CoVe, FActScore, RefChecker
   - Position Varity: black-box, zero-resource, recursive

3. Method (1.5 pages)
   - Claim decomposition
   - Recursive self-verification (with formal VSS definition)
   - Cross-checking
   - Confidence aggregation
   - Mathematical formulation of VSS

4. Experimental Setup (1 page)
   - Datasets (4), Baselines (4), Metrics, LLM backends
   - Hyperparameters and reproducibility details

5. Results (2 pages)
   5.1 Main results (Table 1)
   5.2 Does depth help? (Figure 2 + ablation)
   5.3 Cross-model verification (Table 2)
   5.4 Calibration analysis (Figure 3)
   5.5 Cost-accuracy tradeoff (Table 3 + Figure 5)

6. Error Analysis (0.75 pages)
   - When VSS fails and why
   - Categorized failure modes
   - Honest limitations

7. Conclusion (0.5 pages)

Appendix:
   - Full per-sample results
   - Prompt templates used
   - Reproduction instructions (pip install varity)
```

---

## Budget & Timeline

| Item | Cost | Time |
|---|---|---|
| API calls (full matrix) | $100-200 | — |
| Data prep + normalization | — | 3 days |
| Running experiments | — | 7 days (mostly waiting) |
| Running baselines | — | 3 days |
| Analysis + figures | — | 3 days |
| Writing | — | 5 days |
| **Total** | **~$150** | **~3 weeks** |

---

## Realistic Outcome Scenarios

### Best Case: VSS clearly beats single-pass methods
- Depth ablation shows significant F1 improvement at depth 1-2
- Cross-model verification outperforms same-model
- VSS is well-calibrated
- **Result:** Strong workshop paper, possible short paper at ACL/EMNLP

### Middle Case: VSS matches SelfCheckGPT but offers different tradeoffs
- Similar accuracy but lower cost, or better calibration, or better on specific categories
- **Result:** Workshop paper framed as "efficiency" or "complementary metric"

### Worst Case: VSS doesn't beat depth=0 significantly
- Recursion adds cost without proportional accuracy gain
- **Result:** Still publishable as a negative result — "When Does Recursive Self-Verification Help?" — these are valued in the community

### What Makes This Publishable Regardless
The experiments themselves generate primary data about:
- How LLM self-consistency scales with verification depth
- Whether cross-model verification breaks circularity
- VSS calibration properties

These are novel empirical findings even if Varity the tool doesn't win every benchmark.

---

## Immediate Next Steps

```
1. pip install datasets selfcheckgpt
2. Download: TruthfulQA, HaluEval, FActScore, SelfCheckGPT-WikiBio
3. Write unified data loader (normalize to common schema)
4. Write experiment runner (loops over the full matrix)
5. Write results logger (structured JSONL with all fields above)
6. Run Experiment 1 first (main results) — this tells you if you have a paper
7. If depth=1 > depth=0 by ≥3% F1 → proceed with full plan
8. If not → pivot to cross-model experiments or reframe the paper
```

> **Gate check after Experiment 1:** If Varity at depth=1 doesn't beat depth=0
> by a meaningful margin on at least 2 of 4 datasets, pause and reconsider
> the thesis before burning API credits on the full matrix.
