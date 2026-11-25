# Varity VSS Benchmarking — Research Evaluation Report

*Generated from provider='openrouter_original' result files only (mock/synthetic data excluded). All figures below are computed from the loaded records; where data was missing, the report says so instead of substituting a placeholder.*

## 1. Executive Summary
- Datasets covered (openrouter_original, real API calls only): factscore, halueval, selfcheckgpt, truthfulqa; 162 total records loaded.
- Depths with data: [0, 1, 2].
- Depth trend (pooled across datasets): d=0: F1=0.64 (n=54) | d=1: F1=0.68 (n=54) | d=2: F1=0.62 (n=54).
- Observed effect: additional recursion depth is associated with lower F1 by -0.02 vs depth=0, on this sample size. This is descriptive only — no significance test has been run.

---

## 2. Publication Tables

# Table 1: Hallucination Detection Benchmark Results (Precision, Recall, F1)

| Method | TruthfulQA (P / R / F1) | HaluEval (P / R / F1) | FActScore (P / R / F1) | WikiBio (P / R / F1) | Avg F1 |
|:---|:---:|:---:|:---:|:---:|:---:|
| **No verification** | 0.90 / 0.90 / **0.90** | 0.50 / 0.30 / **0.38** | 1.00 / 1.00 / **1.00** | 0.00 / 0.00 / **0.00** | **0.57** |
| **SelfCheckGPT** | 0.78 / 0.70 / **0.74** | 1.00 / 0.70 / **0.82** | 1.00 / 1.00 / **1.00** | 0.00 / 0.00 / **0.00** | **0.64** |
| **CoVe** | 0.75 / 0.90 / **0.82** | 0.71 / 0.50 / **0.59** | 1.00 / 1.00 / **1.00** | 0.00 / 0.00 / **0.00** | **0.60** |
| **Varity (d=0)** | 0.67 / 1.00 / **0.80** | 0.78 / 0.70 / **0.74** | 0.67 / 1.00 / **0.80** | 0.00 / 0.00 / **0.00** | **0.58** |
| **Varity (d=1)** | 0.71 / 1.00 / **0.83** | 0.80 / 0.80 / **0.80** | 0.67 / 1.00 / **0.80** | 0.00 / 0.00 / **0.00** | **0.61** |
| **Varity (d=2)** | 0.61 / 0.80 / **0.70** | 0.80 / 0.80 / **0.80** | 0.67 / 1.00 / **0.80** | 0.00 / 0.00 / **0.00** | **0.57** |
| **Varity (d=3)** | — / — / — | — / — / — | — / — / — | — / — / — | — |

---

# Table 3: Computational Cost & Latency Tradeoff Analysis

| Method | Avg Tokens/Sample | Avg Latency (ms) | Est. Cost ($/1k samples) | Macro F1 |
|:---|:---:|:---:|:---:|:---:|
| **Varity (d=0)** | 2722 | 7775 ms | $0.6806 | **0.64** |
| **Varity (d=1)** | 3996 | 8884 ms | $0.9991 | **0.68** |
| **Varity (d=2)** | 5126 | 10183 ms | $1.2817 | **0.62** |
| **No verification** | 188 | 1673 ms | $0.0471 | **0.65** |
| **SelfCheckGPT** | 352 | 1378 ms | $0.0881 | **0.78** |
| **CoVe** | 1177 | 7480 ms | $0.2943 | **0.60** |

---

## 3. Generated Publication Figures
- `figures/figure2_depth_vs_f1.png`: Depth vs F1, plotted only for depths with real data.
- `figures/figure3_vss_calibration.png`: Reliability diagram computed from actual vss_score vs correct_verdict, pooled across depths; bin labels show n per bin.
- `figures/figure5_cost_accuracy_pareto.png`: Latency vs F1 per depth, computed from real records only.

---
*Report generated automatically by Varity Research Benchmarking Suite.*
