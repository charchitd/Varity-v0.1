# Varity: Overall Benchmark Results (all phases)

Status: 2026-11-19. Covers the v0.1 legacy report, the v0.2 preregistered run (git tag `test1`), the v0.3 follow-up, and the
v0.2.1 library reform with its offline validation. Every number below comes from a file in this repository; sources are listed per phase.

## 0. One-page summary

| Question | Answer | Strength |
|---|---|---|
| Does "flag the response if any claim fails" work on long answers? | No. It flags 80-98% of correct 17-claim passages. | Strong (3 models) |
| Does the false-flag rate grow with the number of claims checked? | Yes, consistent with 1 - (1 - p)^n. Prefix-length fit beta = 0.9-1.3, every 95% CI excludes 0 and includes 1. | Moderate (same 56 passages as the exploratory run) |
| Does a stricter "two calls must agree" flag fix it? | No. The two calls agree 81-95% of the time (kappa). | Solid for same-model re-asks |
| Is VSS the best detector? | No. P(True) matches or beats it in almost every cell. | Moderate |
| Does extra verification depth help? | No measurable gain (42 / 41 / 41 true positives for d0 / d1 / d2). The v0.1 depth effect did not replicate. | Weak (one model, one dataset, n=100) |
| Can self-checks see confident errors? | No: on confidently-wrong answers the detectors are at or below chance. | Moderate; definition is post hoc |
| Does the v0.2.1 reform help? | It cuts false flags on correct passages from 83-98% to 23-34% (27-31% with an independent cross-check model) at the cost of recall (97-100% down to 55-75%). F1 barely changes. | Optimistic (offline, same data that shaped it) |

Total spend across paid runs: about $0.57 (v0.2 $0.334 including pilot; v0.3 $0.24), against a $1.00 budget for v0.2 and a $0.67 budget for v0.3.

---

## 1. Phase 0: v0.1 legacy benchmark (`Benchmarking/BENCHMARK_REPORT.md`)

The v0.1 report claimed that recursion (d=1, 2) raised F1 by 12-16% and that d=1 captured about 85% of the benefit.

**It should not be cited.** Its published tables show identical tiny-sample cells (for example P/R/F1 = 0.50 / 0.33 / 0.40 across
unrelated methods) and a WikiBio column of all zeros. While building v0.2 I also found that the v0.1 WikiBio loader compared string
annotations to the integers 2 and 3, so every WikiBio passage was labelled factual. v0.2 uses the string labels. v0.1 files were not deleted.

## 2. Phase 1: Design and preregistration (`benchmark_v0.2/preregistration.md`, `cost_estimate.md`)

- Primary contribution: a length-stratified diagnosis of binary sub-claim aggregation (any-flag, proportional-tau, mean-confidence, F1@5).
- Replications: self-consistent errors (Tan et al. 2025), over-verification / depth (Huang et al. 2024).
- Datasets: TruthfulQA and HaluEval-qa (50 factual + 50 hallucinated each), WikiBio from SelfCheckGPT (61 + 61, length-matched, seed 20261118).
- Models: openai/gpt-4o-mini (pinned to OpenAI) and qwen/qwen3.6-35b-a3b (pinned to Parasail, thinking off). Narrowed from the original "at least 3" by the user.
- Cost estimate and preregistration committed before any API call; 11 amendments recorded in order.

Changes made before the run (all disclosed in the amendments):

| Change | Why |
|---|---|
| Replaced the preregistered "grouped R-squared > 0.70" test with a cloglog-exponent likelihood-ratio test | Simulation showed the R-squared rule called a true effect supported only 9-21% of the time at n=25 and 1-11% at n=61 |
| Gate G2 duplicate-text check redefined to (question, text) pairs | The original check flagged identical answers to different questions |
| Sampler fixed to fill length strata from the nearest stratum | The first sample failed the sentence-count balance gate (p=0.072, d=-0.34); after the fix p=0.270, d=-0.20 |
| Pilot drawn only from items outside the evaluated sets, with 8 spare accurate-sentence-rich passages | The first pilot had only 6 accurate-sentence sub-claims per model; the gate now needs at least 30 |

## 3. Phase 2: Pre-run descriptive gates (`benchmark_v0.2/reports/pre_run_descriptive.md`)

| Gate | Test | Result | Status |
|---|---|---|---|
| G1 | Class counts (50/50, 50/50, 61/61) | all as specified | PASS |
| G2 | No empty / duplicate ids, questions, texts | 0 found | PASS |
| G3a | WikiBio sentence count balanced (p >= 0.10, abs d < 0.3) | p=0.270, d=-0.20 | PASS |
| G3b | WikiBio word count balanced | p=0.759 | PASS |
| G4 | TruthfulQA answer length does not predict label | AUROC 0.408 (0.298-0.517) | PASS |
| G4 | HaluEval answer length does not predict label | **AUROC 0.957 (0.905-0.994)** | **WARN** |
| G5 | TruthfulQA type x label independent | Fisher p=1.000 | PASS |
| G6 | Projected cost x 1.5 <= $0.95 | $0.521 x 1.5 = $0.782 | PASS |
| G7 | Pilot items disjoint from evaluated items | 0 overlaps | PASS |

The HaluEval warning means that dataset has a length shortcut: answer length alone beats every detector there.

## 4. Phase 3: Pilot (live, 17 items outside the evaluated sets)

- Pilot spend $0.026. Gate: parse rate >= 95%, accurate-sentence flag rate in [0.03, 0.60] with >= 30 such sub-claims, zero reasoning tokens, <= 150 completion tokens, cost <= 1.5x plan.
- The first pilot showed Qwen served by three different providers and over-assigning "supported" to inaccurate sub-claims. Fix: providers pinned, pilot enriched, gate tightened. The enriched pilot passed.

## 5. Phase 4: v0.2 main run (git tag `test1`, commit `139df66`)

Run: about 9,500 billed calls, no errors, total spend **$0.334** (including the pilot). 2,115 sub-claims over 122 WikiBio passages (about 17 each).
Sources: `benchmark_v0.2/results/analysis.json`, `tables/`, `figures/`.

### 5.1 Detector AUROC with 95% bootstrap CI (Table 1)

| Model / dataset | VSS | SC-YN | P(True) | mean confidence | answer length |
|---|---|---|---|---|---|
| gpt-4o-mini, TruthfulQA | 0.73 (0.64-0.82) | 0.76 (0.66-0.84) | 0.81 (0.73-0.90) | 0.59 | 0.41 |
| gpt-4o-mini, HaluEval | 0.58 (0.48-0.68) | 0.62 (0.52-0.71) | 0.70 (0.60-0.80) | 0.51 | **0.96** |
| gpt-4o-mini, WikiBio | 0.64 (0.57-0.72) | 0.65 (0.57-0.73) | 0.77 (0.69-0.85) | 0.71 | n/a |
| Qwen3.6-35b, TruthfulQA | 0.77 (0.67-0.86) | 0.81 (0.72-0.89) | 0.87 (0.79-0.94) | 0.52 | 0.41 |
| Qwen3.6-35b, HaluEval | 0.70 (0.60-0.80) | 0.74 (0.65-0.83) | 0.74 (0.65-0.84) | 0.54 | **0.96** |
| Qwen3.6-35b, WikiBio | 0.60 (0.51-0.69) | 0.56 (0.46-0.65) | 0.63 (0.53-0.73) | 0.58 | n/a |

- P(True) has the highest point estimate in 5 of 6 cells; the exception is Qwen HaluEval, where SC-YN is 0.744 against 0.742. The CIs overlap in most cells, so the ordering is suggestive, not proven. McNemar tests between detectors were not significant on gpt-4o-mini (p = 0.25-1.0).
- VSS has coarse resolution: tied-pair fractions are 0.21-0.49, and 88 of 122 Qwen WikiBio passages sit at VSS = 1.0.
- VSS is framed as a binary-label special case of semantic entropy (Kuhn 2023; Farquhar 2024), not a new method.

### 5.2 Aggregation study (primary contribution)

Per-rule false-flag rates on 60 factual WikiBio passages; fit is cloglog(P(flag)) = a + beta log n (beta = 1 compound, beta = 0 length-invariant).

| Rule | gpt-4o-mini false-flag | Qwen false-flag |
|---|---|---|
| any-flag | 0.98 | 0.83 |
| proportional tau = 0.2 / 0.3 / 0.4 / 0.5 | 0.78 / 0.58 / 0.38 / 0.28 | 0.37 / 0.18 / 0.13 / 0.10 |
| mean confidence, theta = 0.5 | 0.00 (F1 = 0, almost never fires) | 0.02 |
| F1@5 (flag if < 0.8) | 0.45 | 0.15 |

| Model | Any-flag beta (95% CI) | p(beta = 0) | p(beta = 1) | Pooled outcome | Primary-50 subset | Scrubbed contradicted-only |
|---|---|---|---|---|---|---|
| gpt-4o-mini | not estimable (98% flagged) | 1.0 | 1.0 | **INCONCLUSIVE** | INCONCLUSIVE | SUPPORTED (beta 0.62, p0 = 0.016, p1 = 0.21) |
| Qwen3.6-35b | 1.77 (0.50-3.25) | 0.010 | 0.284 | **PARTIAL** | INCONCLUSIVE | SUPPORTED (beta 0.79, CI 0.38-1.38, p0 = 0.003, p1 = 0.48) |

- Qwen's PARTIAL is weak: its proportional rules with tau >= 0.4 flag only 10-13% of factual passages, so failing to reject beta = 1 reflects few events.
- The scrubbed SUPPORTED results are one of several secondary analyses; they are not the headline.
- Flags cluster within passages: Pearson dispersion X2 = 269 (gpt) and 317 (Qwen) on 59 df, p < 0.0001, ICC about 0.21-0.26. The independence assumption of the compound formula fails.
- Length-minor-error confound (P(at least one minor inaccuracy) by length tercile): 0.84, 0.76, 0.79, so the confound is weak.
- Clean-12 subset (factual passages with no annotated minor error): any-flag false-flag rate 11/12 (gpt, CI 0.62-1.00) and 9/12 (Qwen, CI 0.43-0.95).
- The spec bins [1-4], [5-9], [10+] were degenerate (n is almost always >= 10), so terciles of sub-claim counts (edges 15 and 19) were used and frozen before verification.

### 5.3 Self-consistent errors (replication of Tan et al. 2025)

- The preregistered definition counts stably-correct detections, so the 82-98% rates it produces are an artefact. They are reported unchanged. Per cell (rate of errors that were self-consistent): gpt 0.98 / 0.94 / 0.92 and Qwen 0.90 / 0.92 / 0.82 on TruthfulQA / HaluEval / WikiBio.
- A post-hoc "confident-wrong" version (clearly labelled) gives 18% / 26% / 54% (gpt-4o-mini) and 24% / 32% / 43% (Qwen). On that subset SC-YN and P(True) AUROC is mostly below 0.5. These figures were computed in-session and are not stored in `analysis.json`.

### 5.4 Depth (replication of Huang et al. 2024; gpt-4o-mini, TruthfulQA, n = 100)

| Depth | True positives | Cost | Cost per true positive |
|---|---|---|---|
| d0 | 42 | $0.0026 | $0.000062 |
| d1 | 41 | $0.0131 | $0.000320 |
| d2 | 41 | $0.0143 | $0.000348 |

Transitions: d0 to d1 = 1 correct-to-incorrect vs 2 incorrect-to-correct (McNemar p = 1.0); d1 to d2 = 3 vs 3 (p = 1.0). d1 costs about 5x d0 per true positive. The v0.1 drop at d = 2 is not replicated.

## 6. Phase 5: v0.3 controlled follow-up (`benchmark_v0.3/`, commit `116c6a3d`)

Design (preregistered before any v0.3 call): truncate each factual passage to its first n claims, n in {3, 6, 9, 12}, on the same 56 passages with at least 12 claims; add a strict flag (two independent calls must both say "not supported"); add Llama 3.3 70B (Parasail pinned). Passage-cluster bootstrap, 2,000 resamples. Spend **$0.24** of a $0.67 budget; parse rate 100% for all models; Llama probe passed (100% parsed, pinned provider).

| Model / flag | False-flag rate at n = 3 / 6 / 9 / 12 | beta (95% CI) | Outcome |
|---|---|---|---|
| gpt-4o-mini, strict (= lenient) | 0.43 / 0.64 / 0.88 / 0.95 | 1.24 (0.90-1.67) | SUPPORTED |
| Qwen3.6-35b, strict | 0.18 / 0.43 / 0.59 / 0.71 | 1.30 (0.93-1.80) | SUPPORTED |
| Qwen3.6-35b, lenient | 0.20 / 0.45 / 0.61 / 0.75 | 1.30 (0.93-1.79) | SUPPORTED |
| Llama 3.3 70B, strict | 0.30 / 0.54 / 0.64 / 0.73 | 0.91 (0.63-1.27) | SUPPORTED |
| Llama 3.3 70B, lenient | 0.36 / 0.57 / 0.66 / 0.75 | 0.80 (0.54-1.14) | SUPPORTED |

Whole-passage results (all claims):

| Model | k=0 vs k=1 agreement (kappa) | Strict false flags (CI) | Strict recall | Strict F1 (CI) |
|---|---|---|---|---|
| gpt-4o-mini | 0.95 | 0.98 (0.91-1.00) | 1.00 | 0.67 (0.59-0.75) |
| Qwen3.6-35b | 0.81 | 0.80 (0.68-0.89) | 0.97 | 0.70 (0.62-0.77) |
| Llama 3.3 70B | 0.94 | 0.87 (0.75-0.94) | 1.00 | 0.70 (0.61-0.78) |

Reading: the length effect is real and consistent with compounding, and the stricter flag did not fix the practical problem.
**Not an independent replication:** the passages and decomposition are test1's, and the prefix design and strict flag were chosen after seeing test1. Only the Llama and strict-flag numbers are new data. Six tests (3 models x 2 flags) were run with no multiplicity correction; all six are reported.

## 7. Phase 6: Varity v0.2.1 library reform (`varity/`, commit `9a6f2b32`; `benchmark_v0.2.1/validate.py`)

Change: `CheckResult` gains `response_risk` (fraction of claims the verifiers do not support, using the depth-0 and cross-check votes), `response_flagged` (only after you set a calibrated threshold), `review_queue`, and `Claim.risk`; the cross-check stage accepts an independent `cross_provider`. Per-claim flags and the default `depth` are unchanged. 89 library tests pass; ruff clean; mypy strict clean when targeting Python 3.11.

Offline validation on the stored traces, calling the library function; threshold calibrated inside 5-fold CV (40 repeats), never on the held-out fold:

| Rule | False flags on correct | Recall on hallucinated | F1 | Youden J (recall - false flags) | AUROC (95% CI) |
|---|---|---|---|---|---|
| any-flag (old), gpt-4o-mini | 0.98 | 1.00 | 0.67 | 0.02 | n/a (binary) |
| any-flag (old), Qwen | 0.83 | 0.97 | 0.69 | 0.13 | n/a |
| any-flag (old), Llama | 0.90 | 1.00 | 0.69 | 0.10 | n/a |
| response risk, gpt-4o-mini | 0.34 | 0.73 | 0.70 | 0.39 | 0.77 (0.69-0.85) |
| response risk, Qwen | 0.34 | 0.55 | 0.56 | 0.21 | 0.70 (0.60-0.78) |
| response risk, Llama | 0.23 | 0.63 | 0.67 | 0.40 | 0.78 (0.70-0.86) |
| gpt + Qwen (self + cross) | 0.31 | 0.74 | 0.71 | 0.42 | 0.78 (0.70-0.86) |
| gpt + Llama (self + cross) | 0.31 | 0.75 | 0.72 | 0.43 | 0.81 (0.73-0.88) |
| Qwen + Llama (self + cross) | 0.27 | 0.70 | 0.70 | 0.43 | 0.80 (0.71-0.87) |

Honest reading:
- The gain is a usable operating point (far fewer false alarms), not a better F1; any-flag reaches its recall by flagging nearly everything.
- Discrimination is weaker on long passages: AUROC 0.59-0.68 in the top length tercile versus 0.75-0.94 in the shorter two.
- The rule's form was chosen after seeing test1, on the same 121 usable passages (the pair table shows all three pairs; none was cherry-picked). This is not an independent test.
- The library supports two votes (self + one cross-check). A three-model average gave AUROC 0.81 in an exploratory script but is not reproducible through the library.
- A real end-to-end run of the library pipeline on fresh data has not been done.

## 8. Spend ledger

| Phase | Spend | Budget |
|---|---|---|
| v0.2 pilot | $0.026 | part of $1.00 |
| v0.2 main (including pilot) | $0.334 | $1.00 (abort $0.95) |
| v0.3 (including Llama probe) | $0.24 | $0.67 (abort $0.60) |
| v0.2.1 validation | $0 (offline) | n/a |

## 9. Consolidated limitations

- Two models in v0.2 (below the original "at least 3"); three in v0.3. One seed. 56-61 passages per class in the aggregation study, so CIs are wide.
- Decomposer fixed to gpt-4o-mini for all models; the sub-claim sets are therefore coupled.
- The "factual" WikiBio class contains minor inaccuracies, so some false flags are arguably correct; F1@5 penalises short passages.
- Dataset contamination cannot be ruled out; HaluEval has a length shortcut (answer length AUROC 0.96).
- v0.3 and v0.2.1 reuse the passages that shaped them: no independent confirmation yet. The factual WikiBio pool is exhausted.
- Self-verification does not detect confident errors, and the library reform does not change that.
- Extra tests (scrubbed variants, six v0.3 tests) were not corrected for multiplicity.

## 10. Where things are

| Item | Location |
|---|---|
| v0.2 (test1) preregistration, amendments, cost estimate | `benchmark_v0.2/preregistration.md`, `cost_estimate.md` (git tag `test1`) |
| v0.2 raw traces, analysis, tables, figures | `benchmark_v0.2/results/`, `tables/`, `figures/` |
| v0.3 preregistration and results | `benchmark_v0.3/preregistration.md`, `results/analysis_v03.json`, `figures/figure_1_prefix.pdf` |
| v0.2.1 library and docs | `varity/strategies/response_risk.py`, `docs/aggregation.md` |
| v0.2.1 validation | `benchmark_v0.2.1/validate.py`, `benchmark_v0.2.1/results.json` |
| Reproduce v0.2 tables | `python -m v02.analysis` in `benchmark_v0.2` (see `REPLICATION.md`) |
| Reproduce v0.3 analysis | `python -m v03.analysis` in `benchmark_v0.3` |
| Reproduce v0.2.1 validation | `python benchmark_v0.2.1/validate.py` |

## 11. Still to do

1. `preprint_draft.md` (8-10 pages): test1 as the exploratory run, v0.3 as the controlled follow-up, v0.2.1 as the practical reform.
2. An independent confirmation of the v0.2.1 rule on fresh data and a real pipeline run (needs new passages and a new budget).
3. The 20-passage hand-check of decomposed sub-claims (required only if a primary outcome were SUPPORTED; not triggered in v0.2, where the primary outcomes were INCONCLUSIVE and PARTIAL).
