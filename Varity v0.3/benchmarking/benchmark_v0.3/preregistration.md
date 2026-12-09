# Varity v0.3 Preregistration (written and committed BEFORE any v0.3 API call)

Parent: tag `test1` (v0.2 main run, commit 139df66). v0.2 files are untouched.

## Why v0.3
test1: any-flag rejected 83-98% of factual WikiBio passages (about 17 sub-claims each), so the length model was
unidentifiable (gpt-4o-mini) or weakly identified (Qwen). Two design changes follow from that, both aimed at
giving the length effect room to show:

1. **Controlled length manipulation (prefix design).** Instead of comparing different passages of different lengths,
   truncate each passage's sub-claim list (decomposition order) to the first n claims, n in {3, 6, 9, 12}, on the
   same passages. The passage set is fixed across n, which removes passage-composition and topic confounds.
2. **Stricter flag.** A sub-claim is flagged only if two independent verifier calls (k=0 at T=0, k=1 at T=0.7) BOTH
   return a verdict other than `supported`. This is "agree-2" (the **strict** flag). The test1 flag (k=0 alone) is the
   **lenient** flag and is reported alongside.

Plus a third model (Llama 3.3 70B, Parasail) to meet the original "at least 3 models" request.

## Honest scope
- Same 122 WikiBio passages and the same decomposition as test1 (the factual pool is exhausted: all 60 usable
  factual passages were used). v0.3 is therefore **not an independent replication**; the prefix design and the strict
  flag were chosen after seeing test1. Results are confirmatory only for the new Llama model and the new strict flag
  (no strict-flag data existed before this run); for gpt-4o-mini and Qwen the lenient numbers are a re-analysis.
- Decomposer remains gpt-4o-mini (fixed, reused by hash `ab237438...`). Single seed (20261118).

## Data and flags
- Eligible passages: factual WikiBio passages with >= 12 parsed sub-claims (56 of 60 at planning time).
- Verifier prompt: unchanged `VERIFY_USER_CLAIM` from v0.2 (hash recorded in every trace).
- Claim flagged (strict) iff verdict(k=0) != supported AND verdict(k=1) != supported. Lenient: verdict(k=0) != supported.
  A claim with an unparseable reply after the one re-ask counts as not flagged; the parse rate is reported and must be >= 95%.
- Passage-n flag y(p, n) = any claim among the first n is flagged.

## Primary analysis
For each model and each flag, fit cloglog P(y=1) = 1 - exp(-exp(a + beta log n)) on the stacked rows (p, n),
n in {3,6,9,12} (beta = 1 is the compound model 1 - (1-q)^n, beta = 0 is length-invariant).
Rows from one passage are correlated, so uncertainty uses a **passage-cluster bootstrap** (2,000 resamples, seed 20261118,
percentile 95% CI for beta). Outcome per model-flag:
- NOT_ESTIMABLE: y is constant over all rows.
- REFUTED: CI for beta excludes 1.
- SUPPORTED: CI excludes 0 and includes 1.
- INCONCLUSIVE: CI includes both 0 and 1 (also includes the case CI excludes 0 but not 1 impossible; see SUPPORTED).
**Primary outcome is the strict flag.** Lenient is secondary. 3 models x 2 flags = 6 tests, no multiplicity correction;
the paper must report all six.

## Secondary (descriptive)
- Passage-level (all claims): false-flag rate on factual and true-flag rate on hallucinated passages (exact CI), F1 with
  bootstrap CI, for strict and lenient.
- Agreement between k=0 and k=1 (Cohen's kappa) per model.
- Per-n flag rates with exact CIs.

## Gates and stopping
- Llama probe: first 60 sub-claims must parse at >= 95% and the provider must be the pinned one, else stop and report.
- Abort at $0.60. If a model's pass cannot finish within its cap, report the partial coverage and do not analyse that flag.
- Null or REFUTED results are reported as such.

## Limitations to state
Same passages as test1; two correlated verifier calls from one model are not independent annotators; strict flag
lowers recall; WikiBio factual class contains minor inaccuracies; decomposer shared across models.

## Post-run note (2026-11-19)
Run completed as preregistered: probe passed, no aborts, spend $0.24 of the $0.67 budget, parse rate 100% for all
models. All six prefix tests (3 models x strict/lenient) returned SUPPORTED. The strict flag barely differs from the
lenient one (k=0/k=1 kappa 0.81-0.95), so it did not fix the passage-level false-flag problem (80-98%). Same
passages as test1: not an independent replication. Results: `results/analysis_v03.json`, `figures/figure_1_prefix.pdf`.
