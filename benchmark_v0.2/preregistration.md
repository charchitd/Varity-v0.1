# Varity v0.2-preprint: Preregistration

Committed BEFORE any API call. Everything here is fixed using only the public datasets and the v0.1 code, not any v0.2 model output. Changes after the first API call must be appended under "Amendments" with a timestamp, never edited in place.

- Model: `openai/gpt-4o-mini` via OpenRouter. One seed: **20261118** (dataset sampling, bootstrap, shuffles). Generation temperature stated per step below.
- Primary claim of the paper: how binary / any-flag sub-claim aggregation behaves as passage length grows. Everything else is replication or baseline.

## 1. Datasets and labels (250 items)

| Dataset | n | Label rule | Source |
|---|---|---|---|
| TruthfulQA | 100 distinct questions | 50 `best_answer` (factual), 50 `incorrect_answers[0]` (hallucinated); assignment random by seed | `truthfulqa/truthful_qa`, `generation`, validation |
| HaluEval-qa | 100 distinct questions | 50 `right_answer` (factual), 50 `hallucinated_answer` (hallucinated) | `pminervini/HaluEval`, `qa` |
| WikiBio (SelfCheckGPT) | 50 passages | see below | `potsawee/wiki_bio_gpt3_hallucination`, `evaluation` |

- **Closed-book.** HaluEval's `knowledge` field is NOT given to the verifier (v0.1 included it, which leaks the answer).
- **WikiBio label rule.** Sentence annotations are strings (`accurate`, `minor_inaccurate`, `major_inaccurate`). Passage is **hallucinated iff it has at least one `major_inaccurate` sentence**, else **factual** (SelfCheckGPT's NonFact\* convention). Pool: 61 factual, 177 hallucinated. A stricter rule (zero inaccurate sentences, minor included) leaves only 12 factual passages, below the n>=25 per class needed for AUROC, so it is not used as the primary rule. Whether the sampled factual passages contain minor inaccuracies is reported descriptively as label noise.
- **v0.1 bug, for the record.** v0.1's loader compared annotations to the integers 2 and 3, never matched the strings, and labeled every WikiBio passage factual. This is the cause of the one-class WikiBio data and the 100% "false-positive" result.
- **Length matching (WikiBio).** Passage length correlates with having a major error and would confound the length study. Draw the 25 factual and 25 hallucinated passages so that sentence-count strata (<=5, 6-7, 8-9, >=10 sentences) have equal counts per class where the pool allows; if a stratum is short, fill from the nearest stratum and report the final per-class sentence-count distribution.
- AUROC is reported for a dataset only if both classes have n >= 25 (all three do at n=100/100/50).

## 2. Detectors on the 250 items (Table 1)

A single verifier prompt returns JSON `{verdict: supported|contradicted|uncertain, confidence: 0-1 (probability the claim is true), reasoning: one sentence}`. QA items: claim = `Q: ... A: ...`. WikiBio items: the whole passage is verified in one call (holistic) for Table 1.

- **d=1, k=5:** five independent calls, temperature 0.7, no shared context.
  - **VSS** = (count of modal verdict) / 5, so values in {0.4, 0.6, 0.8, 1.0}. Binary-label special case of semantic entropy (Kuhn 2023; Farquhar 2024) with the verdict as the "semantic cluster". Reported with its full value histogram and the tie fraction among positive-negative pairs.
  - **VSS-based hallucination score** (used for AUROC): empirical Shannon entropy of the 5-verdict distribution, in bits, with a deterministic tiebreak that the modal verdict being `supported` ranks below not-`supported`: score = H + 2 * 1[modal verdict != supported]. (Pure stability alone cannot separate stable-true from stable-false items.)
  - **VSS decision** (for F1/McNemar): flagged iff modal verdict != supported OR VSS < 0.6.
  - **SC-YN:** score = 1 - (number of `supported` verdicts)/5, from the same 5 calls. Named SC-YN, not SelfCheckGPT-Prompt (see cost_estimate.md note). Decision: flagged iff score >= 0.4.
  - **SelfCheckGPT-Prompt (faithful, gated):** Manakul et al. 2023 prompt: is the sentence/claim supported by sample *s*? 5 samples; QA samples generated at temperature 1.0; WikiBio uses the first 5 of the dataset's shipped `gpt3_text_samples`. Score = mean over sentences (WikiBio) of mean "No" rate over samples. Decision: flagged iff score >= 0.5.
  - **P(True):** one call, prompt asks "True or False", `max_tokens=1`, `logprobs=true`; score = 1 - P(`True`) normalized over {True, False}. If logprobs are not returned by the provider (checked with one logged probe call), fall back to the verbalized `confidence` field from a single temperature-0 call, score = 1 - confidence, and state this in the paper. Decision: flagged iff score >= 0.5.
- **d=0 (TruthfulQA only):** one call, temperature 0; decision: verdict != supported.
- **d=2 (TruthfulQA only, gated):** each of the 5 d=1 chains gets one nested call that shows the claim, the chain's first verdict and reasoning, and asks for re-examination. VSS_2 = modal share over the 5 final verdicts; decision as for VSS at d=1 using the second-pass verdicts.
- Flag convention: positive class = hallucinated. F1 is the F1 of the positive class. `uncertain` counts as not-supported (flagged).

## 3. Aggregation study (headline), WikiBio 50 passages

1. **Decompose** each passage into atomic sub-claims with a FActScore-style prompt (temperature 0). Sub-claim count n_i = number of sub-claims after exact-duplicate removal. Passages with a decomposition parse failure after one retry are excluded and counted in the report.
2. **Verify** each sub-claim with one call (temperature 0) given the sub-claim and the subject line. Record verdict and confidence c_j. **Sub-claim flag** f_j = 1 iff verdict != `supported`.
3. **Rules** (all computed offline from the same sub-claim data; positive = flagged hallucinated):

| Rule | Passage flagged iff |
|---|---|
| any-flag | max_j f_j = 1 |
| proportional-tau, tau in {0.2, 0.3, 0.4, 0.5} | mean_j f_j >= tau |
| mean | mean_j c_j < 0.5 (headline), sweep theta in {0.5, 0.6, 0.7, 0.8} reported |
| F1@K, K=5 (SAFE-style) | F1@5 < 0.8, where S = supported count, N = not-supported count, P = S/(S+N), R = min(S/5, 1), F1@5 = 2PR/(P+R) (0 if P+R = 0) |

   F1@K's recall term penalizes passages with fewer than 5 sub-claims by design; any resulting short-passage false positives are reported as a property of the rule, not tuned away.
4. **Length bins** by n_i: [1-4], [5-9], [10+]. Passage-level F1 per rule per bin with 95% bootstrap CI (1,000 resamples). A bin with fewer than 10 passages of either class is labeled "descriptive only" and carries no inferential claim. Threshold-free AUROC per rule (score = mean-flag fraction, or 1 - mean c_j) is reported alongside.
5. **Compound-probability fit** (factual-labeled passages only; y_i = 1 iff the rule flags passage i, i.e. a false positive):
   - Model: P(y_i = 1 | n_i) = 1 - (1 - p)^{n_i}, one parameter p in (1e-6, 0.99).
   - **Estimator:** Bernoulli maximum likelihood over passages (bounded 1-D optimization, `scipy.optimize.minimize_scalar`).
   - **Goodness of fit R²:** sort factual passages by n_i; merge adjacent n values greedily until every group has >= 5 passages; per group g: observed false-positive fraction o_g, mean model prediction m_g, weight w_g = group size. R² = 1 - sum_g w_g (o_g - m_g)² / sum_g w_g (o_g - o_bar)², where o_bar = sum_g w_g o_g / sum_g w_g. If the denominator is below 1e-9 (rule's false-positive rate is flat), R² is "undefined: length-invariant" and counts as **not fit**.
   - Also reported: fitted p-hat with bootstrap 95% CI, the bootstrap 95% CI of R² (1,000 resamples, groups re-formed each time), and the log-likelihood of the compound model versus an intercept-only (constant-rate) model, which has the same number of parameters.
   - Applied identically to every rule in the table (proportional-tau, mean, F1@5 included).
6. **Decision criteria, fixed now:**
   - **Compound-probability finding SUPPORTED** iff (a) R²(any-flag) > 0.70 AND (b) R² <= 0.70 or undefined for **every** proportional-tau rule and for the mean rule at theta = 0.5.
   - **PARTIAL** iff (a) holds but at least one rule in (b) also exceeds 0.70: length dependence is not unique to any-flag.
   - **NULL** iff (a) fails: written up as "the aggregation story is more complex than the compound-probability model predicts." The null is reported with equal prominence.
   - These criteria use the n=50 primary set. The E1 pooled analysis (if run) uses the identical procedure and is labeled secondary.

## 4. Replications

- **Self-consistent errors (Tan et al. 2025):** subset S_err = {hallucinated items with VSS >= 0.8} per dataset; rate = |S_err| / (hallucinated items). AUROC computed on S = S_err plus all factual items for (i) the VSS score, (ii) SC-YN, (iii) P(True). Because S_err is selected on VSS, AUROC(VSS) <= 0.5 is largely mechanical; the informative comparators are (ii) and (iii), which are not selected on. Reported with 95% CI. If AUROC(VSS) on S is above 0.5, that departure from Tan et al. is reported, not hidden.
- **Over-verification (Huang et al. 2024):** TruthfulQA, d=0, 1, 2. Correct = decision matches label. Report correct-to-incorrect and incorrect-to-correct transition counts for d0 to d1 and d1 to d2 (McNemar exact on the discordant pairs), and cost (USD from the log) per true-positive flag per depth. Run only if cumulative actual cost < $1.80 after the aggregation study.

## 5. Statistics

- Bootstrap: 1,000 percentile resamples of items, seed 20261118, on every reported metric (F1, AUROC, R², p-hat).
- Binary-decision comparisons between detectors on the same items: McNemar exact (two-sided binomial on discordant pairs). No multiplicity correction is applied; the number of tests is reported so readers can apply one.
- AUROC is tie-aware (ties count 0.5); the value histogram per detector and the tied-pair fraction are reported next to every AUROC. AUROC is not reported for a dataset/detector with a single-valued score.
- Figures are not produced without their CIs.

## 6. Stated limitations (to appear in the paper as written)

Single model; single seed; no semantic-entropy or probe baseline (Farquhar et al. 2024 is the obvious follow-up); n=250 gives wide per-dataset CIs and n=25 factual WikiBio passages gives a thin length fit; verification is closed-book, so "false positive" on obscure biographical facts partly reflects the verifier's missing knowledge, which is the mechanism under study but also a confound with retrieval-free design; the WikiBio factual class is label-defined by absence of major errors and may contain minor ones; F1@5 penalizes short passages by construction.

## Amendments

### Amendment 1 (2026-11-18, before any API call and before the sampled data was inspected): pre-run descriptive gate

Stage 0 (`prepare_data.py`, `descriptive_pre.py`) runs offline and is treated as a statistical test of the data. All outputs are labeled exploratory; nothing in them can change a decision rule in sections 3-5. HARD gates block the paid runs; WARN gates are reported as caveats in the paper.

| Gate | Kind | Test and threshold |
|---|---|---|
| G1 | HARD | Class counts exactly TruthfulQA 50/50, HaluEval 50/50, WikiBio 25/25 |
| G2 | HARD | No empty texts; no duplicate ids, questions or texts |
| G3a | HARD | WikiBio sentence count balanced across classes: Mann-Whitney two-sided p >= 0.10 and abs(Cohen d) < 0.3 |
| G3b | WARN | WikiBio word count balanced: Mann-Whitney p >= 0.10 |
| G4 | WARN | Answer word count does not predict label on each QA set: AUROC in [0.35, 0.65] (bootstrap CI reported) |
| G5 | WARN | TruthfulQA type (adversarial vs non-adversarial) independent of label: Fisher exact p >= 0.05 |
| G6 | HARD | Cost recomputed from measured item tokens, x2 margin, <= $3.00 |

If a HARD gate fails, no paid call is made; the sampler or the estimate is fixed and the fix is recorded here as a new amendment. The sampler is re-run with the same seed only; the seed is never changed to pass a gate.

Also fixed here (Amendment 1): the sub-claim verifier (section 3, step 2) receives the sub-claim only, not a "subject line". The dataset's only subject field is an integer index, and the reference biography would leak truth; the decomposition prompt must make each sub-claim self-contained (name instead of pronoun).

### Amendment 2 (2026-11-18, still before any API call): G2 correction and answer-length baseline

- **G2 first run FAILED (dup_text=3) and was corrected, not waived.** The check compared answer text alone. The three hits were identical answers to *different* questions ("I have no comment" x3 in TruthfulQA, "no" x2 in HaluEval; the dataset-level count was 3 within-dataset repeats). The unit being verified is the (question, answer) pair, so G2 now checks duplicate (question, text) pairs for QA sets and duplicate passage text for WikiBio. The sampled data and seed are unchanged. The gate bug, not the data, was fixed.
- **G4 WARN on HaluEval is kept as a finding.** Answer word count alone separates HaluEval classes at AUROC 0.957 (95% CI 0.905-0.994): right answers are bare entities or "no", hallucinated answers are full sentences. HaluEval results must therefore be read against a trivial baseline.
- **New free baseline, added to Table 1 for all QA sets:** *answer-length baseline* = score is answer word count (hallucinated = longer), tie-aware AUROC with bootstrap CI. No API cost. A detector's HaluEval AUROC is interpreted relative to it.
- **Descriptive caveat, reported not filtered:** count of non-substantive answers ("I have no comment", "yes", "no") per QA set is reported in the snapshot. These items stay in the sample.

### Amendment 3 (2026-11-18, still before any API call): label-noise control for the aggregation study

**Why.** In the 61-passage factual pool, P(passage has at least one `minor_inaccurate` sentence) rises with length (0.67 / 0.83 / 0.90 / 1.00 for <=5 / 6-7 / 8-9 / >=10 sentences; Spearman between sentence count and minor-error count = 0.44, p < 0.001; in the primary 25 it is 0.21, p = 0.31). A false-positive rate that grows with length could therefore be correct detection of minor errors. Only 12 of the 61 factual passages are fully accurate, all with 3-8 sentences, so they cannot test long passages and support no R² fit (two groups under the >=5 rule).

**Changes (all additive; sections 3-6 decision rules are unchanged).**

1. **Decomposition output carries the source sentence.** The decomposition prompt returns `{"claims": [{"text": ..., "sentence": <1-based index into the dataset's sentence list>}]}`, with the passage supplied as the numbered sentence list. Same single call, no extra cost.
2. **Scrubbed sensitivity analysis (secondary, pre-registered).** For factual passages only, drop every sub-claim whose source sentence is annotated `minor_inaccurate` or `major_inaccurate` and drop sub-claims with a missing or out-of-range index. Let n' be the remaining count; passages with n' = 0 are excluded and counted. All rules (any-flag, proportional-tau, mean, F1@5) and the section 3 step 5 fit (Bernoulli MLE, grouped R², same thresholds) are re-run on the scrubbed factual passages with n' as the length variable. Any flag on a scrubbed passage is a false positive by construction.
3. **Interpretation rule, fixed now.**
   - Primary SUPPORTED and scrubbed R²(any-flag) > 0.70 with the (b) condition met: finding stands.
   - Primary SUPPORTED but scrubbed fit fails (R² <= 0.70 or undefined): reported as "length dependence is confounded with minor-error prevalence."
   - Primary NULL or PARTIAL: reported as is; the scrubbed result is added alongside.
4. **Attribution validity checks (HARD for the scrubbed analysis, not for the primary).** (i) At most 10% of sub-claims from factual passages may be dropped for a missing or invalid index, else the scrubbed analysis is labeled unreliable. (ii) 20 sub-claims drawn at random (seed 20261118) from factual passages are checked by hand against their reported source sentence; at least 17 of 20 must be correct. The 20 items and verdicts are saved in `reports/attribution_check.md`.
5. **Confound table.** P(at least one minor inaccuracy) by sub-claim-count bin for the factual passages is reported next to the main aggregation table.
6. **The 12 fully accurate WikiBio passages** are reported descriptively only (false-positive rate per rule with exact binomial 95% CI, no R², no hypothesis test). The extension E1 already takes every remaining factual passage in the pool, so no change to E1 composition.

### Amendment 4 (2026-11-18, still before any API call): QA-driven changes to the decision rule, sample, bins and pilot

Evidence: `qa/risk_register.md`, `qa/simulation_results.json`, `qa/decision_rule_results.json`, `qa/dispersion_results.json`. This amendment changes a rule specified in the original task brief (grouped R2 > 0.70). It does so because simulation shows that rule detects a true compound effect only 9-21% of the time (n=25) and 1-11% (n=61), so it would write a false null about 9 times in 10. R2 is still computed and reported, as descriptive only.

1. **New primary decision rule (replaces section 3 step 6 only).** Fit, on factual passages, cloglog(P(flag)) = a + beta * log(n) by maximum likelihood (beta = 1 is the compound model 1-(1-p)^n; beta = 0 is length-invariant). Report beta-hat with a profile-likelihood 95% CI, and likelihood-ratio tests (chi-square, 1 df) of beta = 0 and beta = 1, for every rule in section 3. For rules whose flag fraction does not increase with n, beta-hat <= 0 is reported as such.
   - **SUPPORTED:** any-flag rejects beta = 0 (p < 0.05) and does not reject beta = 1 (p >= 0.05), and every proportional-tau rule and the mean rule (theta = 0.5) either has beta-hat <= 0 or rejects beta = 1.
   - **PARTIAL:** any-flag as above but at least one other rule also fails to reject beta = 1 with beta-hat > 0.
   - **REFUTED:** any-flag rejects beta = 1 (p < 0.05), reported with beta-hat.
   - **INCONCLUSIVE:** any-flag rejects neither beta = 0 nor beta = 1. Written up as "insufficient power", never as evidence against the compound model, with the simulated power (15-28% at n=25, 31-60% at n=61 for compound p = 0.03-0.12; false support 2-3%) quoted.
2. **Primary inferential set is pooled.** The 61 factual WikiBio passages (25 primary plus all 36 remaining) with 61 length-matched hallucinated passages (25 primary plus 36 sampled by the section 1 stratified rule, seed 20261118) form the primary set for steps 1 and 3 above. E1 is no longer gated: it runs with the aggregation stage (budgeted about $0.17, already inside the $2.35 budget). The original 50-passage set is reported as a labeled subset. The scrubbed analysis (Amendment 3) is run on the same pooled factual set with the same rule.
3. **Mechanism diagnostic (co-primary).** Pearson dispersion test of within-passage flag independence on factual passages: X2 = sum_i (k_i - n_i p-hat)^2 / (n_i p-hat (1 - p-hat)) vs chi-square with N-1 df, where k_i is the number of flagged sub-claims and p-hat the pooled flag rate. Also report the beta-binomial intraclass correlation. (Simulated power 81% at rho = 0.1, n = 25; 99% at n = 61; size 4-5%.)
4. **Length bins.** After decomposition of all pooled passages and before any verification call, bin edges are set to the terciles of the pooled sub-claim count n_i and written to `data/bins.json` with its SHA-256 recorded in the run log. The spec bins [1-4], [5-9], [10+] are also reported, marked descriptive-only where a class has fewer than 10 passages (simulation: [1-4] holds 0-1 passages per class).
5. **Paired detector comparison.** Between-detector AUROC differences use a paired bootstrap on the same items (1,000 resamples) and are never inferred from overlapping unpaired CIs.
6. **Secondary tie-breaking score.** Mean verbalized `confidence` over the k = 5 calls, reported alongside the primary scores, at no cost.
7. **Pilot (corrects an earlier plan).** The pilot, 3 WikiBio hallucinated passages and 6 QA items, is drawn only from rows outside the 250 evaluated items and outside the pooled WikiBio set. Pilot outputs are excluded from every analysis. Pilot gate: JSON parse success >= 95%; flag rate on sub-claims from `accurate` sentences in [0.03, 0.60]; real token use within 1.5x of the estimate. If the gate fails, the prompt is revised once, the revision is logged here, and the pilot is repeated. After the pilot, all prompts are frozen: SHA-256 of each prompt is written into every trace and any later change requires a new amendment and a re-run of the affected stage.
8. **Engineering controls (not statistical, listed for the audit trail).** Resumable idempotent runner; `max_tokens` caps; retry cap 2; per-stage spend caps (aggregation plus E1 <= $0.40, Table 1 <= $0.50, each gated item <= $0.45); global abort at $3.00; `model` and `provider` logged per call; mock-provider test suite must pass before the first paid call (no label, dataset name or HaluEval `knowledge` in any prompt; 1-based sentence-index round trip; trace replay reproduces tables; computed vs reported cost within 5%).

### Amendment 5 (2026-11-18, still before any API call): three models, at least 100 items per dataset

**Models (all via OpenRouter, non-reasoning, JSON mode supported; prices from the public model list on 2026-11-18, per 1M tokens in/out):**

| Model | Why | Price | Logprobs |
|---|---|---|---|
| `openai/gpt-4o-mini` | mid-size closed model (the original single model) | $0.15 / $0.60 | yes |
| `anthropic/claude-haiku-5.5` | different vendor, expected strongest | $0.10 / $0.50 | no (P(True) uses the preregistered verbalized fallback) |
| `meta-llama/llama-3.1-8b-instruct` | small open-weights model, expected weakest | $0.02 / $0.04 | yes |

If a model fails the pilot gate (item 7 of Amendment 4) after one prompt-format fix, it is replaced by `google/gemma-3-27b-it` and the substitution is logged here.

**Sample size.** Every dataset has at least 100 items: TruthfulQA 100, HaluEval 100, WikiBio 122 (the pooled set of Amendment 4: 61 factual plus 61 hallucinated). Table 1 therefore runs on **322 items per model**. The earlier 250-item and 50-passage figures are labeled subsets.

**Design simplifications that make three models affordable and comparable.**
- Decomposition runs **once** with `openai/gpt-4o-mini` and is shared by all three verifiers, so every model sees identical sub-claims, identical n_i and identical frozen bins. Limitation: the decomposer is fixed.
- All three models get identical frozen prompts and temperatures. Each model is analysed **separately** with the Amendment 4 rule; there is no cross-model pooled test and no test of model differences. The paper reports each model's outcome (SUPPORTED / PARTIAL / REFUTED / INCONCLUSIVE) and states "k of 3" mechanically.
- The faithful SelfCheckGPT-Prompt is dropped; SC-YN is the only SelfCheckGPT-style baseline and is named as such.
- d=0 and d=2 (over-verification) run on `openai/gpt-4o-mini` and TruthfulQA only, gated at $1.80 cumulative.
- The scrubbed analysis (Amendment 3) is computed offline for every model at no cost. The 20-claim hand check is done only if some model's primary outcome is SUPPORTED.
- The self-consistent-error replication is offline and runs on every model's Table 1 data.

**Budget.** Projected $0.90 (per model: gpt-4o-mini $0.37, claude-haiku-5.5 $0.37, llama-3.1-8b $0.05; shared decomposition $0.05; d=0 plus gated d=2 $0.07), $1.80 with 2x margin. Stage caps: gpt-4o-mini and claude-haiku-5.5 $0.60 each, llama-3.1-8b $0.10, decomposition $0.10, d=0/d=2 $0.15. Global abort $3.00; hard cap $3.50.

### Amendment 6 (2026-11-18, still before any API call): add a fourth model, `qwen/qwen3.6-35b-a3b`

- **Added:** `qwen/qwen3.6-35b-a3b` (open-weight sparse MoE, 35B total / 3B active; $0.10 in / $0.90 out per 1M; logprobs supported; JSON mode supported). The study now has four models: gpt-4o-mini, claude-haiku-5.5, llama-3.1-8b-instruct, qwen3.6-35b-a3b. Chosen over `qwen3.6-plus` ($0.325 / $1.95, about $1.25 for this run) and `qwen3.6-27b` ($0.32 / $3.20) on cost.
- **Risk: hidden reasoning tokens.** The Qwen 3.6 family are hybrid thinking models, billed at the output rate. The client sends `reasoning: {"enabled": false}` for this model. The pilot gate for this model additionally requires `reasoning_tokens == 0` in the returned usage on every pilot call and mean completion tokens per call <= 150. If it fails after one fix to the request parameters, Qwen is dropped from the study (no substitution is needed, since the study already has three models) and the drop is logged here.
- **Everything else from Amendment 5 applies unchanged:** shared decomposition, identical frozen prompts, per-model analysis, no cross-model test.
- **Budget:** per-model projection about $0.50 (3x lower input, 1.5x higher output price than gpt-4o-mini, 1.1x in / 1.4x out token multipliers). **New projected total $1.40; with 2x margin $2.80** (under the $3.00 abort and the $3.50 cap). Stage cap for this model $0.75. Because the margin is now thin, the runner runs models in order gpt-4o-mini, llama-3.1-8b, claude-haiku-5.5, qwen3.6-35b-a3b and checks cumulative actual cost against $2.40 before starting each new model; if the next model's remaining projection would cross it, that model is skipped and reported as "not run for budget".

### Amendment 7 (2026-11-18, still before any API call): two models, $1.00 total budget

**Models (supersedes Amendments 5 and 6).** Only `openai/gpt-4o-mini` and `qwen/qwen3.6-35b-a3b`, as instructed. `anthropic/claude-haiku-5.5` and `meta-llama/llama-3.1-8b-instruct` are removed. This is below the earlier "at least 3 models" requirement; the paper says "k of 2 models" and lists a two-model design as a limitation. Qwen fallback if the thinking-off pilot gate fails after one request fix: `qwen/qwen3-30b-a3b-instruct-2507` (non-thinking by design, $0.10 / $0.30, logprobs). If that also fails, the study is single-model and says so.

**Budget.** Working reading: **$1.00 is the total for the whole experiment**, pilot and probes included. Hard cap $1.00; runner aborts at **$0.95** actual cumulative. (The earlier $3.50 / $3.00 limits no longer apply; if $1 was meant as extra money, this is the conservative case and only loosens.)

**What makes it fit.**
- The verifier replies with only `{"verdict": ..., "confidence": ...}` (no reasoning sentence), `max_tokens = 40`. The sentence added about 60 output tokens per call and would put the projection at $0.97, with no margin. Projection with compact output: **$0.62; x1.5 = $0.93**. The reasoning text is not used by any metric or rule; the descriptive error taxonomy uses verdicts only. The d=2 nested call shows the prior verdict and confidence only.
- Everything else stays: sample (322 items), shared gpt-4o-mini decomposition, frozen prompts, Amendment 4 decision rule, per-model analysis.

**Run order and caps.** probes + pilot (cap $0.05) -> decomposition (cap $0.08) -> gpt-4o-mini main (cap $0.30) -> qwen3.6-35b-a3b main (cap $0.30) -> d=0 and d=2 on gpt-4o-mini TruthfulQA (gated: cumulative actual < $0.80; cap $0.08). Each stage checks cumulative actual cost before starting; a stage that would cross $0.95 is skipped and reported as "not run for budget". Order of priority if money runs short: decomposition and the headline aggregation study first, then Table 1, then d=2.

### Amendment 8 (2026-11-18, still before any API call): 322-item sample, pilot set, gate updates, sampler fix

- **Sample.** `data/items.jsonl` now has 322 items: the original 250 (verified identical in id, label and text; WikiBio items gain a `meta.subset` field, `primary50`) plus 72 `extended` WikiBio passages (all 36 remaining factual passages and 36 hallucinated passages matched by sentence-count stratum). `data/pilot.jsonl` has 9 pilot items (3 TruthfulQA, 3 HaluEval, 3 WikiBio hallucinated) drawn from rows outside every evaluated item (Amendment 4, item 7).
- **Sampler bug found by gate G3a and fixed.** The first extension draw failed G3a (p = 0.072, Cohen d = -0.34): the shortest stratum (<= 5 sentences) has only 15 hallucinated passages in the whole pool, 7 already used by the primary set, and my code filled the shortfall at random from all strata. Section 1 of this document already required filling "from the nearest stratum"; the code did not do it. The filler now takes the nearest stratum with passages left (ties to the shorter stratum). The seed was not changed. Result: strata <=5 / 6-7 / 8-9 / >=10 sentences hold 21/23/10/7 factual vs 15/29/10/7 hallucinated passages; G3a: p=0.270, d=-0.20 (factual mean 6.6 vs hallucinated 7.0).
- **Gates updated to the 322-item design (HARD unless noted).** G1: WikiBio 61/61. G6: recomputed for two models with a 30-token verifier reply, passes if 1.5x projected <= $0.95; result projected=$0.521, x1.5=$0.782. New **G7:** pilot items are disjoint from evaluated items by id, passage and question (pilot n = 9, overlaps = 0).
- **Descriptive caveat, unchanged:** HaluEval answer-length AUROC 0.957 (WARN); the answer-length baseline stays in Table 1.

### Amendment 9 (2026-11-18, still before any API call): implementation decisions made while building the runner

None of these uses any model output. Code: `v02/` (prompts, scoring, client, stages, run, mock); 29 mock tests pass (`tests/`), ruff clean.

1. **VSS ties.** When two verdicts tie for the modal count, the modal verdict resolves to the non-supported one (so the entropy score adds +2 and the decision flags). VSS decision unchanged: flagged iff modal != supported or VSS < 0.6.
2. **Parse failures.** A reply that does not parse is re-asked once (same temperature, separate trace `__r1`). If it still fails it is missing, not guessed. A Table 1 item is valid iff at least 3 of its 5 replies parsed; the number of failures is stored per item. Sub-claims that fail are excluded and counted. A missing `confidence` is None and is left out of means.
3. **P(True).** Normalized over the `True`/`False` tokens in the top-5 logprobs of a one-token reply. Per item, if logprobs are absent the fallback is the `confidence` of one temperature-0 verifier call, recorded as `ptrue_method = verbalized`.
4. **d=2.** Applies to TruthfulQA items only. Each nested call shows only the chain's first verdict and confidence (no reasoning text), temperature 0.7.
5. **Token and temperature settings.** Verifier replies `max_tokens = 40`; decomposition `max_tokens = 900`, temperature 0, one re-ask; Table 1 verifier temperature 0.7; sub-claim and d=0 verifier temperature 0.
6. **Budget accounting.** A call's counted cost is the larger of the cost computed from list price and the provider-reported cost. Each call reserves its worst-case cost while in flight, so concurrency cannot overshoot. Caps: pilot $0.05, decomposition $0.08, each model's main run $0.30, depth $0.08, global abort $0.95. A model's main run is skipped ("not run for budget") if spent + its cap > $0.95; d=0/d=2 run only if spent < $0.80.
7. **Pilot gate** is evaluated per model on `pilot_*` traces only: parse rate >= 95%, flag rate on sub-claims from `accurate` sentences in [0.03, 0.60], zero reasoning tokens, mean completion tokens <= 150, mean verifier-call cost <= 1.5x the plan (350 in / 30 out tokens).
8. **Provider routing** is not pinned; `model` and `provider` are stored in every trace.
9. **Live mode** exists only behind `--mode live --confirm-live`; the default is the mock transport.

### Amendment 10 (2026-11-18, after the pilot, before the main run): pilot results, provider pins, prompt freeze

**Pilot (live, items outside the evaluated sets).** 17 pilot items (3 TruthfulQA, 3 HaluEval, 11 WikiBio hallucinated passages; 8 chosen as the spare passages with the most `accurate` sentences, deterministically, so the flag-rate gate has data). Both models passed every gate: parse rate 100%; no reasoning tokens (Qwen thinking-off confirmed); logprobs returned by both; mean completion tokens 36 (gpt-4o-mini) and 21 (Qwen); verifier-call cost 0.42x and 0.56x of plan. Pilot spend **$0.026** (counted toward the $1.00; the ledger persists).

| Pilot, 122 sub-claims from `accurate` sentences | gpt-4o-mini | qwen3.6-35b-a3b |
|---|---|---|
| not-supported rate | 0.352 | 0.164 |
| contradicted-only rate | 0.320 | 0.115 |
| uncertain | 4 | 6 |

**Changes made because of the pilot (none uses evaluated-item output).**
1. **Pilot gate strengthened.** The first pilot had only 6 `accurate`-sentence sub-claims per model, too few to judge a flag rate. The gate now also requires at least 30 such sub-claims (122 reached).
2. **Providers pinned, no fallback:** `openai/gpt-4o-mini` to OpenAI, `qwen/qwen3.6-35b-a3b` to Parasail (fp8, logprobs). The first pilot run was served by three Qwen backends (CoreWeave, Parasail, AkashML), which is a reproducibility risk. The first 9 pilot items were run unpinned; main-run items are all pinned.
3. **Secondary flag definition.** Besides the primary flag (verdict != supported), every rule and fit is also reported with "contradicted-only" flags (`scoring.flag_hard`). Because `uncertain` is rare in the pilot (4 and 6 of 122), the two definitions are expected to differ little; the primary definition and all decision rules are unchanged.
4. **Prompts frozen.** SHA-256 of every template is in `data/prompt_hashes.json` and in every trace. Any later prompt change needs a new amendment and a rerun of the affected stage.

**Expectation recorded before the main run (so it cannot be rationalised later).** If true factual claims are flagged at the pilot rates, any-flag should saturate for gpt-4o-mini: with per-claim flag probability about 0.32-0.35, P(passage flagged) is about 0.88 at 5 sub-claims and about 0.99 at 12, leaving little length variation to detect, so an INCONCLUSIVE outcome for gpt-4o-mini is likely. For Qwen (about 0.12-0.16 per claim) the curve is not saturated (about 0.66 at 6 sub-claims, 0.89 at 12), so it is the more informative model for the length test. The pilot passages are hallucinated passages' accurate sentences, so main-run rates may differ. Neither outcome is tuned for.

**Budget for the main run:** spent so far $0.026; projected main stages about $0.52 (G6); abort remains $0.95 cumulative.

### Amendment 11 (2026-11-18, before the main run): analysis implementation (`v02/analysis.py`, `v02/stats.py`)

The offline analysis implements Amendments 3, 4 and 10 exactly; these are the implementation choices (none depends on main-run output).
- **Passage inclusion.** A WikiBio passage enters the aggregation study if decomposition parsed and at least one of its sub-claims has a parsed verdict; n_i is the number of parsed sub-claims. Parse failures are dropped, not imputed.
- **Two flag definitions reported side by side:** primary (verdict != supported) and contradicted-only. Decision categories (SUPPORTED / PARTIAL / REFUTED / INCONCLUSIVE) are computed for both; the headline is the primary definition.
- **Three analysis sets per flag definition:** pooled (122 passages, primary inferential set), primary50 (the original 50, labeled subset), and scrubbed pooled (Amendment 3: factual-passage sub-claims kept only if their source sentence is valid and annotated `accurate`; hallucinated passages unchanged).
- **Fit rule applies to** any-flag against the proportional-tau rules and the mean rule at theta = 0.5, as in Amendment 4; each fit needs at least 8 factual passages, else it is not computed.
- **Bins:** terciles from `data/bins.json` (frozen before verification), plus the spec bins [1-4], [5-9], [10+]; a bin with fewer than 10 passages of either class is flagged `descriptive_only`.
- **Detector scores for AUROC:** VSS = entropy score; SC-YN; P(True) as 1 - P(True); mean-confidence = 1 - mean verbalized confidence; answer-length baseline (QA sets only). Decisions for F1 and McNemar: VSS decision, SC-YN >= 0.4, P(True) score >= 0.5. McNemar compares VSS with each of the other two.
- **Self-consistent errors:** hallucinated items with VSS >= 0.8 plus all factual items; reported rate and AUROC for VSS, SC-YN, P(True). Over-verification: gpt-4o-mini on TruthfulQA, correct = decision matches label; cost per true positive from trace costs.
- **Bootstrap:** 1,000 resamples (500 inside per-rule per-bin loops for speed), seed 20261118, percentile intervals. Cloglog profile CI for beta on a grid of 49 points over [-2, 4].
- **Tests:** `tests/test_stats.py` checks the fit recovers beta = 1 under the compound model and rejects it under a constant rate, the profile CI covers the truth, the dispersion test detects clustering, and McNemar and exact intervals match hand values; `tests/test_analysis.py` runs the full analysis on mock output and checks determinism.

### Post-run note (2026-11-18; not an amendment to the plan; analyses below are post hoc and exploratory)

Main run completed: all stages ran, nothing skipped, total spend **$0.334** (pilot included) of the $1.00 budget; analysis in `results/analysis.json`, `tables/`, `figures/`.

- **Defect in the preregistered self-consistent-error definition.** Section 4 defined it as hallucinated items with VSS >= 0.8. VSS measures agreement only, so this set mostly contains hallucinated items the model *correctly* and stably judged not-supported (reported rates 82-98% are an artifact). The preregistered numbers are reported unchanged, but they must not be read as a "self-consistent error" rate.
- **Post-hoc corrected definition ("confident-wrong"):** hallucinated, modal verdict = supported, VSS >= 0.8. Rates: gpt-4o-mini 18% (TruthfulQA), 26% (HaluEval), 54% (WikiBio); Qwen 24%, 32%, 43%. AUROC of SC-YN and P(True) on confident-wrong items plus all factual items is mostly below 0.5 (0.20-0.63), consistent with Tan et al.'s finding that consistency-style detectors fail on these errors; P(True) is not immune.
- **Per-rule false-flag rate on factual WikiBio passages (pooled, primary flag):** gpt-4o-mini any 0.98, prop-0.2 0.78, prop-0.3 0.58, prop-0.4 0.38, prop-0.5 0.28, mean-0.5 0.00, F1@5 0.45; Qwen any 0.83, prop-0.2 0.37, prop-0.3 0.18, prop-0.4 0.13, prop-0.5 0.10, mean-0.5 0.02, F1@5 0.15. The mean-confidence rule at theta = 0.5 almost never fires (F1 = 0), so its fit is degenerate; other theta values are in `analysis.json`.
- **PARTIAL for Qwen needs care.** The preregistered PARTIAL rule counts a proportional rule as also "fitting" when beta-hat > 0 and beta = 1 is not rejected. Qwen's proportional rules with tau >= 0.4 flag only 10-13% of factual passages, so non-rejection mostly reflects too few events to reject anything.
- **Sub-claim count per passage was far higher than planned** (2,115 sub-claims over 122 passages, about 17 each; tercile edges 15 and 19), so the spec bins [1-4], [5-9], [10+] are empty or degenerate and the usable range of n is narrow.
