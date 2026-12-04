# Varity v0.4 plan (DRAFT, nothing paid has been run)

Merges `varity_benchmark_strategy.md` (scale, CHOKE framing) with the test1 / v0.3 / v0.2.1 evidence (preregistered design,
length compounding, response-risk rule). Written 2026-11-20. Needs a budget decision and a committed `cost_estimate.md` and
`preregistration.md` before any paid call.

## 1. Literature check of the strategy file's citations

| Citation in strategy file | Status | What is wrong or unverified |
|---|---|---|
| Simhi et al. 2025, "Trust Me, I'm Wrong", Findings of EMNLP 2025 (doi 10.18653/v1/2025.findings-emnlp.792) | Exists | CHOKE = the model answers correctly, then a trivial prompt perturbation makes it hallucinate with high certainty. It is not "errors that self-checks cannot see". The abstract says existing mitigations do worse on CHOKE; it gives no AUROC. The "AUROC 0.25-0.31" and "60-75% miss rate" are NOT in the abstract. Check the full text, or drop them. |
| Cheang et al. 2026, associated vs unassociated hallucinations (Findings of ACL 2026, doi 10.18653/v1/2026.findings-acl.34) | Exists | Title is "Do LLMs Really Know What They Don't Know?". It is about hidden-state probing, not verbalized or consistency detection. "AUROC 0.48-0.69 for AH" is not in the abstract. Its relevance to VSS is indirect. |
| Nikeghbal et al. 2026, "Who Flips?" (arXiv 2606.16011; ICML 2026; Findings EMNLP 2026) | Exists | It measures flips under counterarguments on MMLU (17.5-97.3% across 7 models). It is not a "forced-choice baseline noise floor". The strategy mischaracterises it. |
| HEAL, `yuxuani7/DSRF-HEAL` | Paper exists; repo NOT found | HEAL is arXiv 2506.15065 (Chakraborty et al.): 2,574 perturbed prompts (distractors, object removal, synonym swap, scene-task contradiction) on VirtualHome/BEHAVIOR, 12 LLMs + 3 VLMs. I could not find `DSRF-HEAL` or `yuxuani7`. It is an embodied-planning perturbation set, not "constructed to surface CHOKE" (it predates the CHOKE paper's venue). It has no per-claim factual labels. |
| Min 2023, Manakul 2023, Lin 2022, Li 2023 | Not re-checked | Standard, widely known. |

Consequence: the "z = CHOKE miss rate 55-75%" projection and the "supervisor outreach" headline have no verified source.
Do not quote them. HEAL cannot be a drop-in detection benchmark for a claim-decomposition pipeline.

## 2. Design decisions

Kept from our evidence: preregistration, pinned providers, per-stage caps, cluster bootstrap CIs, length-stratified analysis,
response-risk rule (v0.2.1) as the primary decision rule, any-flag as the comparison.

Taken from the strategy: more items per dataset, CHOKE framing as an exploratory arm.

Dropped: the depth 0/1/2 F1 projection (data show 42/41/41, p=1.0), the `confidence < 0.5` rule, HaluEval as primary.

| Arm | Data | n (target) | Purpose |
|---|---|---|---|
| A. Confirmation of v0.2.1 | FRESH long-form passages (new source, not WikiBio-121) | 150 factual + 150 hallucinated | Independent test of the response-risk rule; threshold fixed on the v0.2.1 data and frozen BEFORE the run |
| B. Short-form detectors | TruthfulQA (500) and length-matched HaluEval (500, bins matched on answer length) | 1,000 | Detector AUROCs with narrower CIs; removes the length shortcut |
| C. CHOKE-style probe (exploratory) | TruthfulQA/HaluEval items the model answers correctly unperturbed, then re-asked under 1 trivial perturbation (paraphrase, distractor sentence) | about 200 | Operationalises Simhi's definition directly: does VSS / response risk flag the perturbed wrong answers? |
| D. HEAL | Only if the repo is found AND a claim-level mapping is defined | 0 until verified | Parked |

Models: gpt-4o-mini, qwen3.6-35b, llama-3.3-70b (same pins). Verifier pairs for the cross-check: one independent model.

Primary preregistered outcomes (draft):
1. Arm A: AUROC and false-flag/recall at the frozen threshold, cluster-bootstrap CIs; rule beats any-flag on Youden J (CI excludes 0).
2. Arm B: VSS vs SC-YN vs P(True) vs length-only AUROC, paired bootstrap.
3. Arm C: detection rate on perturbed-wrong answers versus on unperturbed-wrong answers (exploratory; no confirmatory claim).

## 3. Budget (rough, to be replaced by cost_estimate.md)
Measured so far: v0.2 $0.33, v0.3 $0.24. Arm A about 300 passages x 17 claims x 2 verifiers is about 4x v0.3 per model; Arms B and C are
small per item. Estimate $1.50-2.50 total with the cheap models. Needs your approval of a number before anything is written as final.

## 4. Open items before any paid call
- [ ] Decide the fresh long-form source for Arm A (WikiBio pool is exhausted).
- [ ] Read the CHOKE full text to see how it defines perturbations and certainty, then lock Arm C.
- [ ] Confirm or drop HEAL (Arm D).
- [ ] Write `cost_estimate.md` and `preregistration.md`, commit, then run a probe.
