# Varity v0.2-preprint: Cost Estimate

Written and committed BEFORE any API call. Model: `openai/gpt-4o-mini` via OpenRouter only.

- List price (OpenRouter public `/models`, fetched 2026-11-18): **$0.15 / 1M input tokens, $0.60 / 1M output tokens**.
- Hard cap: **$3.50**. Stop-and-report threshold on the *estimate*: $3.00. Gate before optional spend: cumulative actual cost < **$1.80**.
- Actual cost is logged per call to `results/cost_log.jsonl` from the response `usage` block (tokens x list price; `usage.include=true` is requested so OpenRouter's own cost field is logged alongside). A runner aborts if cumulative actual cost reaches **$3.00**.

## Method

Per-call cost = `in_tokens * 1.5e-7 + out_tokens * 6e-7`. Token counts below are planning assumptions (short prompts, JSON outputs capped with `max_tokens`, one-sentence reasoning). The spec's own per-step allocations are shown for comparison; they are 3-15x above what the token model gives, so they are kept as ceilings, not forecasts.

| Typical call | in tok | out tok | $/call |
|---|---|---|---|
| Short-QA verify (question + answer) | 350 | 90 | 1.07e-4 |
| Whole-passage verify (WikiBio, ~170-tok passage) | 650 | 90 | 1.52e-4 |
| Sub-claim verify (single claim + passage context) | 350 | 90 | 1.07e-4 |
| Nested re-examination (d=2; sees prior verdict) | 450 | 90 | 1.22e-4 |
| Decompose one passage | 800 | 450 | 3.90e-4 |
| P(True) (logprob of one token, `max_tokens=1`) | 350 | 1 | 5.3e-5 |

## Line items

| # | Step | Calls | Spec alloc. | Projected | Budgeted (about 2x) | Cumulative budgeted |
|---|---|---|---|---|---|---|
| 1 | Decompose 50 WikiBio passages | 50 | $0.03 | $0.02 | $0.04 | $0.04 |
| 2 | Verify sub-claims, single call (about 500-750 calls) | 750 | $0.12 | $0.08 | $0.16 | $0.20 |
| 3 | Table 1: VSS d=1, k=5, 250 items (200 QA x5 + 50 passages x5) | 1,250 | $1.25 | $0.15 | $0.30 | $0.50 |
| 4 | P(True), 250 items | 250 | $0.03 | $0.02 | $0.04 | $0.54 |
| 5 | VSS d=0, TruthfulQA 100 | 100 | $0.05 | $0.01 | $0.03 | $0.57 |
| 6 | *Gate: cumulative actual < $1.80* | | | | | |
| 7 | VSS d=2, TruthfulQA 100 x k=5 nested | 500 | $0.90 | $0.06 | $0.12 | $0.69 |
| 8 | Faithful SelfCheckGPT-Prompt (see below), gated | 4,000 | n/a | $0.21 | $0.40 | $1.09 |
| 9 | Extension E1: aggregation study on up to 72 more WikiBio passages, gated | about 1,300 | n/a | $0.12 | $0.25 | $1.34 |
| 10 | Probe calls (logprob availability, JSON-mode sanity) | about 10 | n/a | <$0.01 | $0.01 | $1.35 |
| 11 | Reruns / parse failures buffer | | $1.00 | | $1.00 | **$2.35** |

- **Budgeted total (including 100% rerun buffer): $2.35.** Projected spend: about **$0.67**.
- Spec table total: $2.38 before buffer, $3.38 with buffer. The stop threshold ($3.00) is **not** exceeded by either the spec's figures (before buffer) or mine.
- Rows 8 and 9 are additions beyond the spec's list. Both are individually gated on cumulative actual cost < $1.80 and are skipped if the primary pipeline is not already complete and clean.

## Notes behind the numbers

- **Row 3.** QA items are one claim each (question + answer), so 5 verifier calls per item. WikiBio items in Table 1 are verified as whole passages (5 holistic calls), not 5 calls per sub-claim; the sub-claim study is row 2.
- **Row 7 (d=2).** Each of the 5 d=1 chains gets one nested re-examination call: 100 x 5 = 500 calls. The spec's $0.90 would imply about 1,500 tokens per call and an in/out price mix that does not match gpt-4o-mini; the gate is kept regardless.
- **Row 8, faithful SelfCheckGPT-Prompt.** The spec's version ("mean of k=5 yes/no scores from the same k=5 calls") is not Manakul et al.'s method: that method asks whether each sentence is supported by *separately sampled* generations. I run the spec's free variant, named **SC-YN** (k=5 verifier yes/no, cost 0), and additionally the faithful method (5 sampled answers per QA question, about $0.07 of generation; WikiBio uses the 20 samples shipped in the dataset, free; judge calls about $0.14). If row 8 is skipped for budget reasons the paper does not call SC-YN "SelfCheckGPT-Prompt".
- **Row 9, E1.** Only 25 factual WikiBio passages are in the primary set, which is thin for the central model fit. E1 adds up to 36 more factual and 36 length-matched hallucinated passages from the same dataset (decompose + single verify, same pipeline, about $0.0017 per passage). Primary conclusions are pre-registered on the n=50 set; E1 is a pre-registered secondary pooled analysis.
- **LongFact is cut.** It has no ground-truth labels without search-augmented annotation (SAFE), which is out of budget; passage-level F1 is undefined without labels. The spec marked it optional.
- **No semantic-entropy runs** (clustering needs NLI calls); stated in Limitations.
- Costs are for 1 seed; no multi-seed or multi-model runs.

## Revision 1 (2026-11-18): three models, 322 items (Amendment 5)

Supersedes the single-model line items above where they conflict. Prices: gpt-4o-mini $0.15/$0.60, claude-haiku-5.5 $0.10/$0.50, llama-3.1-8b-instruct $0.02/$0.04 per 1M tokens (in/out). Non-OpenAI token and verbosity multipliers assumed 1.1x in / 1.3-1.4x out.

| Item | gpt-4o-mini | claude-haiku-5.5 | llama-3.1-8b |
|---|---|---|---|
| Verify sub-claims (122 passages x 12, single call) | $0.156 | $0.149 | $0.018 |
| Table 1 QA, k=5 (200 items) | $0.106 | $0.102 | $0.012 |
| Table 1 WikiBio whole-passage, k=5 (122) | $0.092 | $0.082 | $0.012 |
| P(True), 322 items | $0.017 | $0.033 | $0.002 |
| **Per-model total** | **$0.372** | **$0.365** | **$0.045** |

Shared: decomposition once (gpt-4o-mini) $0.048; d=0 $0.011; d=2 (gated) $0.061. **Projected total $0.90; with 2x margin $1.80** (under the $3.00 abort and the $3.50 cap). Gate G6 will be re-run on the 322-item set before any paid call.

## Revision 2 (2026-11-18): fourth model (Amendment 6)

`qwen/qwen3.6-35b-a3b`, $0.10 / $0.90 per 1M tokens, reasoning disabled by request. Projected per-model total about $0.50 (about 1.5M input and 0.39M output tokens). **Projected total $1.40; with 2x margin $2.80.** Runner order and a $2.40 cumulative-actual check before each new model keep the $3.00 abort from being reached. If thinking cannot be disabled (pilot gate), the model is dropped and projected total returns to $0.90.

## Revision 3 (2026-11-18): two models, $1.00 total (Amendment 7)

Supersedes Revisions 1 and 2. Models: gpt-4o-mini ($0.15 / $0.60) and qwen3.6-35b-a3b ($0.10 / $0.90, thinking off). Verifier output 30 tokens per call (verdict + confidence only).

| Item | gpt-4o-mini | qwen3.6-35b-a3b |
|---|---|---|
| Verify sub-claims (122 passages x 12, single call) | $0.103 | $0.108 |
| Table 1 QA, k=5 (200 items) | $0.070 | $0.074 |
| Table 1 WikiBio whole-passage, k=5 (122) | $0.070 | $0.065 |
| P(True), 322 items | $0.017 | $0.013 |
| **Per-model total** | **$0.261** | **$0.259** |

Shared: decomposition once $0.048; d=0 $0.007; d=2 (gated) $0.043. **Projected total $0.62; x1.5 = $0.93; x2 = $1.24.** The runner aborts at $0.95 actual. With the reasoning sentence kept the projection is $0.97, which leaves no margin, hence the compact reply format.
