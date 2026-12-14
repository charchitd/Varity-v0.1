# Varity v0.3: Cost Estimate (written and committed BEFORE any v0.3 API call)

Budget: **$0.67 total for v0.3** (user's choice: the remaining part of the original $1.00; test1 spent $0.334).
Hard abort in the runner: **$0.60**. Per-group caps below. Prices per 1M tokens (in/out), OpenRouter, fetched 2026-11-19.

| Model | Provider (pinned) | Price | Note |
|---|---|---|---|
| openai/gpt-4o-mini | OpenAI | 0.15 / 0.60 | k=0 pass reused from test1 (free) |
| qwen/qwen3.6-35b-a3b | Parasail | 0.10 / 0.90 | thinking off; k=0 reused from test1 |
| meta-llama/llama-3.3-70b-instruct | Parasail | 0.22 / 0.50 | new; logprobs supported |

## Line items (2,115 sub-claims; about 97 input and 17 output tokens per verify call, from test1 traces)

| # | Step | Calls | Projected | Cap |
|---|---|---|---|---|
| 1 | Llama probe (first 60 sub-claims, k=0) | 60 | $0.002 | $0.02 |
| 2 | Llama k=0 pass, all sub-claims | 2,115 | $0.06 | $0.12 |
| 3 | Llama k=1 pass (T=0.7) | 2,115 | $0.06 | $0.12 |
| 4 | GPT-4o-mini k=1 pass (T=0.7) | 2,115 | $0.05 | $0.10 |
| 5 | Qwen k=1 pass (T=0.7) | 2,115 | $0.06 | $0.12 |
| | **Projected total** | | **about $0.24** | |
| | Abort (2.5x projection, under budget) | | $0.60 | |

No decomposition (reused, hash-checked), no Table 1, no depth: out of scope for v0.3.
