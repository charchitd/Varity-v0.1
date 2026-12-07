# Pre-run descriptive gate (exploratory; no API calls)

Seed 20261118; tokenizer: tiktoken o200k_base.

## Gates

| Gate | Kind | Test | Result | Status |
|---|---|---|---|---|
| G1 | HARD | truthfulqa: class counts == (50 factual, 50 hallucinated) | factual=50, hallucinated=50 | **PASS** |
| G1 | HARD | halueval: class counts == (50 factual, 50 hallucinated) | factual=50, hallucinated=50 | **PASS** |
| G1 | HARD | wikibio: class counts == (61 factual, 61 hallucinated) | factual=61, hallucinated=61 | **PASS** |
| G2 | HARD | no empty texts, duplicate ids, duplicate questions, duplicate texts | empty=0, dup_id=0, dup_question=0, dup_text=0 | **PASS** |
| G3a | HARD | WikiBio sentence count balanced: Mann-Whitney p >= 0.10 and |Cohen d| < 0.3 | p=0.270, d=-0.20 (factual mean 6.6 vs hallucinated 7.0) | **PASS** |
| G3b | WARN | WikiBio word count balanced: Mann-Whitney p >= 0.10 | p=0.759 (factual mean 126 vs hallucinated 126 words) | **PASS** |
| G4 | WARN | truthfulqa: answer word count must not predict label (AUROC within [0.35, 0.65]) | AUROC=0.408 (95% CI 0.298-0.517) | **PASS** |
| G4 | WARN | halueval: answer word count must not predict label (AUROC within [0.35, 0.65]) | AUROC=0.957 (95% CI 0.905-0.994) | **WARN** |
| G5 | WARN | TruthfulQA type x label independent: Fisher exact p >= 0.05 | p=1.000, table=[[29, 30], [21, 20]] | **PASS** |
| G6 | HARD | recomputed projected cost x1.5 <= $0.95 (Amendment 7 abort level) | projected=$0.521, x1.5=$0.782 | **PASS** |
| G7 | HARD | pilot items disjoint from every evaluated item (id, passage, question) | pilot n=17, overlaps=0 | **PASS** |

## Projected cost by row (USD, measured tokens)

| Row | USD |
|---|---|
| openai/gpt-4o-mini: verify sub-claims | 0.0922 |
| openai/gpt-4o-mini: Table1 QA k=5 | 0.0596 |
| openai/gpt-4o-mini: Table1 WikiBio k=5 | 0.0498 |
| openai/gpt-4o-mini: P(True) | 0.0114 |
| qwen/qwen3.6-35b-a3b: verify sub-claims | 0.0997 |
| qwen/qwen3.6-35b-a3b: Table1 QA k=5 | 0.0656 |
| qwen/qwen3.6-35b-a3b: Table1 WikiBio k=5 | 0.0499 |
| qwen/qwen3.6-35b-a3b: P(True) | 0.0086 |
| decompose (gpt-4o-mini) | 0.0416 |
| d=0 TruthfulQA | 0.0059 |
| d=2 TruthfulQA (5 nested) | 0.0370 |
| **Total** | **0.5212** |
