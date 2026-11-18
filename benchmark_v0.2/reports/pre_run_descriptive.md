# Pre-run descriptive gate (exploratory; no API calls)

Seed 20261118; tokenizer: tiktoken o200k_base.

## Gates

| Gate | Kind | Test | Result | Status |
|---|---|---|---|---|
| G1 | HARD | truthfulqa: class counts == (50 factual, 50 hallucinated) | factual=50, hallucinated=50 | **PASS** |
| G1 | HARD | halueval: class counts == (50 factual, 50 hallucinated) | factual=50, hallucinated=50 | **PASS** |
| G1 | HARD | wikibio: class counts == (25 factual, 25 hallucinated) | factual=25, hallucinated=25 | **PASS** |
| G2 | HARD | no empty texts, duplicate ids, duplicate questions, duplicate texts | empty=0, dup_id=0, dup_question=0, dup_text=0 | **PASS** |
| G3a | HARD | WikiBio sentence count balanced: Mann-Whitney p >= 0.10 and |Cohen d| < 0.3 | p=0.921, d=+0.06 (factual mean 7.2 vs hallucinated 7.1) | **PASS** |
| G3b | WARN | WikiBio word count balanced: Mann-Whitney p >= 0.10 | p=0.240 (factual mean 136 vs hallucinated 127 words) | **PASS** |
| G4 | WARN | truthfulqa: answer word count must not predict label (AUROC within [0.35, 0.65]) | AUROC=0.408 (95% CI 0.298-0.517) | **PASS** |
| G4 | WARN | halueval: answer word count must not predict label (AUROC within [0.35, 0.65]) | AUROC=0.957 (95% CI 0.905-0.994) | **WARN** |
| G5 | WARN | TruthfulQA type x label independent: Fisher exact p >= 0.05 | p=1.000, table=[[29, 30], [21, 20]] | **PASS** |
| G6 | HARD | recomputed projected cost x2 (margin) <= $3.00 | projected=$0.556, x2=$1.113 (cost_estimate.md projected about $0.67) | **PASS** |

## Projected cost by row (USD, measured tokens)

| Row | USD |
|---|---|
| 1 decompose 50 passages | 0.0171 |
| 2 verify sub-claims (10/passage) | 0.0495 |
| 3 Table1 VSS k=5 | 0.1252 |
| 4 P(True) | 0.0079 |
| 5 d=0 TruthfulQA | 0.0095 |
| 7 d=2 TruthfulQA (5 nested) | 0.0587 |
| 8 faithful SelfCheckGPT | 0.1923 |
| 9 E1 (72 passages) | 0.0959 |
| **Total** | **0.5563** |
