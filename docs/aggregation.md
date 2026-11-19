# Response-level aggregation (v0.2.1)

## What changed
`CheckResult` now carries a response-level verdict built from the **fraction** of claims that verifiers do not support:

| Field | Meaning |
|---|---|
| `response_risk` | Mean claim risk in [0, 1]. Claim risk = share of unsupported votes (depth-0 self verdict, plus the cross-check verdict if present). |
| `response_flagged` | `risk >= VarityConfig.response_threshold`; `None` until you set a threshold (see below). |
| `review_queue` | Claims with risk > 0, riskiest first. |
| `Claim.risk` | Per-claim risk. |

The per-claim dual-signal flags (`Claim.flagged`) are unchanged.

## Why
On 121 long WikiBio passages (about 17 claims each) with three verifier models, flagging a response when *any* claim is
flagged marked 83-98% of correct passages as hallucinated, and the false-flag rate grew with the number of claims checked
(consistent with 1 - (1 - p)^n; prefix-length fit beta = 0.9-1.3, 95% CIs include 1). Re-asking the same model agrees with
itself 81-95% of the time, so a second pass adds little. The fraction of claims flagged does not depend on length.

## Measured effect (offline, `benchmark_v0.2.1/validate.py`)
Threshold calibrated inside 5-fold CV (40 repeats). Same passages that informed the design, so treat as optimistic.

| Rule | False flags on correct | Recall on hallucinated | Youden J (recall - false flags) |
|---|---|---|---|
| any-flag (old), single model | 83-98% | 97-100% | 0.02-0.13 |
| response risk, single model | 23-34% | 55-73% | 0.21-0.40 |
| response risk, self + independent cross-check model | 27-31% | 70-75% | 0.42-0.43 |

F1 barely moves (any-flag 0.67-0.69; new 0.56-0.72) because any-flag buys its recall by flagging nearly everything.
AUROC of the risk score is 0.70-0.81 (CI roughly +/- 0.08). Discrimination is weaker on the longest passages
(AUROC 0.59-0.68 in the top length tercile versus 0.75-0.94 in shorter ones).

## How to use
```python
from varity import Varity, VarityConfig
from varity.strategies import calibrate_threshold

# 1. Calibrate on a few dozen labelled responses from YOUR model (thresholds are model-specific).
risks = [r.response_risk for r in results]          # results from varity.check(...)
t = calibrate_threshold(risks, [True, False, ...])  # True = contains a hallucination

# 2. Use it. An independent verifier model for the cross-check stage helps more than re-asking the same model.
v = Varity(provider, VarityConfig(response_threshold=t, depth=1), cross_provider=other_provider)
res = v.check(text)
res.response_flagged, res.review_queue
```

## Limits
- Validated on one long-form dataset (WikiBio), three cheap models, a gpt-4o-mini decomposer, one seed.
- The rule's form was chosen after seeing the first run; this is not an independent confirmation.
- Self-verification still misses errors the model is confident about; this does not fix that.
- `depth` default is unchanged (2). The one depth test (TruthfulQA, gpt-4o-mini, n=100) showed no gain from depth 2 over 1,
  so `depth=1` is a reasonable setting, but the evidence is thin.
