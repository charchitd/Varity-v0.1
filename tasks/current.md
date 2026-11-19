# Plan: Varity v0.2.1 (response-level reliability reform)

Evidence (benchmark_v0.2 tag `test1`, benchmark_v0.3): any-flag over about 17 claims flags 80-98% of correct passages and
the false-flag rate compounds with length (beta about 1). The fraction of claims flagged is length-stable and, with a
calibrated threshold, gives about 22-35% false flags at 55-77% recall; a cross-model average of fractions did best
(AUROC 0.81, CV F1 0.75, false flags 25%). Same-model re-asks add almost nothing (kappa 0.81-0.95). Extra depth showed no gain.

## Tasks
- [x] Offline evidence study on existing traces (scratchpad; to be reproduced in benchmark_v0.2.1/validate.py)
- [x] `varity/strategies/response_risk.py`: claim risk (votes), response risk (fraction), `calibrate_threshold`
- [x] models: `Claim.risk`, `CheckResult.response_risk/response_flagged/review_queue`, `VarityConfig.response_threshold`
- [x] checker: compute response risk; optional `cross_provider` (independent verifier) for the cross-check stage
- [x] public API passes `cross_provider`
- [x] tests (mock provider only), ruff, mypy --strict
- [x] benchmark_v0.2.1/validate.py using the library function on test1/v0.3 traces, results JSON
- [x] docs/aggregation.md, version 0.2.1, commit

## Decisions
- Default `depth` stays 2 (evidence is one model/dataset); docs recommend depth 1.
- Default `response_threshold` is None: the response verdict is only produced once calibrated (thresholds are model-specific).
- Per-claim dual-signal flagging is unchanged; the new response-level rule is additive and backward compatible.
