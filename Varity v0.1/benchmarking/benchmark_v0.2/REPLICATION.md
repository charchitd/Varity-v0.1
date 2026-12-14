# Replication guide (Varity v0.2-preprint)

Everything below is recomputed from `data/` and `results/traces/` only. No API key is needed to reproduce tables and figures.

| Deliverable | Command (run inside `benchmark_v0.2/`) | Reads |
|---|---|---|
| Sample (322 items + 17 pilot items) | `python -I prepare_data.py` (seed 20261118; downloads public datasets) | Hugging Face datasets |
| Pre-run gate report | `python -I descriptive_pre.py` | `data/items.jsonl`, `data/pilot.jsonl` |
| Risk simulations | `python -I qa/simulate_risks.py`, `qa/simulate_decision_rule.py`, `qa/simulate_dispersion.py` | `data/items.jsonl` |
| Tables 1 and 2, Figures 1 to 3, `results/analysis.json` | `python -m v02.analysis` | `results/traces/`, `data/subclaims.jsonl`, `data/bins.json` |
| Test suite (mock provider, no network) | `python -m pytest tests -q` | none |

Paid steps (not needed to replicate): `python -m v02.run --mode live --confirm-live --stage pilot` then `--stage main`.

## Files
- `preregistration.md`: decision rules and Amendments 1 to 11, in order. `cost_estimate.md`: budget revisions.
- `data/prompt_hashes.json`: SHA-256 of every prompt template (also stored in every trace).
- `results/cost_log.jsonl`: append-only; one line per billed call. `results/run_log.jsonl`: frozen-bins hash.
- `results/traces/<stage>/<model>/<item>__k<k>.json`: raw request prompts, replies, logprobs, usage, provider, cost.
- `results/derived/`: convenience files rebuilt from traces by the stages; analysis does not depend on them for Table 1.

## Pilot traces
Stages named `pilot_*`, `probe_*` use items outside the evaluated sets and are excluded from every analysis.
