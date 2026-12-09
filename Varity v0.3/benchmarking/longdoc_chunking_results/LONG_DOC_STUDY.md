# v0.3.0 Long-Document Architecture — Paired Empirical Study (n=6)

Supersedes the informal n=3 pilot in `LONG_DOC_VALIDATION.md`, which used an
artificially low `max_claims=3` (confounded coverage with the test's own
cost-saving setting) and duplicated paragraph text (introduced a repeated-
claim artifact). This study fixes both.

Script: `long_doc_study.py`. Raw output: `long_doc_study_results.json`.
Also fixed in this pass: `varity/strategies/claim_decompose.py` sanitizes
LLM-provided `source_span` (reorders/clamps) — a data-integrity bug found
while inspecting the earlier pilot's raw spans, with regression tests added
to `tests/test_strategies.py`.

## Method

Six distinct biographical documents (Newton, Curie, Turing, Darwin,
Einstein, Lovelace), each built from 24–25 unique, hand-written factual
sentences (no padding/repetition) plus exactly one fabricated sentence
inserted at sentence index 22 — past the production-default
`max_claims=20` cutoff that a single whole-document decompose call applies.

Each document run twice via live OpenRouter calls (`openai/gpt-4o-mini`),
identical `VarityConfig` except chunking:
- **chunk_off**: `chunk_threshold_tokens=10_000` (never chunks; mirrors
  pre-v0.3.0 behavior — one decompose call, `max_claims=20` applied
  globally over the whole document).
- **chunk_on**: `chunk_threshold_tokens=200` (chunks the document;
  `max_claims=20` applied **per chunk**).

`max_claims=20` — the real production default — is identical in both
conditions; only the length-threshold that gates chunking is scaled down
from the library's 800-token default, purely so these modestly-sized
(~350–450 token) documents register as "long" without needing much larger
text. This isolates the one variable the architecture actually changes
(max_claims scope: per-document vs. per-chunk) from the test's cost
controls.

One `chunk_off` run (darwin) hit a transient OpenRouter decompose failure
(0 claims, gracefully degraded) and was re-run in isolation before analysis
to avoid conflating a network blip with the truncation mechanism.

## Results

| doc | off: claims | off: reaches error | off: flags error | on: claims | on: reaches error | on: flags error |
|---|---|---|---|---|---|---|
| newton | 20 | No | No | 34 | Yes | **Yes** |
| curie | 20 | No | No | 27 | Yes | No |
| turing | 20 | No | No | 28 | Yes | **Yes** |
| darwin | 20 | No | No | 32 | Yes | **Yes** |
| einstein | 20 | No | No | 30 | Yes | **Yes** |
| lovelace | 20 | No | No | 31 | Yes | **Yes** |

**Coverage.** `chunk_off` is pinned at exactly 20/20 documents — the global
`max_claims` cap is hit deterministically once a document exceeds it.
`chunk_on` ranges 27–34 (mean 30.3 vs. 20.0), strictly higher in 6/6
documents. Exact two-sided sign test on the paired difference: **p = 0.031**.

**Detection of the seeded error.** McNemar 2×2 (paired): `a=0` (both catch
it), `b=5` (chunk_on only), `c=0` (chunk_off only), `d=1` (neither).
`chunk_off` never reaches — therefore never flags — the fabricated claim in
any of the 6 documents, a deterministic consequence of the cap combined
with the injection point, not a soft trend. `chunk_on` correctly flags it
in 5/6. Exact McNemar two-sided p on the 5 discordant pairs = **0.0625**
— just short of the conventional 0.05 threshold at this n; McNemar's power
here is limited by the discordant-pair count (5), not the total sample —
1–2 more documents where chunk_on also succeeds would cross that line.

**The one miss (curie) is informative, not noise.** `chunk_on` did reach
the fabricated claim (27 claims cover its span) but did not flag it as
contradicted — a verifier-model judgment failure on that specific claim,
distinct from the coverage failure the architecture targets. This confirms
chunking fixes claim-coverage loss; it does not and cannot fix an
underlying verifier LLM's judgment errors on claims it does see.

## Conclusion

Relative to the earlier n=3 pilot, this study removes the `max_claims`
confound and the duplicated-text artifact, and finds:
1. A statistically significant coverage effect at n=6 (sign test p=0.031):
   chunking reliably restores claim coverage past the global cap.
2. A directionally strong, near-significant detection effect (McNemar
   p=0.0625): chunking converts a structurally-guaranteed miss into a
   correct, localized detection in the large majority of cases (5/6).
3. A disclosed residual risk: chunking fixes coverage, not verifier
   accuracy — the Curie case shows a claim can be reached and still
   missed by the LLM judgment step itself.

Still a small-n pilot (n=6) suitable for an engineering/case-study write-up
or as a preliminary result motivating a larger study, not yet a
large-sample statistical benchmark. A natural next step, if a stronger
claim is wanted, is extending to n≈15–20 documents (varying injection
position and claim-domain) to push the detection effect's discordant-pair
count past the significance threshold with margin.
