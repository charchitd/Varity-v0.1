# v0.3.0 Long-Document Architecture — Validation

Real-API validation (OpenRouter, `openai/gpt-4o-mini`) comparing the v0.3.0
chunked-decomposition path against the pre-v0.3.0 global-decompose behavior,
on the **same current codebase** (`v0.3.0-long-doc-arch` branch) by toggling
`chunk_threshold_tokens` above/below each test document's token count.

Script: `long_doc_validation.py`. Raw output: `long_doc_validation_results.json`.

## Method

Three synthetic biographical documents (Newton, Curie, Turing), each ~900–1100
tokens (well above the library's 800-token chunk threshold), built from real
factual paragraphs with one clearly false claim seeded in the final paragraph
(e.g. "Newton personally traveled to the Moon aboard a wooden rocket ship").
Earlier paragraphs are each repeated 3x before the final paragraph, which also
stress-tests the duplicate-claim-text collision bug (`claim_id` fix) alongside
the chunking fix.

`max_claims=3` is set intentionally low (production default is 20) so the
global-decompose truncation bug is observable on a ~1000-token document
without needing a 20+-claim document — this is a scaled-down analog of the
real bug for cost efficiency, not a production setting.

For each document, ran `Varity.acheck()` twice:
- **chunk_off**: `chunk_threshold_tokens=10000` (never chunks — mirrors
  pre-v0.3.0 behavior: one decompose call, `max_claims` applied globally).
- **chunk_on**: `chunk_threshold_tokens=800` (default — decomposes per chunk,
  `max_claims` applied per chunk, `section_risks` populated).

## Results

| Doc | chunk_off claims | chunk_off reaches error? | chunk_on claims | chunk_on flags the error's chunk? |
|---|---|---|---|---|
| Newton | 3 | No — last claim span ends at char ~528 of 5660; error is at char 5415+ | 15 | **Yes** — chunk 4 (char 5415–5660) risk=1.0, flagged=True |
| Curie | 3 | No — last claim span ends at char ~672 of 4790; error is at char ~4660+ | 12 | No — last chunk (char 4048–4790) risk=0.0; claim coverage inside that chunk still stops ~150 chars in, short of the error sentence |
| Turing | 3 | No — last claim span ends at char ~1033 of 5029; error is at char 4833+ | 12 | **Yes** — chunk 3 (char 4833–5029) risk=1.0, flagged=True |

## Interpretation

1. **Claim coverage**: `chunk_off` always caps at exactly `max_claims=3`
   claims drawn from the start of the document, regardless of document
   length. `chunk_on` scales coverage with document length (12–15 claims
   across 4–5 chunks) — this is root cause #1 from the architecture plan
   (silent truncation) directly confirmed fixed.
2. **Section localization**: `chunk_off` never produces `section_risks`
   (field is always empty pre-chunking). `chunk_on` gives a working,
   non-trivial per-chunk risk signal in all three documents — root cause #3
   (no section-level structure) confirmed addressed.
3. **Detection of the seeded error**: in 2/3 documents, `chunk_on` both
   *reaches* and correctly *flags with risk=1.0* the exact chunk containing
   the injected false claim — something `chunk_off` cannot do by
   construction, since it never decomposes that part of the document.
   In the third (Curie), `chunk_on` reaches much further into the document
   (char 4199 vs 672 of 4790) but the per-chunk `max_claims=3` cap (chosen
   for this test's cost efficiency) still truncates before the very last
   sentence inside the final chunk. At the production default
   (`max_claims=20`), a ~500-token chunk realistically contains far fewer
   than 20 claims, so this residual truncation would not occur — but it
   is worth noting as a limit of the chunk-level cap, not just the
   document-level one, and something to watch if `max_claims` is set very
   low relative to `chunk_size_tokens`.

## Conclusion

The core claims behind the v0.3.0 architecture are confirmed against real
model behavior, not just unit tests: chunking measurably restores claim
coverage and gives actionable section-level risk localization on long
documents, converting a structurally-guaranteed miss (chunk_off) into a
correctly localized detection in the majority of cases tested.

This is a small (n=3), cheap (single-key OpenRouter run) directional
validation, not a large-sample statistical benchmark. Before publishing,
consider a larger-sample run (10–20 long documents) if a stronger
statistical claim is wanted for the PyPI release notes or a paper.
