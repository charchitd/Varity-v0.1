# Varity v0.3.0

## Added
- Long-document chunked architecture: large inputs are split into overlapping
  chunks before claim decomposition, with stable claim IDs and section-level
  risk attribution carried across chunk boundaries.
- Response-level risk rule replacing the previous any-flag heuristic, plus
  cross-provider verification support.

## Fixed
- Chunk-overlap duplicate claims are now deduped, with exclusive section
  assignment per claim.
- LLM-provided `source_span` values are sanitized (reordered and clamped) to
  prevent invalid spans from corrupting downstream scoring.

## Benchmarking
- Real-API validation of the chunked long-document architecture.
- Paired empirical study (n=6) at production `max_claims=20`.
- Quality long-document dataset built from real WikiBio annotations.
- Large-scale multi-domain quality dataset (12,254 units) with checkpointed
  benchmark runs at 6/20/40/60/80 documents.
- Headline result: chunking improves claim recall ~1.7x with no precision
  loss, consistent at both n=40 and n=80. See
  `Benchmarking/PUBLISHABLE_RESULTS.md` for full writeup.

## Notes
- Open ablation not yet resolved: whether the recall gain comes from chunking
  itself or simply from the higher effective `max_claims` ceiling it enables.
  Flagged as a limitation in the benchmark report, not yet closed.
