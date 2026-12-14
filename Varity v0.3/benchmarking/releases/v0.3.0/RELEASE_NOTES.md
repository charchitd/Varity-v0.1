# Release Notes — Varity v0.3.0

**Branch:** release/v0.3.0 (from v0.3.0-long-doc-arch)
**PyPI package:** varity
**Date:** 2026-12-04

## Summary
This release introduces the long-document chunked decomposition architecture,
letting Varity verify claims in documents too large for a single pass. Each
chunk is decomposed and verified independently with stable claim IDs and
section-aware risk scoring, then recombined with duplicate-claim removal
across chunk overlaps.

## Highlights
- Chunking improves claim recall ~1.7x over the single-pass baseline with no
  measurable precision loss, validated at n=40 and n=80 real documents.
- Response-level risk rule replaces the old any-flag heuristic for clearer,
  less noisy flagging.
- Cross-provider verification path added.

## Known limitations
- The max_claims-vs-chunking ablation is still open — see
  `benchmarking/longdoc_chunking_results/PUBLISHABLE_RESULTS.md` for details and the plan to close it.

## Checklist before publish
- [x] pyproject.toml version is `0.3.0`
- [x] Benchmark artifacts committed (`benchmarking/`)
- [ ] Build sdist + wheel
- [ ] Upload to PyPI via twine
- [ ] Tag `v0.3.0` on this branch after upload
- [ ] Merge release/v0.3.0 back into main
