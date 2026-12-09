# Release Notes — Varity v0.3.3

**Type:** README/docs-only patch release
**PyPI package:** varity
**Date:** 2026-12-09

## Summary
No functional changes. Fixes stale links and path casing surfaced by a review
of the live PyPI listing.

## Changes
- README: fixed `Benchmarking/` → `benchmarking/longdoc_chunking_results/` in the
  "Reproduce" section (wrong casing, pointed at a path that no longer exists after
  the `Benchmarking/` → `longdoc_chunking_results/` rename).
- README: added a Changelog section summarizing 0.3.0–0.3.3, linking to
  `benchmarking/releases/` for full per-version notes.
- `docs/index.html`: fixed footer links from `github.com/charchitd/Varity-v0.1`
  to `github.com/charchitd/varity`, matching the Homepage/Repository URLs in
  `pyproject.toml`.
- `docs/medium_post.md`: fixed demo link from
  `charchitd.github.io/Varity-v0.1/` to `charchitd.github.io/varity/`.
- `benchmarking/releases/v0.3.0/RELEASE_NOTES.md`: fixed the same
  `Benchmarking/` casing/path references for consistency.

## Checklist
- [x] pyproject.toml / varity/__init__.py version bumped to 0.3.3
- [x] README updated
- [ ] Build sdist + wheel
- [ ] Upload to PyPI via twine
- [ ] Tag v0.3.3
- [ ] Merge into main
