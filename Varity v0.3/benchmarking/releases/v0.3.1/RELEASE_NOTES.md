# Release Notes — Varity v0.3.1

**Type:** README-only patch release
**PyPI package:** varity
**Date:** 2026-12-04

## Summary
No functional changes. This release exists solely to refresh the README
shown on PyPI, which cannot be edited after upload for a published version.

## Changes
- README rewritten to lead with v0.3.0's long-document chunked architecture:
  new "What's New" section, ASCII diagram of the chunking pipeline, and a
  Long-Document Benchmark section summarizing the ~1.7x recall improvement
  with no precision loss (n=40, n=80).
- Version strings bumped from 0.1.12 references to 0.3.1 across the README
  and CLI banner.

## Checklist
- [x] pyproject.toml / varity/__init__.py version bumped to 0.3.1
- [x] README updated
- [ ] Build sdist + wheel
- [ ] Upload to PyPI via twine
- [ ] Tag v0.3.1
- [ ] Merge into main
