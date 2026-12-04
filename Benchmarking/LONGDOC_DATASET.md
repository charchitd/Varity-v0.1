# longdoc_wikibio — Quality Dataset for Long-Document Benchmarking

`data/longdoc_wikibio.jsonl` — built by `build_longdoc_dataset.py`.

## Why this exists

The project's existing `Benchmarking/data/selfcheckgpt.jsonl` (and the other
three dataset files) contain real short passages, but none exceed ~270
tokens — too short to ever trigger the v0.3.0 chunking path. The earlier
pilots (`long_doc_validation.py`, `long_doc_study.py`) used hand-written
synthetic biographies instead, which is fine for a quick mechanism check but
not for a real empirical claim: no independent ground truth, no sampling
process, author-selected error placement.

This dataset uses 100% real, independently human-annotated content instead.

## A bug found while building this

`Benchmarking/data_loader.py`'s `prepare_selfcheckgpt` compares each
sentence's annotation label to the integers `2`/`3`:
```python
has_major_hallucination = any(lbl == 3 for lbl in labels)
has_minor_hallucination = any(lbl == 2 for lbl in labels)
```
The real dataset (`potsawee/wiki_bio_gpt3_hallucination`) uses the **strings**
`'accurate'`, `'minor_inaccurate'`, `'major_inaccurate'` — this comparison
never matches, so `is_hallucinated` was always `False`. Every `ground_truth`
value `prepare_selfcheckgpt` ever produced was silently `"factual"`, even for
passages annotated entirely `major_inaccurate`. This is consistent with (and
likely explains) the earlier benchmark finding that "all 10 SelfCheckGPT
records are false positives" — the ground truth itself may have been wrong
in the opposite direction, meaning Varity's hallucinated predictions on
those records could have been *correct*, not false positives. `data_loader.py`
has not been patched by this script (out of scope here); `build_longdoc_dataset.py`
compares against the real string labels directly.

## Source

`potsawee/wiki_bio_gpt3_hallucination` (HuggingFace, `evaluation` split) —
238 GPT-3-generated Wikipedia biography passages, each with sentence-level
human annotations (`'accurate'` / `'minor_inaccurate'` / `'major_inaccurate'`).
This is the actual dataset behind the SelfCheckGPT paper's WikiBio
experiments — a real, citable, peer-reviewed benchmark, not synthetic text.

Per-passage stats across all 238 (measured directly, not assumed):
- Token length: min 108, mean 191, median 191, max 268 (gpt-4o-mini tokenizer)
  — confirms no single passage is long enough to exercise chunking on its own.
- 12 passages fully accurate, 77 fully inaccurate, 149 mixed.
- Within mixed passages, mean 38% of sentences are accurate — real documents
  are not binary, which is useful for sentence-level precision/recall, not
  just document-level accuracy.

## How the long documents are built

Each of the 238 real passages keeps its own sentences and labels untouched.
`build_longdoc_dataset.py` concatenates 5 real passages into one document
(≈800-1150 tokens each), where each original passage becomes one "section" —
directly comparable to one chunk under the library's chunking strategy.
Nothing in the text itself is synthetic; only the concatenation boundary is
introduced by this script, and it is recorded precisely (`sections[].char_range`).

Stratification: 12 of the 24 documents get exactly one guaranteed
fully-accurate passage mixed in as a clean negative-control section (random
sampling alone would starve most documents of one, since only 12/238
passages are fully accurate). Any document whose random draw still falls
under 800 tokens is padded with an extra passage until it clears the
threshold.

## Schema (one JSON object per line)

```jsonc
{
  "id": "longdoc_wikibio_003",
  "source_dataset": "longdoc_wikibio",
  "text": "...",                        // full concatenated document
  "n_tokens": 908,
  "n_sentences": 41,
  "n_passages": 5,
  "ground_truth": "hallucinated",       // "hallucinated" if ANY sentence is inaccurate
  "has_clean_control_section": true,
  "sentence_labels": [
    {"text": "...", "label": "accurate" | "minor_inaccurate" | "major_inaccurate",
     "char_span": [12, 85], "source_passage_idx": 103}
  ],
  "sections": [
    {"source_passage_idx": 103, "char_range": [0, 812],
     "is_hallucinated": false, "n_sentences": 8, "n_inaccurate_sentences": 0}
  ]
}
```

`sentence_labels[].char_span` and `sections[].char_range` were verified
byte-exact against `text` (every span round-trips to the original sentence).

## Dataset-level summary (this build, seed=7)

- 24 documents, 837-1147 tokens (mean 958) — all clear the 800-token
  chunking threshold. Re-running with a different `SEED` will resample
  passages and shift these numbers slightly.
- 24/24 documents are `ground_truth: hallucinated` at the document level
  (at least one inaccurate sentence somewhere) — expected, since this
  dataset's real-world base rate is that most GPT-3-generated bios contain
  at least one error. Document-level accuracy alone is not very informative
  here; use `sections[]` (which section) and `sentence_labels[]` (which
  sentence) for a meaningful evaluation, not just the document-level flag.
- ~90% of sections (concatenated passages) are hallucinated, ~10% clean —
  the 12 guaranteed-clean control sections are the main source of the clean
  10%.

## Suggested use

This is designed to replace the hand-written documents in
`long_doc_study.py` with real ground truth: run Varity (chunking on vs off)
per document, then compare predicted section risk/flags against each
section's real `is_hallucinated` label, and predicted claim-level verdicts
against `sentence_labels[].label` where a claim's span overlaps a sentence.
This gives a real confusion matrix (precision/recall/F1 on real human
annotations) instead of a single seeded-error hit/miss per document.
