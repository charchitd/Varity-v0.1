# largescale_multidomain — Large-Scale Quality Dataset

`data/largescale_multidomain.jsonl` — built by `build_largescale_dataset.py`.

## Why this exists

`longdoc_wikibio.jsonl` (24 documents, single domain) proved the dataset
methodology — real content, real ground truth, verified char spans — but is
too small and too narrow (one domain: biography) for a statistically
meaningful benchmark. This dataset scales that same methodology up using
four additional large, real, labeled sources.

## Sources (all real, all independently ground-truthed, zero synthetic text)

| Source | Rows pulled | Units contributed | Label |
|---|---|---|---|
| `pminervini/HaluEval` (`qa`) | 1,000 of 10,000 | ~1,978 (right + hallucinated answer per row) | real binary |
| `pminervini/HaluEval` (`dialogue`) | 1,000 of 10,000 | ~1,974 | real binary |
| `pminervini/HaluEval` (`summarization`) | 1,000 of 10,000 | ~1,974 | real binary |
| `pminervini/HaluEval` (`general`) | all 4,507 | ~4,448 | real binary, independently labeled (not a paired right/wrong design like the other three) |
| `potsawee/wiki_bio_gpt3_hallucination` | all 238 | ~1,880 sentences | real 3-class human annotation (collapsed to binary here; see `longdoc_wikibio.jsonl` for the full 3-class version) |

QA/dialogue/summarization rows are sampled (seed=11) rather than used in
full, to keep the corpus a manageable size while still clearing the 5,000+
unit target by a wide margin; `general` and `biography` are used in full
since they're the smaller sources.

## Method

Every source row is split into one or more "units" — one real labeled
sentence/response each, tagged with its domain and a `source_id` back to
the originating dataset row/sentence. All ~12,400 units are pooled,
shuffled once (seed=11), then packed greedily into documents up to ~1,000
tokens each (same greedy-packing idea as `varity/strategies/chunking.py`'s
own chunk assembly, applied here to build the corpus instead of to split
it). Each document is therefore a deliberately mixed-domain, multi-unit
long document — e.g. a QA answer next to a dialogue turn next to a
biography sentence — which is harder and more realistic than a
single-domain document for exercising claim decomposition.

Documents that land under 800 tokens (packing-boundary and final-remainder
artifacts) are dropped — the whole point of this corpus is to reliably
exceed the library's chunking threshold.

## This build's numbers (seed=11 — exact, not estimated)

- **12,254 labeled units** across 768 documents (804–1002 tokens each,
  mean 949).
- Domain counts: general 4,448 · qa 1,978 · summarization 1,974 ·
  dialogue 1,974 · biography 1,880.
- 5,138/12,254 units (42%) are `hallucinated` — a far more usable balance
  than the WikiBio-only dataset's 90% (because QA/dialogue/summarization
  are each exactly 50/50 by construction: one real right answer, one real
  wrong answer, per row).
- 767/768 documents contain at least one hallucinated unit — as with the
  WikiBio dataset, the document-level flag is nearly always "hallucinated"
  simply because each document bundles ~16 units; use `unit_labels[]`
  (per-sentence ground truth, with verified exact `char_span`) for a
  meaningful evaluation, not the document-level flag alone.
- All 12,254 `char_span` values verified byte-exact against `text` (zero
  mismatches, checked programmatically, not assumed).

## Schema (one JSON object per line)

```jsonc
{
  "id": "largescale_multidomain_0042",
  "source_dataset": "largescale_multidomain",
  "text": "...",                                  // full mixed-domain document
  "n_tokens": 958,
  "n_units": 16,
  "domains_present": ["biography", "dialogue", "general", "qa"],
  "ground_truth": "hallucinated",                  // "hallucinated" if ANY unit is
  "unit_labels": [
    {"text": "...", "label": "factual" | "hallucinated",
     "domain": "qa", "source_id": "qa_4821_right", "char_span": [0, 42]}
  ]
}
```

## Suggested use

Same evaluation design as `LONGDOC_DATASET.md`: run Varity (chunking on vs
off) per document, compare predicted claim verdicts against `unit_labels[]`
by span overlap (precision/recall/F1 per domain and overall), and compare
chunk-level `section_risks` against each unit's true label aggregated per
chunk. At 768 documents / 12,254 units this corpus supports an actual
statistically powered run — unlike the n=6 pilot, you do not need to treat
every result as directional. A live-API run over all 768 documents has a
real cost and time budget, though (see `Benchmarking/experiment_runner.py`'s
sequential-execution gap, not yet fixed) — sample a subset first
(e.g. `data[:N]` for the first full run) before committing to the full set.
