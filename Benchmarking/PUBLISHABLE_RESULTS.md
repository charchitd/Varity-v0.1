# Varity v0.3.0 — Publishable Results & Benchmark Guide

Branch: `v0.3.0-long-doc-arch` (unreleased). This document consolidates the
empirical evidence produced for the long-document chunking architecture into
a form suitable for a technical report, workshop paper, or supporting
material in a larger VSS (Verdict Stability Score) paper. It separates what
is genuinely novel from what is validated engineering, states the
methodology precisely, and gives exact numbers so results are reproducible.

---

## 1. What is actually novel here

Be precise about this before citing anything below as a "contribution":

| Claim | Status |
|---|---|
| Chunking long input before processing | **Not novel.** Standard technique (RAG, map-reduce summarization). |
| Stable `claim_id` instead of text-matching for internal joins | **Not novel.** Bug fix, not a research claim. |
| Per-section risk scores | **Not novel.** Product feature. |
| **LLM self-reported character spans are unreliable as a ground-truth matching key for claim decomposition** | **Novel, generalizable finding.** Directly useful to anyone evaluating claim-decomposition / fact-checking pipelines, not specific to Varity. This is the strongest, most citable result in this document — see §3. |
| **Chunked decomposition inside a *recursive self-verification* loop improves recall without precision loss, at a replicating, strengthening significance level as sample size grows** | **Validated applied-systems result.** Real and statistically solid, but an engineering/systems finding, not a new algorithm. Suitable for a technical report or workshop paper, not a top-tier ML venue on its own. |

**Open question not yet answered** (needed before claiming the *chunking*
mechanism itself, rather than merely removing the `max_claims` cap, drives
the effect): does simply raising `max_claims` to ~60 *without* chunking
reproduce the same recall gain? This ablation has not been run. Until it is,
the honest claim is "chunking recovers it," not "chunking is uniquely
necessary" — see §6.

---

## 2. Architecture summary (what changed, v0.2.1 → v0.3.0)

1. **Stable claim IDs.** `Claim.claim_id` (uuid4) added; `VerificationStep`
   now carries it. All internal joins (`SelfVerifier`, `CrossChecker`,
   `ConfidenceAggregator`, `response_risk`) key by `claim_id`, not claim
   text — fixes silent merging of unrelated claims that happen to share
   text (e.g. a repeated name/date in a long document).
2. **Chunked decomposition.** New `varity/strategies/chunking.py`.
   `should_chunk()` gates on `chunk_threshold_tokens` (default 800).
   `chunk_text()` splits on paragraph/sentence boundaries with overlap, with
   a hard-split fallback for text with no boundaries at all.
   `max_claims` becomes "per chunk" instead of a single global cap when
   chunking is active — this is the mechanism believed to fix the
   long-document claim-truncation problem (see open ablation, §6).
3. **Chunk-overlap claim dedup.** `RecursiveChecker._dedupe_overlapping_claims`
   removes near-duplicate claims (`difflib` ratio ≥ 0.85) whose spans
   overlap, introduced because chunk overlap was producing duplicate claims.
4. **Exclusive section-risk assignment.** `_compute_section_risks` assigns
   each claim to exactly one owning chunk (fixes double-counting a claim
   across overlapping chunk boundaries).
5. **`CheckResult.section_risks`** — per-chunk risk/flag breakdown, empty
   for short (non-chunked) input, so short-text behavior is unchanged.

Relevant commits: `fb3918de`, `359da2bf`, `e9756206`, `51b40f36`, `682a754a`.

---

## 3. Methodology finding: span-matching is a confound (the novel result)

### The bug
An early pilot (`run_largescale_sample.py`, n=6 documents) matched decomposed
claims to ground-truth units by **character-span overlap**
(`claim.source_span` vs. `unit["char_span"]`). Direct inspection — slicing
`text[span[0]:span[1]]` and comparing it to `claim.text` — showed **7 of 10
claims on a densely-packed, lightly-punctuated document had self-reported
spans pointing at unrelated parts of the text.** The LLM's own reported
offsets are not reliable; it is a byproduct of the generation, not a
measured fact.

### The consequence
Under span-overlap matching, the n=6 pilot found chunking **appears to make
verification worse**: McNemar b=5, c=15, p=0.0414 — chunking "broke" 3× more
units than it fixed. This result **reverses** once the ground-truth matching
is corrected (§4): the same architecture, evaluated correctly, shows
chunking helping by roughly the same ratio in the opposite direction.

### The fix
Replaced span-overlap matching with **text similarity**
(`difflib.SequenceMatcher` ratio ≥ 0.55 between a unit's real text and a
claim's decomposed text) in `run_largescale_batched.py`. This sidesteps
self-reported-offset accuracy entirely — it asks "does any claim's *content*
resemble this unit," not "does any claim's *claimed location* overlap this
unit's *claimed location*."

### Why this generalizes
Any benchmark of an LLM-based claim/fact decomposition pipeline that trusts
model-reported spans, offsets, or citations as ground truth for evaluation
— without independently verifying them — is at risk of this exact confound,
in either direction. This is the paper-worthy, reusable finding.

---

## 4. Benchmark Case 1 — n=40 documents, 647 units

**Dataset:** `data/largescale_multidomain.jsonl` (768 real documents, 5
domains: HaluEval qa/dialogue/summarization/general + WikiBio biography
sentences; see `LARGESCALE_DATASET.md`). Sample: first 40 of a seed=29
shuffle. **Model:** `openai/gpt-4o-mini` via OpenRouter. **Config:**
`depth=1, strategy="quick", max_claims=20`, `chunk_threshold_tokens=800`
(on) vs `10_000` (off, i.e. effectively disabled).

| Metric | chunk OFF | chunk ON |
|---|---|---|
| Coverage (unit reached by ≥1 claim, ratio ≥ 0.55) | 15% (99/647) | 24% (156/647) |
| Precision | 0.719 | 0.750 |
| Recall | 0.166 | 0.282 |
| **F1** | **0.270** | **0.409** |

**McNemar (paired per-unit correctness):** b=48 (on-only correct), c=24
(off-only correct), discordant=72, **p = 0.0063**.

---

## 5. Benchmark Case 2 — n=80 documents, 1253 units

Same dataset, model, config, and matching method as Case 1, extended to the
first 80 documents of the same seed=29 shuffle (strict superset of Case 1's
documents).

| Metric | chunk OFF | chunk ON |
|---|---|---|
| Coverage | 14% (173/1253) | 23% (282/1253) |
| Precision | 0.729 | 0.746 |
| Recall | 0.147 | 0.260 |
| **F1** | **0.245** | **0.385** |

**McNemar:** b=89, c=47, discordant=136, **p = 0.0004**.

*(An earlier 80-doc attempt partially failed when the OpenRouter key hit its
usage cap mid-run, producing 27 zero-claim/zero-signal rows; those
documents were identified — `num_claims == 0` in both conditions — purged,
and re-run cleanly after the key limit was raised. The numbers above are
from the clean re-run.)*

---

## 6. Meta-analysis: Case 1 vs. Case 2

| | Case 1 (n=40) | Case 2 (n=80) |
|---|---|---|
| F1 lift (absolute) | +0.139 | +0.140 |
| F1 lift (relative) | +51% | +57% |
| Precision delta | +0.031 | +0.017 (stable) |
| Recall ratio (on/off) | 1.70× | 1.77× |
| McNemar b:c ratio | 2.00:1 | 1.89:1 |
| p-value | 0.0063 | 0.0004 |

**Interpretation:**
- The effect's *magnitude* (F1 lift, recall ratio, b:c ratio) is essentially
  unchanged between n=40 and n=80. A measurement artifact or small-sample
  fluke would be expected to regress toward the null as n grows — instead
  the effect held steady while significance tightened by over an order of
  magnitude (p: 0.0063 → 0.0004).
- Treating the first 40 docs and the second 40 docs as two independent
  replications (b≈48,c≈24 and b≈41,c≈23 respectively, inferred by
  subtraction) gives consistent odds ratios (~2.0 and ~1.8) — the two halves
  of the data agree, which is the signature of a real, reproducible effect
  rather than a lucky first batch.
- Precision is flat to slightly improved in both cases — the recall gain is
  not a precision trade-off.
- Absolute recall remains low (26–28%) even with chunking on. The
  *relative* improvement is robust; the *absolute* detection rate is still
  a real limitation — most hallucinated units are still missed. This is
  the next ceiling to address, likely via the matching threshold or claim
  decomposition granularity, not chunking itself.

---

## 7. Known limitations (state these in any writeup)

1. **Single model** (`gpt-4o-mini`). Not yet validated on a second model —
   needed before claiming the effect generalizes across providers.
2. **No `max_claims`-only ablation yet.** Chunking changes two things at
   once: it splits the input *and* it removes the global 20-claim cap
   (making it per-chunk instead). It has not been shown that chunking is
   necessary — raising `max_claims` alone (no chunking) might reproduce
   some or all of the gain. **This is the critical next experiment before
   any claim that chunking specifically is the fix.**
3. **Matching threshold (0.55) is a fixed hyperparameter**, not swept. No
   sensitivity analysis yet on how results move with threshold choice.
4. **No confidence intervals**, only a point estimate + exact McNemar
   p-value. A bootstrapped CI on F1 would strengthen any writeup.
5. **Domain-pooled, not domain-stratified.** The 5 domains (qa, dialogue,
   summarization, general, biography) are pooled; the effect has not been
   shown to hold within each domain individually — it could be driven
   disproportionately by one or two domains.
6. **No held-out replication corpus.** Both cases draw from the same
   `largescale_multidomain.jsonl`. The independent `longdoc_wikibio.jsonl`
   (single-domain, real WikiBio annotations) has not been used as a
   confirmatory replication set for this specific comparison.

---

## 8. Reproduction guide

### Requirements
- `.env` in `Benchmarking/` with `OPENROUTER_API_KEY` (sufficient balance —
  the n=80 run costs a small amount of real API spend; a prior attempt
  failed mid-run when a $2.00 key limit was hit).
- Repo checked out on `v0.3.0-long-doc-arch`.
- `pip install -e ".[dev]"` from repo root.

### Dataset
Already built at `Benchmarking/data/largescale_multidomain.jsonl` (768
docs, 12,254 units). To rebuild from scratch:
```bash
python Benchmarking/build_largescale_dataset.py
```
See `LARGESCALE_DATASET.md` for schema and source breakdown.

### Running the benchmark
```bash
cd Benchmarking
python -u run_largescale_batched.py
```
- `CHECKPOINTS = [6, 20, 40, 60, 80]` in the script controls reported
  cumulative sample points (edit to change).
- The script is **resumable**: it loads `largescale_batched_results.jsonl`,
  skips any `doc_id` already present, and only runs the documents needed to
  reach the next checkpoint. Safe to interrupt and re-run.
- **Important:** if any row has `num_claims == 0` in both conditions, it
  indicates a provider failure (rate limit, key cap, transient error), not
  a real result — purge and re-run those specific `doc_id`s before trusting
  cumulative stats:
  ```python
  import json
  kept, dropped = [], []
  with open("largescale_batched_results.jsonl", encoding="utf-8") as f:
      for line in f:
          row = json.loads(line)
          (dropped if row["chunk_off"]["num_claims"] == 0 and row["chunk_on"]["num_claims"] == 0 else kept).append(row)
  with open("largescale_batched_results.jsonl", "w", encoding="utf-8") as f:
      for row in kept:
          f.write(json.dumps(row, ensure_ascii=False) + "\n")
  print(f"kept {len(kept)}, dropped {len(dropped)}: {[d['doc_id'] for d in dropped]}")
  ```
- Matching method, threshold, and model are constants at the top of
  `run_largescale_batched.py` (`TEXT_MATCH_THRESHOLD`, `PROVIDER_MODEL`,
  `SEED`) — change there, not inline, to keep runs comparable.

### Other benchmark scripts in this directory (for context, not required for the above)
- `long_doc_study.py` / `LONG_DOC_STUDY.md` — earlier, smaller (n=6)
  document-level paired study on synthetic-boundary real WikiBio text at
  production `max_claims=20`. Complementary, not a replication of §4–5.
- `run_largescale_sample.py` — the original n=6 pilot that used the
  (confounded) span-overlap matching described in §3. Kept for reference /
  as the "before" state of the methodology fix; **do not cite its numbers
  as a result**, only as evidence of the confound.

---

## 9. Suggested framing if writing this up

- **Primary citable claim:** "LLM self-reported claim spans are an
  unreliable ground-truth matching key for evaluating claim-decomposition
  pipelines; text-similarity matching is required, and the choice measurably
  reverses the sign of an architectural comparison" (§3). Frame as a
  methodology/pitfalls note — short paper, workshop paper, or a methods
  section in a larger evaluation paper.
- **Secondary claim:** "Chunked claim decomposition within a recursive
  self-verification pipeline improves recall on long multi-domain documents
  without precision loss (McNemar p=0.0004, n=80/1253 units), with the
  effect size and odds ratio stable across independent sample halves"
  (§4–6). Frame as a validated systems/applied result — technical report or
  supporting evidence, contingent on resolving the `max_claims`-ablation
  caveat in §6/§7 before claiming chunking itself (not just cap removal) is
  the active ingredient.
- Do not frame either as a novel algorithm or theoretical contribution —
  neither is.
