"""Batched, statistically-meaningful benchmark run over
largescale_multidomain.jsonl, chunking ON vs OFF.

Fixes two issues found in the n=6 pilot (run_largescale_sample.py):

1. Ground-truth matching now uses TEXT SIMILARITY (difflib ratio between a
   claim's text and a unit's real text), not char-span overlap. The pilot
   found that ~70% of decomposed claims' self-reported source_span pointed
   at the wrong part of the document on this densely-packed, lightly-
   punctuated multi-domain text — span-based matching was confounded by
   that, not a real measure of chunking's effect. Text similarity sidesteps
   self-reported-offset accuracy entirely. Raw claim text + span are still
   logged per document for transparency/debugging, not thrown away.

2. Documents are processed in BATCHES (default 10 docs/batch, up to 4
   batches = 40 docs, ~640 units) with a few documents running concurrently
   within each batch (asyncio.gather + semaphore) instead of one at a time
   sequentially. Cumulative pooled stats (coverage, confusion matrix,
   McNemar) are printed after every batch, so the result's stability can be
   watched live rather than committing to one fixed N blindly.
"""
import asyncio
import difflib
import json
import os
import random
import sys
from math import comb

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _REPO_ROOT)

from dotenv import dotenv_values

_env = dotenv_values(os.path.join(_HERE, ".env"))

from varity import Varity, VarityConfig
from varity.providers.openai import OpenAIProvider

API_KEY = _env["OPENROUTER_API_KEY"]
PROVIDER_MODEL = "openai/gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

SEED = 29
CHECKPOINTS = [6, 20, 40, 60, 80]
CONCURRENCY_PER_BATCH = 4
TEXT_MATCH_THRESHOLD = 0.55
OUT_PATH = os.path.join(_HERE, "largescale_batched_results.jsonl")


def load_sample_docs() -> list[dict]:
    path = os.path.join(_HERE, "data", "largescale_multidomain.jsonl")
    with open(path, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    rng = random.Random(SEED)
    rng.shuffle(docs)
    return docs[: max(CHECKPOINTS)]


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _best_match_ratio(unit_text: str, claims: list) -> float:
    norm_unit = _normalize(unit_text)
    best = 0.0
    for c in claims:
        ratio = difflib.SequenceMatcher(None, norm_unit, _normalize(c.text)).ratio()
        if ratio > best:
            best = ratio
    return best


async def run_condition(doc: dict, chunk_on: bool, label: str) -> dict:
    provider = OpenAIProvider(api_key=API_KEY, model=PROVIDER_MODEL, base_url=BASE_URL)
    config = VarityConfig(
        depth=1,
        strategy="quick",
        max_claims=20,
        chunk_threshold_tokens=800 if chunk_on else 10_000,
        chunk_size_tokens=500,
        chunk_overlap_tokens=50,
    )
    varity = Varity(provider=provider, config=config)
    result = await varity.acheck(doc["text"])
    await provider.close()

    unit_results = []
    for unit in doc["unit_labels"]:
        # Text-similarity match: does ANY decomposed claim's text resemble
        # this unit's real text closely enough to call it "the same claim"?
        best_flagged_ratio = 0.0
        best_any_ratio = 0.0
        matched_flagged = False
        for c in result.claims:
            ratio = difflib.SequenceMatcher(
                None, _normalize(unit["text"]), _normalize(c.text)
            ).ratio()
            if ratio > best_any_ratio:
                best_any_ratio = ratio
            if ratio >= TEXT_MATCH_THRESHOLD and c.flagged:
                matched_flagged = True
            if ratio >= TEXT_MATCH_THRESHOLD and ratio > best_flagged_ratio:
                best_flagged_ratio = ratio
        reached = best_any_ratio >= TEXT_MATCH_THRESHOLD
        unit_results.append(
            {
                "domain": unit["domain"],
                "true_label": unit["label"],
                "reached": reached,
                "best_match_ratio": round(best_any_ratio, 3),
                "predicted_hallucinated": matched_flagged,
            }
        )

    return {
        "num_claims": len(result.claims),
        "num_flagged": len(result.flagged_claims),
        "num_chunks": len(result.section_risks) if result.section_risks else 0,
        "overall_confidence": round(result.overall_confidence, 3),
        "vss_score": round(result.vss_score, 3),
        "response_risk": round(result.response_risk, 3),
        "claims_raw": [
            {"text": c.text, "flagged": c.flagged, "source_span": list(c.source_span)}
            for c in result.claims
        ],
        "unit_results": unit_results,
    }


async def run_one_doc(doc: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        off = await run_condition(doc, chunk_on=False, label="off")
        on = await run_condition(doc, chunk_on=True, label="on")
        return {"doc_id": doc["id"], "n_tokens": doc["n_tokens"], "n_units": doc["n_units"],
                "domains": doc["domains_present"], "chunk_off": off, "chunk_on": on}


def _confusion(unit_results: list[dict]) -> dict:
    tp = sum(1 for u in unit_results if u["true_label"] == "hallucinated" and u["predicted_hallucinated"])
    fn = sum(1 for u in unit_results if u["true_label"] == "hallucinated" and not u["predicted_hallucinated"])
    fp = sum(1 for u in unit_results if u["true_label"] == "factual" and u["predicted_hallucinated"])
    tn = sum(1 for u in unit_results if u["true_label"] == "factual" and not u["predicted_hallucinated"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3)}


def _mcnemar_exact(off_correct: list[bool], on_correct: list[bool]) -> dict:
    b = sum(1 for o, n in zip(off_correct, on_correct) if (not o) and n)
    c = sum(1 for o, n in zip(off_correct, on_correct) if o and (not n))
    m = b + c
    if m == 0:
        return {"b_on_only_correct": b, "c_off_only_correct": c, "discordant": 0, "p_exact": 1.0}
    k = min(b, c)
    p = min(1.0, sum(comb(m, i) for i in range(0, k + 1)) * 2 / (2 ** m))
    return {"b_on_only_correct": b, "c_off_only_correct": c, "discordant": m, "p_exact": round(p, 4)}


def print_cumulative_stats(all_rows: list[dict], batch_num: int) -> None:
    pooled_off = [u for row in all_rows for u in row["chunk_off"]["unit_results"]]
    pooled_on = [u for row in all_rows for u in row["chunk_on"]["unit_results"]]

    off_correct = [(u["true_label"] == "hallucinated") == u["predicted_hallucinated"] for u in pooled_off]
    on_correct = [(u["true_label"] == "hallucinated") == u["predicted_hallucinated"] for u in pooled_on]

    off_reached = sum(1 for u in pooled_off if u["reached"])
    on_reached = sum(1 for u in pooled_on if u["reached"])

    print(f"\n=== CUMULATIVE after batch {batch_num} ({len(all_rows)} docs, {len(pooled_off)} units) ===")
    print(f"  coverage: off {off_reached}/{len(pooled_off)} ({100*off_reached/len(pooled_off):.0f}%)  "
          f"on {on_reached}/{len(pooled_on)} ({100*on_reached/len(pooled_on):.0f}%)")
    print(f"  confusion off: {_confusion(pooled_off)}")
    print(f"  confusion on : {_confusion(pooled_on)}")
    print(f"  McNemar (paired per-unit correctness): {_mcnemar_exact(off_correct, on_correct)}")


async def main() -> None:
    docs = load_sample_docs()
    print(f"Loaded {len(docs)} candidate documents (seed={SEED}), "
          f"running to checkpoints {CHECKPOINTS}.")

    all_rows: list[dict] = []
    done_ids: set[str] = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                all_rows.append(row)
                done_ids.add(row["doc_id"])
    else:
        with open(OUT_PATH, "w", encoding="utf-8") as _f:
            pass  # create fresh

    if done_ids:
        print(f"Resuming: {len(done_ids)} documents already completed and loaded from {OUT_PATH}.")

    prev_checkpoint = 0
    for checkpoint in CHECKPOINTS:
        target_docs = docs[prev_checkpoint:checkpoint]
        batch_docs = [d for d in target_docs if d["id"] not in done_ids]
        prev_checkpoint = checkpoint

        if not batch_docs:
            print(f"\n--- Checkpoint {checkpoint}: already complete, skipping ---")
            print_cumulative_stats(all_rows, checkpoint)
            continue

        print(f"\n--- Checkpoint {checkpoint}: running {len(batch_docs)} new docs, "
              f"concurrency={CONCURRENCY_PER_BATCH} ---")

        sem = asyncio.Semaphore(CONCURRENCY_PER_BATCH)
        batch_results = await asyncio.gather(*(run_one_doc(d, sem) for d in batch_docs))

        with open(OUT_PATH, "a", encoding="utf-8") as f:
            for row in batch_results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        for row in batch_results:
            off_c, on_c = row["chunk_off"], row["chunk_on"]
            print(f"  {row['doc_id']}: off claims={off_c['num_claims']} flagged={off_c['num_flagged']} | "
                  f"on claims={on_c['num_claims']} chunks={on_c['num_chunks']} flagged={on_c['num_flagged']}")

        all_rows.extend(batch_results)
        print_cumulative_stats(all_rows, checkpoint)

    print(f"\nDone. Full per-document results in {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
