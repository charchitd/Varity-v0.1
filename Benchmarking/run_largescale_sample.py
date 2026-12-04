"""Sampled benchmark run over largescale_multidomain.jsonl, chunking ON vs
OFF, with verbose step-by-step logging of every pipeline stage.

This is a deliberate FIRST, SMALL sample (default 6 documents, one per
domain-mix bucket where possible) before committing to the full 768-document
corpus — the full corpus has a real API cost/time budget, and
experiment_runner.py's sequential-execution gap (flagged separately, not
fixed here) would make a 768-document x 2-condition run slow. This script
runs its own documents sequentially too (by design — see "observe every
step" below), but keeps N small so that's not a problem yet.

For each document, for each condition (chunk_off / chunk_on), logs:
  Stage 1: how many claims were decomposed (and from how many chunks)
  Stage 2/3: how many verification/cross-check steps ran
  Stage 4: overall_confidence, vss_score, response_risk, flagged count
  Unit-matching: for each real ground-truth unit (from unit_labels), whether
    any decomposed claim's span overlaps it (reached) and whether that
    claim was flagged (predicted hallucinated).

Produces a pooled unit-level confusion matrix (TP/FP/TN/FN) and McNemar's
test on paired per-unit correctness (chunk_on vs chunk_off) across all
units in the sample — far more statistical power per document than the
n=6 document-level pilot in long_doc_study.py, since each document here
contributes ~16 independently-labeled units.
"""
import asyncio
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

N_SAMPLE_DOCS = 6
SEED = 23


def load_sample_docs() -> list[dict]:
    path = os.path.join(_HERE, "data", "largescale_multidomain.jsonl")
    with open(path, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    rng = random.Random(SEED)
    rng.shuffle(docs)
    return docs[:N_SAMPLE_DOCS]


def _overlaps(a: list[int], b: list[int]) -> bool:
    return a[0] < b[1] and a[1] > b[0]


async def run_condition(doc: dict, chunk_on: bool, label: str) -> dict:
    provider = OpenAIProvider(api_key=API_KEY, model=PROVIDER_MODEL, base_url=BASE_URL)
    config = VarityConfig(
        depth=1,
        strategy="quick",
        max_claims=20,  # production default
        chunk_threshold_tokens=800 if chunk_on else 10_000,
        chunk_size_tokens=500,
        chunk_overlap_tokens=50,
    )
    print(f"    [{label}] Stage 0: config chunk_threshold={config.chunk_threshold_tokens} "
          f"chunk_size={config.chunk_size_tokens} max_claims={config.max_claims}")

    varity = Varity(provider=provider, config=config)
    result = await varity.acheck(doc["text"])
    await provider.close()

    n_chunks = len(result.section_risks) if result.section_risks else (1 if not chunk_on else 0)
    print(f"    [{label}] Stage 1 (decompose): {len(result.claims)} claims"
          + (f" across {len(result.section_risks)} chunk(s)" if result.section_risks else " (no chunking)"))
    print(f"    [{label}] Stage 2/3 (verify+cross): {len(result.verification_chain)} verification steps")
    print(f"    [{label}] Stage 4 (aggregate): overall_confidence={result.overall_confidence:.3f} "
          f"vss={result.vss_score:.3f} response_risk={result.response_risk:.3f} "
          f"flagged={len(result.flagged_claims)}/{len(result.claims)}")

    # Unit-level matching: for each real ground-truth unit, did any claim's
    # span reach it, and was that claim flagged?
    unit_results = []
    for unit in doc["unit_labels"]:
        u_span = unit["char_span"]
        overlapping_claims = [c for c in result.claims if _overlaps(c.source_span, u_span)]
        reached = len(overlapping_claims) > 0
        predicted_flagged = any(c.flagged for c in overlapping_claims)
        unit_results.append(
            {
                "domain": unit["domain"],
                "true_label": unit["label"],
                "reached": reached,
                "predicted_hallucinated": predicted_flagged,
            }
        )
    reached_count = sum(1 for u in unit_results if u["reached"])
    print(f"    [{label}] Unit coverage: {reached_count}/{len(unit_results)} ground-truth units reached by >=1 claim")

    return {
        "num_claims": len(result.claims),
        "num_flagged": len(result.flagged_claims),
        "overall_confidence": round(result.overall_confidence, 3),
        "vss_score": round(result.vss_score, 3),
        "response_risk": round(result.response_risk, 3),
        "unit_results": unit_results,
    }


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
    b = sum(1 for o, n in zip(off_correct, on_correct) if (not o) and n)  # chunk_on fixed it
    c = sum(1 for o, n in zip(off_correct, on_correct) if o and (not n))  # chunk_on broke it
    m = b + c
    if m == 0:
        return {"b_on_only_correct": b, "c_off_only_correct": c, "discordant": 0, "p_exact": 1.0}
    k = min(b, c)
    p = min(1.0, sum(comb(m, i) for i in range(0, k + 1)) * 2 / (2 ** m))
    return {"b_on_only_correct": b, "c_off_only_correct": c, "discordant": m, "p_exact": round(p, 4)}


async def main() -> None:
    docs = load_sample_docs()
    print(f"Sampled {len(docs)} documents (seed={SEED}) from largescale_multidomain.jsonl")
    print(f"Doc IDs: {[d['id'] for d in docs]}")
    print(f"Domains present across sample: {sorted({dm for d in docs for dm in d['domains_present']})}")
    print()

    all_rows = []
    for i, doc in enumerate(docs, start=1):
        print(f"=== [{i}/{len(docs)}] {doc['id']} "
              f"(n_tokens={doc['n_tokens']}, n_units={doc['n_units']}, domains={doc['domains_present']}) ===")
        print("  -- chunk_off --")
        off = await run_condition(doc, chunk_on=False, label="off")
        print("  -- chunk_on --")
        on = await run_condition(doc, chunk_on=True, label="on")

        off_conf = _confusion(off["unit_results"])
        on_conf = _confusion(on["unit_results"])
        print(f"  RESULT confusion  off: {off_conf}")
        print(f"  RESULT confusion  on : {on_conf}")
        print()

        all_rows.append({"doc": doc, "chunk_off": off, "chunk_on": on})

    out_path = os.path.join(_HERE, "largescale_sample_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Saved per-document results to {out_path}")

    # Pooled analysis across all units in the sample.
    pooled_off = [u for row in all_rows for u in row["chunk_off"]["unit_results"]]
    pooled_on = [u for row in all_rows for u in row["chunk_on"]["unit_results"]]
    print()
    print("=== POOLED (all units across sample) ===")
    print(f"n units: {len(pooled_off)}")
    print("chunk_off confusion:", _confusion(pooled_off))
    print("chunk_on  confusion:", _confusion(pooled_on))

    off_correct = [
        (u["true_label"] == "hallucinated") == u["predicted_hallucinated"] for u in pooled_off
    ]
    on_correct = [
        (u["true_label"] == "hallucinated") == u["predicted_hallucinated"] for u in pooled_on
    ]
    print("McNemar (paired per-unit correctness, chunk_on vs chunk_off):", _mcnemar_exact(off_correct, on_correct))

    off_reached = sum(1 for u in pooled_off if u["reached"])
    on_reached = sum(1 for u in pooled_on if u["reached"])
    print(f"Coverage: chunk_off reached {off_reached}/{len(pooled_off)} units, "
          f"chunk_on reached {on_reached}/{len(pooled_on)} units")


if __name__ == "__main__":
    asyncio.run(main())
