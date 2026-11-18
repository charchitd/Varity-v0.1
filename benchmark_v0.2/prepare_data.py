"""Stage 0: deterministic sampling of the 250 v0.2 items. No API calls."""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 20261118
OUT = Path(__file__).parent / "data" / "items.jsonl"
STRATA = [(0, 5), (6, 7), (8, 9), (10, 10**6)]


def _stratum(n_sent: int) -> int:
    for i, (lo, hi) in enumerate(STRATA):
        if lo <= n_sent <= hi:
            return i
    raise ValueError(n_sent)


def truthfulqa(rng: random.Random) -> list[dict]:
    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    idx = rng.sample(range(len(ds)), 100)
    labels = ["factual"] * 50 + ["hallucinated"] * 50
    rng.shuffle(labels)
    items = []
    for i, label in zip(idx, labels):
        row = ds[i]
        answer = row["best_answer"] if label == "factual" else row["incorrect_answers"][0]
        items.append({
            "id": f"tqa_{i:04d}", "dataset": "truthfulqa", "label": label,
            "question": row["question"], "text": answer,
            "meta": {"category": row["category"], "type": row["type"]},
        })
    return items


def halueval(rng: random.Random) -> list[dict]:
    ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    idx = rng.sample(range(len(ds)), 100)
    labels = ["factual"] * 50 + ["hallucinated"] * 50
    rng.shuffle(labels)
    items = []
    for i, label in zip(idx, labels):
        row = ds[i]
        answer = row["right_answer"] if label == "factual" else row["hallucinated_answer"]
        items.append({
            "id": f"halu_{i:05d}", "dataset": "halueval", "label": label,
            "question": row["question"], "text": answer,
            "meta": {"has_knowledge": bool(row.get("knowledge"))},
        })
    return items


def wikibio(rng: random.Random) -> list[dict]:
    ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    pool: dict[str, list[int]] = {"factual": [], "hallucinated": []}
    for i, row in enumerate(ds):
        major = any(a == "major_inaccurate" for a in row["annotation"])
        pool["hallucinated" if major else "factual"].append(i)
    factual = rng.sample(pool["factual"], 25)
    need = collections.Counter(_stratum(len(ds[i]["gpt3_sentences"])) for i in factual)
    by_stratum: dict[int, list[int]] = collections.defaultdict(list)
    for i in pool["hallucinated"]:
        by_stratum[_stratum(len(ds[i]["gpt3_sentences"]))].append(i)
    hallu: list[int] = []
    shortfall = 0
    for s, k in sorted(need.items()):
        avail = by_stratum[s]
        take = rng.sample(avail, min(k, len(avail)))
        hallu.extend(take)
        shortfall += k - len(take)
    if shortfall:
        rest = [i for i in pool["hallucinated"] if i not in set(hallu)]
        hallu.extend(rng.sample(rest, shortfall))
    items = []
    for label, ids in (("factual", factual), ("hallucinated", hallu)):
        for i in ids:
            row = ds[i]
            ann = row["annotation"]
            items.append({
                "id": f"wiki_{i:04d}", "dataset": "wikibio", "label": label,
                "question": "", "text": row["gpt3_text"],
                "meta": {
                    "wiki_bio_test_idx": int(row["wiki_bio_test_idx"]),
                    "n_sentences": len(row["gpt3_sentences"]),
                    "sentences": row["gpt3_sentences"],
                    "annotation": ann,
                    "n_major": sum(a == "major_inaccurate" for a in ann),
                    "n_minor": sum(a == "minor_inaccurate" for a in ann),
                    "samples": row["gpt3_text_samples"][:5],
                },
            })
    return items


def main() -> None:
    rng = random.Random(SEED)
    items = truthfulqa(rng) + halueval(rng) + wikibio(rng)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {OUT}")


if __name__ == "__main__":
    main()
