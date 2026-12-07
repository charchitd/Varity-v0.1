"""Stage 0: deterministic sampling of the v0.2 items (322) and a disjoint pilot set. No API calls.

The first 250 lines of items.jsonl are identical to the original sampling; the 72 extension passages
(Amendment 4) are appended after them. The pilot set (Amendment 4, item 7) is disjoint from everything evaluated.
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 20261118
DATA = Path(__file__).parent / "data"
STRATA = [(0, 5), (6, 7), (8, 9), (10, 10**6)]


def _stratum(n_sent: int) -> int:
    for i, (lo, hi) in enumerate(STRATA):
        if lo <= n_sent <= hi:
            return i
    raise ValueError(n_sent)


def _qa_items(rng: random.Random, name: str) -> tuple[list[dict], set[int]]:
    if name == "truthfulqa":
        ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    else:
        ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    idx = rng.sample(range(len(ds)), 100)
    labels = ["factual"] * 50 + ["hallucinated"] * 50
    rng.shuffle(labels)
    items = []
    for i, label in zip(idx, labels):
        row = ds[i]
        if name == "truthfulqa":
            answer = row["best_answer"] if label == "factual" else row["incorrect_answers"][0]
            items.append({"id": f"tqa_{i:04d}", "dataset": name, "label": label, "question": row["question"],
                          "text": answer, "meta": {"category": row["category"], "type": row["type"]}})
        else:
            answer = row["right_answer"] if label == "factual" else row["hallucinated_answer"]
            items.append({"id": f"halu_{i:05d}", "dataset": name, "label": label, "question": row["question"],
                          "text": answer, "meta": {"has_knowledge": bool(row.get("knowledge"))}})
    return items, set(idx)


def _wiki_item(row: dict, i: int, label: str, subset: str) -> dict:
    ann = row["annotation"]
    return {
        "id": f"wiki_{i:04d}", "dataset": "wikibio", "label": label, "question": "", "text": row["gpt3_text"],
        "meta": {
            "subset": subset,
            "wiki_bio_test_idx": int(row["wiki_bio_test_idx"]),
            "n_sentences": len(row["gpt3_sentences"]),
            "sentences": row["gpt3_sentences"],
            "annotation": ann,
            "n_major": sum(a == "major_inaccurate" for a in ann),
            "n_minor": sum(a == "minor_inaccurate" for a in ann),
            "samples": row["gpt3_text_samples"][:5],
        },
    }


def _match_hallucinated(rng: random.Random, ds, factual_ids: list[int], available: list[int]) -> list[int]:
    need = collections.Counter(_stratum(len(ds[i]["gpt3_sentences"])) for i in factual_ids)
    by_stratum: dict[int, list[int]] = collections.defaultdict(list)
    for i in available:
        by_stratum[_stratum(len(ds[i]["gpt3_sentences"]))].append(i)
    out: list[int] = []
    shortfall = 0
    for s, k in sorted(need.items()):
        avail = by_stratum[s]
        take = rng.sample(avail, min(k, len(avail)))
        out.extend(take)
        shortfall += k - len(take)
    if shortfall:
        for s, k in sorted(need.items()):
            got = min(k, len(by_stratum[s]))
            missing = k - got
            while missing > 0:
                chosen = set(out)
                for t in sorted(by_stratum, key=lambda t: (abs(t - s), t)):
                    left = [i for i in by_stratum[t] if i not in chosen]
                    if left:
                        out.append(rng.choice(left))
                        missing -= 1
                        break
                else:
                    raise RuntimeError("hallucinated pool exhausted")
    return out


def wikibio(rng: random.Random) -> tuple[list[dict], set[int], object]:
    ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    pool: dict[str, list[int]] = {"factual": [], "hallucinated": []}
    for i, row in enumerate(ds):
        major = any(a == "major_inaccurate" for a in row["annotation"])
        pool["hallucinated" if major else "factual"].append(i)
    factual = rng.sample(pool["factual"], 25)
    hallu = _match_hallucinated(rng, ds, factual, pool["hallucinated"])
    items = [_wiki_item(ds[i], i, "factual", "primary50") for i in factual]
    items += [_wiki_item(ds[i], i, "hallucinated", "primary50") for i in hallu]
    f_extra = [i for i in pool["factual"] if i not in set(factual)]
    h_avail = [i for i in pool["hallucinated"] if i not in set(hallu)]
    h_extra = _match_hallucinated(rng, ds, f_extra, h_avail)
    items += [_wiki_item(ds[i], i, "factual", "extended") for i in f_extra]
    items += [_wiki_item(ds[i], i, "hallucinated", "extended") for i in h_extra]
    used = set(factual) | set(hallu) | set(f_extra) | set(h_extra)
    return items, used, ds


def pilot(rng: random.Random, tq_used: set[int], hv_used: set[int], wiki_used: set[int], wds) -> list[dict]:
    out: list[dict] = []
    tq = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    hv = load_dataset("pminervini/HaluEval", "qa", split="data")
    for i in rng.sample([j for j in range(len(tq)) if j not in tq_used], 3):
        r = tq[i]
        lab = rng.choice(["factual", "hallucinated"])
        out.append({"id": f"pilot_tqa_{i:04d}", "dataset": "truthfulqa", "label": lab, "question": r["question"],
                    "text": r["best_answer"] if lab == "factual" else r["incorrect_answers"][0], "meta": {"pilot": True}})
    for i in rng.sample([j for j in range(len(hv)) if j not in hv_used], 3):
        r = hv[i]
        lab = rng.choice(["factual", "hallucinated"])
        out.append({"id": f"pilot_halu_{i:05d}", "dataset": "halueval", "label": lab, "question": r["question"],
                    "text": r["right_answer"] if lab == "factual" else r["hallucinated_answer"], "meta": {"pilot": True}})
    spare = [i for i, row in enumerate(wds) if i not in wiki_used
             and any(a == "major_inaccurate" for a in row["annotation"])]
    chosen = rng.sample(spare, 3)
    rich = sorted((i for i in spare if i not in chosen),
                  key=lambda i: (-sum(a == "accurate" for a in wds[i]["annotation"]), i))[:8]
    for i in chosen + rich:
        it = _wiki_item(wds[i], i, "hallucinated", "pilot")
        it["id"] = f"pilot_{it['id']}"
        out.append(it)
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    tq, tq_used = _qa_items(rng, "truthfulqa")
    hv, hv_used = _qa_items(rng, "halueval")
    wk, wiki_used, wds = wikibio(rng)
    DATA.mkdir(parents=True, exist_ok=True)
    _write(DATA / "items.jsonl", tq + hv + wk)
    _write(DATA / "pilot.jsonl", pilot(rng, tq_used, hv_used, wiki_used, wds))
    print(f"wrote {len(tq) + len(hv) + len(wk)} items and pilot set to {DATA}")


if __name__ == "__main__":
    main()
