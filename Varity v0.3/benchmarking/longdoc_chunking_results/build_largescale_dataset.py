"""Builds a large-scale, multi-domain quality dataset for empirically
benchmarking the v0.3.0 chunking architecture — real content, real human/
model-paired ground truth, >=5,000 labeled sentence-level units assembled
into long multi-domain documents.

Sources (all real, all with genuine ground truth, no synthetic text):
  - pminervini/HaluEval 'qa'            — 10,000 question/answer pairs,
    each with a real right_answer AND a real hallucinated_answer.
  - pminervini/HaluEval 'dialogue'      — 10,000 dialogue response pairs.
  - pminervini/HaluEval 'summarization' — 10,000 summary pairs.
  - pminervini/HaluEval 'general'       — 4,507 real ChatGPT responses to
    open user queries, each independently labeled hallucinated yes/no.
  - potsawee/wiki_bio_gpt3_hallucination — 238 passages, ~2,100 sentences,
    with real sentence-level human annotations (see build_longdoc_dataset.py
    and LONGDOC_DATASET.md for the detailed single-domain version of this).

Each source contributes "units" (one labeled sentence/response each) to one
large, shuffled pool, which is then packed into long documents — multiple
units per document, mixed across domains, until each document reaches
roughly TARGET_DOC_TOKENS. This gives density (many labeled units per
document) and diversity (five different real-world domains in the same
corpus) at a scale (>=5,000 units) a hand-written pilot cannot reach.

Output: Benchmarking/data/largescale_multidomain.jsonl
"""
import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _REPO_ROOT)

from datasets import load_dataset

from varity.utils import count_tokens

MODEL = "gpt-4o-mini"
SEED = 11
TARGET_DOC_TOKENS = 1000
QA_SAMPLE_ROWS = 1000
DIALOGUE_SAMPLE_ROWS = 1000
SUMM_SAMPLE_ROWS = 1000


def _unit(text: str, label: str, domain: str, source_id: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    return {"text": text, "label": label, "domain": domain, "source_id": source_id}


def load_unit_pool(rng: random.Random) -> list[dict]:
    units: list[dict] = []

    qa = load_dataset("pminervini/HaluEval", "qa", split="data")
    qa_idx = rng.sample(range(len(qa)), min(QA_SAMPLE_ROWS, len(qa)))
    for i in qa_idx:
        row = qa[i]
        units.append(_unit(row["right_answer"], "factual", "qa", f"qa_{i}_right"))
        units.append(_unit(row["hallucinated_answer"], "hallucinated", "qa", f"qa_{i}_hallu"))

    dlg = load_dataset("pminervini/HaluEval", "dialogue", split="data")
    dlg_idx = rng.sample(range(len(dlg)), min(DIALOGUE_SAMPLE_ROWS, len(dlg)))
    for i in dlg_idx:
        row = dlg[i]
        units.append(_unit(row["right_response"], "factual", "dialogue", f"dlg_{i}_right"))
        units.append(_unit(row["hallucinated_response"], "hallucinated", "dialogue", f"dlg_{i}_hallu"))

    summ = load_dataset("pminervini/HaluEval", "summarization", split="data")
    summ_idx = rng.sample(range(len(summ)), min(SUMM_SAMPLE_ROWS, len(summ)))
    for i in summ_idx:
        row = summ[i]
        units.append(_unit(row["right_summary"], "factual", "summarization", f"summ_{i}_right"))
        units.append(_unit(row["hallucinated_summary"], "hallucinated", "summarization", f"summ_{i}_hallu"))

    gen = load_dataset("pminervini/HaluEval", "general", split="data")
    for i, row in enumerate(gen):
        label = "hallucinated" if str(row.get("hallucination", "no")).strip().lower() == "yes" else "factual"
        units.append(_unit(row["chatgpt_response"], label, "general", f"gen_{i}"))

    wikibio = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    for i, row in enumerate(wikibio):
        sentences = row.get("gpt3_sentences", [])
        labels = row.get("annotation", [])
        for s_idx, (sentence, lbl) in enumerate(zip(sentences, labels)):
            binary = "factual" if lbl == "accurate" else "hallucinated"
            units.append(_unit(sentence, binary, "biography", f"wikibio_{i}_{s_idx}"))

    return [u for u in units if u is not None]


def pack_into_documents(units: list[dict], rng: random.Random) -> list[dict]:
    rng.shuffle(units)
    docs: list[dict] = []

    cur_units: list[dict] = []
    cur_tokens = 0
    doc_idx = 0

    def flush():
        nonlocal cur_units, cur_tokens, doc_idx
        if not cur_units:
            return
        parts: list[str] = []
        cursor = 0
        unit_records = []
        for u in cur_units:
            parts.append(u["text"])
            start = cursor
            end = start + len(u["text"])
            unit_records.append(
                {
                    "text": u["text"],
                    "label": u["label"],
                    "domain": u["domain"],
                    "source_id": u["source_id"],
                    "char_span": [start, end],
                }
            )
            cursor = end + 1
            parts.append(" ")
        text = "".join(parts).rstrip()
        docs.append(
            {
                "id": f"largescale_multidomain_{doc_idx:04d}",
                "source_dataset": "largescale_multidomain",
                "text": text,
                "n_tokens": count_tokens(text, MODEL),
                "n_units": len(unit_records),
                "domains_present": sorted({u["domain"] for u in cur_units}),
                "ground_truth": "hallucinated" if any(u["label"] == "hallucinated" for u in cur_units) else "factual",
                "unit_labels": unit_records,
            }
        )
        doc_idx += 1
        cur_units = []
        cur_tokens = 0

    for u in units:
        u_tokens = count_tokens(u["text"], MODEL)
        if cur_tokens + u_tokens > TARGET_DOC_TOKENS and cur_tokens > 0:
            flush()
        cur_units.append(u)
        cur_tokens += u_tokens
    flush()
    return docs


def main() -> None:
    rng = random.Random(SEED)
    units = load_unit_pool(rng)
    print(f"Unit pool: {len(units)} labeled units across domains "
          f"{sorted({u['domain'] for u in units})}")

    docs = pack_into_documents(units, rng)
    # Packing boundaries (and the final leftover remainder) occasionally
    # produce a document under the library's 800-token chunk threshold —
    # drop those few so every document in the dataset actually exercises
    # chunking, which is the whole point of this corpus.
    before = len(docs)
    docs = [d for d in docs if d["n_tokens"] >= 800]
    for new_idx, d in enumerate(docs):
        d["id"] = f"largescale_multidomain_{new_idx:04d}"
    print(f"Dropped {before - len(docs)} documents under 800 tokens.")

    total_units_in_docs = sum(d["n_units"] for d in docs)

    out_path = os.path.join(_HERE, "data", "largescale_multidomain.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_tokens = [d["n_tokens"] for d in docs]
    n_hallucinated_docs = sum(1 for d in docs if d["ground_truth"] == "hallucinated")
    hallucinated_units = sum(
        sum(1 for u in d["unit_labels"] if u["label"] == "hallucinated") for d in docs
    )

    print(f"Built {len(docs)} documents -> {out_path}")
    print(f"  total units embedded in documents: {total_units_in_docs}")
    print(f"  tokens/doc: min={min(n_tokens)} mean={sum(n_tokens)/len(n_tokens):.0f} max={max(n_tokens)}")
    print(f"  docs with >=1 hallucinated unit: {n_hallucinated_docs}/{len(docs)}")
    print(f"  units hallucinated: {hallucinated_units}/{total_units_in_docs} "
          f"({100*hallucinated_units/total_units_in_docs:.0f}%)")

    from collections import Counter
    domain_counts = Counter(u["domain"] for d in docs for u in d["unit_labels"])
    print(f"  unit counts by domain: {dict(domain_counts)}")


if __name__ == "__main__":
    main()
