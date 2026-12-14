"""Builds a quality long-document dataset for empirically benchmarking the
v0.3.0 chunking architecture, from 100% real, human-annotated content.

Source: potsawee/wiki_bio_gpt3_hallucination (the actual SelfCheckGPT
WikiBio benchmark) — 238 GPT-3-generated biography passages, each with
sentence-level human annotations: 'accurate', 'minor_inaccurate', or
'major_inaccurate'.

Why concatenation: each individual passage is short (108-268 tokens, mean
191) and never triggers the library's chunking path on its own. Rather than
write synthetic long documents (as the earlier n=3/n=6 pilots did), this
script concatenates several real, independently-annotated passages into one
long multi-section document — 100% real content and real ground truth,
genuinely long, with each original passage becoming one "section" whose
true label is already known from the human annotation.

Bug fixed here (present in Benchmarking/data_loader.py's prepare_selfcheckgpt,
NOT fixed in that file by this script — see Benchmarking/README note):
that function compares annotation labels to ints (2, 3), but the dataset's
real labels are the strings 'minor_inaccurate'/'major_inaccurate'. That
comparison never matches, so every ground_truth it ever produced was
silently "factual". This script compares against the real string labels.

Output: Benchmarking/data/longdoc_wikibio.jsonl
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

PASSAGES_PER_DOC = 5
N_DOCS = 24
SEED = 7
MODEL = "gpt-4o-mini"


def load_passages() -> list[dict]:
    ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    passages = []
    for i, row in enumerate(ds):
        sentences = row.get("gpt3_sentences", [])
        labels = row.get("annotation", [])  # real values: 'accurate' | 'minor_inaccurate' | 'major_inaccurate'
        if not sentences or len(sentences) != len(labels):
            continue
        is_hallucinated = any(lbl != "accurate" for lbl in labels)
        passages.append(
            {
                "source_idx": i,
                "wiki_bio_test_idx": row.get("wiki_bio_test_idx"),
                "text": row.get("gpt3_text", ""),
                "sentences": sentences,
                "labels": labels,  # aligned 1:1 with sentences
                "is_hallucinated": is_hallucinated,
            }
        )
    return passages


def build_long_doc(doc_id: str, passages: list[dict]) -> dict:
    """Concatenates `passages` (in order) into one document, tracking each
    original sentence's char span and real ground-truth label, plus each
    passage's section char range for section_risks comparison."""
    parts: list[str] = []
    cursor = 0
    sections = []
    sentence_records = []

    for passage in passages:
        section_start = cursor
        for sentence, label in zip(passage["sentences"], passage["labels"]):
            parts.append(sentence)
            s_start = cursor
            s_end = s_start + len(sentence)
            sentence_records.append(
                {
                    "text": sentence,
                    "label": label,
                    "char_span": [s_start, s_end],
                    "source_passage_idx": passage["source_idx"],
                }
            )
            cursor = s_end + 1  # +1 for the joining space
            parts.append(" ")
        section_end = cursor - 1  # drop trailing space from the range
        sections.append(
            {
                "source_passage_idx": passage["source_idx"],
                "char_range": [section_start, section_end],
                "is_hallucinated": passage["is_hallucinated"],
                "n_sentences": len(passage["sentences"]),
                "n_inaccurate_sentences": sum(1 for l in passage["labels"] if l != "accurate"),
            }
        )

    text = "".join(parts).rstrip()
    return {
        "id": doc_id,
        "source_dataset": "longdoc_wikibio",
        "text": text,
        "n_tokens": count_tokens(text, MODEL),
        "n_sentences": len(sentence_records),
        "n_passages": len(passages),
        "ground_truth": "hallucinated" if any(s["is_hallucinated"] for s in sections) else "factual",
        "sentence_labels": sentence_records,
        "sections": sections,
    }


def main() -> None:
    random.seed(SEED)
    passages = load_passages()
    print(f"Loaded {len(passages)} real annotated passages.")

    # Stratify so some documents get a guaranteed fully-accurate section
    # (a clean negative control for section-level false-positive checks) —
    # left to chance, random sampling would starve most documents of one,
    # since only 12/238 passages are fully accurate.
    accurate_pool = [p for p in passages if not p["is_hallucinated"]]
    other_pool = [p for p in passages if p["is_hallucinated"]]
    random.shuffle(accurate_pool)
    random.shuffle(other_pool)

    n_with_control = min(len(accurate_pool), N_DOCS)
    docs = []
    for doc_idx in range(N_DOCS):
        if doc_idx < n_with_control:
            chosen = [accurate_pool[doc_idx]] + [other_pool.pop() for _ in range(PASSAGES_PER_DOC - 1)]
        else:
            chosen = [other_pool.pop() for _ in range(PASSAGES_PER_DOC)]
        random.shuffle(chosen)
        doc = build_long_doc(f"longdoc_wikibio_{doc_idx:03d}", chosen)
        # Every document must clear the library's 800-token chunk threshold —
        # pad with extra passages if a short random draw falls short.
        while doc["n_tokens"] < 800 and other_pool:
            chosen = chosen + [other_pool.pop()]
            doc = build_long_doc(f"longdoc_wikibio_{doc_idx:03d}", chosen)
        doc["has_clean_control_section"] = doc_idx < n_with_control
        docs.append(doc)

    out_path = os.path.join(_HERE, "data", "longdoc_wikibio.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    n_tokens = [d["n_tokens"] for d in docs]
    n_hallucinated_docs = sum(1 for d in docs if d["ground_truth"] == "hallucinated")
    total_sections = sum(d["n_passages"] for d in docs)
    hallucinated_sections = sum(sum(1 for s in d["sections"] if s["is_hallucinated"]) for d in docs)

    print(f"Built {len(docs)} long documents -> {out_path}")
    print(f"  tokens: min={min(n_tokens)} mean={sum(n_tokens)/len(n_tokens):.0f} max={max(n_tokens)}")
    n_controls = sum(1 for d in docs if d["has_clean_control_section"])
    print(f"  docs with >=1 hallucinated section: {n_hallucinated_docs}/{len(docs)}")
    print(f"  docs with a guaranteed clean control section: {n_controls}/{len(docs)}")
    print(f"  sections total={total_sections}, hallucinated={hallucinated_sections} "
          f"({100*hallucinated_sections/total_sections:.0f}%)")


if __name__ == "__main__":
    main()
