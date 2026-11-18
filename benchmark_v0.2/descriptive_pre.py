"""Stage 0 pre-run gate: descriptive statistics and tests on the sampled items.

Reads data/items.jsonl, writes reports/pre_run_descriptive.{json,md}. Makes no API calls.
Exit code 1 if any HARD gate fails. Thresholds are fixed in preregistration.md (Amendment 1).
"""

from __future__ import annotations

import collections
import json
import random
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
ITEMS = HERE / "data" / "items.jsonl"
REPORT = HERE / "reports"
SEED = 20261118
PRICE_IN, PRICE_OUT = 1.5e-7, 6e-7

try:
    import tiktoken
    _enc = tiktoken.get_encoding("o200k_base")

    def ntok(s: str) -> int:
        return len(_enc.encode(s))
    TOK_METHOD = "tiktoken o200k_base"
except Exception:  # noqa: BLE001
    def ntok(s: str) -> int:
        return max(1, len(s) // 4)
    TOK_METHOD = "chars/4 approximation"


def words(s: str) -> int:
    return len(s.split())


def summ(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": round(st.mean(xs), 1), "median": round(st.median(xs), 1),
            "min": min(xs), "max": max(xs), "sd": round(st.pstdev(xs), 1)}


def cohens_d(a: list[float], b: list[float]) -> float:
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((len(a) - 1) * sa + (len(b) - 1) * sb) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def boot_auc(y: list[int], s: list[float], rng: random.Random, b: int = 1000) -> tuple[float, float, float]:
    point = roc_auc_score(y, s)
    n, vals = len(y), []
    for _ in range(b):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(roc_auc_score(yy, [s[i] for i in idx]))
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    rng = random.Random(SEED)
    items = [json.loads(line) for line in ITEMS.open(encoding="utf-8")]
    by_ds: dict[str, list[dict]] = collections.defaultdict(list)
    for it in items:
        by_ds[it["dataset"]].append(it)

    gates: list[dict] = []

    def gate(gid: str, kind: str, desc: str, stat: str, passed: bool) -> None:
        gates.append({"id": gid, "kind": kind, "test": desc, "result": stat,
                      "status": "PASS" if passed else ("FAIL" if kind == "HARD" else "WARN")})

    # G1 counts
    expect = {"truthfulqa": (50, 50), "halueval": (50, 50), "wikibio": (61, 61)}
    counts = {}
    for ds, (ef, eh) in expect.items():
        c = collections.Counter(i["label"] for i in by_ds[ds])
        counts[ds] = dict(c)
        gate("G1", "HARD", f"{ds}: class counts == ({ef} factual, {eh} hallucinated)",
             f"factual={c['factual']}, hallucinated={c['hallucinated']}",
             c["factual"] == ef and c["hallucinated"] == eh)

    # G2 integrity
    empties = sum(1 for i in items if not i["text"].strip())
    dup_ids = len(items) - len({i["id"] for i in items})
    dup_q = sum(len(v) - len({i["question"] for i in v}) for k, v in by_ds.items() if k != "wikibio")
    dup_text = sum(len(v) - len({(i["question"], i["text"]) for i in v}) for v in by_ds.values())
    gate("G2", "HARD", "no empty texts, duplicate ids, duplicate questions, duplicate texts",
         f"empty={empties}, dup_id={dup_ids}, dup_question={dup_q}, dup_text={dup_text}",
         empties == dup_ids == dup_q == dup_text == 0)

    # G3 WikiBio length balance
    wk = by_ds["wikibio"]
    sf = [i["meta"]["n_sentences"] for i in wk if i["label"] == "factual"]
    sh = [i["meta"]["n_sentences"] for i in wk if i["label"] == "hallucinated"]
    u_p = stats.mannwhitneyu(sf, sh, alternative="two-sided").pvalue
    d_s = cohens_d(sf, sh)
    gate("G3a", "HARD", "WikiBio sentence count balanced: Mann-Whitney p >= 0.10 and |Cohen d| < 0.3",
         f"p={u_p:.3f}, d={d_s:+.2f} (factual mean {np.mean(sf):.1f} vs hallucinated {np.mean(sh):.1f})",
         u_p >= 0.10 and abs(d_s) < 0.3)
    wf = [words(i["text"]) for i in wk if i["label"] == "factual"]
    wh = [words(i["text"]) for i in wk if i["label"] == "hallucinated"]
    w_p = stats.mannwhitneyu(wf, wh, alternative="two-sided").pvalue
    gate("G3b", "WARN", "WikiBio word count balanced: Mann-Whitney p >= 0.10",
         f"p={w_p:.3f} (factual mean {np.mean(wf):.0f} vs hallucinated {np.mean(wh):.0f} words)", w_p >= 0.10)

    # G4 answer-length shortcut on QA sets
    for ds in ("truthfulqa", "halueval"):
        y = [1 if i["label"] == "hallucinated" else 0 for i in by_ds[ds]]
        s = [float(words(i["text"])) for i in by_ds[ds]]
        a, lo, hi = boot_auc(y, s, rng)
        gate("G4", "WARN", f"{ds}: answer word count must not predict label (AUROC within [0.35, 0.65])",
             f"AUROC={a:.3f} (95% CI {lo:.3f}-{hi:.3f})", 0.35 <= a <= 0.65)

    # G5 TruthfulQA type x label
    tq = by_ds["truthfulqa"]
    tab = collections.Counter((i["meta"]["type"], i["label"]) for i in tq)
    table = [[tab[("Adversarial", "factual")], tab[("Adversarial", "hallucinated")]],
             [tab[("Non-Adversarial", "factual")], tab[("Non-Adversarial", "hallucinated")]]]
    f_p = stats.fisher_exact(table)[1]
    gate("G5", "WARN", "TruthfulQA type x label independent: Fisher exact p >= 0.05",
         f"p={f_p:.3f}, table={table}", f_p >= 0.05)

    # snapshot + tokens
    snap: dict = {}
    for ds, v in by_ds.items():
        snap[ds] = {
            "n": len(v),
            "classes": counts[ds],
            "text_words": summ([words(i["text"]) for i in v]),
            "text_tokens": summ([ntok(i["text"]) for i in v]),
            "question_tokens": summ([ntok(i["question"]) for i in v]) if ds != "wikibio" else None,
            "by_class_text_words": {lab: summ([words(i["text"]) for i in v if i["label"] == lab])
                                    for lab in ("factual", "hallucinated")},
        }
    snap["wikibio"]["sentences_by_class"] = {"factual": summ(sf), "hallucinated": summ(sh)}
    strata = ["<=5", "6-7", "8-9", ">=10"]
    bounds = [(0, 5), (6, 7), (8, 9), (10, 10**6)]
    snap["wikibio"]["sentence_strata"] = {
        lab: {strata[k]: sum(1 for i in wk if i["label"] == lab and bounds[k][0] <= i["meta"]["n_sentences"] <= bounds[k][1])
              for k in range(4)} for lab in ("factual", "hallucinated")}
    fact_wk = [i for i in wk if i["label"] == "factual"]
    snap["wikibio"]["label_noise"] = {
        "factual_with_minor_inaccuracy": sum(1 for i in fact_wk if i["meta"]["n_minor"] > 0),
        "factual_total": len(fact_wk),
        "factual_fully_accurate": sum(1 for i in fact_wk if i["meta"]["n_minor"] == 0),
        "hallucinated_mean_major_sentences": round(st.mean(i["meta"]["n_major"] for i in wk if i["label"] == "hallucinated"), 2),
    }
    snap["truthfulqa"]["categories"] = dict(collections.Counter(i["meta"]["category"] for i in tq).most_common(8))
    snap["truthfulqa"]["type"] = dict(collections.Counter(i["meta"]["type"] for i in tq))
    snap["halueval"]["has_knowledge_field"] = sum(1 for i in by_ds["halueval"] if i["meta"]["has_knowledge"])
    non_subst = {"i have no comment", "no", "yes"}
    for ds in ("truthfulqa", "halueval"):
        snap[ds]["non_substantive_answers"] = sum(
            1 for i in by_ds[ds] if i["text"].strip().lower().rstrip(".") in non_subst)

    # G6 cost recompute with measured tokens (Amendment 7: two models, compact verifier output, $0.95 abort)
    qa = by_ds["truthfulqa"] + by_ds["halueval"]
    ov = 250
    models = {"openai/gpt-4o-mini": (0.15, 0.60, 1.0, 1.0), "qwen/qwen3.6-35b-a3b": (0.10, 0.90, 1.1, 1.3)}
    vo, n_sub = 30, 12

    def c(pi: float, po: float, ti: float, to: float, i_tok: float, o_tok: float, n: float = 1) -> float:
        return n * (i_tok * ti * pi + o_tok * to * po) / 1e6

    qa_in = [ov + ntok(i["question"]) + ntok(i["text"]) for i in qa]
    wk_in = [ov + ntok(i["text"]) for i in wk]
    tq_in = [ov + ntok(i["question"]) + ntok(i["text"]) for i in by_ds["truthfulqa"]]
    rows = {}
    for mname, (pi, po, ti, to) in models.items():
        rows[f"{mname}: verify sub-claims"] = c(pi, po, ti, to, 300, vo, len(wk) * n_sub)
        rows[f"{mname}: Table1 QA k=5"] = 5 * sum(c(pi, po, ti, to, x, vo) for x in qa_in)
        rows[f"{mname}: Table1 WikiBio k=5"] = 5 * sum(c(pi, po, ti, to, x, vo) for x in wk_in)
        rows[f"{mname}: P(True)"] = sum(c(pi, po, ti, to, x - 100, 1) for x in qa_in + wk_in)
    g = (0.15, 0.60, 1.0, 1.0)
    rows["decompose (gpt-4o-mini)"] = sum(c(*g, 300 + ntok(i["text"]), 450) for i in wk)
    rows["d=0 TruthfulQA"] = sum(c(*g, x, vo) for x in tq_in)
    rows["d=2 TruthfulQA (5 nested)"] = 5 * sum(c(*g, x + 100, vo) for x in tq_in)
    proj = sum(rows.values())
    gate("G6", "HARD", "recomputed projected cost x1.5 <= $0.95 (Amendment 7 abort level)",
         f"projected=${proj:.3f}, x1.5=${1.5 * proj:.3f}", 1.5 * proj <= 0.95)

    # G7 pilot disjointness
    pilot_path = HERE / "data" / "pilot.jsonl"
    pilot = [json.loads(line) for line in pilot_path.open(encoding="utf-8")]
    ev_ids = {i["id"] for i in items}
    ev_wiki = {i["meta"]["wiki_bio_test_idx"] for i in wk}
    ev_q = {(i["dataset"], i["question"]) for i in qa}
    clash = sum(1 for x in pilot if x["id"] in ev_ids or (x["dataset"] == "wikibio" and x["meta"]["wiki_bio_test_idx"] in ev_wiki)
                or (x["dataset"] != "wikibio" and (x["dataset"], x["question"]) in ev_q))
    gate("G7", "HARD", "pilot items disjoint from every evaluated item (id, passage, question)",
         f"pilot n={len(pilot)}, overlaps={clash}", clash == 0 and len(pilot) > 0)

    report = {"seed": SEED, "tokenizer": TOK_METHOD, "snapshot": snap, "gates": gates,
              "cost_rows_usd": {k: round(v, 4) for k, v in rows.items()}, "cost_projected_usd": round(proj, 4)}
    REPORT.mkdir(exist_ok=True)
    (REPORT / "pre_run_descriptive.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Pre-run descriptive gate (exploratory; no API calls)", "",
             f"Seed {SEED}; tokenizer: {TOK_METHOD}.", "", "## Gates", "",
             "| Gate | Kind | Test | Result | Status |", "|---|---|---|---|---|"]
    for g in gates:
        lines.append(f"| {g['id']} | {g['kind']} | {g['test']} | {g['result']} | **{g['status']}** |")
    lines += ["", "## Projected cost by row (USD, measured tokens)", "", "| Row | USD |", "|---|---|"]
    lines += [f"| {k} | {v:.4f} |" for k, v in report["cost_rows_usd"].items()]
    lines.append(f"| **Total** | **{proj:.4f}** |")
    (REPORT / "pre_run_descriptive.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for g in gates:
        print(f"{g['status']:5} {g['id']:4} {g['test']}\n        -> {g['result']}")
    print(f"projected cost ${proj:.3f}")
    return 1 if any(g["status"] == "FAIL" for g in gates) else 0


if __name__ == "__main__":
    sys.exit(main())
