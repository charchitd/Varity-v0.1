"""QA: power and error rates of the candidate cloglog-exponent decision rule (offline).

Model: cloglog(q) = a + beta * log(n).  beta = 1 is the compound model 1-(1-p)^n; beta = 0 is length-invariant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261118)
SIMS = 1200


def q_of(a: float, beta: float, logn: np.ndarray) -> np.ndarray:
    return np.clip(1 - np.exp(-np.exp(a + beta * logn)), 1e-9, 1 - 1e-9)


def ll(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit(y: np.ndarray, logn: np.ndarray) -> dict:
    full = minimize(lambda t: -ll(y, q_of(t[0], t[1], logn)), x0=[-2.0, 0.5],
                    bounds=[(-14, 4), (-4, 6)], method="L-BFGS-B")
    h0 = minimize_scalar(lambda a: -ll(y, q_of(a, 0.0, logn)), bounds=(-14, 4), method="bounded")
    h1 = minimize_scalar(lambda a: -ll(y, q_of(a, 1.0, logn)), bounds=(-14, 4), method="bounded")
    lf = -full.fun
    return {"beta": float(full.x[1]), "p_beta0": float(chi2.sf(max(0, 2 * (lf + h0.fun)), 1)),
            "p_beta1": float(chi2.sf(max(0, 2 * (lf + h1.fun)), 1))}


def main() -> None:
    from datasets import load_dataset
    ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    prim = {}
    for line in (HERE.parent / "data" / "items.jsonl").open(encoding="utf-8"):
        it = json.loads(line)
        if it["dataset"] == "wikibio":
            prim[it["meta"]["wiki_bio_test_idx"]] = it["label"]
    f25 = [len(r["gpt3_sentences"]) for r in ds if prim.get(r["wiki_bio_test_idx"]) == "factual"]
    f61 = [len(r["gpt3_sentences"]) for r in ds if not any(a == "major_inaccurate" for a in r["annotation"])]

    res = {}
    for label, sent in (("n=25 primary", f25), ("n=61 pooled", f61)):
        for gen, p in (("compound p=0.03", 0.03), ("compound p=0.06", 0.06), ("compound p=0.12", 0.12),
                       ("overdispersed p=0.06", 0.06), ("constant FP=0.30", 0.30),
                       ("mild length dep. beta=0.5 (a=-1.6)", None)):
            rej0 = rej1 = sup = 0
            cover1 = 0
            for _ in range(SIMS):
                n = np.maximum(1, np.round(np.array(sent) * 1.6 * np.exp(RNG.normal(0, 0.25, len(sent)))))
                if gen.startswith("constant"):
                    q = np.full(len(n), p)
                elif gen.startswith("overdispersed"):
                    q = 1 - (1 - RNG.beta(p * 5, (1 - p) * 5, len(n))) ** n
                elif gen.startswith("mild"):
                    q = q_of(-1.6, 0.5, np.log(n))
                else:
                    q = 1 - (1 - p) ** n
                y = (RNG.random(len(n)) < q).astype(float)
                f = fit(y, np.log(n))
                r0, r1 = f["p_beta0"] < 0.05, f["p_beta1"] < 0.05
                rej0 += r0
                rej1 += r1
                sup += (r0 and not r1)
            res[f"{label} | {gen}"] = {"P(reject beta=0)": round(rej0 / SIMS, 3),
                                       "P(reject beta=1)": round(rej1 / SIMS, 3),
                                       "P(SUPPORTED: reject 0, keep 1)": round(sup / SIMS, 3)}
            print(label, gen, res[f"{label} | {gen}"], flush=True)
    (HERE / "decision_rule_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
