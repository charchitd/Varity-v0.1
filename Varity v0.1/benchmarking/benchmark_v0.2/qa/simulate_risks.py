"""QA: offline Monte Carlo of design risks (no API calls). Assumed parameters are labeled ASSUMED."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261118)
SIMS = 1500


def passages() -> tuple[list[int], list[int], list[int]]:
    from datasets import load_dataset
    ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
    prim = {}
    for line in (HERE.parent / "data" / "items.jsonl").open(encoding="utf-8"):
        it = json.loads(line)
        if it["dataset"] == "wikibio":
            prim[it["meta"]["wiki_bio_test_idx"]] = it["label"]
    f25, h25, f61 = [], [], []
    for r in ds:
        n = len(r["gpt3_sentences"])
        major = any(a == "major_inaccurate" for a in r["annotation"])
        if r["wiki_bio_test_idx"] in prim:
            (f25 if prim[r["wiki_bio_test_idx"]] == "factual" else h25).append(n)
        if not major:
            f61.append(n)
    return f25, h25, f61


def subclaims(sent: list[int], m: float) -> np.ndarray:
    return np.maximum(1, np.round(np.array(sent) * m * np.exp(RNG.normal(0, 0.25, len(sent))))).astype(int)


def fit_p(n: np.ndarray, y: np.ndarray) -> float:
    def nll(p: float) -> float:
        q = np.clip(1 - (1 - p) ** n, 1e-9, 1 - 1e-9)
        return -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(minimize_scalar(nll, bounds=(1e-6, 0.99), method="bounded").x)


def r2_grouped(n: np.ndarray, y: np.ndarray, p: float) -> float | None:
    order = np.argsort(n, kind="stable")
    n, y = n[order], y[order]
    groups: list[list[int]] = []
    cur: list[int] = []
    for v in sorted(set(n.tolist())):
        cur.extend(np.where(n == v)[0].tolist())
        if len(cur) >= 5:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    w = np.array([len(g) for g in groups], float)
    o = np.array([y[g].mean() for g in groups])
    m = np.array([(1 - (1 - p) ** n[g]).mean() for g in groups])
    obar = (w * o).sum() / w.sum()
    den = (w * (o - obar) ** 2).sum()
    if den < 1e-9:
        return None
    return float(1 - (w * (o - m) ** 2).sum() / den)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    f25, h25, f61 = passages()
    out: dict = {}

    # A. bin occupancy for the spec bins
    occ = {}
    for m in (1.2, 2.0):
        rows = []
        for _ in range(500):
            nf, nh = subclaims(f25, m), subclaims(h25, m)
            bins = lambda x: [int((x <= 4).sum()), int(((x >= 5) & (x <= 9)).sum()), int((x >= 10).sum())]  # noqa: E731
            rows.append(bins(nf) + bins(nh))
        a = np.mean(rows, axis=0)
        occ[f"m={m}"] = {"factual[1-4,5-9,10+]": a[:3].round(1).tolist(), "hallucinated[1-4,5-9,10+]": a[3:].round(1).tolist()}
    out["A_bin_occupancy_primary_n25"] = occ

    # B. fit power and false-support under compound, constant, and overdispersed generators
    res = {}
    for label, sent in (("n=25 primary", f25), ("n=61 pooled", f61)):
        for m in (1.2, 2.0):
            for gen, p in (("compound p=0.03", 0.03), ("compound p=0.06", 0.06), ("compound p=0.12", 0.12),
                           ("overdispersed p=0.06", 0.06), ("constant FP=0.30 (no length dep.)", 0.30)):
                sup = und = 0
                for _ in range(SIMS):
                    n = subclaims(sent, m)
                    if gen.startswith("constant"):
                        q = np.full(len(n), p)
                    elif gen.startswith("overdispersed"):
                        pi = RNG.beta(p * 5, (1 - p) * 5, len(n))
                        q = 1 - (1 - pi) ** n
                    else:
                        q = 1 - (1 - p) ** n
                    y = (RNG.random(len(n)) < q).astype(float)
                    ph = fit_p(n, y)
                    r2 = r2_grouped(n, y, ph)
                    if r2 is None:
                        und += 1
                    elif r2 > 0.70:
                        sup += 1
                res[f"{label} | m={m} | {gen}"] = {"P(R2>0.70)": round(sup / SIMS, 3), "P(undefined)": round(und / SIMS, 3)}
    out["B_fit_decision_power"] = res

    # C. AUROC bootstrap CI half-width
    ci = {}
    for npc in (25, 50):
        for target in (0.65, 0.75, 0.90):
            from scipy.stats import norm
            dprime = np.sqrt(2) * norm.ppf(target)
            hw = []
            for _ in range(60):
                pos, neg = RNG.normal(dprime, 1, npc), RNG.normal(0, 1, npc)
                bs = [auc(RNG.choice(pos, npc), RNG.choice(neg, npc)) for _ in range(300)]
                hw.append((np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2)
            ci[f"{npc}/{npc} per class, true AUROC {target}"] = round(float(np.mean(hw)), 3)
    out["C_auroc_ci_halfwidth"] = ci

    # D. VSS tie structure (ASSUMED verdict distributions)
    probs = {"factual": [0.85, 0.05, 0.10], "hallucinated": [0.45, 0.35, 0.20]}  # supported, contradicted, uncertain

    def scores(label: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        vss, sc = [], []
        for _ in range(n):
            c = RNG.multinomial(5, probs[label])
            modal = int(np.argmax(c))
            p = c[c > 0] / 5
            h = float(-(p * np.log2(p)).sum())
            vss.append(c.max() / 5)
            sc.append(h + 2 * (modal != 0))
        return np.array(vss), np.array(sc)

    vf, sf = scores("factual", 4000)
    vh, sh = scores("hallucinated", 4000)
    allv = np.concatenate([sf, sh])
    tie = float(np.mean(sf[:, None][:2000] == sh[None, :][:, :2000]))
    out["D_vss_ties_assumed"] = {
        "AUROC entropy-score": round(auc(sh, sf), 3),
        "AUROC raw VSS (stability only, hallucinated higher=worse)": round(auc(1 - vh, 1 - vf), 3),
        "tied pair fraction (entropy-score)": round(tie, 3),
        "distinct score values": int(len(np.unique(allv))),
        "P(VSS=1.0) factual / hallucinated": [round(float((vf == 1).mean()), 2), round(float((vh == 1).mean()), 2)],
    }

    (HERE / "simulation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
