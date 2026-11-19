"""v0.3 offline analysis: prefix-length cloglog fit with passage-cluster bootstrap, strict vs lenient flag."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from v02 import stats as T
from v02.client import MODELS
from v02.stages import read_jsonl
from v03 import ALL_MODELS, LLAMA, SEED

NS = (3, 6, 9, 12)
V02 = Path(__file__).resolve().parents[2] / "benchmark_v0.2"


def default_k0(root: Path, model: str) -> Path:
    slug = MODELS[model].slug
    if model == LLAMA:
        return root / "results" / "derived" / f"verify_k0_{slug}.jsonl"
    return V02 / "results" / "derived" / f"verify_subclaim_{slug}.jsonl"


def _verdicts(path: Path) -> dict[str, str | None]:
    return {r["cid"]: r["verdict"] for r in read_jsonl(path)}


def claim_flags(root: Path, model: str, k0_path: Path | None = None) -> dict:
    """Per passage: ordered lenient and strict flags plus label. Unparseable replies count as not flagged."""
    v0 = _verdicts(k0_path or default_k0(root, model))
    v1 = _verdicts(root / "results" / "derived" / f"verify_k1_{MODELS[model].slug}.jsonl")
    out, miss, total = {}, 0, 0
    for rec in read_jsonl(root / "data" / "subclaims.jsonl"):
        if not rec["ok"]:
            continue
        cids = [c["cid"] for c in rec["claims"]]
        a = [v0.get(c) for c in cids]
        b = [v1.get(c) for c in cids]
        miss += sum(x is None for x in a) + sum(x is None for x in b)
        total += 2 * len(cids)
        out[rec["passage_id"]] = {
            "label": rec["label"],
            "lenient": [x is not None and x != "supported" for x in a],
            "strict": [x is not None and x != "supported" and y is not None and y != "supported"
                       for x, y in zip(a, b)],
            "v0": a, "v1": b}
    return {"passages": out, "parse_rate": 1 - miss / total if total else 0.0}


def fit_beta(n: np.ndarray, y: np.ndarray) -> float | None:
    """Beta of cloglog(P(y)) = a + beta*log n; None if y is constant."""
    if y.min() == y.max():
        return None
    ln = np.log(n.astype(float))
    r = minimize(lambda t: -T._ll(y.astype(float), T._q(t[0], t[1], ln)), x0=[-2.0, 0.5],
                 bounds=[(-14, 4), (-4, 6)], method="L-BFGS-B")
    return float(r.x[1])


def prefix_matrix(passages: dict, flag: str, label: str = "factual", ns=NS) -> np.ndarray:
    rows = [[int(any(p[flag][:n])) for n in ns] for p in passages.values()
            if p["label"] == label and len(p[flag]) >= max(ns)]
    return np.asarray(rows, int)


def prefix_fit(y: np.ndarray, ns=NS, b: int = 2000, seed: int = SEED) -> dict:
    """Point fit + passage-cluster bootstrap CI and the preregistered outcome."""
    n_arr = np.tile(np.asarray(ns), (y.shape[0], 1))
    beta = fit_beta(n_arr.ravel(), y.ravel())
    res = {"n_passages": int(y.shape[0]), "rate_by_n": {str(n): float(y[:, i].mean()) for i, n in enumerate(ns)},
           "beta": beta, "ci": None, "n_boot_valid": 0}
    if beta is None:
        return {**res, "outcome": "NOT_ESTIMABLE"}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        idx = rng.integers(0, y.shape[0], y.shape[0])
        v = fit_beta(n_arr[idx].ravel(), y[idx].ravel())
        if v is not None:
            vals.append(v)
    res["n_boot_valid"] = len(vals)
    if len(vals) < 0.9 * b:
        return {**res, "outcome": "NOT_ESTIMABLE"}
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    res["ci"] = [lo, hi]
    inc0, inc1 = lo <= 0 <= hi, lo <= 1 <= hi
    res["outcome"] = "REFUTED" if not inc1 else ("INCONCLUSIVE" if inc0 else "SUPPORTED")
    return res


def passage_level(passages: dict, flag: str) -> dict:
    fac = [any(p[flag]) for p in passages.values() if p["label"] == "factual"]
    hal = [any(p[flag]) for p in passages.values() if p["label"] == "hallucinated"]
    y = [0] * len(fac) + [1] * len(hal)
    pred = [int(x) for x in fac + hal]
    return {"false_flag_rate": sum(fac) / len(fac), "false_flag_ci": T.exact_ci(sum(fac), len(fac)),
            "true_flag_rate": sum(hal) / len(hal), "true_flag_ci": T.exact_ci(sum(hal), len(hal)),
            "f1": T.boot_f1(y, pred, b=1000)}


def kappa(a: list[bool], b: list[bool]) -> float | None:
    a_, b_ = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a_ == b_).mean())
    pe = float(a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean()))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def model_block(root: Path, model: str, k0_path: Path | None = None, b: int = 2000) -> dict:
    cf = claim_flags(root, model, k0_path)
    ps = cf["passages"]
    out = {"parse_rate": cf["parse_rate"], "prefix": {}, "passage_level": {}}
    for flag in ("strict", "lenient"):
        out["prefix"][flag] = prefix_fit(prefix_matrix(ps, flag), b=b)
        out["passage_level"][flag] = passage_level(ps, flag)
    pairs = [(x, y) for p in ps.values() for x, y in zip(p["v0"], p["v1"]) if x is not None and y is not None]
    out["kappa_k0_k1"] = kappa([x != "supported" for x, _ in pairs], [y != "supported" for _, y in pairs])
    return out


def figure(res: dict, root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(res["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for flag, col in (("lenient", "#888888"), ("strict", "#1f5fa8")):
            pf = res["models"][m]["prefix"][flag]
            rates = [pf["rate_by_n"][str(n)] for n in NS]
            k = pf["n_passages"]
            ci = [T.exact_ci(round(r * k), k) for r in rates]
            beta = "n/a" if pf["beta"] is None else f"{pf['beta']:.2f}"
            ax.errorbar(NS, rates, yerr=[[r - c[0] for r, c in zip(rates, ci)], [c[1] - r for r, c in zip(rates, ci)]],
                        marker="o", color=col, capsize=3, label=f"{flag} (beta={beta})")
        ax.set_title(m.split("/")[-1], fontsize=9)
        ax.set_xlabel("claims checked (n)")
        ax.set_xticks(NS)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("false-flag rate, factual passages")
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / "figure_1_prefix.pdf")
    plt.close(fig)


def run(root: Path, models: list[str] | None = None, k0_paths: dict | None = None, b: int = 2000) -> dict:
    models = models or ALL_MODELS
    res = {"seed": SEED, "ns": list(NS),
           "models": {m: model_block(root, m, (k0_paths or {}).get(m), b) for m in models}}
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "analysis_v03.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    figure(res, root)
    return res


if __name__ == "__main__":
    r = run(Path(__file__).resolve().parent.parent)
    for m, v in r["models"].items():
        print(m, {f: (v["prefix"][f]["outcome"], v["prefix"][f]["beta"], v["prefix"][f]["ci"]) for f in v["prefix"]})
