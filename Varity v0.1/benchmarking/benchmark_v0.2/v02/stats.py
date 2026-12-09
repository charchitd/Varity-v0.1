"""Statistics for the preregistered analyses (Amendment 4). Pure functions."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import binom, binomtest, chi2

from v02.scoring import auroc

SEED = 20261118


def _q(a: float, beta: float, logn: np.ndarray) -> np.ndarray:
    return np.clip(1 - np.exp(-np.exp(a + beta * logn)), 1e-9, 1 - 1e-9)


def _ll(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def cloglog_fit(n: list[int], y: list[int], ci_grid: bool = True) -> dict:
    """Fit cloglog(P(flag)) = a + beta*log(n). beta=1 is the compound model, beta=0 is length-invariant.

    Returns beta-hat, LR-test p-values for beta=0 and beta=1, profile 95% CI for beta, and the compound p-hat.
    """
    yy, ln = np.asarray(y, float), np.log(np.asarray(n, float))
    full = minimize(lambda t: -_ll(yy, _q(t[0], t[1], ln)), x0=[-2.0, 0.5], bounds=[(-14, 4), (-4, 6)],
                    method="L-BFGS-B")
    lf = -full.fun

    def restricted(b: float) -> float:
        return -minimize_scalar(lambda a: -_ll(yy, _q(a, b, ln)), bounds=(-14, 4), method="bounded").fun

    l0, l1 = restricted(0.0), restricted(1.0)
    out = {"beta": float(full.x[1]), "p_beta0": float(chi2.sf(max(0.0, 2 * (lf - l0)), 1)),
           "p_beta1": float(chi2.sf(max(0.0, 2 * (lf - l1)), 1)), "n": len(y), "flag_rate": float(yy.mean())}
    p_hat = minimize_scalar(lambda p: -_ll(yy, np.clip(1 - (1 - p) ** np.exp(ln), 1e-9, 1 - 1e-9)),
                            bounds=(1e-6, 0.99), method="bounded").x
    out["p_hat"] = float(p_hat)
    if ci_grid:
        grid = np.linspace(-2, 4, 49)
        prof = np.array([restricted(b) for b in grid])
        inside = grid[prof >= lf - chi2.ppf(0.95, 1) / 2]
        out["beta_ci"] = (float(inside.min()), float(inside.max())) if len(inside) else (float("nan"),) * 2
    return out


def grouped_r2(n: list[int], y: list[int], p: float, min_group: int = 5) -> float | None:
    """Descriptive grouped R2 of the compound model (groups of adjacent n values with >= min_group passages)."""
    n_a, y_a = np.asarray(n), np.asarray(y, float)
    groups: list[list[int]] = []
    cur: list[int] = []
    for v in sorted(set(n_a.tolist())):
        cur.extend(np.where(n_a == v)[0].tolist())
        if len(cur) >= min_group:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    w = np.array([len(g) for g in groups], float)
    o = np.array([y_a[g].mean() for g in groups])
    m = np.array([(1 - (1 - p) ** n_a[g]).mean() for g in groups])
    obar = (w * o).sum() / w.sum()
    den = (w * (o - obar) ** 2).sum()
    return None if den < 1e-9 else float(1 - (w * (o - m) ** 2).sum() / den)


def dispersion_test(k: list[int], n: list[int]) -> dict:
    """Pearson overdispersion test of within-passage flag independence plus a moment estimate of the ICC."""
    k_a, n_a = np.asarray(k, float), np.asarray(n, float)
    p = k_a.sum() / n_a.sum()
    if not 0 < p < 1:
        return {"x2": None, "df": len(k) - 1, "p": None, "rho": None, "flag_rate": float(p)}
    x2 = float(np.sum((k_a - n_a * p) ** 2 / (n_a * p * (1 - p))))
    df = len(k) - 1
    rho = max(0.0, (x2 / df - 1) / (n_a.mean() - 1)) if n_a.mean() > 1 and df > 0 else None
    return {"x2": x2, "df": df, "p": float(chi2.sf(x2, df)), "rho": rho, "flag_rate": float(p)}


def outcome(any_fit: dict, other_fits: dict[str, dict]) -> str:
    """Amendment 4 outcome category for the compound-probability claim (any-flag vs the other rules)."""
    rej0, rej1 = any_fit["p_beta0"] < 0.05, any_fit["p_beta1"] < 0.05
    if rej1:
        return "REFUTED"
    if not rej0:
        return "INCONCLUSIVE"
    clash = [r for r, f in other_fits.items() if f["beta"] > 0 and f["p_beta1"] >= 0.05]
    return "PARTIAL" if clash else "SUPPORTED"


def boot_auroc(pos: list[float], neg: list[float], b: int = 1000, seed: int = SEED) -> dict:
    """Tie-aware AUROC with percentile bootstrap CI; None if a class is empty or the score is constant."""
    if not pos or not neg or len(set(pos) | set(neg)) < 2:
        return {"auroc": None, "lo": None, "hi": None, "n_pos": len(pos), "n_neg": len(neg)}
    rng = np.random.default_rng(seed)
    p, q = np.asarray(pos, float), np.asarray(neg, float)
    vals = [auroc(list(rng.choice(p, len(p))), list(rng.choice(q, len(q)))) for _ in range(b)]
    return {"auroc": auroc(pos, neg), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)),
            "n_pos": len(pos), "n_neg": len(neg)}


def paired_boot_auroc_diff(y: list[int], a: list[float], b: list[float], reps: int = 1000, seed: int = SEED) -> dict:
    """Paired bootstrap of AUROC(a) - AUROC(b) on the same items."""
    rng = np.random.default_rng(seed)
    y_a, a_a, b_a = np.asarray(y), np.asarray(a, float), np.asarray(b, float)
    diffs = []
    for _ in range(reps):
        idx = rng.integers(0, len(y_a), len(y_a))
        yy = y_a[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(auroc(list(a_a[idx][yy == 1]), list(a_a[idx][yy == 0]))
                     - auroc(list(b_a[idx][yy == 1]), list(b_a[idx][yy == 0])))
    pos, neg = y_a == 1, y_a == 0
    d = auroc(list(a_a[pos]), list(a_a[neg])) - auroc(list(b_a[pos]), list(b_a[neg]))
    return {"diff": float(d), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}


def f1_binary(y_true: list[int], y_pred: list[int]) -> float:
    """F1 of the positive class (hallucinated = 1)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def boot_f1(y_true: list[int], y_pred: list[int], b: int = 1000, seed: int = SEED) -> dict:
    """F1 with percentile bootstrap CI."""
    if not y_true:
        return {"f1": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    t, p = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(b):
        idx = rng.integers(0, len(t), len(t))
        vals.append(f1_binary(list(t[idx]), list(p[idx])))
    return {"f1": f1_binary(y_true, y_pred), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "n": len(t)}


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired correctness."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(b, c), n, 0.5)))
    return {"a_only": b, "b_only": c, "p": p}


def exact_ci(k: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson 95% interval."""
    ci = binomtest(k, n).proportion_ci(method="exact")
    return float(ci.low), float(ci.high)
