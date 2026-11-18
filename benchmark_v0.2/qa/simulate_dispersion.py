"""QA: power of the within-passage flag-dependence (overdispersion) test (offline)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2

RNG = np.random.default_rng(20261118)
HERE = Path(__file__).parent


def stat(k, n):
    p = k.sum() / n.sum()
    x2 = float(np.sum((k - n * p) ** 2 / (n * p * (1 - p)))) if 0 < p < 1 else 0.0
    return x2, len(k) - 1


out = {}
for npass, label in ((25, "n=25"), (61, "n=61")):
    for rho in (0.0, 0.1, 0.3, 0.6):
        rej = 0
        for _ in range(3000):
            n = np.maximum(1, np.round(np.array(RNG.choice([5, 6, 7, 8, 9, 10, 12], npass)) * 1.6)).astype(int)
            pbar = 0.08
            if rho == 0:
                k = RNG.binomial(n, pbar)
            else:
                a = pbar * (1 - rho) / rho
                b = (1 - pbar) * (1 - rho) / rho
                k = RNG.binomial(n, RNG.beta(a, b, npass))
            x2, df = stat(k, n)
            rej += chi2.sf(x2, df) < 0.05
        out[f"{label} rho={rho}"] = round(rej / 3000, 3)
print(json.dumps(out, indent=1))
(HERE / "dispersion_results.json").write_text(json.dumps(out, indent=1))
