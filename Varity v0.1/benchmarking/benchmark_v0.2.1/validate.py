"""Offline validation of the Varity v0.2.1 response-risk rule on the stored test1 / v0.3 verifier traces (no API calls).

Uses the *library* functions (`varity.strategies.response_risk`), so what is measured is what ships. Thresholds are
calibrated inside cross-validation (5 folds x 40 repeats, stratified by label only through the random split), never on
the held-out fold. Baseline: the old rule "flag the response if any claim is flagged".

Honest scope: same 122 WikiBio passages that informed the design (122 = 61 factual + 61 hallucinated; 121 usable),
three verifier models, a decomposer fixed to gpt-4o-mini. The rule form was chosen after seeing test1, so these numbers
are optimistic about generalisation; they are not an independent test.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark_v0.2"))

from varity.models import Claim, VerificationStep  # noqa: E402
from varity.strategies.response_risk import calibrate_threshold, response_risk  # noqa: E402
from v02.scoring import auroc  # noqa: E402
from v02.stats import boot_auroc  # noqa: E402

SEED = 20261118
SRC = {
    "gpt-4o-mini": ROOT / "benchmark_v0.2/results/derived/verify_subclaim_gpt4omini.jsonl",
    "qwen3.6-35b": ROOT / "benchmark_v0.2/results/derived/verify_subclaim_qwen36.jsonl",
    "llama-3.3-70b": ROOT / "benchmark_v0.3/results/derived/verify_k0_llama33.jsonl",
}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load() -> tuple[list[dict], dict[str, dict[str, str | None]]]:
    subs = [r for r in _rows(ROOT / "benchmark_v0.3/data/subclaims.jsonl") if r["ok"]]
    verdicts = {m: {r["cid"]: r["verdict"] for r in _rows(p)} for m, p in SRC.items()}
    return subs, verdicts


def risk_of(rec: dict, voters: list[dict[str, str | None]]) -> float:
    """Library response risk with the first voter as self-verify (depth 0) and the second, if any, as cross-check."""
    claims = [Claim(text=c["cid"], claim_type="factual", source_span=(0, 1)) for c in rec["claims"]]
    steps = []
    for depth, v in zip((0, -1), voters):
        for c in rec["claims"]:
            verdict = v.get(c["cid"])
            if verdict in ("supported", "contradicted", "uncertain"):
                steps.append(VerificationStep(depth=depth, claim_text=c["cid"], verdict=verdict, reasoning=""))
    return response_risk(claims, steps)[1]


def any_flag(rec: dict, v: dict[str, str | None]) -> float:
    return float(any(v.get(c["cid"]) not in (None, "supported") for c in rec["claims"]))


def cv_metrics(score: np.ndarray, y: np.ndarray, reps: int = 40, folds: int = 5) -> dict:
    rng = np.random.default_rng(SEED)
    ff, rec, f1 = [], [], []
    for _ in range(reps):
        parts = np.array_split(rng.permutation(len(y)), folds)
        for i in range(folds):
            te = parts[i]
            tr = np.concatenate([parts[j] for j in range(folds) if j != i])
            try:
                t = calibrate_threshold(list(score[tr]), [bool(b) for b in y[tr]])
            except ValueError:
                continue
            pred = score[te] >= t
            tp = int((pred & (y[te] == 1)).sum())
            fp = int((pred & (y[te] == 0)).sum())
            fn = int((~pred & (y[te] == 1)).sum())
            ff.append(pred[y[te] == 0].mean())
            rec.append(pred[y[te] == 1].mean())
            f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"false_flag": float(np.mean(ff)), "recall": float(np.mean(rec)), "f1": float(np.mean(f1)),
            "youden_j": float(np.mean(rec) - np.mean(ff))}


def main() -> dict:
    subs, verdicts = load()
    y = np.array([int(r["label"] == "hallucinated") for r in subs])
    models = list(SRC)
    configs: dict[str, list[str]] = {m: [m] for m in models}
    for a, b in itertools.permutations(models, 2):
        if models.index(a) < models.index(b):
            configs[f"{a} + {b} (self + cross)"] = [a, b]
    out: dict = {"n_passages": int(len(y)), "n_factual": int((y == 0).sum()), "n_hallucinated": int(y.sum()),
                 "old_any_flag": {}, "new_response_risk": {}}
    for m in models:
        s = np.array([any_flag(r, verdicts[m]) for r in subs])
        pred = s >= 1
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        out["old_any_flag"][m] = {"false_flag": float(pred[y == 0].mean()), "recall": float(pred[y == 1].mean()),
                                  "f1": 2 * tp / (2 * tp + fp + fn),
                                  "youden_j": float(pred[y == 1].mean() - pred[y == 0].mean())}
    for name, voters in configs.items():
        s = np.array([risk_of(r, [verdicts[v] for v in voters]) for r in subs])
        au = boot_auroc(list(s[y == 1]), list(s[y == 0]), b=1000)
        out["new_response_risk"][name] = {"auroc": au["auroc"], "auroc_ci": [au["lo"], au["hi"]],
                                          "auroc_by_length_tercile": _terciles(subs, s, y), **cv_metrics(s, y)}
    return out


def _terciles(subs: list[dict], s: np.ndarray, y: np.ndarray) -> list[float | None]:
    n = np.array([r["n_subclaims"] for r in subs])
    t = np.digitize(n, np.quantile(n, [1 / 3, 2 / 3]))
    res: list[float | None] = []
    for i in range(3):
        pos, neg = list(s[(y == 1) & (t == i)]), list(s[(y == 0) & (t == i)])
        res.append(auroc(pos, neg) if pos and neg else None)
    return res


if __name__ == "__main__":
    res = main()
    path = Path(__file__).resolve().parent / "results.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("old any-flag:")
    for k, v in res["old_any_flag"].items():
        print(f"  {k:16s} false-flag {v['false_flag']:.2f} recall {v['recall']:.2f} F1 {v['f1']:.2f} J {v['youden_j']:.2f}")
    print("new response-risk (library function, CV-calibrated threshold):")
    for k, v in res["new_response_risk"].items():
        lo, hi = v["auroc_ci"]
        print(f"  {k:44s} AUROC {v['auroc']:.2f} [{lo:.2f},{hi:.2f}] false-flag {v['false_flag']:.2f} "
              f"recall {v['recall']:.2f} F1 {v['f1']:.2f}")
