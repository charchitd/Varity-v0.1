import numpy as np
import pytest

from v02 import stats as T


def test_cloglog_recovers_compound_and_rejects_constant():
    rng = np.random.default_rng(1)
    n = rng.integers(4, 25, 4000)
    y = (rng.random(4000) < 1 - (1 - 0.06) ** n).astype(int)
    f = T.cloglog_fit(list(n), list(y), ci_grid=False)
    assert f["beta"] == pytest.approx(1.0, abs=0.15) and f["p_beta0"] < 0.001 and f["p_beta1"] > 0.05
    assert f["p_hat"] == pytest.approx(0.06, abs=0.01)
    y2 = (rng.random(4000) < 0.4).astype(int)
    g = T.cloglog_fit(list(n), list(y2), ci_grid=False)
    assert g["p_beta0"] > 0.01 and g["p_beta1"] < 0.001


def test_cloglog_profile_ci_contains_truth():
    rng = np.random.default_rng(2)
    n = rng.integers(4, 25, 800)
    y = (rng.random(800) < 1 - (1 - 0.05) ** n).astype(int)
    lo, hi = T.cloglog_fit(list(n), list(y))["beta_ci"]
    assert lo < 1.0 < hi


def test_outcome_categories():
    base = {"beta": 1.0, "p_beta0": 0.01, "p_beta1": 0.5}
    assert T.outcome(base, {"prop": {"beta": -0.2, "p_beta1": 0.9}}) == "SUPPORTED"
    assert T.outcome(base, {"prop": {"beta": 0.8, "p_beta1": 0.4}}) == "PARTIAL"
    assert T.outcome({**base, "p_beta1": 0.01}, {}) == "REFUTED"
    assert T.outcome({**base, "p_beta0": 0.4}, {}) == "INCONCLUSIVE"


def test_dispersion_test_detects_clustering_not_independence():
    rng = np.random.default_rng(3)
    n = rng.integers(6, 14, 300)
    k_ind = rng.binomial(n, 0.1)
    k_clu = rng.binomial(n, rng.beta(0.5, 4.5, 300))
    assert T.dispersion_test(list(k_ind), list(n))["p"] > 0.01
    d = T.dispersion_test(list(k_clu), list(n))
    assert d["p"] < 0.001 and d["rho"] > 0.05
    assert T.dispersion_test([0, 0], [5, 5])["p"] is None


def test_grouped_r2_flat_is_undefined():
    assert T.grouped_r2([5] * 10 + [8] * 10, [1] * 20, 0.2) is None


def test_boot_auroc_and_degenerate():
    r = T.boot_auroc([3, 4, 5, 6] * 10, [1, 2, 3, 4] * 10, b=200)
    assert 0.7 < r["auroc"] < 0.95 and r["lo"] < r["auroc"] < r["hi"]
    assert T.boot_auroc([1, 1], [1, 1])["auroc"] is None


def test_paired_diff_zero_for_identical_scores():
    y = [1, 0] * 30
    s = list(np.random.default_rng(4).random(60))
    d = T.paired_boot_auroc_diff(y, s, s, reps=100)
    assert d["diff"] == 0 and d["lo"] == 0 and d["hi"] == 0


def test_f1_and_mcnemar_and_exact_ci():
    assert T.f1_binary([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.5)
    assert T.f1_binary([1, 1], [0, 0]) == 0.0
    m = T.mcnemar_exact([True] * 10 + [False] * 2, [False] * 10 + [True] * 2)
    assert m["a_only"] == 10 and m["b_only"] == 2 and m["p"] == pytest.approx(0.0386, abs=1e-3)
    assert T.mcnemar_exact([True], [True])["p"] == 1.0
    lo, hi = T.exact_ci(0, 12)
    assert lo == 0.0 and hi == pytest.approx(0.2646, abs=1e-3)
