import numpy as np
import pandas as pd
import pytest

from tsfm_bench.stats import bootstrap, paired_difference


def _scores(values_by_series):
    rows = [{"series": f"s{i}", "item_id": f"s{i}#w{k}", "mase": v + k * 0.0}
            for i, v in enumerate(values_by_series) for k in range(2)]
    return pd.DataFrame(rows)


def test_bootstrap_ci_contains_mean_and_ratio():
    rng = np.random.default_rng(1)
    base = rng.uniform(1, 3, 50)
    scores = {"seasonal_naive": _scores(base), "m": _scores(base * 0.5)}
    t = bootstrap(scores, "mase", n_boot=500)
    assert t.loc["m", "ci_lo"] <= t.loc["m", "mean"] <= t.loc["m", "ci_hi"]
    assert t.loc["m", "ratio"] == pytest.approx(0.5)
    assert t.loc["m", "ratio_lo"] == pytest.approx(0.5) == t.loc["m", "ratio_hi"]  # exact halving
    assert t.loc["seasonal_naive", "ratio"] == 1.0


def test_paired_difference_detects_and_does_not_detect():
    rng = np.random.default_rng(2)
    base = rng.uniform(1, 3, 80)
    scores = {"a": _scores(base), "b": _scores(base + 0.2), "c": _scores(base + rng.normal(0, 0.3, 80))}
    d = paired_difference(scores, "a", "b", n_boot=500)
    assert d["ci_hi"] < 0 and d["frac_a_better"] == 1.0          # a clearly better
    d = paired_difference(scores, "a", "c", n_boot=500)
    assert d["ci_lo"] < 0 < d["ci_hi"]                           # indistinguishable


def test_rul_bootstrap_paired_difference():
    from tsfm_bench.stats import rul_bootstrap
    rng = np.random.default_rng(3)
    truth = rng.uniform(5, 120, 100)
    mk = lambda noise: pd.DataFrame({"unit": np.arange(100), "rul_true": truth,
                                     "rul_pred": truth + rng.normal(0, noise, 100)})
    t = rul_bootstrap({"ref": mk(5), "bad": mk(30)}, "ref", n_boot=300)
    assert t.loc["ref", "diff_rmse"] == 0
    assert t.loc["bad", "diff_lo"] > 0                     # clearly worse than the reference
    assert t.loc["ref", "rmse_lo"] <= t.loc["ref", "rmse"] <= t.loc["ref", "rmse_hi"]


def test_rul_bootstrap_resamples_clusters():
    from tsfm_bench.stats import rul_bootstrap
    rng = np.random.default_rng(4)
    truth = rng.uniform(5, 60, 18)
    df = pd.DataFrame({"unit": np.arange(18), "cluster": np.repeat(list("abcdef"), 3),
                       "rul_true": truth, "rul_pred": truth + 5.0})
    t = rul_bootstrap({"ref": df, "m": df.assign(rul_pred=truth + 10.0)}, "ref", cap=None, n_boot=200)
    assert t.loc["m", "rmse"] == pytest.approx(10.0) and t.loc["m", "diff_rmse"] == pytest.approx(5.0)
    assert t.loc["m", "diff_lo"] == pytest.approx(5.0) == pytest.approx(t.loc["m", "diff_hi"])  # constant shift


def test_cell_sign_flip_test():
    from tsfm_bench.stats import cell_sign_flip_test
    cells = list("abcdef")
    base = pd.DataFrame({"unit": range(12), "cluster": np.repeat(cells, 2), "rul_true": 10.0, "rul_pred": 10.0})
    worse = base.assign(rul_pred=15.0)
    r = cell_sign_flip_test(base, worse)                 # a better on all 6 cells
    assert r["n_a_better"] == 6 and r["p"] == pytest.approx(2 / 2 ** 6)
    assert cell_sign_flip_test(base, base)["p"] == 1.0
