import numpy as np
import pandas as pd
import pytest

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.rul import (
    add_rul, failure_threshold, first_crossing, fit_health_indicator, nasa_score,
    rul_from_forecast, rul_interval_coverage, rul_metrics,
)


def test_nasa_score_known_values():
    assert nasa_score([50], [50]) == pytest.approx(0.0)
    assert nasa_score([50], [37]) == pytest.approx(np.e - 1)    # d = -13: early
    assert nasa_score([50], [60]) == pytest.approx(np.e - 1)    # d = +10: late
    assert nasa_score([50], [60]) > nasa_score([50], [40])      # lateness is penalised more


def test_rul_metrics_perfect():
    m = rul_metrics([10, 50, 130], [10, 50, 130])
    assert m["rmse"] == 0 and m["nasa_score"] == 0


def test_first_crossing():
    assert first_crossing(np.array([0.1, 0.5, 0.9, 1.1]), 1.0) == 4
    assert first_crossing(np.array([0.1, 0.5]), 1.0) == 3       # never: len + 1


def test_rul_from_forecast_orders_bounds():
    H = 100
    steps = np.arange(1, H + 1)[:, None]
    # increasing HI; higher quantiles are larger -> cross the threshold earlier
    q = 0.01 * steps + np.array(QUANTILE_LEVELS)[None, :] * 0.2
    r = rul_from_forecast(q, QUANTILE_LEVELS, threshold=0.6, cap=125)
    assert r["rul_lo"] <= r["rul_pred"] <= r["rul_hi"]


def test_interval_coverage():
    assert rul_interval_coverage([10, 20, 30], [5, 25, 25], [15, 30, 35]) == pytest.approx(2 / 3)


def test_health_indicator_tracks_life_fraction():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 21):
        T = int(rng.integers(100, 200))
        c = np.arange(1, T + 1)
        rows.append(pd.DataFrame({"unit": u, "cycle": c,
                                  "a": c / T + rng.normal(0, 0.02, T),
                                  "b": -2 * c / T + rng.normal(0, 0.02, T)}))
    train = pd.concat(rows, ignore_index=True)
    hi = fit_health_indicator(train, ["a", "b"])
    pred = hi.transform(train)
    life = train["cycle"] / train.groupby("unit")["cycle"].transform("max")
    assert np.corrcoef(pred, life)[0, 1] > 0.99
    assert failure_threshold(train, hi) == pytest.approx(1.0, abs=0.1)


def test_add_rul():
    df = pd.DataFrame({"unit": [1, 1, 1], "cycle": [1, 2, 3]})
    assert add_rul(df, cap=1)["rul_clip"].tolist() == [1, 1, 0]


def test_ordinal_labels_and_head_recover_a_deterministic_rul():
    pytest.importorskip("torch")
    import numpy as np

    from tsfm_bench.heads import expected_rul, fit_ordinal_head, ordinal_labels

    hz = np.arange(5, 55, 5)
    # uncensored unit of length 40 observed at t = 10: failure in 30 points
    y = ordinal_labels(np.array([10]), np.array([39]), np.array([40]), hz)[0]
    assert (y[hz < 30] == 0).all() and (y[hz >= 30] == 1).all()
    # right-censored at c = 20, observed at t = 10: T > 20, so horizons <= 10 are 0, longer ones unknown
    y = ordinal_labels(np.array([10]), np.array([20]), np.array([np.inf]), hz)[0]
    assert (y[hz <= 10] == 0).all() and np.isnan(y[hz > 10]).all()

    rng = np.random.default_rng(0)
    L = 60
    t = np.arange(1, L + 1)
    feat = np.stack([t / L + 0.01 * rng.normal(size=L), np.ones(L)], 1)      # the feature encodes the age
    Y = ordinal_labels(t, np.full(L, L - 1), np.full(L, L), hz)
    head = fit_ordinal_head(feat, Y, steps=400, weight_decay=0.0)
    pred = expected_rul(head, feat, hz)
    assert np.corrcoef(pred, np.minimum(L - t, hz.max()))[0, 1] > 0.9


def test_ridge_lags_uses_known_future_inputs():
    pytest.importorskip("scipy")
    from tsfm_bench.models.base import Series
    from tsfm_bench.models.ridge_lags import RidgeLags

    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    y = np.r_[0, 0, a[:-2]] * 2.0            # y_t = 2 a_{t-2}: exactly determined by the inputs
    T, H = 280, 5
    s = Series("x", y[:T], 1, known_covariates={"a": a[: T + H]})
    q = RidgeLags(n_lags=4).predict([s], H, (0.1, 0.5, 0.9))[0]
    assert np.abs(q[:, 1] - y[T:T + H]).max() < 0.05
