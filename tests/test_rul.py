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
