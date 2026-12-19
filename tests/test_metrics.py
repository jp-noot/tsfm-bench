import numpy as np
import pandas as pd
import pytest

from tsfm_bench.metrics import (
    QUANTILE_LEVELS,
    aggregate_scores,
    geometric_mean,
    interval_coverage,
    mase,
    mase_scale,
    weighted_quantile_loss,
)


def test_mase_scale_seasonal():
    history = np.array([1.0, 2.0, 3.0, 2.0, 3.0, 4.0])  # m=3 : |2-1|,|3-2|,|4-3|... -> 1
    assert mase_scale(history, 3) == pytest.approx(1.0)


def test_mase_equals_one_when_error_matches_scale():
    history = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])  # zero scale (m=2) -> NaN
    assert np.isnan(mase_scale(history, 2))
    history = np.arange(10.0)                           # m=1 : scale 1
    assert mase(np.array([10.0, 11.0]), np.array([11.0, 12.0]), history, 1) == pytest.approx(1.0)


def test_mase_ignores_nan_targets():
    history = np.arange(10.0)
    y = np.array([10.0, np.nan])
    assert mase(y, np.array([11.0, 99.0]), history, 1) == pytest.approx(1.0)


def test_wql_perfect_forecast_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    q = np.tile(y[:, None], (1, len(QUANTILE_LEVELS)))
    assert weighted_quantile_loss(y, q) == pytest.approx(0.0)


def test_wql_median_only_known_value():
    # constant forecast = 0 at all levels, y = 1: pinball = tau, mean of taus = 0.5,
    # WQL = 2 * 0.5 * sum(1) / sum(1) = 1
    y = np.ones(4)
    q = np.zeros((4, len(QUANTILE_LEVELS)))
    assert weighted_quantile_loss(y, q) == pytest.approx(1.0)


def test_coverage():
    y = np.array([1.0, 5.0, 2.0, np.nan])
    assert interval_coverage(y, np.zeros(4), np.full(4, 3.0)) == pytest.approx(2 / 3)


def test_geometric_mean_symmetry():
    assert geometric_mean([0.5, 2.0]) == pytest.approx(1.0)
    assert geometric_mean([0.5, 2.0, np.nan]) == pytest.approx(1.0)


def test_aggregate_by_dataset_equalizes_weights():
    scores = pd.DataFrame({
        "dataset": ["A", "A", "A", "B"],
        "task": ["a1", "a2", "a3", "b1"],
        "score": [0.5, 0.5, 0.5, 2.0],
    })
    agg = aggregate_scores(scores)
    assert agg["gmean_by_dataset"] == pytest.approx(1.0)       # sqrt(0.5 * 2)
    assert agg["gmean_all"] == pytest.approx((0.5**3 * 2.0) ** 0.25)
