"""End-to-end runner test with the seasonal naive on synthetic data."""

import numpy as np
import pytest
import pandas as pd
import yaml

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.models import get_model
from tsfm_bench.models.base import Series
from tsfm_bench.report import summarize
from tsfm_bench.runner import run_task
from tsfm_bench.tasks import Task


def _write_project(root):
    rng = np.random.default_rng(0)
    T = 24 * 30
    rows = []
    for i in range(3):
        t = np.arange(T)
        y = 5 + np.sin(2 * np.pi * t / 24 + i) + rng.normal(0, 0.1, T)
        rows.append(pd.DataFrame({"item_id": f"s{i}",
                                  "timestamp": pd.date_range("2024-01-01", periods=T, freq="1h"),
                                  "target": y}))
    (root / "data" / "processed").mkdir(parents=True)
    pd.concat(rows).to_parquet(root / "data" / "processed" / "toy.parquet")
    (root / "configs").mkdir()
    (root / "configs" / "toy_dataset.yaml").write_text(yaml.safe_dump({
        "name": "toy", "path": "data/processed/toy.parquet", "freq": "1h",
        "columns": {"item_id": "item_id", "timestamp": "timestamp", "target": "target"}}))
    return Task(name="toy_h24", dataset="configs/toy_dataset.yaml", horizon=24,
                context_length=500, n_windows=2, season_length=24)


def test_seasonal_naive_output_shape():
    model = get_model("seasonal_naive")
    s = Series("x", np.sin(np.arange(100) * 2 * np.pi / 24), season_length=24)
    (q,) = model.predict([s], 48, QUANTILE_LEVELS)
    assert q.shape == (48, len(QUANTILE_LEVELS))
    assert np.all(np.diff(q, axis=1) >= 0)  # non-crossing quantiles


def test_run_task_and_report(tmp_path):
    task = _write_project(tmp_path)
    m = run_task(get_model("seasonal_naive"), task, root=tmp_path)
    assert m["n_windows"] == 6
    assert np.isfinite(m["mase"]) and np.isfinite(m["wql"])
    assert (tmp_path / "results" / "metrics" / "seasonal_naive__toy_h24.json").exists()
    assert (tmp_path / "results" / "forecasts" / "seasonal_naive__toy_h24.parquet").exists()


def test_law_residual_follows_linear_trend():
    y = 2.0 - 0.01 * np.arange(60)                       # perfectly linear fade
    model = get_model("law_residual", base={"name": "seasonal_naive"}, law="linear")
    (q,) = model.predict([Series("x", y, season_length=1)], 10, QUANTILE_LEVELS)
    med = q[:, QUANTILE_LEVELS.index(0.5)]
    assert q.shape == (10, len(QUANTILE_LEVELS))
    assert np.allclose(med, 2.0 - 0.01 * np.arange(60, 70), atol=1e-6)   # law carries the trend
    assert model.name == "seasonal_naive+linear"


def test_law_prior_and_covariate_hybrids_run(tmp_path):
    rows = []
    for cell, slope in [("B0005", -0.0030), ("B0006", -0.0034), ("B0007", -0.0032)]:   # same temperature
        y = 2.0 + slope * np.arange(80)
        rows.append(pd.DataFrame({"item_id": cell, "cycle": np.arange(1, 81), "target": y,
                                  "ambient_temperature": 24}))
    data = tmp_path / "cells.parquet"
    pd.concat(rows).to_parquet(data)

    y = 2.0 - 0.01 * np.arange(60)
    s = Series("B0005#w0", y, season_length=1)
    prior = get_model("law_prior_residual", base={"name": "seasonal_naive"}, data=str(data))
    (q,) = prior.predict([s], 5, QUANTILE_LEVELS)
    assert q.shape == (5, len(QUANTILE_LEVELS)) and np.isfinite(q).all()
    # the slope is the mean of the OTHER cells (B0006, B0007), not the series' own slope
    med = q[:, QUANTILE_LEVELS.index(0.5)]
    assert np.mean(np.diff(med)) == pytest.approx(-0.0033, abs=3e-4)

    cov = get_model("law_covariate", base={"name": "seasonal_naive"}, law="linear")
    (q,) = cov.predict([s], 5, QUANTILE_LEVELS)
    assert q.shape == (5, len(QUANTILE_LEVELS)) and cov.name == "seasonal_naive+cov-linear"
