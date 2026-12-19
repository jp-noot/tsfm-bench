"""Apply a model to a task and write the forecasts and metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data.schema import DatasetConfig, load_dataset
from .metrics import (
    QUANTILE_LEVELS,
    interval_coverage,
    mase,
    weighted_quantile_loss,
)
from .models.base import Forecaster
from .tasks import Task, make_windows


def run_task(
    model: Forecaster,
    task: Task,
    root: str | Path = ".",
    batch_size: int = 32,
    results_dir: str | Path = "results",
) -> dict:
    root, results_dir = Path(root), Path(root) / results_dir
    ds_cfg = DatasetConfig.from_yaml(root / task.dataset)
    windows = make_windows(load_dataset(ds_cfg, root), task)
    if not windows:
        raise ValueError(f"No window for task {task.name} (series too short?)")

    levels = QUANTILE_LEVELS
    i50 = levels.index(0.5)
    i_lo, i_hi = levels.index(0.1), levels.index(0.9)

    t0 = time.perf_counter()
    forecasts: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        batch = [w.series for w in windows[i:i + batch_size]]
        forecasts.extend(model.predict(batch, task.horizon, levels))
    runtime = time.perf_counter() - t0

    rows, m_mase, m_wql, m_cov = [], [], [], []
    for w, q in zip(windows, forecasts):
        q = np.asarray(q, dtype=float)
        assert q.shape == (task.horizon, len(levels)), f"unexpected shape: {q.shape}"
        m_mase.append(mase(w.y_true, q[:, i50], w.series.target, task.season_length))
        m_wql.append(weighted_quantile_loss(w.y_true, q, levels))
        m_cov.append(interval_coverage(w.y_true, q[:, i_lo], q[:, i_hi]))
        for h in range(task.horizon):
            rows.append({"item_id": w.series.item_id, "step": h + 1, "y_true": w.y_true[h],
                         **{f"q{lv}": q[h, j] for j, lv in enumerate(levels)}})

    metrics = {
        "model": model.name,
        "task": task.name,
        "dataset": ds_cfg.name,
        "mase": float(np.nanmean(m_mase)),
        "wql": float(np.nanmean(m_wql)),
        "coverage80": float(np.nanmean(m_cov)),
        "n_windows": len(windows),
        "horizon": task.horizon,
        "runtime_s": runtime,
    }

    (results_dir / "forecasts").mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(results_dir / "forecasts" / f"{model.name}__{task.name}.parquet")
    with open(results_dir / "metrics" / f"{model.name}__{task.name}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
