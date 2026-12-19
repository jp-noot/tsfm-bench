"""Task definition and split into test windows (rolling origin)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .data.schema import SeriesData
from .models.base import Series


@dataclass
class Task:
    name: str
    dataset: str          # path of the dataset YAML
    horizon: int
    context_length: int
    n_windows: int
    season_length: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Task":
        with open(path) as f:
            return cls(**yaml.safe_load(f))


@dataclass
class Window:
    series: Series          # history given to the model
    y_true: np.ndarray      # t+1 .. t+H


def make_windows(data: list[SeriesData], task: Task) -> list[Window]:
    """The last `n_windows` consecutive, disjoint windows of each series.

    Window k (0 = oldest) has its forecast origin at T - H * (n_windows - k). Series too
    short for a given window are skipped for that window.
    """
    H = task.horizon
    windows: list[Window] = []
    for s in data:
        T = len(s.target)
        for k in range(task.n_windows):
            cutoff = T - H * (task.n_windows - k)
            if cutoff < 2:
                continue
            start = max(0, cutoff - task.context_length)
            series = Series(
                item_id=f"{s.item_id}#w{k}",
                target=s.target[start:cutoff],
                season_length=task.season_length,
                past_covariates={n: v[start:cutoff] for n, v in s.past_covariates.items()},
                known_covariates={n: v[start:cutoff + H] for n, v in s.known_covariates.items()},
            )
            windows.append(Window(series=series, y_true=s.target[cutoff:cutoff + H]))
    return windows
