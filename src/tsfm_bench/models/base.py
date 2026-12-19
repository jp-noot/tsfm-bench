"""Interface shared by all models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Series:
    """One series to forecast.

    target            : target history, length T (NaN = missing value).
    past_covariates   : {name: array of length T}, known up to t only.
    known_covariates  : {name: array of length T + H}, also known in the future.
    """

    item_id: str
    target: np.ndarray
    season_length: int
    past_covariates: dict[str, np.ndarray] = field(default_factory=dict)
    known_covariates: dict[str, np.ndarray] = field(default_factory=dict)


class Forecaster(ABC):
    """A probabilistic forecasting model.

    `predict` returns, for each series, an (H, Q) array: one column per level in
    `quantile_levels`, one row per time step t+1 .. t+H. Levels must include 0.5
    (median). A model that does not support covariates ignores them.
    """

    name: str = "base"
    supports_covariates: bool = False

    @abstractmethod
    def predict(
        self,
        batch: list[Series],
        horizon: int,
        quantile_levels: tuple[float, ...],
    ) -> list[np.ndarray]:
        ...
