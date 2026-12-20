"""Hybrid forecaster: an empirical degradation law for the trend + a foundation model for the residual.

For each series: fit the law on the history, subtract it, let the base model forecast the residual
(quantiles), then add the law extrapolated over the horizon back:

    forecast_q(t+h) = law(t+h) + residual_q(t+h)

The law carries the long-term trend (which foundation models extrapolate poorly over long horizons),
the foundation model carries the short-term dynamics (e.g. capacity regeneration).
Covariates are not used.
"""

from __future__ import annotations

import numpy as np

from ..degradation import fit_law
from .base import Forecaster, Series


class LawResidual(Forecaster):
    supports_covariates = False

    def __init__(self, base: dict | Forecaster, law: str = "linear", **_):
        from . import get_model

        if isinstance(base, dict):
            cfg = dict(base)
            base = get_model(cfg.pop("name"), **cfg)
        self.base, self.law = base, law
        self.name = f"{base.name}+{law}"

    def predict(self, batch, horizon, quantile_levels):
        laws, residual_batch = [], []
        for s in batch:
            y = np.asarray(s.target, dtype=float)
            f, _ = fit_law(self.law, y)
            laws.append(f)
            residual_batch.append(Series(s.item_id, y - f(np.arange(len(y))), s.season_length))
        residuals = self.base.predict(residual_batch, horizon, quantile_levels)
        return [q + f(np.arange(len(s.target), len(s.target) + horizon))[:, None]
                for s, f, q in zip(batch, laws, residuals)]


class LawCovariate(Forecaster):
    """Hybrid 2: the fitted law (over history AND horizon) is given as a known future covariate.

    The model forecasts the capacity itself; the law is its only covariate. Models without covariate
    support (Granite) would simply ignore it.
    """

    supports_covariates = True

    def __init__(self, base: dict | Forecaster, law: str = "linear", **_):
        from . import get_model

        if isinstance(base, dict):
            cfg = dict(base)
            base = get_model(cfg.pop("name"), **cfg)
        self.base, self.law = base, law
        self.name = f"{base.name}+cov-{law}"

    def predict(self, batch, horizon, quantile_levels):
        out = []
        for s in batch:
            y = np.asarray(s.target, dtype=float)
            f, _ = fit_law(self.law, y)
            out.append(Series(s.item_id, y, s.season_length,
                              known_covariates={"law": f(np.arange(len(y) + horizon))}))
        return self.base.predict(out, horizon, quantile_levels)


class LawPriorResidual(Forecaster):
    """Hybrid 3: the rate of the trend is learned from OTHER cells; the foundation model forecasts the residual.

    Only the level is fitted on the series (mean of its last `anchor` points). The rate is estimated on the complete
    lives of the other cells (as for a supervised baseline), in one of several ways:

    shape  "linear": C(x) = level + k (x - x0)            k = least-squares slope of each other cell
           "sqrt"  : C(x) = level + k (sqrt(x+1) - sqrt(x0+1))   k = coefficient of the fit C ~ c0 + k sqrt(x+1)
                     (diffusion-limited SEI growth: fade ~ sqrt of time)
    rate   "class" : mean k of the other cells with the same temperature class (the original prior)
           "arrhenius": log(-k) = a + b / T_kelvin fitted on all other cells (a single activation energy; it can
                     interpolate between temperature classes)
           "reg"   : ridge of k on (1 / T_kelvin, initial capacity) over all other cells

    Series ids must start with the cell id (`B0005#w0`, `B0005@62`).
    """

    supports_covariates = False

    def __init__(self, base: dict | Forecaster, data: str = "data/processed/battery_nasa.parquet",
                 anchor: int = 10, shape: str = "linear", rate: str = "class", **_):
        import re
        from pathlib import Path

        import pandas as pd

        from . import get_model

        assert shape in ("linear", "sqrt") and rate in ("class", "arrhenius", "reg")
        if isinstance(base, dict):
            cfg = dict(base)
            base = get_model(cfg.pop("name"), **cfg)
        self.base, self.anchor, self._split, self.shape, self.rate = base, anchor, re, shape, rate
        self.name = f"{base.name}+prior" + ("" if (shape, rate) == ("linear", "class") else f"-{shape}-{rate}")
        df = pd.read_parquet(Path(__file__).resolve().parents[3] / data)
        self._k, self._temp, self._y0 = {}, {}, {}
        for c, g in df.sort_values(["item_id", "cycle"]).groupby("item_id"):
            y = g["target"].to_numpy()
            x = np.arange(len(y), dtype=float)
            x = x if shape == "linear" else np.sqrt(x + 1)
            self._k[c] = float(np.polyfit(x, y, 1)[0])
            self._temp[c] = int(g["ambient_temperature"].iloc[0])
            self._y0[c] = float(y[0])

    def _features(self, c):
        return np.array([1.0 / (self._temp[c] + 273.15), self._y0[c]])

    def _prior_rate(self, cell: str, y0: float) -> float:
        others = [c for c in self._k if c != cell]
        if self.rate == "class":
            same = [c for c in others if self._temp[c] == self._temp[cell]]
            return float(np.mean([self._k[c] for c in same]))
        T = np.array([1.0 / (self._temp[c] + 273.15) for c in others])
        k = np.array([self._k[c] for c in others])
        if self.rate == "arrhenius":
            b, a = np.polyfit(T, np.log(np.maximum(-k, 1e-6)), 1)
            return float(-np.exp(a + b / (self._temp[cell] + 273.15)))
        X = np.array([self._features(c) for c in others])
        mu, sd = X.mean(0), X.std(0) + 1e-12
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=1.0).fit((X - mu) / sd, k)
        return float(m.predict(((np.array([1.0 / (self._temp[cell] + 273.15), y0]) - mu) / sd)[None])[0])

    def predict(self, batch, horizon, quantile_levels):
        laws, res = [], []
        g = (lambda t: np.asarray(t, float)) if self.shape == "linear" else (lambda t: np.sqrt(np.asarray(t, float) + 1))
        for s in batch:
            y = np.asarray(s.target, dtype=float)
            k = self._prior_rate(self._split.split(r"[#@]", s.item_id)[0], float(y[0]))
            a = min(self.anchor, len(y))
            x0 = len(y) - 1 - (a - 1) / 2
            level = float(np.mean(y[-a:]))
            f = (lambda t, k=k, x0=x0, level=level: level + k * (g(t) - g(x0)))
            laws.append(f)
            res.append(Series(s.item_id, y - f(np.arange(len(y))), s.season_length))
        residuals = self.base.predict(res, horizon, quantile_levels)
        return [q + f(np.arange(len(s.target), len(s.target) + horizon))[:, None]
                for s, f, q in zip(batch, laws, residuals)]
