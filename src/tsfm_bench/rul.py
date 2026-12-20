"""Remaining useful life (RUL) prediction on C-MAPSS.

Foundation models forecast series values, not a RUL. Bridge used here:
  1. a health indicator (HI) = linear combination of sensors, fitted on the training
     engines to approximate the elapsed life fraction (0 = new, ~1 = failure);
  2. the model forecasts the HI over `horizon` cycles (quantiles);
  3. RUL = number of cycles before the forecast crosses the failure threshold, defined as
     the median HI at the last cycle of the training engines.

WARNING: fitting the HI uses the training labels (supervised linear regression): part of
the information therefore comes from labelled data, not from the foundation model, which
only extrapolates the curve. The HI below handles a single operating condition only
(FD001, FD003); FD002 and FD004 (6 conditions) need per-condition normalisation, not done here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
# Non-constant sensors in FD001 (see scripts/prepare_cmapss.py).
SENSORS_FD001 = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP = 125  # usual RUL cap in the literature


def load_cmapss(subset: str, raw_dir: str | Path):
    """Return (train, test, true_rul); true_rul = RUL at the last cycle of each test engine."""
    raw = Path(raw_dir)

    def read(kind: str) -> pd.DataFrame:
        return pd.read_csv(raw / f"{kind}_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)

    return read("train"), read("test"), np.loadtxt(raw / f"RUL_{subset}.txt")


def normalize_by_condition(train: pd.DataFrame, test: pd.DataFrame, sensors: list[str],
                           n_conditions: int = 6, seed: int = 0):
    """Multi-condition subsets (FD002, FD004): cluster the operating settings of the training set
    (6 regimes) and standardise every sensor with the mean/std of its regime (train statistics).

    Returns copies of (train, test) whose `sensors` columns are normalised per regime.
    """
    from sklearn.cluster import KMeans

    ops = ["op1", "op2", "op3"]
    km = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed).fit(train[ops])
    tr, te = train.copy(), test.copy()
    tr["cond"], te["cond"] = km.labels_, km.predict(test[ops])
    stats = tr.groupby("cond")[sensors].agg(["mean", "std"])
    for c in sensors:
        for df in (tr, te):
            m = df["cond"].map(stats[(c, "mean")])
            sd = df["cond"].map(stats[(c, "std")]).replace(0, 1.0)
            df[c] = (df[c] - m) / sd
    return tr, te


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """RUL of the training engines (full run-to-failure trajectories)."""
    out = df.copy()
    out["rul"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    out["rul_clip"] = out["rul"].clip(upper=cap)
    return out


@dataclass
class HealthIndicator:
    sensors: list[str]
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = (df[self.sensors].to_numpy(dtype=float) - self.mean) / self.std
        return x @ self.coef + self.intercept


def fit_health_indicator(train: pd.DataFrame, sensors: list[str], alpha: float = 1.0) -> HealthIndicator:
    """Ridge regression of the elapsed life fraction (cycle / max cycle) on the sensors."""
    life = (train["cycle"] / train.groupby("unit")["cycle"].transform("max")).to_numpy()
    x = train[sensors].to_numpy(dtype=float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    xs = (x - mean) / std
    ym = life.mean()
    coef = np.linalg.solve(xs.T @ xs + alpha * np.eye(xs.shape[1]), xs.T @ (life - ym))
    return HealthIndicator(sensors, mean, std, coef, float(ym))


def failure_threshold(train: pd.DataFrame, hi: HealthIndicator) -> float:
    """Median HI at the last cycle of each training engine."""
    last = train.sort_values("cycle").groupby("unit").tail(1)
    return float(np.median(hi.transform(last)))


def first_crossing(path: np.ndarray, threshold: float) -> int:
    """First step (1 = t+1) at which the path reaches the threshold; len(path)+1 if it never does."""
    idx = np.flatnonzero(np.asarray(path) >= threshold)
    return int(idx[0]) + 1 if idx.size else len(path) + 1


def rul_from_forecast(q: np.ndarray, levels: tuple[float, ...], threshold: float,
                      cap: int = RUL_CAP) -> dict[str, float]:
    """RUL from an HI forecast of shape (H, Q).

    The HI increases towards failure: the high quantile crosses the threshold first, so it
    gives the lower bound of the RUL. Per-quantile paths are not joint trajectories: the
    interval is an approximation.
    """
    col = {round(lv, 4): j for j, lv in enumerate(levels)}
    cross = lambda lv: min(first_crossing(q[:, col[lv]], threshold), cap)  # noqa: E731
    return {"rul_pred": cross(0.5), "rul_lo": cross(0.9), "rul_hi": cross(0.1)}


def nasa_score(rul_true, rul_pred) -> float:
    """Asymmetric PHM08 competition score: penalises late predictions more."""
    d = np.asarray(rul_pred, dtype=float) - np.asarray(rul_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def rul_metrics(rul_true, rul_pred, cap: int = RUL_CAP) -> dict[str, float]:
    t, p = np.asarray(rul_true, dtype=float), np.asarray(rul_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae": float(np.mean(np.abs(p - t))),
        "nasa_score": nasa_score(t, p),
        "rmse_clip": float(np.sqrt(np.mean((np.minimum(p, cap) - np.minimum(t, cap)) ** 2))),
    }


def rul_interval_coverage(rul_true, lo, hi) -> float:
    t = np.asarray(rul_true, dtype=float)
    return float(np.mean((t >= np.asarray(lo)) & (t <= np.asarray(hi))))


# ---------------------------------------------------------------- supervised baseline

def window_features(df: pd.DataFrame, sensors: list[str], window: int = 30) -> pd.DataFrame:
    """Per (engine, cycle) features: last value, rolling mean and rolling standard deviation."""
    df = df.sort_values(["unit", "cycle"])
    g = df.groupby("unit")[sensors]
    feats = df[sensors].add_suffix("_last")
    feats = pd.concat([
        feats,
        g.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True).add_suffix("_mean"),
        g.rolling(window, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0).add_suffix("_std"),
        df[["cycle"]],
    ], axis=1)
    feats.index = df.index
    return feats


def fit_gbm(train: pd.DataFrame, sensors: list[str], cap: int = RUL_CAP):
    """Gradient boosting: (window features) -> capped RUL. Supervised reference."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr = add_rul(train, cap)
    x = window_features(tr, sensors)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(x.loc[tr.index], tr["rul_clip"].loc[x.index])
    return model


def gbm_predict_last(model, test: pd.DataFrame, sensors: list[str]) -> np.ndarray:
    """Prediction at the last cycle of each test engine (units in ascending order)."""
    x = window_features(test, sensors)
    last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).sort_values("unit")
    return model.predict(x.loc[last.index])
