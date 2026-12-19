"""Evaluation metrics.

- MASE on the median; scale = in-sample seasonal naive error.
- Approximate CRPS = mean weighted quantile loss (WQL) over a grid of quantile levels.
- Empirical coverage of a central interval.
- Geometric mean and aggregations (global / balanced per dataset).

Missing values (NaN) in y_true are excluded. A zero or undefined scale returns NaN
(e.g. a constant sensor); the NaN is then ignored during aggregation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Common evaluation grid (9 deciles), identical for all models.
QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def mase_scale(history: np.ndarray, season_length: int) -> float:
    """Mean absolute in-sample seasonal naive error (MASE denominator)."""
    h = np.asarray(history, dtype=float)
    m = season_length if (season_length >= 1 and len(h) > season_length) else 1
    if len(h) <= m:
        return float("nan")
    diffs = np.abs(h[m:] - h[:-m])
    diffs = diffs[~np.isnan(diffs)]
    if diffs.size == 0:
        return float("nan")
    scale = float(diffs.mean())
    return scale if scale > 0 else float("nan")


def mase(y_true: np.ndarray, y_median: np.ndarray, history: np.ndarray, season_length: int) -> float:
    y_true = np.asarray(y_true, dtype=float)
    valid = ~np.isnan(y_true)
    if not valid.any():
        return float("nan")
    err = float(np.mean(np.abs(y_true[valid] - np.asarray(y_median, dtype=float)[valid])))
    scale = mase_scale(history, season_length)
    return err / scale if np.isfinite(scale) else float("nan")


def weighted_quantile_loss(
    y_true: np.ndarray, quantiles: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS
) -> float:
    """Approximate CRPS: mean over levels of 2 * sum(pinball) / sum(|y|).

    quantiles: array (H, Q), one column per level in `levels`.
    The sum(|y|) normalisation follows the GIFT-Eval definition (to be re-checked
    against their code before comparing with published numbers).
    """
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    valid = ~np.isnan(y)
    if not valid.any():
        return float("nan")
    y, q = y[valid], q[valid]
    denom = float(np.abs(y).sum())
    if denom == 0:
        return float("nan")
    tau = np.asarray(levels, dtype=float)[None, :]
    e = y[:, None] - q
    pinball = np.maximum(tau * e, (tau - 1.0) * e)
    return float(np.mean(2.0 * pinball.sum(axis=0) / denom))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of observed values inside [lower, upper]."""
    y = np.asarray(y_true, dtype=float)
    valid = ~np.isnan(y)
    if not valid.any():
        return float("nan")
    inside = (y[valid] >= np.asarray(lower)[valid]) & (y[valid] <= np.asarray(upper)[valid])
    return float(inside.mean())


def geometric_mean(values) -> float:
    """Geometric mean of the finite, strictly positive values."""
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return float("nan")
    return float(np.exp(np.log(v).mean()))


def aggregate_scores(scores: pd.DataFrame) -> dict[str, float]:
    """Aggregate normalised scores (ratios to the seasonal naive).

    scores: columns `dataset`, `task`, `score`.
    Returns:
      - gmean_all        : geometric mean over all tasks (GIFT-Eval style)
      - gmean_by_dataset : geometric mean per dataset, then across datasets (IND-Eval style)
    """
    per_dataset = scores.groupby("dataset")["score"].apply(geometric_mean)
    return {
        "gmean_all": geometric_mean(scores["score"]),
        "gmean_by_dataset": geometric_mean(per_dataset),
    }
