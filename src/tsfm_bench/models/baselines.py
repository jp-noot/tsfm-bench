"""Probabilistic seasonal naive baseline.

Median: the value at the same position in the previous season.
Quantiles: the empirical quantiles of the in-sample seasonal differences
y_t - y_{t-m} are added to that median.

WARNING: this probabilistic definition is a choice made in this project. The reference
used by the benchmarks (GIFT-Eval, IND-Eval) may differ, so scores normalised by this
model are comparable to published numbers only after checking their protocol.
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster, Series


class SeasonalNaive(Forecaster):
    name = "seasonal_naive"

    def predict(self, batch, horizon, quantile_levels):
        out = []
        for s in batch:
            y = np.asarray(s.target, dtype=float)
            m = s.season_length if (s.season_length >= 1 and len(y) > s.season_length) else 1
            last = y[-m:] if len(y) >= m else y
            last = np.where(np.isnan(last), np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0, last)
            reps = int(np.ceil(horizon / len(last)))
            point = np.tile(last, reps)[:horizon]

            diffs = y[m:] - y[:-m] if len(y) > m else np.array([0.0])
            diffs = diffs[~np.isnan(diffs)]
            if diffs.size == 0:
                diffs = np.array([0.0])
            offsets = np.quantile(diffs, quantile_levels)
            out.append(point[:, None] + offsets[None, :])
        return out
