"""Timestral adapter (package `timestral`, class `TimestralForecaster`).

API checked in the mistralai/timestral repository:
  - `TimestralForecaster.from_pretrained("mistralai/Timestral-123M")`;
  - `forecast(context (B, V, T), prediction_length, past_covariates=(B, C, T),
    known_covariates=(B, C, T + H))`; NaN = missing value;
  - output `quantiles` of shape (B, V, H, 21), levels 0.01 ... 0.99 (the 9 deciles are in it).

Series in a batch have different lengths: they are left-padded with NaN (missing values
for the model).

The weights are under a "Modified MIT" licence (the code is Apache 2.0): see the
repository README before any use beyond research.
There is no training code in that repository (inference only).
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster


class Timestral(Forecaster):
    name = "timestral"
    supports_covariates = True

    def __init__(self, variant: str = "123M", device: str = "cpu", checkpoint: str | None = None, **_):
        from timestral import TimestralForecaster  # lazy import

        self.variant = variant
        self.forecaster = TimestralForecaster.from_pretrained(
            checkpoint or f"mistralai/Timestral-{variant}", device=device
        )

    @staticmethod
    def _left_pad(arrays: list[np.ndarray], length: int) -> np.ndarray:
        out = np.full((len(arrays), length), np.nan, dtype=np.float32)
        for i, a in enumerate(arrays):
            a = np.asarray(a, dtype=np.float32)[-length:]
            out[i, length - len(a):] = a
        return out

    def predict(self, batch, horizon, quantile_levels):
        Tmax = max(len(s.target) for s in batch)
        context = self._left_pad([s.target for s in batch], Tmax)[:, None, :]  # (B, 1, T)

        kwargs = {}
        past_names = list(batch[0].past_covariates)
        known_names = list(batch[0].known_covariates)
        if past_names:
            kwargs["past_covariates"] = np.stack(
                [self._left_pad([s.past_covariates[k] for k in past_names], Tmax) for s in batch]
            )  # (B, C_past, T)
        if known_names:
            kwargs["known_covariates"] = np.stack(
                [self._left_pad([s.known_covariates[k] for k in known_names], Tmax + horizon) for s in batch]
            )  # (B, C_known, T + H)

        forecast = self.forecaster.forecast(context, prediction_length=horizon, **kwargs)
        q = np.asarray(forecast.quantiles)  # (B, 1, H, 21)
        native = np.asarray(forecast.quantile_levels, dtype=float)
        idx = [int(np.argmin(np.abs(native - lv))) for lv in quantile_levels]
        for i, lv in zip(idx, quantile_levels):
            assert abs(native[i] - lv) < 1e-6, f"level {lv} missing from the native Timestral grid"
        return [q[b, 0][:, idx] for b in range(len(batch))]  # (H, Q)
