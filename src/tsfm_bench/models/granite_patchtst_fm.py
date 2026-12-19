"""Granite PatchTST-FM adapter (package `granite-tsfm`, module `tsfm_public`).

API read from the ibm-granite/granite-tsfm repository (`PatchTSTFMForPrediction.forward`):
  - `past_values`: list of 1D tensors (different lengths accepted); NaNs are treated
    as missing values by the model;
  - `prediction_length`, `quantile_levels` (subset of the 99 levels 0.01 ... 0.99);
  - the total context (history + horizon) is bounded by `config.context_length` (8192);
  - no covariates: the model only takes target series (not stated as supported in the
    model cards nor in the code read).

Weights: ibm-granite/granite-timeseries-patchtst-fm-r2 (dual licence OpenMDW 1.0 / Apache 2.0).
No documented fine-tuning for this model.
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster


class GranitePatchTSTFM(Forecaster):
    name = "granite_patchtst_fm"
    supports_covariates = False

    def __init__(self, checkpoint: str = "ibm-granite/granite-timeseries-patchtst-fm-r2",
                 device: str = "cpu", **_):
        import torch  # lazy import
        from tsfm_public import PatchTSTFMForPrediction

        self._torch = torch
        self.device = device
        self.model = PatchTSTFMForPrediction.from_pretrained(checkpoint).to(device).eval()

    def predict(self, batch, horizon, quantile_levels):
        torch = self._torch
        past = []
        for s in batch:
            y = np.asarray(s.target, dtype=np.float32)
            if np.isnan(y).all():
                y = np.zeros_like(y)
            past.append(torch.from_numpy(y).to(self.device))

        with torch.inference_mode():
            out = self.model(
                past_values=past,
                prediction_length=horizon,
                quantile_levels=list(quantile_levels),
            )

        results = []
        for x in out.quantile_outputs:
            arr = x.float().cpu().numpy()
            if arr.ndim == 3:          # (Q, H, 1) for a univariate series
                arr = arr[..., 0]
            assert arr.shape == (len(quantile_levels), horizon), f"unexpected shape: {arr.shape}"
            results.append(arr.T)      # (H, Q)
        return results
