"""Chronos-2 adapter (package `chronos-forecasting`, class `Chronos2Pipeline`).

API checked in the amazon-science/chronos-forecasting repository:
  - input: list of dicts {target, past_covariates, future_covariates};
    the keys of `future_covariates` must be a subset of those of `past_covariates`
    (a covariate known in the future therefore also has its past in `past_covariates`);
  - `predict_quantiles` returns a list of tensors (n_variates, H, Q);
    its default levels are exactly the 9 deciles 0.1 ... 0.9 used by this project.

Weights: amazon/chronos-2 (120M), autogluon/chronos-2-small (28M).
Fine-tuning exists in the same package (`Chronos2Pipeline.fit`, full or LoRA mode):
it is intended for phase 2.
"""

from __future__ import annotations

import numpy as np

from .base import Forecaster

CHECKPOINTS = {
    "base": "amazon/chronos-2",
    "small": "autogluon/chronos-2-small",
}


class Chronos2(Forecaster):
    name = "chronos2"
    supports_covariates = True

    def __init__(self, variant: str = "base", device: str = "cpu", batch_size: int = 64,
                 cross_learning: bool = False, checkpoint: str | None = None, **_):
        from chronos import Chronos2Pipeline  # lazy import

        self.variant = variant
        self.batch_size = batch_size
        self.cross_learning = cross_learning
        self.pipeline = Chronos2Pipeline.from_pretrained(
            checkpoint or CHECKPOINTS[variant], device_map=device
        )

    def predict(self, batch, horizon, quantile_levels):
        inputs = []
        for s in batch:
            T = len(s.target)
            item = {"target": np.asarray(s.target, dtype=np.float32)}
            past = {k: np.asarray(v, dtype=np.float32) for k, v in s.past_covariates.items()}
            future = {}
            for k, v in s.known_covariates.items():
                v = np.asarray(v, dtype=np.float32)
                past[k] = v[:T]
                future[k] = v[T:T + horizon]
            if past:
                item["past_covariates"] = past
            if future:
                item["future_covariates"] = future
            inputs.append(item)

        quantiles, _ = self.pipeline.predict_quantiles(
            inputs,
            prediction_length=horizon,
            quantile_levels=list(quantile_levels),
            batch_size=self.batch_size,
            cross_learning=self.cross_learning,
        )
        return [q[0].float().numpy() for q in quantiles]  # (1, H, Q) -> (H, Q)
