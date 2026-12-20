"""Model registry. Imports are lazy: each model only loads its dependencies when requested."""

from __future__ import annotations

from importlib import import_module

from .base import Forecaster, Series

_REGISTRY = {
    "seasonal_naive": ("tsfm_bench.models.baselines", "SeasonalNaive"),
    "chronos2": ("tsfm_bench.models.chronos2", "Chronos2"),
    "granite_patchtst_fm": ("tsfm_bench.models.granite_patchtst_fm", "GranitePatchTSTFM"),
    "timestral": ("tsfm_bench.models.timestral", "Timestral"),
    "ridge_lags": ("tsfm_bench.models.ridge_lags", "RidgeLags"),
    "law_residual": ("tsfm_bench.models.law_residual", "LawResidual"),
    "law_covariate": ("tsfm_bench.models.law_residual", "LawCovariate"),
    "law_prior_residual": ("tsfm_bench.models.law_residual", "LawPriorResidual"),
}


def get_model(name: str, **config) -> Forecaster:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model: {name!r}. Available: {sorted(_REGISTRY)}")
    module, cls = _REGISTRY[name]
    return getattr(import_module(module), cls)(**config)


__all__ = ["Forecaster", "Series", "get_model"]
