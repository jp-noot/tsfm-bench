"""Per-window scores and cluster bootstrap confidence intervals.

Windows of the same series (e.g. the two windows of one engine) are not independent, so the
bootstrap resamples whole *series* (clusters), not windows. The same resample is applied to
all models, which gives paired intervals for differences and ratios between models.

Scores are recomputed from the saved forecasts (results/forecasts/*.parquet) and the dataset,
so no model needs to be run again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data.schema import DatasetConfig, load_dataset
from .metrics import QUANTILE_LEVELS, interval_coverage, mase, weighted_quantile_loss
from .tasks import Task, make_windows


def window_scores(model_name: str, task: Task, root: str | Path = ".",
                  results_dir: str | Path = "results") -> pd.DataFrame:
    """One row per window: `series` (cluster id), `item_id`, `mase`, `wql`, `coverage80`."""
    root = Path(root)
    fc = pd.read_parquet(root / results_dir / "forecasts" / f"{model_name}__{task.name}.parquet")
    ds = DatasetConfig.from_yaml(root / task.dataset)
    windows = {w.series.item_id: w for w in make_windows(load_dataset(ds, root), task)}
    levels = QUANTILE_LEVELS
    cols = [f"q{lv}" for lv in levels]
    i50, i_lo, i_hi = levels.index(0.5), levels.index(0.1), levels.index(0.9)
    rows = []
    for item_id, g in fc.groupby("item_id", sort=False):
        w = windows[item_id]
        q = g.sort_values("step")[cols].to_numpy()
        rows.append({
            "series": item_id.split("#")[0],
            "item_id": item_id,
            "mase": mase(w.y_true, q[:, i50], w.series.target, task.season_length),
            "wql": weighted_quantile_loss(w.y_true, q, levels),
            "coverage80": interval_coverage(w.y_true, q[:, i_lo], q[:, i_hi]),
        })
    return pd.DataFrame(rows)


def _per_series(scores: pd.DataFrame, metric: str) -> pd.Series:
    return scores.groupby("series")[metric].mean()


def bootstrap(scores: dict[str, pd.DataFrame], metric: str, baseline: str = "seasonal_naive",
              n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Cluster bootstrap of the mean `metric` per model.

    Returns one row per model with the mean, its CI, and (for `mase` and `wql`) the ratio to
    `baseline` (mean over series of the model / mean over series of the baseline) with its CI.
    All models share the same resamples.
    """
    per = pd.DataFrame({m: _per_series(s, metric) for m, s in scores.items()}).dropna()
    x = per.to_numpy()                                     # (n_series, n_models)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)                            # (n_boot, n_models)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2], axis=0)
    out = pd.DataFrame({"model": per.columns, "mean": x.mean(axis=0), "ci_lo": lo, "ci_hi": hi})
    if metric in ("mase", "wql") and baseline in per.columns:
        b = list(per.columns).index(baseline)
        ratio = means / means[:, [b]]
        rlo, rhi = np.quantile(ratio, [alpha / 2, 1 - alpha / 2], axis=0)
        out["ratio"] = x.mean(axis=0) / x[:, b].mean()
        out["ratio_lo"], out["ratio_hi"] = rlo, rhi
    out["n_series"] = len(x)
    return out.set_index("model")


def paired_difference(scores: dict[str, pd.DataFrame], a: str, b: str, metric: str = "mase",
                      n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Mean of metric(a) - metric(b) over series, with a paired cluster-bootstrap CI.

    If the CI contains 0, the data cannot separate the two models.
    """
    d = (_per_series(scores[a], metric) - _per_series(scores[b], metric)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "frac_a_better": float((d < 0).mean())}


# ---------------------------------------------------------------- RUL (one prediction per engine)

def rul_bootstrap(preds: dict[str, pd.DataFrame], reference: str, cap: int | None = 125,
                  n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Bootstrap over engines of the RUL metrics (RMSE, MAE, NASA score).

    preds: {model: DataFrame[unit, rul_true, rul_pred(, cluster)]}. The same engines are resampled for all
    models; if a `cluster` column is present (e.g. several origins per battery cell), whole clusters are
    resampled instead of single rows. `diff_*` columns give the paired difference to `reference` (model - reference):
    a CI above 0 means the model is significantly worse than the reference.
    With `cap`, both true and predicted RUL are capped (usual protocol); None = no cap.
    """
    from .rul import nasa_score

    names = list(preds)
    base = preds[names[0]].sort_values("unit")
    groups = (base.groupby("cluster").indices if "cluster" in base.columns
              else {i: np.array([i]) for i in range(len(base))})   # position-based, after sorting
    group_idx = list(groups.values())
    units = base["unit"].to_numpy()
    t = base["rul_true"].to_numpy(dtype=float)
    p = np.stack([preds[m].sort_values("unit")["rul_pred"].to_numpy(dtype=float) for m in names], axis=1)
    if cap is not None:
        t, p = np.minimum(t, cap), np.minimum(p, cap)
    assert all((preds[m].sort_values("unit")["unit"].to_numpy() == units).all() for m in names)

    def metrics(tt, pp):  # tt (n,), pp (n, M) -> {name: (M,)}
        e = pp - tt[:, None]
        return {"rmse": np.sqrt((e ** 2).mean(axis=0)), "mae": np.abs(e).mean(axis=0),
                "nasa": np.array([nasa_score(tt, pp[:, j]) for j in range(pp.shape[1])])}

    point = metrics(t, p)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(group_idx), size=(n_boot, len(group_idx)))
    boot = []
    for pk in picks:                                       # resample whole clusters (e.g. cells)
        i = np.concatenate([group_idx[g] for g in pk])
        boot.append(metrics(t[i], p[i]))
    ref = names.index(reference)
    rows = []
    for j, m in enumerate(names):
        row = {"model": m}
        for k in ("rmse", "mae", "nasa"):
            draws = np.array([b[k][j] for b in boot])
            lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
            row.update({k: point[k][j], f"{k}_lo": lo, f"{k}_hi": hi})
        d = np.array([b["rmse"][j] - b["rmse"][ref] for b in boot])
        dlo, dhi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
        row.update({"diff_rmse": point["rmse"][j] - point["rmse"][ref], "diff_lo": dlo, "diff_hi": dhi})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def cell_sign_flip_test(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> dict[str, float]:
    """Exact paired sign-flip permutation test on per-cluster mean absolute RUL errors (a - b).

    Both frames need `unit`, `cluster`, `rul_true`, `rul_pred`. Errors are averaged within each cluster
    (e.g. the 3 origins of a cell), so the clusters are the independent units. With n clusters the
    smallest possible two-sided p-value is 2 / 2**n.
    """
    import itertools

    def per_cluster(d):
        return (d.rul_pred - d.rul_true).abs().groupby(d.cluster).mean()

    diff = (per_cluster(pred_a) - per_cluster(pred_b)).dropna().to_numpy()
    signs = np.array(list(itertools.product([-1, 1], repeat=len(diff))))
    p = float((np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-12).mean())
    return {"mean_diff": float(diff.mean()), "n_a_better": int((diff < 0).sum()), "n": len(diff), "p": p}
