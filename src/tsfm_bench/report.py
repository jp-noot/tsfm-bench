"""Metric aggregation: normalisation by the seasonal naive, then geometric means."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import aggregate_scores

BASELINE = "seasonal_naive"


def load_metrics(results_dir: str | Path = "results") -> pd.DataFrame:
    files = sorted((Path(results_dir) / "metrics").glob("*.json"))
    return pd.DataFrame([json.load(open(f)) for f in files])


def normalized_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add `mase_rel` and `wql_rel`: model error / seasonal naive error, per task."""
    base = df[df["model"] == BASELINE].set_index("task")[["mase", "wql"]]
    if base.empty:
        raise ValueError(f"No results for baseline {BASELINE!r}: run it first.")
    out = df[df["model"] != BASELINE].copy()
    out["mase_rel"] = out["mase"].values / base.loc[out["task"], "mase"].values
    out["wql_rel"] = out["wql"].values / base.loc[out["task"], "wql"].values
    return out


def summarize(results_dir: str | Path = "results") -> pd.DataFrame:
    scores = normalized_scores(load_metrics(results_dir))
    rows = []
    for model, g in scores.groupby("model"):
        a_mase = aggregate_scores(g.rename(columns={"mase_rel": "score"}))
        a_wql = aggregate_scores(g.rename(columns={"wql_rel": "score"}))
        rows.append({
            "model": model,
            "n_tasks": len(g),
            "MASE gmean (all tasks)": a_mase["gmean_all"],
            "MASE gmean (par dataset)": a_mase["gmean_by_dataset"],
            "CRPS gmean (all tasks)": a_wql["gmean_all"],
            "CRPS gmean (par dataset)": a_wql["gmean_by_dataset"],
            "80% coverage (mean)": g["coverage80"].mean(),
            "total time (s)": g["runtime_s"].sum(),
        })
    if not rows:  # only the baseline was run
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("MASE gmean (par dataset)")
