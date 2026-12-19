"""Common data format: "long" parquet (one row per time step).

Expected columns (names configurable in configs/datasets/*.yaml):
item_id, timestamp, target, plus optional covariate columns.
Univariate targets only for now (IND-Eval has multivariate targets: to be added).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass
class DatasetConfig:
    name: str
    path: str
    freq: str
    columns: dict[str, str]
    past_covariates: list[str] = field(default_factory=list)
    known_covariates: list[str] = field(default_factory=list)
    leakage: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DatasetConfig":
        with open(path) as f:
            return cls(**yaml.safe_load(f))


@dataclass
class SeriesData:
    """One full series (before splitting into windows)."""

    item_id: str
    target: np.ndarray
    past_covariates: dict[str, np.ndarray]
    known_covariates: dict[str, np.ndarray]


def load_dataset(cfg: DatasetConfig, root: str | Path = ".") -> list[SeriesData]:
    df = pd.read_parquet(Path(root) / cfg.path)
    c = cfg.columns
    df = df.sort_values([c["item_id"], c["timestamp"]])
    out = []
    for item_id, g in df.groupby(c["item_id"], sort=False):
        out.append(
            SeriesData(
                item_id=str(item_id),
                target=g[c["target"]].to_numpy(dtype=float),
                past_covariates={k: g[k].to_numpy(dtype=float) for k in cfg.past_covariates},
                known_covariates={k: g[k].to_numpy(dtype=float) for k in cfg.known_covariates},
            )
        )
    return out
