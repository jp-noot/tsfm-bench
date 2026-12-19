"""Generate a small synthetic dataset to test the bench end to end."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
rows = []
for i in range(5):
    T = 24 * 60
    t = np.arange(T)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24 + i) + 0.01 * t + rng.normal(0, 0.5, T)
    rows.append(pd.DataFrame({
        "item_id": f"s{i}",
        "timestamp": pd.date_range("2024-01-01", periods=T, freq="1h"),
        "target": y,
    }))

out = Path(__file__).resolve().parents[1] / "data" / "processed" / "example.parquet"
pd.concat(rows).to_parquet(out)
print(f"written: {out}")
