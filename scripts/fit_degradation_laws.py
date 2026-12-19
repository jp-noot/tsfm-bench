"""Fit empirical degradation laws on the NASA battery cells and evaluate them like the models.

    python scripts/fit_degradation_laws.py

1. In-sample fit on the whole series (how well each law describes a cell).
2. RUL by extrapolation from the same origins as run_battery_rul.py (laws fitted on the cycles seen
   so far): writes results/rul/law_<name>__BATTERY_predictions.parquet.
3. Capacity forecast MASE on the same windows as the `battery_nasa_h10` task.
4. Saves the curves in results/degradation/curves.npz for scripts/plot_degradation.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_bench.data.schema import DatasetConfig, load_dataset
from tsfm_bench.degradation import LAWS, fit_law
from tsfm_bench.metrics import mase
from tsfm_bench.tasks import Task, make_windows

ROOT = Path(__file__).resolve().parents[1]
EOL, FRACTIONS, HORIZON = 1.4, (0.5, 0.7, 0.85), 150

df = pd.read_parquet(ROOT / "data/processed/battery_nasa.parquet").sort_values(["item_id", "cycle"])
cells = {c: g["target"].to_numpy() for c, g in df.groupby("item_id")}
eol = {c: int(np.flatnonzero(y <= EOL)[0]) + 1 for c, y in cells.items() if (y <= EOL).any()}


def crossing(path):
    idx = np.flatnonzero(np.asarray(path) <= EOL)
    return min(int(idx[0]) + 1, HORIZON) if idx.size else HORIZON


# 1. in-sample fit
rows = []
for c, y in cells.items():
    for law in LAWS:
        f, used = fit_law(law, y)
        rows.append({"cell": c, "law": law, "used": used,
                     "rmse_Ah": float(np.sqrt(np.mean((f(np.arange(len(y))) - y) ** 2)))})
ins = pd.DataFrame(rows)
print("In-sample RMSE (Ah), law fitted on the whole series:")
print(ins.pivot(index="cell", columns="law", values="rmse_Ah").round(3).to_string())
print("fallbacks to linear:", int((ins.law != ins.used).sum()), "\n")

# 2. RUL by extrapolation
origins = [(c, int(round(f * eol[c]))) for c in eol for f in FRACTIONS]
truth = np.array([eol[c] - k for c, k in origins])
out = ROOT / "results" / "rul"
curves = {"cells": cells, "eol": eol, "origins": origins}
ext = {}
print("RUL by extrapolation (18 predictions: 6 cells x 3 origins)")
for law in LAWS:
    pred = []
    for c, k in origins:
        f, _ = fit_law(law, cells[c][:k])
        path = f(np.arange(k, k + HORIZON))
        pred.append(crossing(path))
        ext[(law, c, k)] = path
    pd.DataFrame({"unit": np.arange(len(origins)), "cluster": [c for c, _ in origins],
                  "origin": [k for _, k in origins], "rul_true": truth, "rul_pred": pred}).to_parquet(
        out / f"law_{law}__BATTERY_predictions.parquet")
    err = np.array(pred) - truth
    print(f"  law_{law:12s} RMSE {np.sqrt((err**2).mean()):6.1f}  MAE {np.abs(err).mean():6.1f}  bias {err.mean():+6.1f}")

# 3. capacity forecast on the battery_nasa_h10 windows
task = Task.from_yaml(ROOT / "configs/tasks/battery_nasa_h10.yaml")
windows = make_windows(load_dataset(DatasetConfig.from_yaml(ROOT / task.dataset), ROOT), task)
print("\nCapacity forecast MASE on the 28 windows of battery_nasa_h10 (point forecast):")
for law in LAWS:
    m = []
    for w in windows:
        f, _ = fit_law(law, w.series.target)
        h = len(w.series.target)
        m.append(mase(w.y_true, f(np.arange(h, h + task.horizon)), w.series.target, 1))
    print(f"  law_{law:12s} MASE {np.nanmean(m):.3f}")

# 4. curves for the plots
(ROOT / "results" / "degradation").mkdir(parents=True, exist_ok=True)
full = {f"{law}|{c}": fit_law(law, y)[0](np.arange(len(y))) for c, y in cells.items() for law in LAWS}
np.savez(ROOT / "results" / "degradation" / "curves.npz",
         **{f"cell|{c}": y for c, y in cells.items()}, **{f"full|{k}": v for k, v in full.items()},
         **{f"ext|{law}|{c}|{k}": v for (law, c, k), v in ext.items()})
