"""Bearing RUL on FEMTO: forecast the vibration indicator and find when it reaches the failure level.

    python scripts/run_femto_rul.py --models chronos2 timestral granite_patchtst_fm
    python scripts/make_rul_ci.py --subset FEMTO --reference mean_life --cap 0

Truth: remaining time until the END OF THE RECORDING (as in the PHM 2012 challenge), in points of 50 s.
(The 20 g rule is not usable as a failure time here: 7 of the 17 bearings never exceed 20 g, one exceeds it
at 74% of its record.) Indicator: log RMS of the horizontal vibration (`data/processed/femto.parquet`).
Failure level of a held-out bearing = median of the last 10 indicator values of the OTHER 16 bearings
(leave-one-bearing-out, the analogue of the C-MAPSS threshold). Origins at 50 / 70 / 85% of each record.
Methods: foundation models (median path first reaching the level, else the horizon), `linear` (line fitted on
the last 20 points), `mean_life` (mean record length of the other bearings minus the current point), `constant` (mean true RUL of the
other bearings).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.models import get_model
from tsfm_bench.models.base import Series

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.5, 0.7, 0.85)

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=["chronos2", "timestral", "granite_patchtst_fm"])
parser.add_argument("--horizon", type=int, default=300)
parser.add_argument("--level", choices=["absolute", "relative"], default="absolute",
                    help="relative: failure level = healthy level of THIS bearing (median of its first 15%% of points) "
                         "+ the median rise (healthy -> end) observed on the other bearings")
args = parser.parse_args()
H = args.horizon

df = pd.read_parquet(ROOT / "data/processed/femto.parquet").sort_values(["item_id", "step"])
hi = {b: g["target"].to_numpy() for b, g in df.groupby("item_id")}
length = {b: len(y) for b, y in hi.items()}
origins = [(b, int(round(f * length[b]))) for b in hi for f in FRACTIONS]
healthy = lambda y: float(np.median(y[: max(5, int(0.15 * len(y)))]))      # first 15% of the points (seen at any origin)
if args.level == "absolute":
    level = {b: float(np.median([hi[o][-10:].mean() for o in hi if o != b])) for b in hi}
else:
    rise = {o: float(hi[o][-10:].mean() - healthy(hi[o])) for o in hi}
    level = {b: healthy(hi[b]) + float(np.median([rise[o] for o in hi if o != b])) for b in hi}
tag = "FEMTO" if args.level == "absolute" else "FEMTOREL"
truth = [length[b] - k for b, k in origins]


def crossing(path, lv):
    idx = np.flatnonzero(np.asarray(path) >= lv)
    return min(int(idx[0]) + 1, H) if idx.size else H


preds = {}
for name in args.models:
    cfg = yaml.safe_load(open(ROOT / "configs/models" / f"{name}.yaml"))
    model = get_model(cfg.pop("name"), **cfg)
    fc = model.predict([Series(f"{b}@{k}", hi[b][:k], season_length=1) for b, k in origins], H, QUANTILE_LEVELS)
    i50 = QUANTILE_LEVELS.index(0.5)
    preds[name] = [crossing(q[:, i50], level[b]) for q, (b, _) in zip(fc, origins)]

lin = []
for b, k in origins:
    y = hi[b][max(0, k - 20):k]
    slope, icpt = np.polyfit(np.arange(len(y)), y, 1)
    path = icpt + slope * (len(y) - 1 + np.arange(1, H + 1))
    lin.append(crossing(path, level[b]))
preds["linear"] = lin
preds["mean_life"] = [int(np.clip(np.mean([length[o] for o in hi if o != b]) - k, 1, H)) for b, k in origins]

# `constant`: mean true RUL of the OTHER bearings over all their origins (leave-one-bearing-out)
preds["constant"] = [int(round(np.mean([t for (o, _), t in zip(origins, truth) if o != b]))) for b, _ in origins]

out = ROOT / "results" / "rul"
for name, p in preds.items():
    pd.DataFrame({"unit": np.arange(len(origins)), "cluster": [b for b, _ in origins], "origin": [k for _, k in origins],
                  "rul_true": truth, "rul_pred": p}).to_parquet(out / f"{name}__{tag}_predictions.parquet")
    err = np.array(p) - np.array(truth)
    print(f"{name:22s} RMSE {np.sqrt((err**2).mean()):6.1f}  MAE {np.abs(err).mean():6.1f}  bias {err.mean():+6.1f}")
print("median true RUL:", int(np.median(truth)), "points; max", max(truth))
