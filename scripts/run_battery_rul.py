"""RUL on the NASA battery cells: forecast the capacity and find when it crosses end of life.

For each cell with an observed end of life (first cycle with capacity <= 1.4 Ah) and for several
forecast origins (fractions of the life), predict the number of remaining discharge cycles.

    python scripts/run_battery_rul.py --models chronos2 timestral+linear granite_patchtst_fm
    python scripts/make_battery_rul_ci.py   # confidence intervals (resampling cells)

Methods: foundation models (median capacity path crossing 1.4 Ah), `linear` (extrapolate a straight
line fitted on the last 20 cycles) and `mean_life` (mean end-of-life cycle of the OTHER cells minus
the current cycle: a leave-one-cell-out supervised constant). B0007 never reaches 1.4 Ah and is skipped.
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
EOL = 1.4          # Ah
FRACTIONS = (0.5, 0.7, 0.85)

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=["chronos2", "timestral", "granite_patchtst_fm"])
parser.add_argument("--data", default="data/processed/battery_nasa.parquet")
parser.add_argument("--min-eol", type=int, default=0, help="skip cells whose end of life comes before this cycle")
parser.add_argument("--tag", default="BATTERY", help="suffix of the prediction files")
parser.add_argument("--horizon", type=int, default=150, help="forecast horizon = RUL cap")
args = parser.parse_args()

HORIZON = args.horizon   # RUL is capped at the horizon
df = pd.read_parquet(ROOT / args.data).sort_values(["item_id", "cycle"])
cells = {c: g["target"].to_numpy() for c, g in df.groupby("item_id")}
eol = {c: int(np.flatnonzero(y <= EOL)[0]) + 1 for c, y in cells.items() if (y <= EOL).any() and int(np.flatnonzero(y <= EOL)[0]) + 1 >= args.min_eol}
print("end of life (cycle):", eol)

origins = [(c, int(round(f * eol[c]))) for c in eol for f in FRACTIONS]   # origin = number of cycles seen
truth = {(c, k): eol[c] - k for c, k in origins}


def crossing(path):  # first step (1 = next cycle) with capacity <= EOL, else HORIZON
    idx = np.flatnonzero(np.asarray(path) <= EOL)
    return min(int(idx[0]) + 1, HORIZON) if idx.size else HORIZON


preds = {}
for name in args.models:
    if "+" in name:   # hybrid "<model>+<law>": law for the trend, model for the residual
        base_name, spec = name.split("+")      # spec: <law> | cov-<law> | prior
        base_cfg = yaml.safe_load(open(ROOT / "configs/models" / f"{base_name}.yaml"))
        if spec.startswith("prior"):   # prior | prior-<shape>-<rate>, e.g. prior-sqrt-arrhenius
            kw = dict(zip(("shape", "rate"), spec.split("-")[1:]))
            model = get_model("law_prior_residual", base=base_cfg, data=args.data, **kw)
        elif spec.startswith("cov-"):
            model = get_model("law_covariate", base=base_cfg, law=spec[4:])
        else:
            model = get_model("law_residual", base=base_cfg, law=spec)
    else:
        cfg = yaml.safe_load(open(ROOT / "configs/models" / f"{name}.yaml"))
        model = get_model(cfg.pop("name"), **cfg)
    batch = [Series(f"{c}@{k}", cells[c][:k], season_length=1) for c, k in origins]
    fc = model.predict(batch, HORIZON, QUANTILE_LEVELS)
    i50 = QUANTILE_LEVELS.index(0.5)
    preds[name] = [crossing(q[:, i50]) for q in fc]

lin = []
for c, k in origins:
    y = cells[c][max(0, k - 20):k]
    slope, icpt = np.polyfit(np.arange(len(y)), y, 1)
    steps = np.arange(1, HORIZON + 1)
    lin.append(crossing(icpt + slope * (len(y) - 1 + steps)))
preds["linear"] = lin
preds["mean_life"] = [int(np.clip(np.mean([e for o, e in eol.items() if o != c]) - k, 1, HORIZON))
                      for c, k in origins]

out = ROOT / "results" / "rul"
out.mkdir(parents=True, exist_ok=True)
for name, p in preds.items():
    pd.DataFrame({"unit": np.arange(len(origins)), "cluster": [c for c, _ in origins],
                  "origin": [k for _, k in origins],
                  "rul_true": [truth[o] for o in origins], "rul_pred": p}).to_parquet(
        out / f"{name}__{args.tag}_predictions.parquet")
    err = np.array(p) - np.array([truth[o] for o in origins])
    print(f"{name:22s} RMSE {np.sqrt((err**2).mean()):6.1f}  MAE {np.abs(err).mean():6.1f}  bias {err.mean():+6.1f}")
