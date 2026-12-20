"""RUL prediction on C-MAPSS: foundation model (forecast the HI, then threshold crossing)
or supervised baseline.

    python scripts/run_rul.py --model configs/models/chronos2.yaml --subset FD001
    python scripts/run_rul.py --baseline gbm --subset FD001
    python scripts/run_rul.py --baseline constant --subset FD001
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.models import get_model
from tsfm_bench.models.base import Series
from tsfm_bench.rul import (
    RUL_CAP, SENSORS_FD001, add_rul, failure_threshold, fit_gbm, fit_health_indicator,
    gbm_predict_last, load_cmapss, normalize_by_condition, rul_from_forecast, rul_interval_coverage, rul_metrics,
)

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--model", help="foundation model YAML")
parser.add_argument("--baseline", choices=["gbm", "constant"])
parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"],
                    help="FD002/FD004 (6 operating conditions): sensors normalised per regime")
parser.add_argument("--horizon", type=int, default=200)
parser.add_argument("--override", nargs="*", default=[], help="key=value to override in the YAML")
args = parser.parse_args()
assert bool(args.model) != bool(args.baseline), "give --model OR --baseline"

train, test, rul_true = load_cmapss(args.subset, ROOT / "data" / "raw" / "CMAPSS")
if args.subset in ("FD002", "FD004"):
    train, test = normalize_by_condition(train, test, SENSORS_FD001)
units = np.sort(test["unit"].unique())
assert len(units) == len(rul_true)
extra = {}
t0 = time.perf_counter()

if args.baseline == "gbm":
    name = "gbm"
    rul_pred = np.minimum(gbm_predict_last(fit_gbm(train, SENSORS_FD001), test, SENSORS_FD001), RUL_CAP)
elif args.baseline == "constant":
    name = "constant"
    rul_pred = np.full(len(units), add_rul(train)["rul_clip"].mean())
else:
    cfg = yaml.safe_load(open(args.model))
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = v
    model_key = cfg.pop("name")
    name = model_key + (f"-{cfg['variant']}" if "variant" in cfg else "")
    model = get_model(model_key, **cfg)

    hi = fit_health_indicator(train, SENSORS_FD001)
    thr = failure_threshold(train, hi)
    test = test.copy()
    test["hi"] = hi.transform(test)
    batch = [Series(f"u{u}", g.sort_values("cycle")["hi"].to_numpy(), season_length=1)
             for u, g in test.groupby("unit")]
    forecasts = []
    for i in range(0, len(batch), 32):
        forecasts.extend(model.predict(batch[i:i + 32], args.horizon, QUANTILE_LEVELS))
    res = pd.DataFrame([rul_from_forecast(q, QUANTILE_LEVELS, thr) for q in forecasts])
    rul_pred = res["rul_pred"].to_numpy(dtype=float)
    extra = {
        "hi_threshold": thr,
        "coverage_rul_80": rul_interval_coverage(rul_true, res["rul_lo"], res["rul_hi"]),
    }
    print(f"failure threshold (HI): {thr:.3f}; median HI at the last test cycle: "
          f"{test.sort_values('cycle').groupby('unit').tail(1)['hi'].median():.3f}")

runtime = time.perf_counter() - t0
out = {"model": name, "subset": args.subset, "n_units": len(units), "runtime_s": runtime,
       **rul_metrics(rul_true, rul_pred), **extra}

d = ROOT / "results" / "rul"
d.mkdir(parents=True, exist_ok=True)
json.dump(out, open(d / f"{name}__{args.subset}.json", "w"), indent=2)
pd.DataFrame({"unit": units, "rul_true": rul_true, "rul_pred": rul_pred}).to_parquet(
    d / f"{name}__{args.subset}_predictions.parquet")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()})
