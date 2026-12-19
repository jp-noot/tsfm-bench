"""Bootstrap confidence intervals (resampling engines) for the RUL results.

    python scripts/make_rul_ci.py --subset FD001 --reference gbm
"""

import argparse
from pathlib import Path

import pandas as pd

from tsfm_bench.stats import cell_sign_flip_test, rul_bootstrap

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--subset", default="FD001")
parser.add_argument("--reference", default="gbm")
parser.add_argument("--cap", type=int, default=125, help="RUL cap (0 = none)")
parser.add_argument("--n-boot", type=int, default=2000)
args = parser.parse_args()

files = sorted((ROOT / "results" / "rul").glob(f"*__{args.subset}_predictions.parquet"))
preds = {f.name.split("__")[0]: pd.read_parquet(f) for f in files}
assert args.reference in preds, f"no predictions for reference {args.reference!r}: {sorted(preds)}"
order = [args.reference] + [m for m in preds if m != args.reference]
t = rul_bootstrap({m: preds[m] for m in order}, args.reference, cap=args.cap or None, n_boot=args.n_boot)
pd.set_option("display.width", 200)
first = next(iter(preds.values()))
n_units = first["cluster"].nunique() if "cluster" in first.columns else len(first)
print(f"{args.subset}: {len(first)} predictions, 95% bootstrap over {n_units} "
      f"{'clusters (cells)' if 'cluster' in first.columns else 'engines'}, "
      f"RUL cap {args.cap or 'none'}; diff = model - {args.reference} (RMSE)\n")
print(t.round(2).to_string())
(ROOT / "results" / "ci").mkdir(parents=True, exist_ok=True)
t.round(4).to_csv(ROOT / "results" / "ci" / f"rul_{args.subset}.csv")

if "cluster" in first.columns:      # few clusters: exact per-cluster sign-flip test against the reference
    print(f"\nexact sign-flip test on per-cell MAE (model vs {args.reference}); smallest possible p = "
          f"{2 / 2 ** first['cluster'].nunique():.3f}")
    for m in order[1:]:
        r = cell_sign_flip_test(preds[m], preds[args.reference])
        print(f"  {m:30s} mean diff {r['mean_diff']:+6.2f}  better on {r['n_a_better']}/{r['n']} cells  p = {r['p']:.3f}")
