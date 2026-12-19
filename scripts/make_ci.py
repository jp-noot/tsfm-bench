"""Bootstrap confidence intervals (resampling series) from the saved forecasts.

    python scripts/make_ci.py --task configs/tasks/cmapss_fd001_h30.yaml \
        --models seasonal_naive chronos2 timestral granite_patchtst_fm \
        --compare chronos2 timestral
"""

import argparse
from pathlib import Path

import pandas as pd

from tsfm_bench.stats import bootstrap, paired_difference, window_scores
from tsfm_bench.tasks import Task

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--models", nargs="+",
                    default=["seasonal_naive", "chronos2", "timestral", "granite_patchtst_fm"])
parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired MASE difference A - B")
parser.add_argument("--n-boot", type=int, default=2000)
parser.add_argument("--no-save", action="store_true", help="do not write results/ci and results/per_series")
args = parser.parse_args()

task = Task.from_yaml(args.task)
scores = {m: window_scores(m, task, ROOT) for m in args.models}
pd.set_option("display.width", 200)
n_series = scores[args.models[0]]["series"].nunique()
print(f"task {task.name}: {len(scores[args.models[0]])} windows, {n_series} series "
      f"(95% cluster bootstrap over series)\n")
tables = []
for metric in ("mase", "wql", "coverage80"):
    t = bootstrap(scores, metric, n_boot=args.n_boot)
    print(f"--- {metric}")
    print(t.round(5 if metric == "wql" else 3).to_string())
    tables.append(t.assign(metric=metric).reset_index())
if args.compare:
    a, b = args.compare
    d = paired_difference(scores, a, b, n_boot=args.n_boot)
    verdict = "cannot be separated" if d["ci_lo"] <= 0 <= d["ci_hi"] else (
        f"{a} better" if d["diff"] < 0 else f"{b} better")
    print(f"\npaired MASE difference {a} - {b}: {d['diff']:+.3f} "
          f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] -> {verdict}")

# per-series (per-engine) table: mean MASE of each model, and the best model
per = pd.DataFrame({m: s.groupby("series")["mase"].mean() for m, s in scores.items()})
per["best"] = per.drop(columns=["seasonal_naive"], errors="ignore").idxmin(axis=1)
print("\n--- per series: how often each model has the lowest MASE")
print(per["best"].value_counts().to_string())

if not args.no_save:
    (ROOT / "results" / "ci").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "per_series").mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(ROOT / "results" / "ci" / f"{task.name}.csv", index=False)
    per.round(4).to_csv(ROOT / "results" / "per_series" / f"{task.name}.csv")
