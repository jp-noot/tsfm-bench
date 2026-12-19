"""Print the summary table from results/metrics/."""

from pathlib import Path

import pandas as pd

from tsfm_bench.report import summarize

ROOT = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
summary = summarize(ROOT / "results")
if summary.empty:
    print("No model results to compare (only the seasonal_naive baseline has been run).")
else:
    print(summary.round(4).to_string(index=False))
