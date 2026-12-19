"""Convert the C-MAPSS (NASA) files to the project's long parquet format.

The files are not downloaded here: place train_FD00X.txt (and optionally test_FD00X.txt
and RUL_FD00X.txt) in data/raw/CMAPSS/. Each row: unit, cycle, 3 operating settings,
21 sensors, space-separated.

    python scripts/prepare_cmapss.py --subset FD001
    -> data/processed/cmapss_fd001.parquet

The `train_*` files are used (full run-to-failure trajectories). The "time" axis is the
cycle number (no real calendar): the timestamp written is a fictitious fixed-step
calendar, used only for ordering.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

parser = argparse.ArgumentParser()
parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "CMAPSS"))
args = parser.parse_args()

src = Path(args.raw_dir) / f"train_{args.subset}.txt"
if not src.exists():
    raise SystemExit(f"File not found: {src}\nPlace the C-MAPSS data (NASA Prognostics Data Repository) there.")

df = pd.read_csv(src, sep=r"\s+", header=None, names=COLUMNS)
df["item_id"] = args.subset + "_u" + df["unit"].astype(str)
df["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(df["cycle"], unit="h")
out = ROOT / "data" / "processed" / f"cmapss_{args.subset.lower()}.parquet"
df.drop(columns=["unit"]).to_parquet(out)

n_const = [c for c in COLUMNS[2:] if df[c].nunique() <= 1]
print(f"written: {out}  ({df['item_id'].nunique()} units, {len(df)} rows)")
print(f"constant columns (unusable as target): {n_const}")
