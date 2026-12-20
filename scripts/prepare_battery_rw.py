"""Convert the NASA "Randomized Battery Usage 1: Random Walk" cells (RW9-RW12) to the long parquet format.

Two sets: `rw1` (RW9-RW12, "Random Walk": random charge and discharge currents) and `rw2` (RW3-RW6,
"Room Temperature Random Walk": charge to 4.2 V, then random discharge between 0.5 and 4 A; 22-44 points per cell).
Source: NASA PCoE data set (US government work), manual download of the .mat files (the direct links
return HTTP 403). Place the extracted folder anywhere and pass `--mat-dir <.../data/Matlab>`.

The cells are cycled with random currents (-4.5 A ... 4.5 A, 5-minute steps). Every 1500 random steps a
*reference discharge* (2 A down to 3.2 V) measures the capacity: Q = integral of the current (Ah).
The temperature column is the median (robust to sensor glitches) of the per-step mean temperature, rounded to
5 C (RW9, RW10: 35; RW11, RW12: 25); it is used to pick "similar cells" for the prior-slope hybrid.
One series per cell = the capacity at each reference discharge (about 77 points per cell, 2.1 Ah down to
0.75-1.1 Ah). The time axis is the index of the reference discharge (one point every ~1500 random steps,
about 2 days), NOT a usage cycle count comparable with `battery_nasa`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
SETS = {   # name -> (cells, output file)
    "rw1": (["RW9", "RW10", "RW11", "RW12"], "battery_rw.parquet"),    # random charge AND discharge
    "rw2": (["RW3", "RW4", "RW5", "RW6"], "battery_rw2.parquet"),      # charge to 4.2 V, random discharge 0.5-4 A
}
EOL_CAPACITY = 1.4  # Ah, same criterion as the other battery set

parser = argparse.ArgumentParser()
parser.add_argument("--mat-dir", required=True)
parser.add_argument("--set", choices=list(SETS) + ["all"], default="rw1")
parser.add_argument("--min-points", type=int, default=19,
                    help="`all` only: drop cells with fewer reference discharges (RW21-RW28 have 10-14)")
args = parser.parse_args()

if args.set == "all":   # --mat-dir = folder holding the 7 data sets; every RW*.mat found below it
    files = sorted(Path(args.mat_dir).glob("**/Matlab/RW*.mat"), key=lambda f: int(f.stem[2:]))
    OUT = "battery_rw_all.parquet"
else:
    CELLS, OUT = SETS[args.set]
    files = [Path(args.mat_dir) / f"{c}.mat" for c in CELLS]
rows = []
for f in files:
    c = f.stem
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    ref = [s for s in m["data"].step if s.comment == "reference discharge"]
    temps = np.concatenate([np.atleast_1d(np.asarray(s.temperature, float)) for s in m["data"].step
                            if "random walk" in str(s.comment) and np.size(s.temperature) > 0])
    temps = temps[(temps > -10) & (temps < 100)]   # RW3: 73% of the samples are a saturated -4095 (dead sensor)
    temp_class = int(round(np.median(temps) / 5) * 5)   # measured median temperature (valid samples only), to the nearest 5 C
    if args.set == "all" and sum(x.comment == "reference discharge" for x in m["data"].step) < args.min_points:
        print(f"skipped {c}: fewer than {args.min_points} reference discharges")
        continue
    cap = np.array([np.trapezoid(s.current, s.relativeTime) / 3600 for s in ref])
    for i, q in enumerate(cap, 1):
        rows.append({"item_id": c, "cycle": i, "target": float(q), "ambient_temperature": temp_class})
d = pd.DataFrame(rows)
d["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d["cycle"], unit="D")
out = ROOT / "data" / "processed" / OUT
d[["item_id", "timestamp", "target", "cycle", "ambient_temperature"]].to_parquet(out)
print(f"written: {out}")
for c, g in d.groupby("item_id", sort=False):
    y = g["target"].to_numpy()
    x = np.flatnonzero(y <= EOL_CAPACITY)
    print(c, len(y), "start", round(y[0], 2), "end", round(y[-1], 2), "eol", int(x[0]) + 1 if x.size else None,
          "non-monotone steps:", int((np.diff(y) > 0.02).sum()))
