"""Convert the FEMTO / PRONOSTIA bearings (IEEE PHM 2012 challenge) to a health-indicator series per bearing.

Input (manual download, not redistributed): the 6 bearings of `Learning_set` and the 11 of `Full_Test_Set`
(17 bearings run to failure). Each `acc_*.csv` is a 0.1 s snapshot (2560 samples at 25.6 kHz) taken every 10 s.

    python scripts/prepare_femto.py --root "<.../10. FEMTO Bearing>" --step 5

One series per bearing, one point per `step` snapshots (default 5, i.e. one point every ~50 s):
  target     log RMS of the horizontal acceleration
  v_rms      log RMS of the vertical acceleration (past covariate)
  h_kurt     kurtosis of the horizontal acceleration (past covariate)
  condition  operating condition 1-3 (first digit of the bearing name)
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--root", default=str(ROOT / "data_extra/femto/10. FEMTO Bearing"))
parser.add_argument("--step", type=int, default=5)
args = parser.parse_args()


def read(f):
    x = pd.read_csv(f, header=None)
    return x if x.shape[1] >= 6 else pd.read_csv(f, header=None, sep=";")   # some bearings use ";"


dirs = sorted(glob.glob(f"{args.root}/Training_set/Learning_set/Bearing*")
              + glob.glob(f"{args.root}/Validation_Set/Full_Test_Set/Bearing*"), key=os.path.basename)
rows = []
for d in dirs:
    name = os.path.basename(d)
    files = sorted(glob.glob(f"{d}/acc_*.csv"))
    for j, k in enumerate(range(0, len(files), args.step), 1):
        x = read(files[k]).iloc[:, 4:6].to_numpy(np.float64)
        h, v = x[:, 0], x[:, 1]
        rows.append({"item_id": name, "step": j, "target": np.log(np.sqrt(np.mean(h ** 2)) + 1e-9),
                     "v_rms": np.log(np.sqrt(np.mean(v ** 2)) + 1e-9), "h_kurt": float(kurtosis(h)),
                     "condition": int(name[7]), "n_snapshots": len(files)})
df = pd.DataFrame(rows)
df["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(df["step"] * args.step * 10, unit="s")
out = ROOT / "data" / "processed" / "femto.parquet"
df.to_parquet(out)
print(f"written: {out}: {df['item_id'].nunique()} bearings, {len(df)} points")
print(df.groupby("item_id").agg(points=("step", "size"), cond=("condition", "first")).T.to_string())
