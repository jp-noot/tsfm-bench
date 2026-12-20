"""Peak and RMS of the horizontal acceleration of EVERY FEMTO snapshot (no sub-sampling).

Used to define the failure time with the PHM 2012 challenge rule: the first snapshot whose horizontal
vibration amplitude exceeds 20 g. Writes data/processed/femto_full.parquet (item_id, snapshot, peak_h, rms_h).

    python scripts/femto_peaks.py --root "<.../10. FEMTO Bearing>"
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--root", default=str(ROOT / "data_extra/femto/10. FEMTO Bearing"))
args = parser.parse_args()


def read(f):
    x = pd.read_csv(f, header=None)
    return x if x.shape[1] >= 6 else pd.read_csv(f, header=None, sep=";")


dirs = sorted(glob.glob(f"{args.root}/Training_set/Learning_set/Bearing*")
              + glob.glob(f"{args.root}/Validation_Set/Full_Test_Set/Bearing*"), key=os.path.basename)
rows = []
for d in dirs:
    name = os.path.basename(d)
    for j, f in enumerate(sorted(glob.glob(f"{d}/acc_*.csv")), 1):
        h = read(f).iloc[:, 4].to_numpy(np.float64)
        rows.append((name, j, float(np.abs(h).max()), float(np.sqrt(np.mean(h ** 2)))))
    print(name, j, flush=True)
df = pd.DataFrame(rows, columns=["item_id", "snapshot", "peak_h", "rms_h"])
df.to_parquet(ROOT / "data" / "processed" / "femto_full.parquet")
