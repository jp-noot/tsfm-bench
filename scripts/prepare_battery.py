"""Convert the NASA Li-ion battery aging data to the project's long parquet format.

Input: `metadata.csv` of the Kaggle mirror `patrickfleith/nasa-battery-dataset` (a conversion of the
original NASA PCoE .mat files; NASA's page gives no licence, so the data is not redistributed here):

    python -c "import kagglehub; print(kagglehub.dataset_download('patrickfleith/nasa-battery-dataset'))"
    python scripts/prepare_battery.py --metadata <path>/cleaned_dataset/metadata.csv

One series per cell: the discharge capacity (Ah) at each discharge cycle. The "time" axis is the
discharge cycle number (fictitious calendar, used only for ordering).

Cell selection (see the README): B0005, B0006, B0007, B0018 (24 C) and B0042, B0043, B0044 (22 C).
For B0042-B0044, discharge cycles with a capacity below 0.5 Ah (a block of ~47 cycles at ~0.07 Ah and
a few zeros: invalid measurements) are removed. The 4 C cells and the small experiments are not used.
End of life = first cycle with a capacity <= 1.4 Ah (NASA criterion for a 2 Ah cell).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = (ROOT / "data/raw/BATTERY/datasets/patrickfleith/nasa-battery-dataset/versions/2/"
           "cleaned_dataset/metadata.csv")
CELLS = ["B0005", "B0006", "B0007", "B0018", "B0042", "B0043", "B0044"]
EXT_CELLS = CELLS + ["B0046", "B0047", "B0048"]   # + 4 C cells: capacity forecasting only (EOL at cycle 10-17)
MIN_VALID_CAPACITY = 0.5   # Ah
EOL_CAPACITY = 1.4         # Ah

parser = argparse.ArgumentParser()
parser.add_argument("--metadata", default=str(DEFAULT))
args = parser.parse_args()
if not Path(args.metadata).exists():
    raise SystemExit(f"File not found: {args.metadata}\nSee the docstring for how to download the data.")

m = pd.read_csv(args.metadata)
m["Capacity"] = pd.to_numeric(m["Capacity"], errors="coerce")
d_all = m[(m["type"] == "discharge") & m["battery_id"].isin(EXT_CELLS)].sort_values(["battery_id", "uid"])
d_all = d_all[d_all["Capacity"] >= MIN_VALID_CAPACITY].copy()
d = d_all[d_all["battery_id"].isin(CELLS)].copy()
d["cycle"] = d.groupby("battery_id").cumcount() + 1
d["item_id"] = d["battery_id"]
d["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d["cycle"], unit="D")
d["target"] = d["Capacity"]
out = ROOT / "data" / "processed" / "battery_nasa.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
d[["item_id", "timestamp", "target", "cycle", "ambient_temperature"]].to_parquet(out)

ext = d_all.copy()
ext["cycle"] = ext.groupby("battery_id").cumcount() + 1
ext["item_id"] = ext["battery_id"]
ext["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(ext["cycle"], unit="D")
ext["target"] = ext["Capacity"]
ext[["item_id", "timestamp", "target", "cycle", "ambient_temperature"]].to_parquet(
    ROOT / "data" / "processed" / "battery_nasa_ext.parquet")
print("also written: battery_nasa_ext.parquet (10 cells, for capacity forecasting only)")

rows = []
for c, g in d.groupby("battery_id"):
    y = g["target"].to_numpy()
    cross = np.flatnonzero(y <= EOL_CAPACITY)
    rows.append({"cell": c, "temp_C": int(g["ambient_temperature"].iloc[0]), "cycles": len(y),
                 "start_Ah": round(y[0], 3), "end_Ah": round(y[-1], 3),
                 "eol_cycle": int(cross[0]) + 1 if cross.size else None})
print(f"written: {out}")
print(pd.DataFrame(rows).to_string(index=False))
