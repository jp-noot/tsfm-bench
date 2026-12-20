"""FEMTO bearing RUL with an ordinal head on frozen Chronos-2 embeddings (leave-one-bearing-out).

    python scripts/run_femto_or.py
    python scripts/make_rul_ci.py --subset FEMTOOR --reference constant --cap 0

Features: the cached embeddings of the course notebook 23 (one snapshot in ten, Chronos-2 small, two vibration
channels; `data_extra/cache/FEMTO_chronos2-small.npz`), `mean` or `last` pooling. Truth, origins (50 / 70 / 85% of the
record) and the `constant` baseline are those of `run_femto_rul.py`, with a point = 100 s here (one snapshot in
ten); predictions are written in SECONDS so that they can be compared with the forecast-based methods
(whose points are 50 s). Methods: ordinal head (expected RUL), ridge on the (capped) RUL, constant.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from pathlib import Path

from tsfm_bench.heads import expected_rul, fit_ordinal_head, ordinal_labels

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.5, 0.7, 0.85)
POINT_S = 100                      # one embedded snapshot in ten, one snapshot every 10 s
HORIZONS = np.arange(5, 155, 5)    # in points
SEEDS = (0, 1, 2)

full = pd.read_parquet(ROOT / "data/processed/femto_full.parquet")
bearings = sorted(full["item_id"].unique())
length = {b: int(np.ceil((full["item_id"] == b).sum() / 10)) for b in bearings}   # points of 100 s
cache = np.load(ROOT / "data_extra/cache/FEMTO_chronos2-small.npz")
assert cache["mean"].shape[0] == sum(length.values())
grp = np.concatenate([[b] * length[b] for b in bearings])
age = np.concatenate([np.arange(1, length[b] + 1) for b in bearings])           # points observed at that embedding
origins = [(b, int(round(f * length[b]))) for b in bearings for f in FRACTIONS]
truth = np.array([length[b] - k for b, k in origins], float)

out = {}
for pooling in ("mean", "last"):
    F = cache[pooling].astype(np.float64)
    p_or = np.zeros(len(origins)); p_rd = np.zeros(len(origins))
    for b in bearings:
        tr, te = grp != b, grp == b
        mu, sd = F[tr].mean(0), F[tr].std(0)
        sd[sd == 0] = 1.0
        Z = (F - mu) / sd
        L = np.array([length[g] for g in grp])
        Y = ordinal_labels(age[tr], L[tr] - 1, L[tr], HORIZONS)
        rows = [i for i, (o, _) in enumerate(origins) if o == b]
        Zq = np.stack([Z[te][k - 1] for _, k in (origins[i] for i in rows)])
        preds = [expected_rul(fit_ordinal_head(Z[tr], Y, seed=s), Zq, HORIZONS) for s in SEEDS]
        p_or[rows] = np.mean(preds, axis=0)
        y_rul = np.minimum(L[tr] - age[tr], HORIZONS.max())
        p_rd[rows] = np.clip(Ridge(alpha=1000.0).fit(Z[tr], y_rul).predict(Zq), 0, HORIZONS.max())
    out[f"or_{pooling}"], out[f"ridge_{pooling}"] = p_or, p_rd
out["constant"] = np.array([np.mean([t for (o, _), t in zip(origins, truth) if o != b]) for b, _ in origins])

dest = ROOT / "results" / "rul"
for name, p in out.items():
    pd.DataFrame({"unit": np.arange(len(origins)), "cluster": [b for b, _ in origins], "origin": [k for _, k in origins],
                  "rul_true": truth * POINT_S, "rul_pred": p * POINT_S}).to_parquet(dest / f"{name}__FEMTOOR_predictions.parquet")
    err = (p - truth) * POINT_S
    print(f"{name:14s} RMSE {np.sqrt((err**2).mean()):7.0f} s  MAE {np.abs(err).mean():7.0f} s  bias {err.mean():+7.0f} s")
print("median true RUL:", int(np.median(truth) * POINT_S), "s")
