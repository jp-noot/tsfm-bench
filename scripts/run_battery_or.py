"""Battery RUL with an ordinal head on frozen Chronos-2 embeddings, with and without the censored cells.

    python scripts/run_battery_or.py --mat-root data_extra
    python scripts/make_rul_ci.py --subset RWOR --reference linear --cap 60

Evaluation cells = the 17 RW cells of `run_battery_rul.py --data battery_rw_all` (EOL >= 4, capacity <= 1.4 Ah),
origins at 50 / 70 / 85% of the life, truth capped at 60, leave-one-cell-out.
Training rows = every prefix of every training cell (features: Chronos-2 small embedding of the capacity prefix, mean
over patches, standardised; control: 3 hand-made features q_k, q_k/q_1, slope of the last 5 points).
Censored cells (RW21-RW28, 10-14 reference discharges, never below 1.4 Ah, ~45 C) enter ONLY as right-censored
units (lo = last observed index, hi = inf), which the masked ordinal loss can use and a regression cannot.
Caveat: they are at 45 C while the evaluation cells are at 25-35 C, i.e. censoring depends on temperature.
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.linear_model import Ridge

from tsfm_bench.heads import expected_rul, fit_ordinal_head, ordinal_labels

ROOT = Path(__file__).resolve().parents[1]
EOL, CAP, MIN_K, FRACTIONS = 1.4, 60, 3, (0.5, 0.7, 0.85)
HORIZONS = np.arange(2, CAP + 1, 2)
SEEDS = (0, 1, 2)
parser = argparse.ArgumentParser()
parser.add_argument("--mat-root", default="data_extra")
args = parser.parse_args()

# ---- series -----------------------------------------------------------------------------------------------
df = pd.read_parquet(ROOT / "data/processed/battery_rw_all.parquet").sort_values(["item_id", "cycle"])
cells = {c: g["target"].to_numpy() for c, g in df.groupby("item_id")}
eol = {c: int(np.flatnonzero(y <= EOL)[0]) + 1 for c, y in cells.items() if (y <= EOL).any()}
eol = {c: e for c, e in eol.items() if e >= 4}                      # same filter as the line / hybrids (17 cells)
cens = {}
for f in sorted(glob.glob(str(ROOT / args.mat_root / "[46]*/*/data/Matlab/RW2[1-8].mat"))):
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    cap = np.array([np.trapezoid(s.current, s.relativeTime) / 3600 for s in m["data"].step if s.comment == "reference discharge"])
    assert (cap > EOL).all()
    cens[Path(f).stem] = cap
print("evaluation cells:", len(eol), "| censored cells:", {c: len(v) for c, v in cens.items()})

# ---- features ---------------------------------------------------------------------------------------------
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("autogluon/chronos-2-small", device_map="cpu")


def prefixes(y, kmax):
    return [(k, y[:k]) for k in range(MIN_K, kmax + 1)]


def embed(ys):
    out, _ = pipe.embed([torch.tensor(y, dtype=torch.float32) for y in ys], batch_size=64)
    return np.stack([e[0].float().numpy().mean(0) for e in out])   # (n, d): mean over patches of the 1 variate


def simple(y):
    k = len(y)
    s = np.polyfit(np.arange(min(5, k)), y[-5:], 1)[0] if k >= 2 else 0.0
    return np.array([y[-1], y[-1] / y[0], s])


rows = []   # (cell, k, lo, hi, emb, simple)
for pool, kind in ((cells, "unc"), (cens, "cen")):
    for c, y in pool.items():
        if kind == "unc" and c not in eol:
            continue
        kmax = eol[c] - 1 if kind == "unc" else len(y)
        pk = prefixes(y, kmax)
        E = embed([p for _, p in pk])
        for (k, p), e in zip(pk, E):
            lo, hi = (eol[c] - 1, eol[c]) if kind == "unc" else (len(y), np.inf)
            rows.append((c, kind, k, lo, hi, e, simple(p)))
cell = np.array([r[0] for r in rows]); kind = np.array([r[1] for r in rows]); K = np.array([r[2] for r in rows])
LO = np.array([r[3] for r in rows], float); HI = np.array([r[4] for r in rows], float)
FE = np.stack([r[5] for r in rows]).astype(np.float64); FS = np.stack([r[6] for r in rows])
print("rows:", len(rows), "uncensored:", (kind == "unc").sum(), "censored:", (kind == "cen").sum())

origins = [(c, int(round(f * eol[c]))) for c in eol for f in FRACTIONS]
truth = np.array([min(eol[c] - k, CAP) for c, k in origins], float)

# ---- leave-one-cell-out -----------------------------------------------------------------------------------
out = {}
for fname, F in (("emb", FE), ("simple", FS)):
    for use_cens in (False, True):
        p_or = np.zeros(len(origins)); p_rd = np.zeros(len(origins))
        for c in eol:
            tr = (cell != c) & ((kind == "unc") | use_cens)
            mu, sd = F[tr].mean(0), F[tr].std(0)
            sd[sd == 0] = 1.0
            Z = (F - mu) / sd
            Y = ordinal_labels(K[tr], LO[tr], HI[tr], HORIZONS)
            rows_i = [i for i, (o, _) in enumerate(origins) if o == c]
            Zq = np.stack([Z[(cell == c) & (K == origins[i][1])][0] for i in rows_i])
            p_or[rows_i] = np.mean([expected_rul(fit_ordinal_head(Z[tr], Y, seed=s), Zq, HORIZONS) for s in SEEDS], axis=0)
            u = tr & (kind == "unc")                       # a regression cannot use censored rows
            y_rul = np.minimum(LO[u] + 1 - K[u], CAP)
            alpha = 1000.0 if fname == "emb" else 1.0
            p_rd[rows_i] = np.clip(Ridge(alpha=alpha).fit(Z[u], y_rul).predict(Zq), 0, CAP)
        tag = f"{fname}_{'cens' if use_cens else 'nocens'}"
        out[f"or_{tag}"] = p_or
        if not use_cens:
            out[f"ridge_{fname}"] = p_rd
# leave-one-cell-out mean life minus current cycle, as `mean_life` of run_battery_rul.py
out["constant"] = np.array([min(max(np.mean([eol[o] for o in eol if o != c]) - k, 0), CAP) for c, k in origins])

dest = ROOT / "results" / "rul"
for name, p in out.items():
    pd.DataFrame({"unit": np.arange(len(origins)), "cluster": [c for c, _ in origins], "origin": [k for _, k in origins],
                  "rul_true": truth, "rul_pred": p}).to_parquet(dest / f"{name}__RWOR_predictions.parquet")
    err = p - truth
    print(f"{name:16s} RMSE {np.sqrt((err**2).mean()):6.2f}  MAE {np.abs(err).mean():6.2f}  bias {err.mean():+6.2f}")
