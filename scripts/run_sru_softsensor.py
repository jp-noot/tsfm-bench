"""SRU: virtual sensor (instantaneous regression) vs forecasting with known inputs, on the SAME test steps.

    python scripts/run_sru_softsensor.py

Protocol of the course notebook 22: windows of L = 30 steps of a1-a5 ending at t, chronological split 6000 / 2000 / rest
(the last 2,052 steps are the test), ridge / GBM on the last step or the flattened window, ridge on the cached frozen
Chronos-2-small embeddings (`data_extra/cache/SRU_chronos2-small.npz`, last-token and mean pooling); alpha chosen on the
validation block, refit on train + validation. The soft sensor uses NO past value of y.
Forecasters: the 2,052 test steps are cut into 171 consecutive windows of 12 steps; Chronos-2 and Timestral get the
512 previous steps of y (and of a1-a5, known up to the end of the window = `known` setting), persistence = last y.
They use past y (up to 12 steps old), which the soft sensor does not: the comparison is about what each setting can
reach, not a like-for-like model comparison. Metric: RMSE and R2 over the 2,052 steps; 95% interval from a block
bootstrap (blocks of 96 steps = 8 windows), paired differences.
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.models import get_model
from tsfm_bench.models.base import Series

ROOT = Path(__file__).resolve().parents[1]
L, N_TRAIN, N_VAL, H, CTX, BLOCK = 30, 6000, 2000, 12, 512, 96
df = pd.read_csv(ROOT / "data_extra/sru.csv")
A, Y = df[[f"a{i}" for i in range(1, 6)]].to_numpy(np.float32), df[["y1", "y2"]].to_numpy(float)
idx = np.arange(L - 1, len(df))
X = np.stack([A[i - L + 1:i + 1] for i in idx]); Yw = Y[idx]
tr, va, te = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + N_VAL), np.arange(N_TRAIN + N_VAL, len(X))
emb = np.load(ROOT / "data_extra/cache/SRU_chronos2-small.npz")
assert len(emb["mean"]) == len(X) and len(te) == 2052


def sfit(M):
    m, s = M.mean(0), M.std(0); s[s == 0] = 1; return m, s


def ridge(F, y, alphas=(1e-2, 1, 1e2, 1e3, 1e4)):
    m, s = sfit(F[tr]); Z = (F - m) / s
    a = min(alphas, key=lambda a: np.mean((Ridge(alpha=a).fit(Z[tr], y[tr]).predict(Z[va]) - y[va]) ** 2))
    trv = np.r_[tr, va]; m, s = sfit(F[trv]); Z = (F - m) / s
    return Ridge(alpha=a).fit(Z[trv], y[trv]).predict(Z[te])


# ---- forecasters on the same steps (test step i of `te` is row index idx[te][i] of the raw data) ----------
t0 = idx[te][0]                          # first test step in raw indexing
origins = [t0 + w * H for w in range(len(te) // H)]
models = {n: get_model(**{**yaml.safe_load(open(ROOT / f"configs/models/{n}.yaml"))}) for n in ("chronos2", "timestral")}
i50 = QUANTILE_LEVELS.index(0.5)
P = {}
for j, tname in enumerate(("y1", "y2")):
    y = Y[:, j]
    def series(o, known):
        s = max(0, o - CTX)
        return Series(f"w{o}", y[s:o], 1, known_covariates={f"a{k+1}": A[s:o + H, k] for k in range(5)} if known else {})
    p = {"persistence": np.concatenate([np.full(H, y[o - 1]) for o in origins])}
    for n, m in models.items():
        for known in (True, False):
            fc = m.predict([series(o, known) for o in origins], H, QUANTILE_LEVELS)
            p[f"{n} ({'known inputs' if known else 'no inputs'})"] = np.concatenate([q[:, i50] for q in fc])
    yy = Yw[:, j]; F_win, F_last = X.reshape(len(X), -1), X[:, -1, :]
    p["SOFT ridge, flattened window"] = ridge(F_win, yy)
    p["SOFT ridge, Chronos-2 embedding (last)"] = ridge(emb["last"].astype(np.float64), yy)
    p["SOFT ridge, Chronos-2 embedding (mean)"] = ridge(emb["mean"].astype(np.float64), yy)
    trv = np.r_[tr, va]
    p["SOFT GBM, flattened window"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(F_win[trv], yy[trv]).predict(F_win[te])
    p["constant (train mean)"] = np.full(len(te), yy[trv].mean())
    P[tname] = (p, yy[te])

rng = np.random.default_rng(0); nb = len(te) // BLOCK
boots = [np.concatenate([np.arange(b * BLOCK, (b + 1) * BLOCK) for b in rng.integers(0, nb, nb)]) for _ in range(2000)]
rows = []
for tname, (p, yt) in P.items():
    ref = np.array([np.sqrt(np.mean((p["SOFT ridge, flattened window"][s] - yt[s]) ** 2)) for s in boots])
    for k, v in p.items():
        rm = lambda s: np.sqrt(np.mean((v[s] - yt[s]) ** 2))
        b = np.array([rm(s) for s in boots]); d = b - ref
        full = rm(slice(None))
        rows.append({"target": tname, "method": k, "rmse": full, "rmse_lo": np.percentile(b, 2.5), "rmse_hi": np.percentile(b, 97.5),
                     "r2": 1 - full**2 / np.mean((yt - yt.mean()) ** 2), "diff_vs_softridge": full - rm(slice(None)) * 0 - np.sqrt(np.mean((p["SOFT ridge, flattened window"] - yt) ** 2)),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
out = pd.DataFrame(rows)
(ROOT / "results/ci").mkdir(exist_ok=True)
out.to_csv(ROOT / "results/ci/sru_softsensor.csv", index=False)
print(out.round(4).to_string(index=False))
