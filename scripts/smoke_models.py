"""Quick test of a model adapter on synthetic series (downloads the weights).

    python scripts/smoke_models.py --model configs/models/timestral.yaml --override variant=5M
"""

import argparse
import time

import numpy as np
import yaml

from tsfm_bench.metrics import QUANTILE_LEVELS
from tsfm_bench.models import get_model
from tsfm_bench.models.base import Series

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--override", nargs="*", default=[], help="key=value to override in the YAML")
parser.add_argument("--horizon", type=int, default=24)
args = parser.parse_args()

with open(args.model) as f:
    cfg = yaml.safe_load(f)
for kv in args.override:
    k, v = kv.split("=", 1)
    cfg[k] = v
name = cfg.pop("name")

t0 = time.perf_counter()
model = get_model(name, **cfg)
print(f"[{name}] loading: {time.perf_counter() - t0:.1f}s")

rng = np.random.default_rng(0)
H = args.horizon
batch = []
for i, T in enumerate([300, 450, 400]):                      # different lengths
    t = np.arange(T)
    y = 10 + 2 * np.sin(2 * np.pi * t / 24 + i) + rng.normal(0, 0.2, T)
    y[50] = np.nan                                          # one missing value
    batch.append(Series(f"s{i}", y, season_length=24))

t0 = time.perf_counter()
out = model.predict(batch, H, QUANTILE_LEVELS)
dt = time.perf_counter() - t0

assert len(out) == len(batch)
for q in out:
    assert q.shape == (H, len(QUANTILE_LEVELS)), q.shape
    assert np.isfinite(q).all()
    assert np.all(np.diff(q, axis=1) >= -1e-4), "crossing quantiles"
i50 = QUANTILE_LEVELS.index(0.5)
print(f"[{name}] OK: shape {out[0].shape}, {dt:.2f}s for {len(batch)} series")
print(f"[{name}] median of s0 (first 5 steps): {np.round(out[0][:5, i50], 2)}")
