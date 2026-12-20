"""Ordinal-regression RUL head (the idea of DAST-OR, PHME 2024) on frozen features.

Instead of a RUL, the head predicts for each horizon h the cumulative probability F(h) = P(RUL <= h) (one sigmoid
output per horizon, trained with a binary cross-entropy that is MASKED where the label is unknown). Censoring is
handled by the labels: if the failure time T is only known to lie in (l, r] (r = inf for a right-censored unit),
the label of horizon h at origin t is 1 if r <= t + h, 0 if l >= t + h, and unknown (NaN, masked) otherwise.
The point prediction is the expected RUL, the integral of 1 - F(h) over the horizon grid.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def ordinal_labels(t: np.ndarray, lo: np.ndarray, hi: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """Labels (n, n_horizons) in {0, 1, NaN} for origins `t` (number of points observed), with the failure time of
    each row known to lie in (lo, hi]. Uncensored unit of length L: lo = L - 1, hi = L. Right-censored at c: lo = c,
    hi = inf (rows with t > c must be dropped by the caller: nothing was observed after c)."""
    t, lo, hi = (np.asarray(a, float)[:, None] for a in (t, lo, hi))
    h = np.asarray(horizons, float)[None, :]
    return np.where(hi <= t + h, 1.0, np.where(lo >= t + h, 0.0, np.nan)).astype(np.float32)


def fit_ordinal_head(Z: np.ndarray, Y: np.ndarray, steps: int = 300, weight_decay: float = 1e-3,
                     lr: float = 1e-2, seed: int = 0) -> nn.Module:
    """Linear head on features Z (n, d) with masked BCE on labels Y (n, n_horizons) that may contain NaN."""
    torch.manual_seed(seed)
    head = nn.Linear(Z.shape[1], Y.shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    Zt, Yt = torch.tensor(Z, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    ok = ~torch.isnan(Yt)
    Yz = torch.nan_to_num(Yt)
    for _ in range(steps):
        opt.zero_grad()
        loss = (nn.functional.binary_cross_entropy_with_logits(head(Zt), Yz, reduction="none") * ok).sum() / ok.sum()
        loss.backward()
        opt.step()
    return head


def expected_rul(head: nn.Module, Z: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """E[min(RUL, max horizon)] = integral of 1 - F(h), F made monotone by a cumulative maximum."""
    with torch.no_grad():
        F = torch.sigmoid(head(torch.tensor(Z, dtype=torch.float32))).numpy()
    F = np.maximum.accumulate(F, axis=1)
    h = np.concatenate([[0.0], np.asarray(horizons, float)])
    S = np.concatenate([np.ones((len(F), 1)), 1.0 - F], axis=1)
    return ((S[:, :-1] + S[:, 1:]) / 2 * np.diff(h)[None, :]).sum(axis=1)
