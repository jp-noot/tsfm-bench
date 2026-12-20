"""Classical supervised baseline fitted on the context only: direct ridge regression on lagged inputs.

For each horizon step h a ridge model is fitted on the history of the series (no pre-training, same information as the
foundation models): y_{t+h} ~ y_{t-l'} (l' in 0..n_lags-1) + a_{t+h-l} (l in lmin..lmin+n_lags-1) for every covariate
a, with lmin = 0 if the covariate is known over the horizon, h if it is only known up to the origin. `alpha` is picked among `alphas` on the last quarter of the context. Quantiles are
Gaussian around the prediction with the standard deviation of the in-sample residuals.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Ridge

from .base import Forecaster


class RidgeLags(Forecaster):
    supports_covariates = True

    def __init__(self, n_lags: int = 12, alphas=(1.0, 100.0, 1e3, 1e4), **_):
        self.n_lags, self.alphas, self.name = n_lags, tuple(alphas), "ridge_lags"

    def _forecast(self, s, horizon):
        y = np.asarray(s.target, float)
        T, L = len(y), self.n_lags
        covs = {k: np.asarray(v, float) for k, v in {**s.past_covariates, **s.known_covariates}.items()}
        known = set(s.known_covariates)
        out, sd = np.zeros(horizon), np.zeros(horizon)
        for h in range(1, horizon + 1):
            def feats(t):   # features for predicting y[t] from information available at origin t-h
                f = [y[t - h - l] for l in range(L)]
                for k, a in covs.items():
                    lmin = 0 if k in known else h
                    f += [a[t - lmin - l] for l in range(L)]
                return f
            ts = range(h + L - 1 + L, T)    # enough history for every lag
            if len(ts) < 20:
                out[h - 1], sd[h - 1] = y[-1], max(y.std(), 1e-6)
                continue
            X = np.array([feats(t) for t in ts]); Y = y[list(ts)]
            mu, sg = X.mean(0), X.std(0); sg[sg == 0] = 1
            Xs = (X - mu) / sg
            cut = int(0.75 * len(Y))      # alpha chosen on the last quarter of the CONTEXT (time split), then refit on all
            alpha = min(self.alphas, key=lambda a: np.mean((Ridge(alpha=a).fit(Xs[:cut], Y[:cut]).predict(Xs[cut:]) - Y[cut:]) ** 2))
            m = Ridge(alpha=alpha).fit(Xs, Y)
            sd[h - 1] = max(np.std(Y - m.predict((X - mu) / sg)), 1e-6)
            out[h - 1] = m.predict(((np.array(feats(T + h - 1)) - mu) / sg)[None])[0]
        return out, sd

    def predict(self, batch, horizon, quantile_levels):
        z = norm.ppf(np.asarray(quantile_levels))
        res = []
        for s in batch:
            m, sd = self._forecast(s, horizon)
            res.append(m[:, None] + sd[:, None] * z[None, :])
        return res
