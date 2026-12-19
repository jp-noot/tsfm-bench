"""Empirical capacity-fade laws for batteries, fitted per cell by least squares.

All laws map a cycle index x (0, 1, 2, ...) to a capacity in Ah:

  linear      C(x) = a + b x
  exponential C(x) = a exp(b x)                      (b <= 0)
  double_exp  C(x) = a exp(b x) + c exp(d x)         (Saha & Goebel 2009 style; b, d <= 0)
  power       C(x) = C0 - k x**p                     (p in [0.3, 3], k >= 0; p = 0.5 is a sqrt law)

`fit_law` falls back to the linear law if the optimiser fails, and returns the name actually used.
Capacity has regeneration jumps (the cell recovers after rest): they are not modelled here.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.optimize import curve_fit

LAWS = ("linear", "exponential", "double_exp", "power")


def _linear(x, a, b):
    return a + b * x


def _exp(x, a, b):
    return a * np.exp(b * x)


def _dexp(x, a, b, c, d):
    return a * np.exp(b * x) + c * np.exp(d * x)


def _power(x, c0, k, p):
    return c0 - k * np.power(x, p)


def fit_law(law: str, y: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Fit `law` on the capacity series y (index = cycle). Returns (function of x, law used)."""
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    n = max(len(y), 2)
    y0, y1 = float(y[:3].mean()), float(y[-3:].mean())
    slope = (y1 - y0) / n
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if law == "linear":
                p, _ = curve_fit(_linear, x, y)
                return (lambda t, p=p: _linear(np.asarray(t, float), *p)), "linear"
            if law == "exponential":
                b0 = min(np.log(max(y1, 1e-3) / y0) / n, -1e-6)
                p, _ = curve_fit(_exp, x, y, p0=[y0, b0], bounds=([0, -1], [10, 0]), maxfev=20000)
                return (lambda t, p=p: _exp(np.asarray(t, float), *p)), "exponential"
            if law == "double_exp":
                p, _ = curve_fit(_dexp, x, y, p0=[0.5 * y0, -0.5 / n, 0.5 * y0, -0.01 / n],
                                 bounds=([0, -1, 0, -1], [10, 0, 10, 0]), maxfev=40000)
                return (lambda t, p=p: _dexp(np.asarray(t, float), *p)), "double_exp"
            if law == "power":
                p, _ = curve_fit(_power, x, y, p0=[y0, max(-slope, 1e-4), 1.0],
                                 bounds=([0, 0, 0.3], [10, 10, 3.0]), maxfev=40000)
                return (lambda t, p=p: _power(np.asarray(t, float), *p)), "power"
    except (RuntimeError, ValueError):
        pass
    p, _ = np.polyfit(x, y, 1)[::-1], None
    a, b = p[0], p[1]
    return (lambda t, a=a, b=b: a + b * np.asarray(t, float)), "linear"
