"""Plots of the degradation-law fits (needs matplotlib, which is not a core dependency).

    python scripts/plot_degradation.py     # reads results/degradation/curves.npz

Writes results/degradation/fits.png (in-sample fits) and extrapolation.png (fit on 70% of the life).
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
d = np.load(ROOT / "results" / "degradation" / "curves.npz")
cells = sorted(k.split("|")[1] for k in d.files if k.startswith("cell|"))
laws = ["linear", "exponential", "double_exp", "power"]
colors = dict(zip(laws, ["#888888", "#1f77b4", "#d62728", "#2ca02c"]))
EOL = 1.4

fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharey=False)
for ax, c in zip(axes.ravel(), cells):
    y = d[f"cell|{c}"]
    ax.plot(y, ".", ms=3, color="black", label="measured")
    for law in laws:
        ax.plot(d[f"full|{law}|{c}"], color=colors[law], lw=1.3, label=law)
    ax.axhline(EOL, color="red", ls="--", lw=0.8)
    ax.set_title(f"{c}"); ax.set_xlabel("discharge cycle"); ax.set_ylabel("capacity (Ah)")
axes.ravel()[0].legend(fontsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Degradation laws fitted on the whole series (in-sample)")
fig.tight_layout(); fig.savefig(ROOT / "results" / "degradation" / "fits.png", dpi=75)

ext_cells = sorted({k.split("|")[2] for k in d.files if k.startswith("ext|")})
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, c in zip(axes.ravel(), ext_cells):
    y = d[f"cell|{c}"]
    origins = sorted({int(k.split("|")[3]) for k in d.files if k.startswith("ext|") and k.split("|")[2] == c})
    k70 = origins[1]                                  # middle origin = 70% of the life
    ax.plot(y, ".", ms=3, color="black", label="measured")
    ax.axvline(k70, color="black", lw=0.8, ls=":")
    for law in laws:
        path = d[f"ext|{law}|{c}|{k70}"]
        ax.plot(np.arange(k70, k70 + len(path)), path, color=colors[law], lw=1.3, label=law)
    ax.axhline(EOL, color="red", ls="--", lw=0.8)
    ax.set_xlim(0, len(y) * 1.1); ax.set_ylim(min(y.min(), EOL) - 0.1, y.max() + 0.05)
    ax.set_title(f"{c}: fitted on the first {k70} cycles"); ax.set_xlabel("discharge cycle")
axes.ravel()[0].legend(fontsize=8)
fig.suptitle("Extrapolation from 70% of the life to the end of life (1.4 Ah, red)")
fig.tight_layout(); fig.savefig(ROOT / "results" / "degradation" / "extrapolation.png", dpi=75)
print("written")
