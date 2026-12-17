"""
Poster figure: the pair correlation <cos(k_L x1) cos(k_L x2)> of the exact two-body ground state (N = 2, Mathieu solution, python/exact_N2.py)
against V0. Same style and page size as the other poster figures (12 x 11 figure, fixed crop 11.01 x 9.82 in, poster background outside
the axes). It goes from 0 (uncorrelated, uniform state) towards 1 (both atoms always in the same kind of well) as |V0| grows; small |V0|:
|q|/2 with q = V0 / 8 pi^2.

Usage (from the repository root, after python/exact_N2.py):  python python/plots/plot_exact_N2_poster.py [preview.png]
Output: final_imag/exact_N2_coscos_poster.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

POSTER_BG = "#DCECED"                                               # LaTeX figtitle!15!white, figtitle = #177E89
POSTER_BBOX = Bbox.from_bounds(-0.11, -0.04, 11.01, 9.82)          # as in plot_quantum_depletion.py / plot_lambda_vs_V0.py
XMIN = -205                                                         # same V0 range as lambda_vs_V0_poster.pdf
COLOR_N2 = plt.cm.jet(0.0)                                          # colour of N = 2 in the other figures

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 38,
    "axes.labelsize": 42,
    "xtick.labelsize": 34,
    "ytick.labelsize": 34,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
    "figure.facecolor": POSTER_BG,
    "axes.facecolor": "white",
    "savefig.facecolor": POSTER_BG,
})

X = np.loadtxt(os.path.join("numpy_arrays_GP", "exact_N2.csv"), delimiter=",", skiprows=1)    # V0 (col 0), <cos cos> (col 19)
X = X[np.argsort(X[:, 0])]

fig, ax = plt.subplots(figsize=(12, 11))
ax.plot(X[:, 0], X[:, 19], "-", color=COLOR_N2, lw=5)
ax.set_xlim(XMIN, 0)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])                              # no 1.0 label: it would stick out of the fixed crop
ax.set_xticks([-200, -150, -100, -50, 0])
ax.set_xlabel(r"$V_0/\varepsilon$")
ax.set_ylabel(r"$\langle\cos(k_Lx_1)\cos(k_Lx_2)\rangle$")
ax.grid(True, ls="--", alpha=0.6)
ax.text(0.95, 0.93, r"$N=2$, exact", transform=ax.transAxes, ha="right", va="top", fontsize=40)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "exact_N2_coscos_poster.pdf"), bbox_inches=POSTER_BBOX)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches=POSTER_BBOX, dpi=40)
print("Saved final_imag/exact_N2_coscos_poster.pdf")
