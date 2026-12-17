"""
Two-mode models against exact diagonalisation: E/N (top) and lambda_1/N (bottom) against V0, one column per N.
  exact                      python/exact_diag_cell.Cell(N, MODES[N])                     black solid, dots
  two-mode, branch orbitals  phi_A, phi_B optimised (best two-mode state)                  red solid
  two-mode, GP branches      phi_A, phi_B from the GP orbital                                red dotted
  LMG                        uniform + cos 2 pi x                                           blue dashed
  three-mode                 1, cos 2 pi x, cos 4 pi x (Cell(N, 3))                         green dash-dot
Data: numpy_arrays_GP/branch_two_mode.csv (python/branch_two_mode.py); three-mode computed here.

Usage (from the repository root):  python python/plots/plot_branch_two_mode.py [preview.png]
Output: final_imag/branch_two_mode.pdf, final_imag/branch_two_mode.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell, EPS  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 32,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 26,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

COLS = (5, 20, 50)
R = np.loadtxt(os.path.join("numpy_arrays_GP", "branch_two_mode.csv"), delimiter=",", skiprows=1)
STY = {3: dict(color="k", ls="-", lw=2.5, zorder=5),
       2: dict(color="tab:red", ls="-", lw=2.5, zorder=4),
       1: dict(color="tab:red", ls=":", lw=2.5, zorder=4),
       0: dict(color="tab:blue", ls="--", lw=2.5, zorder=3)}
LAB = {3: "exact", 2: "two-mode, optimised branch orbitals", 1: "two-mode, GP branch orbitals", 0: "LMG (uniform + $\\cos 2\\pi x$)"}
THREE = dict(color="tab:green", ls="-.", lw=2.5, zorder=3)

fig, ax = plt.subplots(2, len(COLS), figsize=(9 * len(COLS), 15), sharex=True)
for j, N in enumerate(COLS):
    S = R[R[:, 0] == N]
    V = np.unique(S[:, 1])
    cell = Cell(N, 3)
    three = []
    for v in sorted(V, reverse=True):
        e = cell.ground(v)
        lam = np.sort(np.linalg.eigvalsh(cell.obdm()))[::-1]
        three.append((v, e / N, lam[1] / N))
    three = np.array(sorted(three))
    for m in (0, 1, 2, 3):
        X = S[S[:, 2] == m]
        X = X[np.argsort(X[:, 1])]
        ax[0, j].plot(-X[:, 1], X[:, 3], **STY[m])
        ax[1, j].plot(-X[:, 1], X[:, 5] / N, **STY[m])
    ax[0, j].plot(-three[:, 0], three[:, 1], **THREE)
    ax[1, j].plot(-three[:, 0], three[:, 2], **THREE)
    ax[0, j].set_title(fr"$N={N}$")
    ax[1, j].set_xlabel(r"$|V_0|$")
    for a in ax[:, j]:
        a.axvline(2 * np.pi ** 2, color="0.6", lw=1.2, ls="--", zorder=1)
        a.grid(True, ls="--", alpha=0.5)
ax[0, 0].set_ylabel(r"$E_0/N$")
ax[1, 0].set_ylabel(r"$\lambda_1/N$")

h = [Line2D([], [], **STY[m]) for m in (3, 2, 1, 0)] + [Line2D([], [], **THREE)]
lab = [LAB[m] for m in (3, 2, 1, 0)] + [r"three-mode ($1$, $\cos 2\pi x$, $\cos 4\pi x$)"]
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False)

os.makedirs("final_imag", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join("final_imag", "branch_two_mode." + ext), bbox_inches="tight", dpi=150)
PREVIEW = next((x for x in sys.argv[1:] if not x.startswith("--")), None)
if PREVIEW:
    fig.savefig(PREVIEW, bbox_inches="tight", dpi=50)
print("Saved final_imag/branch_two_mode.pdf and .png")
