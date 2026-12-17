"""
Total-energy difference E_LMG - E_DMC = N (E_LMG/N - E_DMC/N) in the threshold region -25 <= V0 <= -15, several N.

LMG: exact two-mode ground state, all terms kept (python/lmg_two_mode.py). DMC: numpy_arrays_GP/energy_vs_V0_several_N.csv (final trial where
present), error bar N x statistical error of E/N (no time-step or population bias included). In E/N this difference is O(1/N) and squashed to 0;
in the total energy it shows whether the two-mode model holds the O(1) (zero-point) correction around threshold or leaves a residual.

Usage (from the repository root):  python python/plots/plot_lmg_threshold_energy.py [preview.png]
Log y axis (every difference is positive).
Output: final_imag/lmg_threshold_energy.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.two_mode import lmg_ground as ground, WR  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 34,
    "axes.labelsize": 34,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 25,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

SIZES = (2, 5, 10, 20, 30, 50)
COLORS = {N: plt.cm.viridis(i / (len(SIZES) - 1)) for i, N in enumerate(SIZES)}
WIN = (-25.0, -15.0)

R = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_several_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, E/N, err, trial (0 original, 1 final)

fig, ax = plt.subplots(figsize=(16, 11))
for N in SIZES:
    c = COLORS[N]
    S = R[(R[:, 0] == N) & (R[:, 1] >= WIN[0]) & (R[:, 1] <= WIN[1])]
    rows = {}
    for r in S:
        if r[1] not in rows or r[4] == 1:                               # final trial where present
            rows[r[1]] = r
    S = np.array([rows[V] for V in sorted(rows)])
    d = np.array([ground(N, V)[0] for V in S[:, 1]]) - N * S[:, 2]
    ax.errorbar(S[:, 1], d, yerr=N * S[:, 3], fmt="o-", color=c, mec="k", mew=1.2, ms=10, lw=2, capsize=3, zorder=4)
    for V, dd, e in zip(S[:, 1], d, N * S[:, 3]):
        print(f"N={N:3d} V0={V:6.1f}  E_LMG-E_DMC = {dd:8.4f} +- {e:.4f}")
ax.set_yscale("log")                                                    # all differences > 0 (LMG is variational)
ax.axvline(-WR, color="0.4", ls=":", lw=2)
ax.set_xlim(WIN[0] - 0.5, WIN[1] + 0.5)
ax.set_xlabel(r"$V_0$")
ax.set_ylabel(r"$E_{\rm LMG}-E_{\rm DMC}$")
ax.grid(True, ls="--", alpha=0.5)
h = [Line2D([], [], color=COLORS[N], lw=4) for N in SIZES] + [Line2D([], [], color="0.4", ls=":", lw=2)]
lab = [fr"$N={N}$" for N in SIZES] + [r"$V_0=-2\pi^2$"]
ax.legend(h, lab, loc="upper right", frameon=True, ncol=2)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lmg_threshold_energy.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/lmg_threshold_energy.pdf")
