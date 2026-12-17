"""
Quantum depletion N - lambda_0 against V0 at N = 5, 20, 50, 500 (one panel each): DMC against the exact two-mode (LMG) ground state and the
two approximations it contains.

  LMG (two-mode exact): phi_0 = 1, phi_1 = sqrt2 cos(2 pi x); H = 2 pi^2 n_1 + V0/(2N) (C^2 - N/2), C = (a0+ a1 + a1+ a0)/sqrt2
      (= python/exact_diag_cell.Cell(N, M=2)), diagonalised in the Z2-even sector (n_1 even). By parity <a0+ a1> = 0, so the one-body
      density matrix is diagonal: lambda_0 = max(<n_0>, <n_1>) and N - lambda_0 = min(<n_0>, <n_1>).
  Bogoliubov (soft mode, finite N), below the threshold |V0|_c(N) = 2 pi^2 N/(N-1) of that N: the Holstein-Primakoff (1/N) limit of LMG,
      N' = (1 - sqrt t)^2 / (4 sqrt t), t = 1 - |V0| (N-1) / (N 2 pi^2). Diverges at threshold.
  Two-mode mean-field cat, above |V0|_c(N): the cat of the two coherent states (spin angles +- theta), cos theta = 2 pi^2 N / ((N-1) |V0|),
      orbital overlap s = cos theta, N - lambda_0 = N (1 - s) / 2.
  DMC: python/obdm_eigs_vs_N.py (extrapolated estimator, final trials), N - lambda_0. No DMC at N = 500.

Usage (from the repository root, after python/obdm_eigs_vs_N.py):  python python/plots/plot_depletion_lmg.py [preview.png]
Output: final_imag/depletion_lmg.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

W = 2 * np.pi ** 2
SIZES = (5, 20, 50, 500)
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_hartree_finite_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
COLORS[20] = "#2a9d3a"
COLORS[500] = "#6a3d9a"
XLIM = (-52, -2)


def lmg_depletion(V0, Np):
    """N - lambda_0 of the exact LMG (two-mode) ground state."""
    k = np.arange(0, Np + 1, 2).astype(float)
    up = lambda q: np.sqrt(np.clip((Np - q) * (q + 1), 0, None))       # <q+1| a1+ a0 |q>
    d = (up(k) ** 2 + up(k - 1) ** 2 * (k > 0)) / 2                     # <k| C^2 |k>
    o = up(k[:-1]) * up(k[:-1] + 1) / 2                                 # <k+2| C^2 |k>
    f = V0 / (2 * Np)
    _, v = np.linalg.eigh(np.diag(W * k + f * (d - Np / 2)) + np.diag(f * o, 1) + np.diag(f * o, -1))
    n1 = v[:, 0] ** 2 @ k
    return min(n1, Np - n1)


A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[A[:, 3] == 2]                                                     # extrapolated estimator; columns N, V0, ., ., lambda0, lambda1, noise

fig, axes = plt.subplots(1, len(SIZES), figsize=(10 * len(SIZES), 10.5))
for a, Np in zip(axes, SIZES):
    col = COLORS[Np]
    vcN = W * Np / (Np - 1)
    V = np.linspace(*XLIM, 800)
    a.plot(V, [lmg_depletion(v, Np) for v in V], "-.", color="0.25", lw=3, zorder=3)
    Vb = V[-V < vcN]
    t = 1 - np.abs(Vb) / vcN
    a.plot(Vb, (1 - np.sqrt(t)) ** 2 / (4 * np.sqrt(t)), "--", color=col, lw=2.8, zorder=3)
    Vm = V[-V > vcN]
    a.plot(Vm, Np * (1 - vcN / np.abs(Vm)) / 2, "-", color=col, lw=3, zorder=3)
    S = A[(A[:, 0] == Np) & (A[:, 1] >= XLIM[0]) & (A[:, 1] <= XLIM[1])]
    if len(S):
        a.errorbar(S[:, 1], Np - S[:, 4], yerr=S[:, 6], fmt="o", color=col, mec="k", mew=1.2, ms=11, capsize=3, zorder=4)
    a.set_yscale("log")
    a.set_ylim(5e-3, Np)
    a.set_xlim(*XLIM)
    a.set_title(fr"$N={Np}$")
    a.set_xlabel(r"$V_0/\varepsilon$")
    a.grid(True, ls="--", alpha=0.6)
axes[0].set_ylabel(r"$N-\lambda_0$")

h = [Line2D([], [], color="0.25", ls="-.", lw=3), Line2D([], [], color="0.3", ls="--", lw=2.8), Line2D([], [], color="0.3", lw=3),
     Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=11)]
lab = ["LMG (two-mode exact)", "Bogoliubov (soft mode)", "two-mode MF cat", "DMC"]
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=28, frameon=False, columnspacing=2.0)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "depletion_lmg.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/depletion_lmg.png")
