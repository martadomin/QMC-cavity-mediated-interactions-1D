"""
lambda_0 (top eigenvalue of the even sector, phi_+) against N at fixed V0; companion of plot_lambda1_vs_N.py (same V0 values and colours).
Left: lambda_0 / N, which tends to 1 below threshold and to lambda_+^GP / N (GP cat, numpy_arrays_GP/gp_dense.csv, dashed) above it.
Right: the depletion N - lambda_0, log-log: O(1) below threshold, O(N) above it.
Dash-dot: exact two-mode (LMG) ground state, phi_0 = 1, phi_1 = sqrt2 cos(2 pi x) (as in plot_depletion_lmg.py): lambda_0 = max(<n_0>, <n_1>),
drawn to N = 1000 to show the large-N trend. Two modes overestimate the overlap of the branches, so above threshold LMG lambda_0 lies above DMC.
DMC: 2 DMC - VMC, final trials (python/obdm_eigs_vs_N.py); error bars: noise of one mode occupation.

Usage (from the repository root, after python/obdm_eigs_vs_N.py):  python python/plots/plot_lambda0_vs_N.py [preview.png]
Output: final_imag/lambda0_vs_N.png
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
    "legend.fontsize": 24,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

W = 2 * np.pi ** 2
V0S = (-10.0, -20.0, -50.0, -100.0)                                   # as in plot_lambda1_vs_N.py: uniform, threshold, cat, deep cat
REGIME = {-10.0: "uniform", -20.0: "threshold", -50.0: "cat", -100.0: "deep cat"}
COLORS = {V: plt.cm.viridis(i / (len(V0S) - 1)) for i, V in enumerate(V0S)}
NMAX_LMG = 1000
SHOW_THEORY = False                                                     # LMG and GP cat curves: off, DMC only


def lmg_lambda0(V0, Np):
    """lambda_0 of the exact LMG (two-mode) ground state."""
    k = np.arange(0, Np + 1, 2).astype(float)
    up = lambda q: np.sqrt(np.clip((Np - q) * (q + 1), 0, None))       # <q+1| a1+ a0 |q>
    d = (up(k) ** 2 + up(k - 1) ** 2 * (k > 0)) / 2                     # <k| C^2 |k>
    o = up(k[:-1]) * up(k[:-1] + 1) / 2                                 # <k+2| C^2 |k>
    f = V0 / (2 * Np)
    _, v = np.linalg.eigh(np.diag(W * k + f * (d - Np / 2)) + np.diag(f * o, 1) + np.diag(f * o, -1))
    n1 = v[:, 0] ** 2 @ k
    return max(n1, Np - n1)


A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[A[:, 3] == 2]                                                     # extrapolated estimator; columns N, V0, ., ., lambda0, lambda1, noise
G = np.loadtxt(os.path.join("numpy_arrays_GP", "gp_dense.csv"), delimiter=",", skiprows=1)
lp_inf = lambda V: np.interp(V, G[::-1, 0], G[::-1, 9])                # GP cat lambda_+ / N at N -> infinity

NL = np.unique(np.round(np.geomspace(2, NMAX_LMG, 70)).astype(int))
fig, (al, ar) = plt.subplots(1, 2, figsize=(28, 11.5))
for V in V0S:
    c = COLORS[V]
    S = A[A[:, 1] == V]
    S = S[np.argsort(S[:, 0])]
    al.errorbar(S[:, 0], S[:, 4] / S[:, 0], yerr=S[:, 6] / S[:, 0], fmt="o-", color=c, mec="k", mew=1.2, ms=11, lw=2.2, capsize=3, zorder=4)
    ar.errorbar(S[:, 0], S[:, 0] - S[:, 4], yerr=S[:, 6], fmt="o-", color=c, mec="k", mew=1.2, ms=11, lw=2.2, capsize=3, zorder=4)
    if SHOW_THEORY:
        L = np.array([lmg_lambda0(V, n) for n in NL])
        al.plot(NL, L / NL, "-.", color=c, lw=2.8, zorder=3)
        ar.plot(NL, NL - L, "-.", color=c, lw=2.8, zorder=3)
        if -V > W:
            al.axhline(lp_inf(V), color=c, ls="--", lw=2.2)
            ar.plot(NL, NL * (1 - lp_inf(V)), "--", color=c, lw=2.2)
for a in (al, ar):
    a.set_xscale("log")
    a.set_xlabel(r"$N$")
    a.set_xticks([2, 3, 5, 10, 20, 30, 50])
    a.set_xticklabels(["2", "3", "5", "10", "20", "30", "50"])
    a.set_xlim(1.8, 60)
    a.grid(True, which="major", ls="--", alpha=0.5)
al.set_ylim(0.5, 1.01)
al.set_ylabel(r"$\lambda_0/N$")
ar.set_yscale("log")
ar.set_ylim(5e-3, 30)
ar.set_ylabel(r"$N-\lambda_0$")

handles = [Line2D([], [], color=COLORS[V], lw=3.5) for V in V0S]
labels = [fr"$V_0={V:g}$ ({REGIME[V]})" for V in V0S]
al.legend(handles, labels, loc="center right", bbox_to_anchor=(1.0, 0.62), ncol=1, columnspacing=0.9, handletextpad=0.4, handlelength=1.6)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lambda0_vs_N.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/lambda0_vs_N.png")
