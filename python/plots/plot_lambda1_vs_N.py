"""
lambda_1 (top eigenvalue of the odd sector, phi_-) against N at fixed V0: is the second mode a depletion (O(1)) or a second condensate (O(N))?
Left: lambda_1, log-log. Dotted (left only): one-mode Bogoliubov N' of the cos(2 pi x) mode (critical_window_two_mode.bogoliubov), valid while
|V0| < |V0|_c(N) = 2 pi^2 N / (N - 1), i.e. N < N_c = |V0| / (|V0| - 2 pi^2); it diverges at N_c. Dashed: N lambda_-^GP / N at N -> infinity (GP cat,
numpy_arrays_GP/gp_dense.csv), the extensive value. Right: lambda_1 / N, which tends to 0 below threshold and to lambda_-^GP / N above it.
DMC: 2 DMC - VMC, final trials (python/obdm_eigs_vs_N.py); error bars: noise of one mode occupation.

Usage (from the repository root, after python/obdm_eigs_vs_N.py):  python python/plots/plot_lambda1_vs_N.py [preview.png]
Output: final_imag/lambda1_vs_N.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from critical_window_two_mode import bogoliubov  # noqa: E402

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

VC_INF = 2 * np.pi ** 2
V0S = (-10.0, -20.0, -50.0, -100.0)                                   # uniform, threshold (2 pi^2 = 19.74), cat, deep cat
REGIME = {-10.0: "uniform", -20.0: "threshold", -50.0: "cat", -100.0: "deep cat"}
COLORS = {V: plt.cm.viridis(i / (len(V0S) - 1)) for i, V in enumerate(V0S)}
SHOW_THEORY = False                                                     # Bogoliubov and GP cat curves: off, DMC only (as lambda0_vs_N)

A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[A[:, 3] == 2]                                                     # extrapolated estimator
G = np.loadtxt(os.path.join("numpy_arrays_GP", "gp_dense.csv"), delimiter=",", skiprows=1)
lm_inf = lambda V: np.interp(V, G[::-1, 0], G[::-1, 10])               # GP cat lambda_- / N at N -> infinity

Nc = np.geomspace(1.8, 70, 400)
fig, (ax, ar) = plt.subplots(1, 2, figsize=(28, 11.5))
for V in V0S:
    S = A[A[:, 1] == V]
    S = S[np.argsort(S[:, 0])]
    c = COLORS[V]
    ax.errorbar(S[:, 0], S[:, 5], yerr=S[:, 6], fmt="o-", color=c, mec="k", mew=1.2, ms=11, lw=2.2, capsize=3, zorder=4)
    ar.errorbar(S[:, 0], S[:, 5] / S[:, 0], yerr=S[:, 6] / S[:, 0], fmt="o-", color=c, mec="k", mew=1.2, ms=11, lw=2.2, capsize=3, zorder=4)
    if not SHOW_THEORY:
        continue
    below = Nc < (np.inf if -V < VC_INF else -V / (-V - VC_INF))
    nb = np.array([bogoliubov(V, n)[0] for n in Nc[below]])
    keep = nb < 30
    ax.plot(Nc[below][keep], nb[keep], ":", color=c, lw=3)
    if -V > VC_INF:
        ax.plot(Nc, Nc * lm_inf(V), "--", color=c, lw=2.5)
        ar.axhline(lm_inf(V), color=c, ls="--", lw=2.5)
for a in (ax, ar):
    a.set_xscale("log")
    a.set_xlabel(r"$N$")
    a.set_xticks([2, 3, 5, 10, 20, 30, 50])
    a.set_xticklabels(["2", "3", "5", "10", "20", "30", "50"])
    a.set_xlim(1.8, 60)
    a.grid(True, which="both", ls="--", alpha=0.5)
ax.set_yscale("log")
ax.set_ylim(5e-3, 30)
ax.set_ylabel(r"$\lambda_1$")
ar.set_ylim(-0.01, 0.5)
ar.set_ylabel(r"$\lambda_1/N$")

handles = [Line2D([], [], color=COLORS[V], lw=3.5) for V in V0S]
labels = [fr"$V_0={V:g}$ ({REGIME[V]})" for V in V0S]
if SHOW_THEORY:
    handles += [Line2D([], [], color="0.3", ls=":", lw=3), Line2D([], [], color="0.3", ls="--", lw=2.5)]
    labels += [r"Bogoliubov $N'$", r"GP cat $N\lambda_-/N$, $N\to\infty$"]
ar.legend(handles, labels, loc="center right", bbox_to_anchor=(1.0, 0.4), ncol=1, columnspacing=0.9, handletextpad=0.4, handlelength=1.6)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lambda1_vs_N.pdf"), bbox_inches="tight")
fig.savefig(os.path.join("final_imag", "lambda1_vs_N.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=60)      # optional PNG preview
print("Saved final_imag/lambda1_vs_N.pdf")
