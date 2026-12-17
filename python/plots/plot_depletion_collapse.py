"""
Finite-size scaling of N - lambda_0 across the threshold, cat trial, 2 DMC - VMC (numpy_arrays_OBDM/obdm_eigs_vs_N.csv), existing runs only.

Scaling variable with the finite-N threshold |V0|_c(N) = 2 pi^2 N / (N - 1) (where the finite-N Bogoliubov soft mode goes soft):
    t_N = 1 - |V0| (N - 1) / (N omega_R),   s_N = t_N N^{2/3},   omega_R = 2 pi^2;   s_N > 0 below threshold.

(a) (N - lambda_0) / N^{1/3} against s_N. Dashed, one per N, no fitted parameters: the soft-mode Bogoliubov depletion at finite N,
    v^2 = (1 - sqrt t_N)^2 / (4 sqrt t_N)  (A = eps + V0', B = V0', V0' = V0 (N-1)/(2N), omega = eps sqrt t_N, v^2 = (A/omega - 1)/2),
    and in grey its N -> infinity limit 1 / (4 sqrt s_N). The scaled data do not collapse for N <= 50 (see b).
(b) N - lambda_0 at fixed s_N (linear interpolation between neighbouring V0 of each N; error interpolated from the run noise) against N, log-log,
    with weighted power-law fits N^x over N = 15 ... 50. The x are effective exponents: all above the mean-field 1/3 (dotted) and drifting
    down with N, so N <= 50 is not yet in the scaling regime.

Usage (from the repository root, after python/obdm_eigs_vs_N.py):  python python/plots/plot_depletion_collapse.py [preview.png]
Output: final_imag/depletion_collapse.pdf, numpy_arrays_OBDM/depletion_collapse_exponents.csv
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
    "legend.fontsize": 23,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

WR = 2 * np.pi ** 2
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_energy_several_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
SIZES = (10, 15, 20, 30, 40, 50)
FIT_N = (15, 20, 30, 40, 50)
S_FIX = (1.0, 0.5, 0.0, -0.5, -1.0)
SMIN, SMAX = -2.0, 4.0

A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[(A[:, 3] == 2) & (A[:, 2] == 0)]                                # extrapolated estimator, cat runs


def series(N):
    """s_N, N - lambda_0, noise of the cat runs at this N, sorted by s_N."""
    S = A[A[:, 0] == N]
    s = (1 - np.abs(S[:, 1]) * (N - 1) / (N * WR)) * N ** (2 / 3)
    o = np.argsort(s)
    return s[o], N - S[o, 4], S[o, 6]


def bog(t):
    return (1 - np.sqrt(t)) ** 2 / (4 * np.sqrt(t))


fig, (pa, pb) = plt.subplots(1, 2, figsize=(30, 12))
for N in SIZES:
    s, d, e = series(N)
    k = (s >= SMIN) & (s <= SMAX)
    c = COLORS[N]
    pa.errorbar(s[k], d[k] / N ** (1 / 3), yerr=e[k] / N ** (1 / 3), fmt="o-", color=c, mec="k", mew=1.2, ms=10, lw=2.2, capsize=3, zorder=4)
    sb = np.linspace(0.05, SMAX, 300)
    pa.plot(sb, bog(sb * N ** (-2 / 3)) / N ** (1 / 3), "--", color=c, lw=2.2, zorder=3)
sb = np.linspace(0.12, SMAX, 300)
pa.plot(sb, 1 / (4 * np.sqrt(sb)), "-", color="0.45", lw=3, zorder=2)
pa.axvline(0, color="0.4", ls="--", lw=2)
pa.set_xlim(SMIN, SMAX)
pa.set_ylim(0, 0.45)
pa.set_xlabel(r"$s_N=\left(1-\frac{|V_0|}{2\pi^2}\frac{N-1}{N}\right)N^{2/3}$")
pa.set_ylabel(r"$(N-\lambda_0)/N^{1/3}$")
pa.grid(True, ls="--", alpha=0.6)
h = [Line2D([], [], color=COLORS[N], marker="o", mec="k", lw=2.2, ms=10) for N in SIZES]
lab = [fr"$N={N}$" for N in SIZES]
h += [Line2D([], [], color="0.2", ls="--", lw=2.2), Line2D([], [], color="0.45", lw=3)]
lab += [r"Bogoliubov, finite $N$", r"$1/(4\sqrt{s_N})$, $N\to\infty$"]
pa.legend(h, lab, loc="upper right", ncol=2, columnspacing=0.9, handletextpad=0.4)
pa.set_title("(a)", loc="left", fontsize=36)

rows = []
Nf = np.array(FIT_N, float)
for j, st in enumerate(S_FIX):
    d, e = [], []
    for N in FIT_N:
        s, dd, ee = series(N)
        d.append(np.interp(st, s, dd))
        e.append(np.interp(st, s, ee))
    d, e = np.array(d), np.array(e)
    w = d / e                                                         # weights 1 / sigma(log d)
    (x, c0), cov = np.polyfit(np.log(Nf), np.log(d), 1, w=w, cov="unscaled")
    dx = np.sqrt(cov[0, 0])
    chi2 = np.sum(((np.log(d) - (x * np.log(Nf) + c0)) * w) ** 2) / (len(Nf) - 2)
    rows.append((st, x, dx, chi2))
    col = plt.cm.coolwarm(j / (len(S_FIX) - 1))
    pb.errorbar(Nf, d, yerr=e, fmt="o", color=col, mec="k", mew=1.2, ms=11, capsize=3, zorder=4,
                label=fr"$s_N={st:+.1f}$: $x={x:.2f}\pm{dx:.2f}$")
    Ng = np.geomspace(13, 60, 50)
    pb.plot(Ng, np.exp(c0) * Ng ** x, "-", color=col, lw=2.2, zorder=3)
Ng = np.geomspace(13, 60, 50)
pb.plot(Ng, 0.2 * (Ng / 15) ** (1 / 3), ":", color="0.3", lw=3, label=r"$\propto N^{1/3}$ (mean field)")
pb.set_xscale("log")
pb.set_yscale("log")
pb.set_xticks([15, 20, 30, 40, 50])
pb.set_xticklabels(["15", "20", "30", "40", "50"])
pb.xaxis.set_minor_formatter(plt.NullFormatter())
pb.set_xlim(13, 60)
pb.set_ylim(0.08, 4)                                                  # room for the legend above the data
pb.set_xlabel(r"$N$")
pb.set_ylabel(r"$N-\lambda_0$ at fixed $s_N$")
pb.grid(True, which="both", ls="--", alpha=0.5)
pb.legend(loc="upper left", fontsize=23, title=r"fit $\propto N^{x}$, $N=15\ldots50$", title_fontsize=23)
pb.set_title("(b)", loc="left", fontsize=36)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "depletion_collapse.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
np.savetxt(os.path.join("numpy_arrays_OBDM", "depletion_collapse_exponents.csv"), np.array(rows), delimiter=",", comments="", fmt="%.6g",
           header="s_N,exponent_x,err_x,chi2_per_dof")
for st, x, dx, chi2 in rows:
    print(f"s_N = {st:+.1f}: N - lambda_0 ~ N^({x:.3f} +- {dx:.3f}), chi2/dof = {chi2:.2f}")
print("Saved final_imag/depletion_collapse.pdf, numpy_arrays_OBDM/depletion_collapse_exponents.csv")
