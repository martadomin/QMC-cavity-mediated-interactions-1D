"""
lambda_2 against N, one panel per V0 with its own y axis, DMC only (tau = 32 runs, N <= 20), against exact diagonalisation.

DMC lambda_2 is estimated as n2 = <phi2|rho|phi2>, the occupation of the exact lambda_2 natural orbital phi2 in the DMC one-body
density matrix (python/lambda012_vs_N.py, column n2). For the exact rho this is lambda_2 itself; for a noisy rho it avoids the upward bias
of taking an eigenvalue (the largest of many noise eigenvalues). Error bars: noise of one mode occupation.
  filled triangles: DMC mixed, filled circles: DMC extrapolated (2 mixed - VMC), with the cat trial of the production runs;
  open diamonds (V0 <= -30): ratio extrapolation mixed^2 / VMC (= linear extrapolation of ln rho), asymmetric error bars from mixed +- error (linear
  propagation fails when mixed is within its error of 0), VMC error added in quadrature; only
  where mixed and VMC are both positive;
  stars (N = 5, V0 <= -30): DMC extrapolated with the two-mode trial of python/two_mode_trial_dmc.py (12-parameter Jastrow);
  line: exact diagonalisation.

Usage (from the repository root, after python/lambda012_vs_N.py):  python python/plots/plot_lambda2_panels.py [preview.png]
Output: final_imag/lambda2_panels.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 30,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 26,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

V0S = (-10.0, -20.0, -30.0, -50.0, -100.0)
REGIME = {-10.0: "uniform", -20.0: "threshold", -30.0: "shallow cat", -50.0: "cat", -100.0: "deep cat"}
COLORS = {V: plt.cm.viridis(i / (len(V0S) - 1)) for i, V in enumerate(V0S)}
PREVIEW = next((x for x in sys.argv[1:] if not x.startswith("--")), None)

R = np.loadtxt(os.path.join("numpy_arrays_OBDM", "lambda012_vs_N.csv"), delimiter=",", skiprows=1)
TM = os.path.join("numpy_arrays_OBDM", "two_mode_trial_test_big.csv")
T2 = np.atleast_2d(np.loadtxt(TM, delimiter=",", skiprows=1)) if os.path.exists(TM) else np.zeros((0, 15))

fig, axs = plt.subplots(2, 3, figsize=(27, 15))
for a, V in zip(axs.flat, V0S):
    c = COLORS[V]
    E = R[(R[:, 1] == V) & (R[:, 2] == 0) & (R[:, 0] <= 20)]
    E = E[np.argsort(E[:, 0])]
    a.plot(E[:, 0], E[:, 5], "-", color="k", lw=2.5, zorder=3)
    for src, mk, dx in ((3, "^", -0.25), (1, "o", 0.15)):
        S = R[(R[:, 1] == V) & (R[:, 2] == src) & (R[:, 7] == 32000)]
        S = S[np.argsort(S[:, 0])]
        a.errorbar(S[:, 0] + dx, S[:, 10], yerr=S[:, 6], fmt=mk, color=c, mec="k", mew=1.2, ms=13, capsize=4, elinewidth=1.8, zorder=4)
    if V <= -30:                                                         # ratio extrapolation mixed^2 / VMC (cat phase only)
        Mi = {r[0]: r for r in R[(R[:, 1] == V) & (R[:, 2] == 3) & (R[:, 7] == 32000)]}
        Vm = {r[0]: r for r in R[(R[:, 1] == V) & (R[:, 2] == 2) & (R[:, 7] == 32000)]}
        pts = []
        for n in sorted(set(Mi) & set(Vm)):
            m, dm, v, dv = Mi[n][10], Mi[n][6], Vm[n][10], Vm[n][6]
            if m > 0 and v > 0:
                r_ = m * m / v                                           # bars from mixed +- dm (asymmetric: r -> 0 as m -> 0),
                lo = max(m - dm, 0.0) ** 2 / v                           # VMC error added in quadrature (relative)
                hi = (m + dm) ** 2 / v
                pts.append((n, r_, np.hypot(r_ - lo, r_ * dv / v), np.hypot(hi - r_, r_ * dv / v)))
        if pts:
            P_ = np.array(pts)
            a.errorbar(P_[:, 0] + 0.45, P_[:, 1], yerr=P_[:, 2:4].T, fmt="D", color="w", mec=c, mew=2.5, ms=11, ecolor=c, capsize=4,
                       elinewidth=1.8, zorder=4)
    for r in T2[T2[:, 1] == V]:
        a.errorbar(r[0], r[13], yerr=r[14], fmt="*", color="#d62728", mec="k", mew=1.0, ms=24, capsize=4, zorder=5)
    a.axhline(0, color="0.5", lw=1)
    a.set_title(fr"$V_0={V:g}$ ({REGIME[V]})", pad=28)
    a.set_xticks([0, 5, 10, 15, 20])
    a.set_xlim(0, 21.5)
    a.grid(True, ls="--", alpha=0.5)
    a.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
for a in axs[1, :2]:
    a.set_xlabel(r"$N$")
axs[0, 2].set_xlabel(r"$N$")
for a in axs[:, 0]:
    a.set_ylabel(r"$\lambda_2$")

lg = axs[1, 2]
lg.axis("off")
h = [Line2D([], [], color="k", lw=2.5),
     Line2D([], [], marker="^", color="0.55", mec="k", mew=1.2, ls="", ms=13),
     Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="", ms=13),
     Line2D([], [], marker="D", color="w", mec="0.3", mew=2.5, ls="", ms=11),
     Line2D([], [], marker="*", color="#d62728", mec="k", mew=1.0, ls="", ms=24)]
lab = ["exact diagonalisation", "DMC mixed", r"DMC extrapolated, $2\,$mixed$\,-\,$VMC", r"DMC ratio, mixed$^2/$VMC",
       "DMC extrapolated,\ntwo-mode trial"]
lg.legend(h, lab, loc="center", frameon=False, handlelength=2.2, labelspacing=1.2)
lg.text(0.5, 0.02, r"DMC: $\lambda_2\simeq\langle\phi_2|\rho|\phi_2\rangle$, $\phi_2$ = exact natural orbital", ha="center", va="bottom",
        fontsize=21, transform=lg.transAxes)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lambda2_panels.png"), bbox_inches="tight", dpi=200)
if PREVIEW:
    fig.savefig(PREVIEW, bbox_inches="tight", dpi=50)
print("Saved final_imag/lambda2_panels.png")
