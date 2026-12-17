"""
lambda_1/N of the two-mode (LMG) model against DMC, several N.

LMG: lambda_1 = <n_1>, occupation of cos(2 pi x) in the two-mode ground state (python/lmg_two_mode.py). DMC: lambda_1 of the extrapolated OBDM,
top eigenvalue of the odd block (numpy_arrays_OBDM/obdm_eigs_vs_N.csv, estimator 2; cat runs for V0 > -29, single-branch runs rebuilt into the cat
for V0 <= -29, as in python/obdm_eigs_vs_N.py), error bar = noise of one mode occupation.
GP (dashed): cat of the two self-consistent single-branch GP orbitals chi_A(x) and chi_B(x) = chi_A(x + 1/2) (python/dmc_gp_delta._ground, V0 -> V0 (N-1)/N),
rho = (N/2)(|chi_A><chi_A| + |chi_B><chi_B|), whose eigenvalues are N(1 +- s)/2 with s = <chi_A|chi_B> = sum_n (-1)^n c_n^2 (plane-wave
coefficients c_n): lambda_1/N = (1 - s)/2. Zero below the finite-N GP threshold 2 pi^2 N/(N - 1).

Usage (from the repository root):  python python/plots/plot_lmg_lambda1_vs_dmc.py [preview.png]
Output: final_imag/lmg_lambda1_vs_dmc.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.two_mode import lmg_ground as ground, WR  # noqa: E402
from common.gp import _ground, NMAX  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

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

SIZES = (2, 5, 10, 20, 50)
COLORS = {N: plt.cm.viridis(i / (len(SIZES) - 1)) for i, N in enumerate(SIZES)}
VMIN = -100.0
BRANCH_FROM = -29.0
ZOOM_V, ZOOM_Y = (-26.0, -14.0), (0.0, 0.10)                           # inset: threshold region

O = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, trial (0 cat, 1 branch), estimator (0 VMC, 1 mixed, 2 extrap), lambda0, lambda1, noise, closure
O = O[O[:, 3] == 2]


def dmc_lambda1(N):
    rows = {}
    for r in O[(O[:, 0] == N) & (O[:, 1] >= VMIN)]:
        V = r[1]
        want = 1 if V <= BRANCH_FROM else 0
        if V not in rows or r[2] == want:
            rows[V] = r
    return np.array([rows[V] for V in sorted(rows)])


def gp_lambda1(V0, N):
    """(1 - s)/2, s = overlap of the GP branch orbital with itself shifted by half a period (self-consistency as in dmc_gp_delta.gp_energy)."""
    r = (N - 1) / N
    f = lambda A: A - V0 * r * _ground(A)[1]
    lo, hi = V0 * r, -1e-8
    if V0 >= 0 or f(lo) * f(hi) > 0:
        return 0.0                                                     # uniform state: s = 1
    c, _ = _ground(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
    s = np.sum((-1.0) ** np.arange(-NMAX, NMAX + 1) * c ** 2)
    return (1 - s) / 2


fig, ax = plt.subplots(figsize=(16, 11.5))
Vg = np.linspace(VMIN, 0, 201)
ai = ax.inset_axes([0.585, 0.555, 0.40, 0.425])                            # zoom on the threshold region
Vz = np.linspace(*ZOOM_V, 141)
for N in SIZES:
    c = COLORS[N]
    D = dmc_lambda1(N)
    ax.plot(Vg, [ground(N, v)[2] / N for v in Vg], "-", color=c, lw=2.5, zorder=2)
    ax.plot(Vg, [gp_lambda1(v, N) for v in Vg], "--", color=c, lw=2.5, zorder=3)
    ax.errorbar(D[:, 1], D[:, 5] / N, yerr=D[:, 6] / N, fmt="o", color=c, mec="k", mew=1.2, ms=10, capsize=3, zorder=4)
    ai.plot(Vz, [ground(N, v)[2] / N for v in Vz], "-", color=c, lw=2.2, zorder=2)
    ai.plot(Vz, [gp_lambda1(v, N) for v in Vz], "--", color=c, lw=2.2, zorder=3)
    Z = D[(D[:, 1] >= ZOOM_V[0]) & (D[:, 1] <= ZOOM_V[1])]
    ai.errorbar(Z[:, 1], Z[:, 5] / N, yerr=Z[:, 6] / N, fmt="o", color=c, mec="k", mew=1.0, ms=7, capsize=2, zorder=4)
ai.set_xlim(*ZOOM_V)
ai.set_ylim(*ZOOM_Y)
ai.axvline(-WR, color="0.4", ls=":", lw=2)
ai.tick_params(labelsize=20)
ai.set_xticks([-26, -22, -18, -14])
ai.grid(True, ls="--", alpha=0.5)
ai.set_facecolor("white")
ai.set_zorder(10)                                                        # above the main-panel reference lines
ax.indicate_inset_zoom(ai, edgecolor="0.3")
ax.axhline(0.5, xmax=0.585, color="0.3", ls="--", lw=1.5)                      # stops at the inset
ax.set_ylabel(r"$\lambda_1/N$")
for a in (ax,):
    a.axvline(-WR, color="0.4", ls=":", lw=2)
    a.set_xlabel(r"$V_0$")
    a.grid(True, ls="--", alpha=0.5)
ax.set_xlim(VMIN - 2, 1)
ax.set_ylim(-0.02, 0.64)                                                 # room for the inset above lambda_1/N = 1/2

h = [Line2D([], [], color=COLORS[N], lw=4) for N in SIZES]
lab = [fr"$N={N}$" for N in SIZES]
h += [Line2D([], [], color="0.3", lw=2.5), Line2D([], [], color="0.3", ls="--", lw=2.5),
      Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="", ms=10)]
lab += ["two-mode (LMG), exact", r"GP branches, $(1-s)/2$", "DMC"]
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.5)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lmg_lambda1_vs_dmc.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/lmg_lambda1_vs_dmc.pdf")
