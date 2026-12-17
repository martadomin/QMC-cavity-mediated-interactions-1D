"""
Energy per particle against V0 (-50 <= V0 <= 0), one panel per N: DMC against three theories, to see where each one fails.

  LMG (solid):           exact two-mode ground state, all terms kept (python/lmg_two_mode.py).
  Hartree (dashed):      single-orbital mean field Psi = prod_i phi(x_i) at finite N: the GP functional with the pair count N(N-1)/2,
                         V0 -> V0 (N-1)/N (python/dmc_gp_delta.gp_energy(V0, N)). Zero below the Hartree threshold 2 pi^2 N/(N-1).
  Hartree + Bogoliubov (dot-dashed): Hartree + zero-point energy of the Bogoliubov modes around the uniform state (below the Hartree threshold) or one Hartree branch
                         (above), Delta E = (1/2)[sum_k omega_k - tr Q(L + X)Q]; same function as bogoliubov_energy in
                         python/plots/plot_energy_several_N.py (copied: importing that script would run it).
  DMC (dots):            numpy_arrays_GP/energy_vs_V0_several_N.csv (final trial where present), statistical error bars.
Grey and black solid lines in every panel: the analytic references, exact N = 2 (two Mathieu problems, E/N = pi^2 a_0(|V0|/(8 pi^2)), as in
plot_energy_several_N.py) and GP at N -> infinity (gp_energy(V0, inf)). Inset in each panel: zoom on the threshold region ZOOM_V.

Usage (from the repository root, after python/plots/plot_energy_several_N.py):  python python/plots/plot_energy_theories.py [preview.png]
Output: final_imag/energy_theories.pdf, final_imag/energy_theories.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq
from scipy.special import mathieu_a

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.two_mode import lmg_ground as ground, WR  # noqa: E402
from common.gp import _ground, gp_energy, NMAX, EPSK  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.titlesize": 30,
    "axes.labelsize": 30,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 26,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

SIZES = (5, 10, 20, 50)
VMIN = -50.0
ZOOM_V = (-26.0, -14.0)
C_LMG, C_GP, C_BOG = "#1f77b4", "#d62728", "#2ca02c"
C_N2, C_INF = "0.6", "k"                                                # analytic references, the same in every panel
_n = np.arange(-NMAX, NMAX + 1)
_COS = 0.5 * (np.eye(len(_n), k=1) + np.eye(len(_n), k=-1))           # cos(2 pi x) in the plane-wave basis


def bogoliubov_energy(V0, Np):
    """E/N of GP + Bogoliubov zero-point energy at finite N (uniform state or one GP branch)."""
    r, M = (Np - 1) / Np, len(_n)
    f = lambda A: A - V0 * r * _ground(A)[1]
    A = brentq(f, V0 * r, -1e-8, xtol=1e-14, rtol=1e-14) if V0 < 0 and f(V0 * r) * f(-1e-8) < 0 else 0.0
    h = np.diag(EPSK * _n.astype(float) ** 2) + A * _COS
    w, v = np.linalg.eigh(h)
    c = v[:, 0]
    Q = np.eye(M) - np.outer(c, c)
    g = _COS @ c
    X = V0 * r * np.outer(g, g)
    Lp, Xp = Q @ (h - w[0] * np.eye(M) + X) @ Q, Q @ X @ Q
    om = np.linalg.eigvals(np.block([[Lp, Xp], [-Xp, -Lp]])).real
    return gp_energy(V0, Np) + 0.5 * (om[om > 1e-9].sum() - np.trace(Lp)) / Np


R = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_several_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, E/N, err, trial (0 original, 1 final)


def dmc(N):
    rows = {}
    for r in R[(R[:, 0] == N) & (R[:, 1] >= VMIN)]:
        if r[1] not in rows or r[4] == 1:                               # final trial where present
            rows[r[1]] = r
    return np.array([rows[V] for V in sorted(rows)])


def draw(a, N, V, D, ms):
    a.plot(V, np.pi ** 2 * mathieu_a(0, np.abs(V) / (8 * np.pi ** 2)), "-", color=C_N2, lw=2, zorder=2)      # exact N = 2 (Mathieu)
    a.plot(V, [gp_energy(v, np.inf) for v in V], "-", color=C_INF, lw=2, zorder=2)         # GP, N -> infinity
    a.plot(V, [ground(N, v)[0] / N for v in V], "-", color=C_LMG, lw=3, zorder=3)
    a.plot(V, [gp_energy(v, N) for v in V], "--", color=C_GP, lw=3, zorder=3)
    a.plot(V, [bogoliubov_energy(v, N) for v in V], "-.", color=C_BOG, lw=3, zorder=3)
    a.errorbar(D[:, 1], D[:, 2], yerr=D[:, 3], fmt="o", color="0.25", mec="k", ms=ms, capsize=3, zorder=4)
    a.axvline(-WR * N / (N - 1), color="0.4", ls=":", lw=2)


fig, axs = plt.subplots(2, 2, figsize=(24, 17), sharex=True)
for a, N in zip(axs.flat, SIZES):
    D = dmc(N)
    draw(a, N, np.linspace(VMIN, 0, 251), D, 9)
    ai = a.inset_axes([0.42, 0.07, 0.55, 0.52])
    Z = D[(D[:, 1] >= ZOOM_V[0]) & (D[:, 1] <= ZOOM_V[1])]
    draw(ai, N, np.linspace(*ZOOM_V, 241), Z, 7)
    lo = min(Z[:, 2].min(), ground(N, ZOOM_V[0])[0] / N, bogoliubov_energy(ZOOM_V[0], N))
    ai.set_xlim(*ZOOM_V)
    ai.set_ylim(lo - 0.05 * abs(lo), 0.02 * abs(lo))
    ai.set_xticks([-26, -22, -18, -14])
    ai.tick_params(labelsize=20)
    ai.grid(True, ls="--", alpha=0.5)
    ai.set_facecolor("white")
    ai.set_zorder(10)
    a.indicate_inset_zoom(ai, edgecolor="0.3")
    a.set_xlim(VMIN - 1, 0.5)
    a.set_title(fr"$N={N}$")
    a.grid(True, ls="--", alpha=0.5)
for a in axs[1]:
    a.set_xlabel(r"$V_0$")
for a in axs[:, 0]:
    a.set_ylabel(r"$E/N$")

h = [Line2D([], [], marker="o", color="0.25", mec="k", ls="", ms=9), Line2D([], [], color=C_LMG, lw=3),
     Line2D([], [], color=C_GP, ls="--", lw=3), Line2D([], [], color=C_BOG, ls="-.", lw=3), Line2D([], [], color="0.4", ls=":", lw=2),
     Line2D([], [], color=C_N2, lw=2), Line2D([], [], color=C_INF, lw=2)]
lab = ["DMC", "two-mode (LMG)", "Hartree", "Hartree + Bogoliubov", r"Hartree threshold $2\pi^2N/(N-1)$",
       r"exact $N=2$ (Mathieu)", r"GP, $N\to\infty$"]
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.2)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "energy_theories.pdf"), bbox_inches="tight")
fig.savefig(os.path.join("final_imag", "energy_theories.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/energy_theories.pdf and .png")
for N in SIZES:
    D = dmc(N)
    for V in (-15.0, -20.0, -22.0, -25.0, -30.0, -40.0, -50.0):
        r = D[D[:, 1] == V]
        if len(r):
            print(f"N={N:3d} V0={V:6.0f}  DMC {r[0, 2]:9.4f}  LMG {ground(N, V)[0] / N:9.4f}  Hartree {gp_energy(V, N):9.4f}  "
                  f"H+Bog {bogoliubov_energy(V, N):9.4f}")
