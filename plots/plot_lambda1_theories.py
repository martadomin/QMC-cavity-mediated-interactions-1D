"""
lambda_1/N against V0, one panel per N: DMC against three theories, to see where each one fails.

  LMG (solid):           exact two-mode ground state, lambda_1 = <n_1> (python/lmg_two_mode.py).
  Hartree (dashed):      cat of the two self-consistent single-branch Hartree (finite-N GP) orbitals chi_A, chi_B(x) = chi_A(x + 1/2) (V0 -> V0 (N-1)/N, as in
                         python/dmc_gp_delta.gp_energy): lambda_1/N = (1 - s)/2, s = <chi_A|chi_B>. Zero below the GP threshold 2 pi^2 N/(N-1).
  GP + Bogoliubov (dot-dashed): branch matrix rho_A = (N - N')|chi_A><chi_A| + rho_dep, rho_dep = sum_k v_k v_k^T from the Bogoliubov-de Gennes
                         equations around chi_A (same equations as python/bogoliubov_depletion.bogoliubov, for general N). The cat matrix
                         (rho_A + T rho_A T)/2, T = half-period shift = (-1)^n on plane wave n, has the odd block of rho_A, so lambda_1 = top
                         eigenvalue of the odd-n block of rho_A. Without depletion this is N (1 - s)/2; below threshold it is the depletion of
                         the soft cos(2 pi x) mode. Diverges at the GP threshold (soft mode).
  DMC (dots):            lambda_1 of the extrapolated OBDM (numpy_arrays_OBDM/obdm_eigs_vs_N.csv, estimator 2; cat runs for V0 > -29, branch runs
                         rebuilt into the cat for V0 <= -29), error bar = noise of one mode occupation.
Log y axis, so the threshold region (lambda_1/N ~ 1e-3 - 1e-2) and the deep phase (-> 1/2) are both visible.

Usage (from the repository root):  python python/plots/plot_lambda1_theories.py [preview.png]
Output: final_imag/lambda1_theories.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.two_mode import lmg_ground as ground, WR  # noqa: E402
from common.gp import _ground, NMAX, EPSK  # noqa: E402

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
VMIN = -100.0
BRANCH_FROM = -29.0
YLIM = (1e-3, 0.7)
n = np.arange(-NMAX, NMAX + 1)
M = len(n)
COS = 0.5 * (np.eye(M, k=1) + np.eye(M, k=-1))                          # cos(2 pi x) in the plane-wave basis
ODD = n % 2 != 0
C_LMG, C_GP, C_BOG = "#1f77b4", "#d62728", "#2ca02c"


def gp_branch(V0, R):
    f = lambda A: A - V0 * R * _ground(A)[1]
    lo, hi = V0 * R, -1e-8
    A = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14) if V0 < 0 and f(lo) * f(hi) < 0 else 0.0
    h = np.diag(EPSK * n.astype(float) ** 2) + A * COS
    w, v = np.linalg.eigh(h)
    return v[:, 0] * np.sign(v[NMAX, 0]), w[0], h


def theories(V0, N):
    """(GP lambda_1/N, GP + Bogoliubov lambda_1/N)."""
    R = (N - 1) / N
    c, mu, h = gp_branch(V0, R)
    gp = np.sum(c[ODD] ** 2)                                           # (1 - s)/2
    Q = np.eye(M) - np.outer(c, c)
    g = COS @ c
    X = V0 * R * np.outer(g, g)
    Lp = Q @ (h - mu * np.eye(M) + X) @ Q
    Xp = Q @ X @ Q
    w, V = np.linalg.eig(np.block([[Lp, Xp], [-Xp, -Lp]]))
    w, V = w.real, V.real
    rho = np.zeros((M, M))
    for k in np.where(w > 1e-7)[0]:
        u, v = V[:M, k], V[M:, k]
        nrm = u @ u - v @ v
        if nrm > 1e-12:
            rho += np.outer(v, v) / nrm
    rho_A = (N - np.trace(rho)) * np.outer(c, c) + rho
    bog = np.linalg.eigvalsh(rho_A[np.ix_(ODD, ODD)])[-1] / N
    return gp, bog


O = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, trial (0 cat, 1 branch), estimator (0 VMC, 1 mixed, 2 extrap), lambda0, lambda1, noise, closure
O = O[O[:, 3] == 2]


def dmc_lambda1(N):
    rows = {}
    for r in O[(O[:, 0] == N) & (O[:, 1] >= VMIN)]:
        if r[1] not in rows or r[2] == (1 if r[1] <= BRANCH_FROM else 0):
            rows[r[1]] = r
    return np.array([rows[V] for V in sorted(rows)])


fig, axs = plt.subplots(2, 2, figsize=(24, 17), sharex=True, sharey=True)
for a, N in zip(axs.flat, SIZES):
    VC = WR * N / (N - 1)                                              # GP threshold at this N
    Vg = np.concatenate([np.linspace(VMIN, -VC * 1.002, 300), np.linspace(-VC * 0.998, -1, 200)])
    T = np.array([theories(v, N) for v in Vg])
    above = Vg < -VC
    a.plot(Vg, [ground(N, v)[2] / N for v in Vg], "-", color=C_LMG, lw=3, zorder=3)
    a.plot(Vg[above], T[above, 0], "--", color=C_GP, lw=3, zorder=3)
    for part in (above, ~above):                                       # no line across the divergence
        a.plot(Vg[part], T[part, 1], "-.", color=C_BOG, lw=3, zorder=3)
    D = dmc_lambda1(N)
    a.errorbar(D[:, 1], D[:, 5] / N, yerr=D[:, 6] / N, fmt="o", color="0.25", mec="k", ms=9, capsize=3, zorder=4)
    a.axvline(-VC, color="0.4", ls=":", lw=2)
    a.axhline(0.5, color="0.6", ls="-", lw=1)
    a.set_yscale("log")
    a.set_ylim(*YLIM)
    a.set_xlim(VMIN - 2, 0)
    a.set_title(fr"$N={N}$")
    a.grid(True, ls="--", alpha=0.5, which="major")
for a in axs[1]:
    a.set_xlabel(r"$V_0$")
for a in axs[:, 0]:
    a.set_ylabel(r"$\lambda_1/N$")

h = [Line2D([], [], marker="o", color="0.25", mec="k", ls="", ms=9), Line2D([], [], color=C_LMG, lw=3),
     Line2D([], [], color=C_GP, ls="--", lw=3), Line2D([], [], color=C_BOG, ls="-.", lw=3), Line2D([], [], color="0.4", ls=":", lw=2)]
lab = ["DMC", "two-mode (LMG)", r"Hartree branches, $(1-s)/2$", "Hartree + Bogoliubov", r"Hartree threshold $2\pi^2N/(N-1)$"]
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.2)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lambda1_theories.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/lambda1_theories.pdf")
for N in SIZES:
    D = dmc_lambda1(N)
    for V in (-15.0, -20.0, -25.0, -30.0, -50.0, -100.0):
        r = D[D[:, 1] == V]
        if len(r):
            gp, bog = theories(V, N)
            print(f"N={N:3d} V0={V:6.0f}  DMC {r[0, 5] / N:.4f}  LMG {ground(N, V)[2] / N:.4f}  GP {gp:.4f}  GP+Bog {bog:.4f}")
