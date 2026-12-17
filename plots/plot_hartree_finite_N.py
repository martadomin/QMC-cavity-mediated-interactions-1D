"""
Finite-N Hartree (single-orbital mean field, all atoms in one orbital phi) against DMC at three sizes, one panel each.

With g = 0 the Hartree ansatz Psi = prod_i phi(x_i) gives the GP functional with the pair count N(N-1)/2, i.e. V0 -> V0 (N-1)/N
(python/dmc_gp_delta.gp_energy(V0, N)); its threshold moves to |V0|_c(N) = 2 pi^2 N/(N-1). Also shown: GP at N -> infinity, Hartree +
Bogoliubov zero-point energy (bogoliubov_energy from plot_energy_several_N.py, same formula), and the DMC energies (final-setting cat and
single-branch runs, read directly so that the deep runs are included).

Usage (from the repository root, after python/plots/plot_energy_several_N.py):  python python/plots/plot_hartree_finite_N.py [preview.png]
Output: final_imag/hartree_finite_N.png
"""

import glob
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gp import gp_energy, _ground, EPSK, NMAX  # noqa: E402

plt.rcParams.update({
    "axes.titlesize": 36,  # was set as a side effect of importing analysis/dmc_gp_delta.py
    "font.family": "serif",
    "font.size": 34,
    "axes.labelsize": 34,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 25,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

VC_INF = 2 * np.pi ** 2
SIZES = (5, 20, 50, 500)                                               # N = 500: mean field only (no DMC run at that size)
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_energy_several_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
COLORS[20] = "#2a9d3a"                                                  # darker green than jet's (too bright on white)
COLORS[500] = "#6a3d9a"                                                 # purple, outside the jet family
XLIMS = {5: (-80, -5), 20: (-45, -5), 50: (-45, -5), 500: (-45, -5)}                # V0 range per panel
ZOOM_X, ZOOM_Y = (-30, -14), (-1.0, 0.05)                             # threshold zoom, the same in all insets (compare the gap to DMC)

_n = np.arange(-NMAX, NMAX + 1)
_COS = 0.5 * (np.eye(len(_n), k=1) + np.eye(len(_n), k=-1))


def bogoliubov_energy(V0, Np):
    """E/N of Hartree + Bogoliubov zero-point energy at finite N (copy of plot_energy_several_N.bogoliubov_energy)."""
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


def lmg_energy(V0, Np):
    """E/N of the exact ground state of the two-mode (LMG) truncation: phi_0 = 1, phi_1 = sqrt2 cos(2 pi x).
    H = 2 pi^2 n_1 + V0/(2N) (C^2 - N/2), C = (a0+ a1 + a1+ a0)/sqrt2 = sqrt2 J_x, i.e. 2 pi^2 (J_z + N/2) + (V0/N) J_x^2 - V0/4.
    Basis |n_1 = k>, k even (Z2-even sector, where the ground state lives); C^2 is tridiagonal in k -> k +- 2.
    Same Hamiltonian as python/exact_diag_cell.Cell(N, M=2) (agrees to 1e-10)."""
    k = np.arange(0, Np + 1, 2).astype(float)
    up = lambda q: np.sqrt((Np - q) * (q + 1))                          # <q+1| a1+ a0 |q>
    d = (up(k) ** 2 + up(k - 1) ** 2 * (k > 0)) / 2                     # <k| C^2 |k>
    o = up(k[:-1]) * up(k[:-1] + 1) / 2                                 # <k+2| C^2 |k>
    f = V0 / (2 * Np)
    H = np.diag(2 * np.pi ** 2 * k + f * (d - Np / 2)) + np.diag(f * o, 1) + np.diag(f * o, -1)
    return np.linalg.eigvalsh(H)[0] / Np


def final_runs(Np):
    """rows (N, V0, E/N, err/N) of the finished cat and single-branch runs with the final settings (as plot_energy_several_N.final_runs)."""
    out = {}
    for base in ("numpy_arrays_DMC_cat", "numpy_arrays_DMC_branch"):
        for f in glob.glob(os.path.join(base, "constant_density_1.0", "energy", "V0=*", f"energy_1200_0.0010_{Np}_8000_*_IS.npy")):
            m = re.match(rf"energy_1200_0\.0010_{Np}_8000_(-[\d.]+)_", os.path.basename(f))
            e = np.load(f)
            out[round(float(m[1]) * Np * 2) / 2] = (e[0] / Np, e[1] / Np)
    return [(Np, v, e, err) for v, (e, err) in sorted(out.items())]


D = np.array([r for Np in SIZES for r in final_runs(Np)])
fig, axes = plt.subplots(1, len(SIZES), figsize=(10 * len(SIZES), 10.5))
for a, Np in zip(axes, SIZES):
    XLIM = XLIMS[Np]
    V = np.linspace(*XLIM, 600)
    Einf = np.array([gp_energy(v, np.inf) for v in V])
    col = COLORS[Np]
    EH = np.array([gp_energy(v, Np) for v in V])
    EB = np.array([bogoliubov_energy(v, Np) for v in V])
    EL = np.array([lmg_energy(v, Np) for v in V])
    S = D[(D[:, 0] == Np) & (D[:, 1] >= XLIM[0]) & (D[:, 1] <= XLIM[1])]

    def draw(ax, k=1.0):
        ax.plot(V, Einf, "k-", lw=3.5 * k, zorder=3)
        ax.plot(V, EH, "-", color=col, lw=3.5 * k, zorder=3)
        ax.plot(V, EB, "--", color=col, lw=2.6 * k, zorder=3)
        ax.plot(V, EL, "-.", color="0.35", lw=2.6 * k, zorder=3)
        ax.errorbar(S[:, 1], S[:, 2], yerr=S[:, 3], fmt="o", color=col, mec="k", mew=1.2 * k, ms=11 * k, capsize=3 * k, zorder=4)
        ax.grid(True, ls="--", alpha=0.6)

    draw(a)
    a.set_title(fr"$N={Np}$")
    a.set_xlim(*XLIM)
    a.set_xlabel(r"$V_0/\varepsilon$")
    a.set_ylim(None, 0.03 * -a.get_ylim()[0])

    # inset: zoom on the threshold region (lower right of each panel is empty)
    ins = a.inset_axes([0.5, 0.06, 0.46, 0.46])
    draw(ins, k=0.7)
    ins.set_xlim(*ZOOM_X)
    ins.set_ylim(*ZOOM_Y)
    ins.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ins.tick_params(labelsize=22)
    a.indicate_inset_zoom(ins, edgecolor="0.25", lw=1.8)
axes[0].set_ylabel(r"$E/N\,[\varepsilon]$")

h = [Line2D([], [], color="k", lw=3.5), Line2D([], [], color="0.3", lw=3.5), Line2D([], [], color="0.3", ls="--", lw=2.6),
     Line2D([], [], color="0.35", ls="-.", lw=2.6), Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=11)]
lab = [r"GP, $N\to\infty$", r"Hartree, finite $N$", "Hartree + Bogoliubov", "LMG (two-mode exact)", "DMC"]
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=28, frameon=False, columnspacing=2.0)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "hartree_finite_N.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/hartree_finite_N.png")
