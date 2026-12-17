"""
Three-mode energy per particle against DMC, several N.

Three-mode truncation psi(x) = phi_0 c_0 + phi_1 c_1 + phi_2 c_2, phi_0 = 1, phi_1 = sqrt2 cos(2 pi x), phi_2 = sqrt2 cos(4 pi x), omega_R = 2 pi^2:
  H_3 = omega_R (n_1 + 4 n_2) + V0/(2N) [C^2 - N/2 - n_1/4 + n_2/4 - (c_0^+ c_2 + h.c.)/(2 sqrt2)],
  C = (c_0^+ c_1 + h.c.)/sqrt2 + (c_1^+ c_2 + h.c.)/2,
i.e. the subtracted one-body term is sum_i (P cos P)^2_i (P = projector on the three modes), the exact projection of the pair interaction.
Diagonalised exactly with python/exact_diag_cell.Cell(N, 3) (cat sector, same zero of energy as DMC).
Solid lines: three-mode; thin dashed lines: two-mode (LMG, python/lmg_two_mode.py) for reference; dots: DMC (final trial where present,
else the original trial), numpy_arrays_GP/energy_vs_V0_several_N.csv.

Range V0 >= VMIN = -50. Inset: zoom on the threshold region ZOOM_V.

Usage (from the repository root, after python/plots/plot_energy_several_N.py):  python python/plots/plot_three_mode_vs_dmc.py [preview.png]
Output: final_imag/three_mode_vs_dmc.pdf, final_imag/three_mode_vs_dmc.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell  # noqa: E402
from common.two_mode import lmg_ground as lmg, WR  # noqa: E402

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
VMIN = -50.0
ZOOM_V = (-30.0, -14.0)                                                # V0 window of the inset (threshold region)
COLORS = {N: plt.cm.viridis(i / (len(SIZES) - 1)) for i, N in enumerate(SIZES)}


def three_mode(N, V):
    """E/N of Cell(N, 3) on the grid V (swept from 0 down, warm-started Lanczos)."""
    cell, out = Cell(N, 3), {}
    for v in sorted(V, reverse=True):
        out[v] = cell.ground(v) / N
    return np.array([out[v] for v in V])


R = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_several_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, E/N, err, trial (0 original, 1 final)

fig, ax = plt.subplots(figsize=(16, 11.5))
Vg = np.linspace(VMIN, 0, 201)
Vz = np.linspace(*ZOOM_V, 161)
ai = ax.inset_axes([0.44, 0.08, 0.53, 0.50])                            # zoom on the threshold region
zlo = 0.0
for N in SIZES:
    c = COLORS[N]
    S = R[R[:, 0] == N]
    keep = [r for r in S if r[4] == 1 or not np.any((S[:, 1] == r[1]) & (S[:, 4] == 1))]   # final trial where present
    S = np.array(sorted(keep, key=lambda r: r[1]))
    S = S[S[:, 1] >= VMIN]
    V = Vg[Vg >= S[:, 1].min()]
    ax.plot(V, three_mode(N, V), "-", color=c, lw=2.8, zorder=3)
    ax.plot(V, [lmg(N, v)[0] / N for v in V], "--", color=c, lw=1.6, alpha=0.8, zorder=2)
    ax.errorbar(S[:, 1], S[:, 2], yerr=S[:, 3], fmt="o", color=c, mec="k", mew=1.2, ms=10, capsize=3, zorder=4)
    Ez = three_mode(N, Vz)
    ai.plot(Vz, Ez, "-", color=c, lw=2.4, zorder=3)
    ai.plot(Vz, [lmg(N, v)[0] / N for v in Vz], "--", color=c, lw=1.4, alpha=0.8, zorder=2)
    Z = S[(S[:, 1] >= ZOOM_V[0]) & (S[:, 1] <= ZOOM_V[1])]
    ai.errorbar(Z[:, 1], Z[:, 2], yerr=Z[:, 3], fmt="o", color=c, mec="k", mew=1.0, ms=8, capsize=2, zorder=4)
    zlo = min(zlo, Ez.min(), Z[:, 2].min() if len(Z) else 0.0)
    for v0 in (-20.0, -25.0, -30.0, -40.0, -50.0):
        r = S[S[:, 1] == v0]
        if len(r):
            print(f"N={N:3d} V0={v0:5.0f}  DMC {r[0, 2]:9.5f} +- {r[0, 3]:.5f}  three-mode {three_mode(N, [v0])[0]:9.5f}  "
                  f"LMG {lmg(N, v0)[0] / N:9.5f}")
ai.set_xlim(*ZOOM_V)
ai.set_ylim(1.08 * zlo, 0.02)
ai.axvline(-WR, color="0.4", ls=":", lw=2)
ai.tick_params(labelsize=22)
ai.set_xticks([-30, -25, -20, -15])
ai.grid(True, ls="--", alpha=0.5)
ai.set_facecolor("white")
ai.set_zorder(10)
ax.indicate_inset_zoom(ai, edgecolor="0.3")
ax.axvline(-WR, color="0.4", ls=":", lw=2)
ax.set_xlabel(r"$V_0$")
ax.set_xlim(VMIN - 1.5, 0.5)
ax.grid(True, ls="--", alpha=0.5)
ax.set_ylabel(r"$E/N$")

h = [Line2D([], [], color=COLORS[N], lw=4) for N in SIZES]
lab = [fr"$N={N}$" for N in SIZES]
h += [Line2D([], [], color="0.3", lw=2.8), Line2D([], [], color="0.3", ls="--", lw=1.6),
      Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="", ms=10)]
lab += ["three-mode, exact", "two-mode (LMG)", "DMC"]                  # 3 x 3 legend; dotted line: V0 = -2 pi^2 (in the caption)
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.5)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "three_mode_vs_dmc.pdf"), bbox_inches="tight")
fig.savefig(os.path.join("final_imag", "three_mode_vs_dmc.png"), bbox_inches="tight", dpi=200)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/three_mode_vs_dmc.pdf and .png")
