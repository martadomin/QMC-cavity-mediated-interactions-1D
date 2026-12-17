"""
Two-mode (LMG) energy per particle against DMC, several N.

Two-mode truncation psi(x) = phi_0 c_0 + phi_1 c_1, phi_0 = 1/sqrt(N), phi_1 = sqrt(2/N) cos(2 pi x), omega_R = 2 pi^2:
  H_2 = omega_R n_1 + V0/(2N) [C^2 - N/2],   C = sqrt2 J_x,  n_1 = J_z + N/2
diagonalised exactly in the (N+1)-dimensional basis |n_1> (all terms kept, same zero of energy as DMC). Lines: LMG ground state;
dots: DMC (final trial where present, else the original trial), from numpy_arrays_GP/energy_vs_V0_several_N.csv.

Range V0 >= VMIN = -50. Inset: zoom on the threshold region ZOOM_V.

Usage (from the repository root, after python/plots/plot_energy_several_N.py):  python python/plots/plot_lmg_vs_dmc.py [preview.png]
Output: final_imag/lmg_vs_dmc.pdf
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

WR = 2 * np.pi ** 2
SIZES = (2, 5, 10, 20, 50)
VMIN = -50.0
ZOOM_V = (-30.0, -14.0)                                                # V0 window of the inset (threshold region)
COLORS = {N: plt.cm.viridis(i / (len(SIZES) - 1)) for i, N in enumerate(SIZES)}


def lmg_ground(N, V0):
    """Ground-state energy of H_2 (all terms) in the basis n_1 = 0..N."""
    n = np.arange(N + 1)
    a = 0.5 * np.sqrt((n[:-1] + 1) * (N - n[:-1]))                    # <n+1|J_x|n>
    Jx = np.diag(a, 1) + np.diag(a, -1)
    H = np.diag(WR * n - V0 / 4.0) + V0 / N * Jx @ Jx   # V0/(2N) C^2 = V0/N J_x^2
    return np.linalg.eigvalsh(H)[0]


R = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_several_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, E/N, err, trial (0 original, 1 final)

fig, ax = plt.subplots(figsize=(16, 11.5))
Vg = np.linspace(VMIN, 0, 201)
ai = ax.inset_axes([0.44, 0.08, 0.53, 0.50])                            # zoom on the threshold region
zlo = 0.0
for N in SIZES:
    c = COLORS[N]
    S = R[R[:, 0] == N]
    keep = [r for r in S if r[4] == 1 or not np.any((S[:, 1] == r[1]) & (S[:, 4] == 1))]   # final trial where present
    S = np.array(sorted(keep, key=lambda r: r[1]))
    S = S[S[:, 1] >= VMIN]
    Vmin = S[:, 1].min()
    V = Vg[Vg >= Vmin]
    ax.plot(V, [lmg_ground(N, v) / N for v in V], "-", color=c, lw=2.5, zorder=2)
    ax.errorbar(S[:, 1], S[:, 2], yerr=S[:, 3], fmt="o", color=c, mec="k", mew=1.2, ms=10, capsize=3, zorder=4)
    Vz = np.linspace(*ZOOM_V, 161)
    Ez = np.array([lmg_ground(N, v) / N for v in Vz])
    ai.plot(Vz, Ez, "-", color=c, lw=2.2, zorder=2)
    Z = S[(S[:, 1] >= ZOOM_V[0]) & (S[:, 1] <= ZOOM_V[1])]
    ai.errorbar(Z[:, 1], Z[:, 2], yerr=Z[:, 3], fmt="o", color=c, mec="k", mew=1.0, ms=8, capsize=2, zorder=4)
    zlo = min(zlo, Ez.min(), Z[:, 2].min() if len(Z) else 0.0)
ai.set_xlim(*ZOOM_V)
ai.set_ylim(1.08 * zlo, 0.02)
ai.axvline(-WR, color="0.4", ls=":", lw=2)
ai.tick_params(labelsize=22)
ai.set_xticks([-30, -25, -20, -15])
ai.grid(True, ls="--", alpha=0.5)
ax.indicate_inset_zoom(ai, edgecolor="0.3")
for a in (ax,):
    a.axvline(-WR, color="0.4", ls=":", lw=2)
    a.set_xlabel(r"$V_0$")
    a.set_xlim(VMIN - 1.5, 0.5)
    a.grid(True, ls="--", alpha=0.5)
ax.set_ylabel(r"$E/N$")

h = [Line2D([], [], color=COLORS[N], lw=4) for N in SIZES]
lab = [fr"$N={N}$" for N in SIZES]
h += [Line2D([], [], color="0.3", lw=2.5), Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="", ms=10),
      Line2D([], [], color="0.4", ls=":", lw=2)]
lab += ["two-mode (LMG), exact", "DMC", r"$V_0=-2\pi^2$"]
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.5)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lmg_vs_dmc.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/lmg_vs_dmc.pdf")
