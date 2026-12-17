"""
Poster figures for the exact two-body problem (N = 2, Mathieu solution, python/exact_N2.py). Same page size and style as the other narrow poster
figures (12 x 11 figure, fixed crop 11.01 x 9.82 in, poster background outside the axes), so two of them side by side come out equally tall.

  psi2_N2_poster.pdf               |Psi(x1, x2)|^2 on one lambda x lambda cell at V0 = -10, -40, -100, -200 (2 x 2), one shared colour scale,
                                   normalised to 1 over the cell (uniform = 1, units lambda^-2). Weight builds up on the diagonals x1 = x2 and
                                   x1 = x2 +- lambda: both atoms in the same kind of well.
  energy_N2_expansions_poster.pdf  E/N = pi^2 a_0(q), q = V0 / 8 pi^2, against the small-q series up to q^8 [DLMF 28.6.1] and the large-|q|
                                   expansion -2|q| + 2 sqrt|q| - 1/4 - 1/(32 sqrt|q|) [DLMF 28.8.1]. Exact line drawn underneath
                                   the two approximations.

Usage (from the repository root, after python/exact_N2.py):  python python/plots/plot_N2_poster.py [preview_prefix]
Output: final_imag/psi2_N2_poster.pdf, final_imag/energy_N2_expansions_poster.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.special import mathieu_a

POSTER_BG = "#DCECED"                                               # LaTeX figtitle!15!white, figtitle = #177E89
POSTER_BBOX = Bbox.from_bounds(-0.11, -0.04, 11.01, 9.82)          # as in plot_quantum_depletion.py / plot_lambda_vs_V0.py
FIG = (12, 11)
COLOR_N2 = plt.cm.jet(0.0)                                          # colour of N = 2 in the other figures
PI2 = np.pi ** 2
QC = 1.4688
GREEN = "#5ec962"                                                   # light green, readable on top of the navy exact line

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 38,
    "axes.labelsize": 42,
    "xtick.labelsize": 34,
    "ytick.labelsize": 34,
    "legend.fontsize": 30,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
    "figure.facecolor": POSTER_BG,
    "axes.facecolor": "white",
    "savefig.facecolor": POSTER_BG,
    "legend.facecolor": "white",
})
prefix = sys.argv[1] if len(sys.argv) > 1 else None
os.makedirs("final_imag", exist_ok=True)


def save(fig, name):
    fig.savefig(os.path.join("final_imag", name + ".pdf"), bbox_inches=POSTER_BBOX)
    if prefix:
        fig.savefig(f"{prefix}_{name}.png", bbox_inches=POSTER_BBOX, dpi=40)
    plt.close(fig)


def inch_axes(fig, x0, y0, w, h):
    """axes placed in inches (figure FIG)."""
    return fig.add_axes([x0 / FIG[0], y0 / FIG[1], w / FIG[0], h / FIG[1]])


# ---- |Psi|^2 maps --------------------------------------------------------------------------------------------------------
W = np.load(os.path.join("numpy_arrays_GP", "exact_N2_wavefunctions.npz"))
x = W["x"]
dx = x[1] - x[0]
ext = (x[0], x[-1] + dx, x[0], x[-1] + dx)
VS = (-10, -40, -100, -200)
P = {v: W[f"V{v:g}_Psi"] ** 2 for v in VS}
P = {v: p / (p.sum() * dx * dx) for v, p in P.items()}                 # integral over one lambda x lambda cell = 1
vmax = max(p.max() for p in P.values())

fig = plt.figure(figsize=FIG)
S, L, B, HG, VG = 3.6, 1.5, 1.1, 0.3, 0.75                          # map size, left, bottom, gaps (inches); titles stay inside the crop
for k, v in enumerate(VS):
    r, c = divmod(k, 2)
    a = inch_axes(fig, L + c * (S + HG), B + (1 - r) * (S + VG), S, S)
    im = a.imshow(P[v].T, origin="lower", extent=ext, cmap="plasma", vmin=0, vmax=vmax, aspect="equal", interpolation="bilinear")
    a.set_title(fr"$V_0={v}\,\varepsilon$", fontsize=34, pad=10)
    a.set_xticks([0, 0.5])
    a.set_yticks([0, 0.5])
    a.tick_params(labelsize=30)
    if r == 1:
        a.set_xlabel(r"$x_1/\lambda$", fontsize=36)
    else:
        a.set_xticklabels([])
    if c == 0:
        a.set_ylabel(r"$x_2/\lambda$", fontsize=36)
    else:
        a.set_yticklabels([])
cax = inch_axes(fig, L + 2 * S + HG + 0.3, B, 0.32, 2 * S + VG)
cb = fig.colorbar(im, cax=cax)
cb.ax.tick_params(labelsize=30)
cb.set_label(r"$|\Psi(x_1,x_2)|^2\ [\lambda^{-2}]$", fontsize=36)
save(fig, "psi2_N2_poster")

# ---- E/N: exact against the expansions -----------------------------------------------------------------------------------
V = -np.linspace(0, 205, 820)
A = np.abs(V) / (8 * PI2)
H = np.sqrt(np.where(A > 0, A, np.nan))
E = PI2 * mathieu_a(0, A)
Es = PI2 * (-A ** 2 / 2 + 7 * A ** 4 / 128 - 29 * A ** 6 / 2304 + 68687 * A ** 8 / 18874368)
El = PI2 * (-2 * A + 2 * H - 0.25 - 1 / (32 * H))

fig, ax = plt.subplots(figsize=FIG)
ax.plot(V, E, "-", color=COLOR_N2, lw=5, zorder=2)                  # exact underneath, approximations on top
ax.plot(V, Es, "--", color="#d1495b", lw=3.5, zorder=4)
k = A > 0.3
ax.plot(V[k], El[k], "--", color=GREEN, lw=3.5, zorder=5)
ax.set_xlim(-205, 0)
ax.set_ylim(-24, 1)
ax.set_xticks([-200, -150, -100, -50, 0])
ax.set_xlabel(r"$V_0/\varepsilon$")
ax.set_ylabel(r"$E/N\,[\varepsilon]$")
ax.grid(True, ls="--", alpha=0.6)
h = [Line2D([], [], color=COLOR_N2, lw=5), Line2D([], [], color="#d1495b", ls="--", lw=3.5), Line2D([], [], color=GREEN, ls="--", lw=3.5)]
lab = [r"exact, $\pi^2 a_0(q)$", r"small $q$, up to $q^8$", r"large $|q|$, up to $|q|^{-1/2}$"]
ax.legend(h, lab, loc="lower right", fontsize=28, framealpha=0.95, handlelength=1.6, handletextpad=0.5, labelspacing=0.3)
save(fig, "energy_N2_expansions_poster")
print("Saved final_imag/psi2_N2_poster.pdf, final_imag/energy_N2_expansions_poster.pdf")
