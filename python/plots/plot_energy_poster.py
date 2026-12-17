"""
Poster versions of energy_vs_V0_several_N.pdf: same data, curves and colours (DMC, exact N = 2, GP N -> infinity, GP + Bogoliubov at finite N >= 10),
single panel, larger type, legend outside on the right. DMC: final trials only (the original-trial points are left out).

  energy_poster_zoom.pdf          the threshold zoom only
  energy_poster_full_inset.pdf    full range, zoom as an inset (zoomed region marked)
  energy_poster_zoom_inset.pdf    zoom, full range as an inset (zoomed region marked)

Usage (from the repository root, after python/plots/plot_energy_several_N.py):  python python/plots/plot_energy_poster.py [preview_prefix]
Output: the three PDFs above in final_imag/
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

POSTER_BG = "#DCECED"                                               # LaTeX figtitle!15!white, figtitle = #177E89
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

VC_INF = 2 * np.pi ** 2
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_energy_several_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
FULL = dict(xlim=(-52, 0), ylim=(-6.3, 0.3))
ZOOM = dict(xlim=(-31, -8), ylim=(-1.0, 0.05))
POSTER_W = 13.5                                                    # figure width (inches; height 11), legend outside adds to it

D = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_several_N.csv"), delimiter=",", skiprows=1)
D = D[D[:, 4] == 1]                                                   # final trials only (original-trial points left out)
with open(os.path.join("numpy_arrays_GP", "energy_vs_V0_theory.csv")) as fh:
    head = fh.readline().strip().split(",")
T = np.loadtxt(os.path.join("numpy_arrays_GP", "energy_vs_V0_theory.csv"), delimiter=",", skiprows=1)
Vd, Eg, E2 = T[:, 0], T[:, 1], T[:, 2]
EB = {int(h[len("bogoliubov_N"):]): T[:, i] for i, h in enumerate(head) if h.startswith("bogoliubov_N")}


def draw(a, inset=False):
    """All curves and points on axes a; thinner and smaller in an inset."""
    k = 0.6 if inset else 1.0
    a.axvline(-VC_INF, color="0.4", ls="--", lw=2.5 * k)
    a.plot(Vd, E2, "-", color=COLORS[2], lw=3 * k, zorder=2)
    a.plot(Vd, Eg, "k-", lw=4.5 * k, zorder=3)
    for Np, Eb in EB.items():
        a.plot(Vd, Eb, "--", color=COLORS[Np], lw=2.4 * k, zorder=2)
    for Np in np.unique(D[:, 0]).astype(int):
        S = D[D[:, 0] == Np]
        if Np != 2:                                                      # N = 2 has its exact line
            a.plot(S[:, 1], S[:, 2], "-", color=COLORS[Np], lw=2.6 * k, zorder=2)
        for final, face in ((1, COLORS[Np]), (0, "white")):
            P = S[S[:, 4] == final]
            if len(P):
                a.errorbar(P[:, 1], P[:, 2], yerr=P[:, 3], fmt="o", color=COLORS[Np], mfc=face, mec="k", mew=1.3 * k,
                           ms=12 * k, capsize=3 * k, zorder=4)
    a.grid(True, ls="--", alpha=0.6)


def legend(fig, ax):
    h = [Line2D([], [], color="k", lw=4.5), Line2D([], [], color="0.4", ls="--", lw=2.5),
         Line2D([], [], color=COLORS[40], ls="--", lw=2.6),
         Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=13)]
    lab = [r"GP, $N\to\infty$", r"$|V_0|_c=2\pi^2$", r"MF + Bogoliubov", "DMC"]
    shown = [Np for Np in ALL_SIZES if Np in D[:, 0]]
    h += [Line2D([], [], color=COLORS[Np], lw=5) for Np in shown]
    lab += [fr"$N={Np}$" for Np in shown]
    ax.legend(h, lab, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, handlelength=1.6, handletextpad=0.5, labelspacing=0.35)


def labels(a):
    a.set_xlabel(r"$V_0/\varepsilon$")
    a.set_ylabel(r"$E/N\,[\varepsilon]$")


def frame(a, box):
    a.set_xlim(*box["xlim"])
    a.set_ylim(*box["ylim"])


def save(fig, name, prefix):
    fig.savefig(os.path.join("final_imag", name + ".pdf"), bbox_inches="tight")
    if prefix:
        fig.savefig(f"{prefix}_{name}.png", bbox_inches="tight", dpi=40)
    plt.close(fig)


prefix = sys.argv[1] if len(sys.argv) > 1 else None
os.makedirs("final_imag", exist_ok=True)

# 1. zoom only
fig, ax = plt.subplots(figsize=(POSTER_W, 11))
draw(ax)
frame(ax, ZOOM)
labels(ax)
legend(fig, ax)
save(fig, "energy_poster_zoom", prefix)

# 2. full range, zoom as inset (empty lower right: weak coupling, deep energies)
fig, ax = plt.subplots(figsize=(POSTER_W, 11))
draw(ax)
frame(ax, FULL)
labels(ax)
ins = ax.inset_axes([0.47, 0.05, 0.5, 0.5])
draw(ins, inset=True)
frame(ins, ZOOM)
ins.set_xticks([-30, -20, -10])
ins.set_yticks([-1, -0.5, 0])
ins.tick_params(labelsize=24)
ax.indicate_inset_zoom(ins, edgecolor="0.25", lw=2)
legend(fig, ax)
save(fig, "energy_poster_full_inset", prefix)

# 3. zoom, full range as inset (empty lower right of the zoom)
fig, ax = plt.subplots(figsize=(POSTER_W, 11))
draw(ax)
frame(ax, ZOOM)
labels(ax)
ins = ax.inset_axes([0.5, 0.05, 0.47, 0.47])
draw(ins, inset=True)
frame(ins, FULL)
ins.set_xticks([-40, -20, 0])
ins.set_yticks([-6, -3, 0])
ins.tick_params(labelsize=24)
ins.add_patch(plt.Rectangle((ZOOM["xlim"][0], ZOOM["ylim"][0]), np.diff(ZOOM["xlim"])[0], np.diff(ZOOM["ylim"])[0],
                            fill=False, ec="0.25", lw=2, zorder=6))
legend(fig, ax)
save(fig, "energy_poster_zoom_inset", prefix)
print("Saved final_imag/energy_poster_zoom.pdf, energy_poster_full_inset.pdf, energy_poster_zoom_inset.pdf")
