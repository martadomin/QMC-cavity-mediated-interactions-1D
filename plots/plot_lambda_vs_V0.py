"""
lambda_0 / N and lambda_1 / N against V0 at several N: DMC (2 DMC - VMC; dots joined by lines, colours as in energy_vs_V0_several_N.pdf)
and the GP cat at N -> infinity, lambda_pm / N = (1 +- S) / 2 with S the overlap of the two branches (numpy_arrays_GP/gp_dense.csv).
lambda_0: top eigenvalue in the even sector (phi_+); lambda_1: top eigenvalue in the odd sector (phi_-; the cos(2 pi x) mode below threshold).

DMC points: final trials (python/obdm_eigs_vs_N.py) and, only where no final-trial run exists (deeper than the final runs of that N), the
original trial (numpy_arrays_DMC; longest, then largest, run, same estimator via obdm_eigs_vs_N.measure), drawn alike. Where both exist
(-25 ... -50) they differ by up to 0.05 in lambda/N; deep in the phase the original-trial lambda_0 + lambda_1 exceeds N (by 6 % at V0 = -200).
Error bars: noise of one mode occupation, mostly smaller than the dots.

lambda_vs_V0_poster.pdf: both in one panel, poster type sizes, N = 2 as the exact Mathieu line (numpy_arrays_GP/exact_N2.csv), legends inside, same page size as the depletion posters.

Usage (from the repository root, after python/obdm_eigs_vs_N.py and python/exact_N2.py):  python python/plots/plot_lambda_vs_V0.py [preview.png]
Output: final_imag/lambda_vs_V0_several_N.pdf, final_imag/lambda_vs_V0_poster.pdf
"""

import glob
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.obdm_eigs_vs_N import measure  # noqa: E402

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

POSTER_BG = "#DCECED"                                               # LaTeX figtitle!15!white, figtitle = #177E89
VC_INF = 2 * np.pi ** 2
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_energy_several_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
XMIN = -205

A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[A[:, 3] == 2]                                                    # extrapolated estimator; columns N, V0, ., ., lambda0, lambda1, noise
G = np.loadtxt(os.path.join("numpy_arrays_GP", "gp_dense.csv"), delimiter=",", skiprows=1)
G = G[G[:, 0] >= XMIN]
X2 = np.loadtxt(os.path.join("numpy_arrays_GP", "exact_N2.csv"), delimiter=",", skiprows=1)   # python/exact_N2.py: V0, ..., lambda0 (15), lambda1 (16)
X2 = X2[(X2[:, 0] >= XMIN)]
X2 = X2[np.argsort(X2[:, 0])]


def original_runs():
    """rows (N, V0, lambda0, lambda1, noise) of the original-trial runs deeper than the final runs of that N."""
    best = {}
    for f in glob.glob(os.path.join("numpy_arrays_DMC", "constant_density_1.0", "obdm", "V0=*", "obdm_extrap_*_IS.npy")):
        m = re.match(r"obdm_extrap_(\d+)_([\d.]+)_(\d+)_(\d+)_(-[\d.]+)_", os.path.basename(f))
        Np = int(m[3])
        V = round(float(m[5]) * Np * 2) / 2
        if Np not in A[:, 0] or V >= A[A[:, 0] == Np, 1].min():
            continue
        key = (float(m[2]) * int(m[4]), int(m[1]))                     # longest, then largest
        if (Np, V) not in best or key > best[(Np, V)][0]:
            best[(Np, V)] = (key, f)
    rows = []
    for (Np, V), (_, f) in sorted(best.items()):
        l0, l1, noise, _ = measure(np.load(f), Np)
        rows.append((Np, V, l0, l1, noise))
    return np.array(rows)


O = original_runs()
shown = [Np for Np in ALL_SIZES if Np in A[:, 0]]


def series(Np, col):
    """V0, lambda/N, err/N, final flag of the final + original points of this N, sorted by V0 (col: 4 = lambda_0, 5 = lambda_1)."""
    S = A[A[:, 0] == Np]
    rows = [(v, l / Np, e / Np, 1) for v, l, e in zip(S[:, 1], S[:, col], S[:, 6])]
    if len(O):
        P = O[O[:, 0] == Np]
        rows += [(v, l / Np, e / Np, 0) for v, l, e in zip(P[:, 1], P[:, col - 2], P[:, 4])]
    return np.array(sorted(rows))


def draw(a, col, k=1.0, exact_n2=False):
    for Np in shown:
        if exact_n2 and Np == 2:
            a.plot(X2[:, 0], X2[:, 15 if col == 4 else 16] / 2, "-", color=COLORS[2], lw=4 * k, zorder=4)
            continue
        R = series(Np, col)
        a.errorbar(R[:, 0], R[:, 1], yerr=R[:, 2], fmt="o-", color=COLORS[Np], mec="k", mew=1.2 * k, ms=10 * k, lw=2.2 * k, capsize=3,
                   zorder=4)                                                       # final and original trial drawn alike (they agree closely)


fig, axes = plt.subplots(1, 2, figsize=(28, 11.5))
for a, col, gcol, lab in ((axes[0], 4, 9, r"$\lambda_0/N$"), (axes[1], 5, 10, r"$\lambda_1/N$")):
    a.axvline(-VC_INF, color="0.4", ls="--", lw=2)
    a.plot(G[:, 0], G[:, gcol], "k-", lw=3.5, zorder=3)
    draw(a, col)
    a.set_xlabel(r"$V_0/\varepsilon$")
    a.set_ylabel(lab)
    a.set_xlim(XMIN, 0)
    a.grid(True, ls="--", alpha=0.6)
axes[0].set_ylim(0.45, 1.02)
axes[1].set_ylim(-0.02, 0.55)

handles = [Line2D([], [], color="k", lw=3.5), Line2D([], [], color="0.4", ls="--", lw=2),
           Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=10)]
handles += [Line2D([], [], color=COLORS[Np], lw=3.5) for Np in shown]
labels = [r"GP cat, $N\to\infty$", r"$|V_0|_c=2\pi^2$", "DMC"] + [fr"$N={Np}$" for Np in shown]
axes[1].legend(handles, labels, loc="lower left", ncol=2, columnspacing=0.9, handletextpad=0.4, handlelength=1.4)
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "lambda_vs_V0_several_N.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=60)      # optional PNG preview
print("Saved final_imag/lambda_vs_V0_several_N.pdf")

# single panel: lambda_0/N (upper family) and lambda_1/N (lower family) together, poster type sizes, N = 2 exact. Same page size as the
# depletion posters (12 x 11 figure, fixed crop POSTER_BBOX, 11.01 x 9.82 in), legends inside: line types upper left, sizes over an empty
# strip added on the right (no tick labels there): the sizes legend starts at V0 = LEG_LEFT and the axis ends just after it
LEG_LEFT = -19.0
POSTER_BBOX = Bbox.from_bounds(-0.11, -0.04, 11.01, 9.82)              # as in plot_quantum_depletion.py
with plt.rc_context({"font.size": 38, "axes.labelsize": 42, "xtick.labelsize": 34, "ytick.labelsize": 34, "figure.facecolor": POSTER_BG, "axes.facecolor": "white", "savefig.facecolor": POSTER_BG, "legend.facecolor": "white"}):
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.axvline(-VC_INF, color="0.4", ls="--", lw=2.5)
    for gcol in (9, 10):
        ax.plot(G[:, 0], G[:, gcol], "k-", lw=4.5, zorder=3)
    for col in (4, 5):
        draw(ax, col, k=1.2, exact_n2=True)
    ax.text(XMIN + 8, 0.76, r"$\lambda_0/N$", fontsize=44, va="center")     # family labels, mirror positions about 1/2 (same distance
    ax.text(XMIN + 8, 0.24, r"$\lambda_1/N$", fontsize=44, va="center")     # from the N = 2 line, since lambda_1 = N - lambda_0 there)
    ax.set_xlim(XMIN, 60)                                                           # provisional, fixed below from the legend width
    ax.set_xticks([-200, -150, -100, -50, 0])
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel(r"$V_0/\varepsilon$")
    ax.set_ylabel(r"$\lambda_i/N$")
    ax.grid(True, ls="--", alpha=0.6)
    LEG = dict(fontsize=27, framealpha=0.95, handlelength=1.4, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.4)
    leg_n = ax.legend([Line2D([], [], color=COLORS[Np], lw=5) for Np in shown], [fr"${Np}$" for Np in shown],
                      title=r"$N$", title_fontsize=29, loc="center left", borderaxespad=0, **{k: v for k, v in LEG.items() if k != "borderaxespad"})
    fig.canvas.draw()
    w = leg_n.get_window_extent().width / ax.get_window_extent().width             # legend width, axes fraction (does not depend on xlim)
    xmax = XMIN + (LEG_LEFT - XMIN) / (1 - w - 0.012)                               # axis ends just after the legend
    ax.set_xlim(XMIN, xmax)
    leg_n.set_bbox_to_anchor(((LEG_LEFT - XMIN) / (xmax - XMIN), 0.5), transform=ax.transAxes)
    ax.add_artist(leg_n)
    ax.legend([Line2D([], [], color="k", lw=4.5), Line2D([], [], color="0.4", ls="--", lw=2.5), Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=13)],
              [r"GP, $N\to\infty$", r"$|V_0|_c=2\pi^2$", "DMC"], loc="upper left", **LEG)
    fig.savefig(os.path.join("final_imag", "lambda_vs_V0_poster.pdf"), bbox_inches=POSTER_BBOX)
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1].replace(".png", "_poster.png"), bbox_inches=POSTER_BBOX, dpi=40)
    plt.close(fig)
print("Saved final_imag/lambda_vs_V0_poster.pdf")
