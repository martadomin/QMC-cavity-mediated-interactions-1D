"""
Quantum depletion against V0 at several N, DMC (2 DMC - VMC, final trials, python/obdm_eigs_vs_N.py), colours as in energy_vs_V0_several_N.pdf.

Three panels:
  (a) N - lambda_0 (log scale). Above threshold it counts the second condensate: for the cat, N - lambda_0 ~ N (1 - s) / 2 with s the overlap of
      the two GP branches (within 2 % for N >= 20, |V0| >= 30; not drawn).
  (b) N - lambda_0 - lambda_1 (atoms outside both condensate modes). The quadratic estimator DMC^2/VMC was tested and is not used: applied to
      each eigenvalue, sum_i lambda_i,DMC^2 / lambda_i,VMC >= N (Cauchy-Schwarz), so it biases N - lambda_0 - lambda_1 below zero wherever the
      trial misplaces weight between lambda_0 and lambda_1 (down to -0.17 atoms just past threshold); on the matrix elements it is unstable.
  (c) quantum depletion N_dep, one line per N: N - lambda_0 up to the finite-N Bogoliubov threshold of that N, where the soft-mode frequency
      omega = sqrt(eps (eps + V0 (N - 1)/N)) vanishes, |V0|_c(N) = 2 pi^2 N / (N - 1) (the same as the GP threshold); N - lambda_0 - lambda_1 beyond it.
Dashed line: the thermodynamic-limit threshold 2 pi^2.

Bogoliubov (black, N -> infinity, the same line in all three panels): the total depletion N' = sum_k ||v_k||^2, around the uniform state below
threshold and around one GP branch above it, as in python/bogoliubov_depletion.py but with (N - 1)/N -> 1 (the quantity of Nagy et al. 2008, Fig. 8).
It diverges at 2 pi^2 from both sides through the soft mode. Below threshold that mode is cos(2 pi x) = phi_-, so N' is lambda_1 and is removed in
(b); above threshold the soft mode lies in span{phi_+, phi_-} (it moves atoms between the two branches), so in the cat it is condensate and is also
removed by N - lambda_0 - lambda_1. Only N'_out ~ 2e-3, the part outside the two modes, is left for (b). Nagy's near-threshold form
hbar omega_R / (4 lambda_1) is only the divergent part of N' and overshoots it by 1.5-30x on our V0 grid, so it is not drawn.
Single-branch diamonds (SHOW_BRANCH, off for now) in (a) and (c): the single-branch runs as they are (numpy_arrays_OBDM/branch_depletion.csv, from python/obdm_eigs_vs_N.py), N - lambda_0 of
one branch, the depletion of the symmetry-broken state: the quantity Bogoliubov around one branch computes (non-positive values left out in (a)). All single-branch runs are shown.
Error bars: noise of one mode occupation (sqrt(2) x for N - lambda_0 - lambda_1).

Usage (from the repository root, after python/obdm_eigs_vs_N.py):  python python/plots/plot_quantum_depletion.py [preview.png]
Output: final_imag/quantum_depletion_several_N.pdf, final_imag/quantum_depletion_poster.pdf (panel (a) alone, poster style)
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmc_gp_delta import _ground, EPSK, NMAX  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 34,
    "axes.labelsize": 34,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 23,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

POSTER_BG = "#DCECED"                                               # LaTeX figtitle!15!white, figtitle = #177E89
VC_INF = 2 * np.pi ** 2
SHOW_BRANCH = False                                   # single-branch diamonds in (a), (c): off for now
ALL_SIZES = (2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50)     # same colours as plot_energy_several_N.py
COLORS = {Np: plt.cm.jet(i / (len(ALL_SIZES) - 1)) for i, Np in enumerate(ALL_SIZES)}
vc = lambda Np: VC_INF * Np / (Np - 1)

n = np.arange(-NMAX, NMAX + 1)
M = len(n)
COS = 0.5 * (np.eye(M, k=1) + np.eye(M, k=-1))          # cos(2 pi x) in the plane-wave basis


def bogoliubov_inf(V0):
    """(N', N'_out, soft-mode frequency) of Bogoliubov around one GP branch at N -> infinity."""
    f = lambda A: A - V0 * _ground(A)[1]
    A = brentq(f, V0, -1e-8, xtol=1e-14, rtol=1e-14) if V0 < -VC_INF else 0.0
    h = np.diag(EPSK * n.astype(float) ** 2) + A * COS
    w, v = np.linalg.eigh(h)
    c, mu = v[:, 0] * np.sign(v[NMAX, 0]), w[0]
    Q = np.eye(M) - np.outer(c, c)
    g = COS @ c
    X = V0 * np.outer(g, g)
    Lp, Xp = Q @ (h - mu * np.eye(M) + X) @ Q, Q @ X @ Q
    w, V = np.linalg.eig(np.block([[Lp, Xp], [-Xp, -Lp]]))
    rho = np.zeros((M, M))
    omega, most = np.inf, -1.0
    for k in np.where(w.real > 1e-7)[0]:
        u, vv = V[:M, k].real, V[M:, k].real
        nrm = u @ u - vv @ vv
        if nrm > 1e-12:
            rho += np.outer(vv, vv) / nrm
            if vv @ vv / nrm > most:                                   # soft mode = the mode carrying the most depletion (not always the lowest)
                omega, most = w[k].real, vv @ vv / nrm
    cp, cm = c * (n % 2 == 0), c * (n % 2 != 0)
    cp /= np.linalg.norm(cp)
    cm = cm / np.linalg.norm(cm) if np.linalg.norm(cm) > 1e-12 else np.where(np.abs(n) == 1, 1 / np.sqrt(2), 0.0)
    P = np.outer(cp, cp) + np.outer(cm, cm)
    return np.trace(rho), np.trace(rho) - np.trace(P @ rho), omega


A = np.loadtxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), delimiter=",", skiprows=1)
A = A[(A[:, 3] == 2) & (A[:, 1] >= -50)]                               # extrapolated estimator, common V0 range
BR = np.loadtxt(os.path.join("numpy_arrays_OBDM", "branch_depletion.csv"), delimiter=",", skiprows=1)
BR = BR[(BR[:, 3] == 2) & (BR[:, 1] >= -50)]                           # single-branch runs, N - lambda_0 of one branch, extrapolated
BR = np.array([r for r in BR if r[2] == BR[(BR[:, 0] == r[0]) & (BR[:, 1] == r[1]), 2].max()])   # longest run (tau = 32 where it exists)
BR = np.delete(BR, [2, 3], axis=1)                                     # columns: N, V0, lambda0_branch, noise, N - lambda0_branch
Vlo = -VC_INF * (1 - np.geomspace(1e-3, 1, 200))                      # below threshold, dense near it
Vhi = -VC_INF * (1 + np.geomspace(1e-3, 1.6, 200))                    # above threshold, to about -52
Blo = np.array([bogoliubov_inf(v) for v in Vlo])
Bhi = np.array([bogoliubov_inf(v) for v in Vhi])

fig, (pa, pb, pc) = plt.subplots(1, 3, figsize=(40, 12))
sizes = np.unique(A[:, 0]).astype(int)
for Np in sizes:
    S = A[A[:, 0] == Np]
    S = S[np.argsort(S[:, 1])]
    c = COLORS[Np]
    above = -S[:, 1] > vc(Np)                                          # past the Bogoliubov (= GP) threshold of this N
    d1, d2, e1, e2 = Np - S[:, 4], S[:, 7], S[:, 6], np.sqrt(2) * S[:, 6]
    style = dict(color=c, mec="k", mew=1.2, ms=10, capsize=3, zorder=4)
    pa.errorbar(S[:, 1], d1, yerr=e1, fmt="o-", lw=2.2, **style)
    pb.errorbar(S[:, 1], d2, yerr=e2, fmt="o", **style)              # no lines: values are noise around 0
    pc.errorbar(S[:, 1], np.where(above, d2, d1), yerr=np.where(above, e2, e1), fmt="o-", lw=2.2, **style)
for Np in (np.unique(BR[:, 0]).astype(int) if SHOW_BRANCH else []):                             # symmetry-broken state: depletion of one branch, compared with Bogoliubov
    S = BR[BR[:, 0] == Np]
    for a in (pa, pc):
        keep = S[:, 4] > 0 if a is pa else np.ones(len(S), bool)       # log axis: positive values only
        a.errorbar(S[keep, 1], S[keep, 4], yerr=S[keep, 3], fmt="D", color=COLORS[Np], mec="k", mew=1.8, ms=13, capsize=3, zorder=6)
for a in (pa, pb, pc):                                                 # total Bogoliubov N' (uniform state below threshold, one branch above), same line in every panel
    a.plot(Vlo, Blo[:, 0], "k-", lw=3.5, zorder=5)
    a.plot(Vhi, Bhi[:, 0], "k-", lw=3.5, zorder=5)
for a, lab in ((pa, r"(a) $N-\lambda_0$"), (pb, r"(b) $N-\lambda_0-\lambda_1$"), (pc, r"(c) $N_{\rm dep}$")):
    a.axvline(-VC_INF, color="0.4", ls="--", lw=2)
    a.set_xlim(-52, 0)
    a.set_xlabel(r"$V_0/\varepsilon$")
    a.set_ylabel(lab)
    a.grid(True, ls="--", alpha=0.6)
for a in (pb, pc):
    a.axhline(0, color="0.3", lw=1.5)
pa.set_yscale("log")
pa.set_ylim(3e-3, 40)
pc.set_ylim(-0.08, 0.9)

shown = [Np for Np in ALL_SIZES if Np in sizes]
pb.add_artist(pb.legend([Line2D([], [], color=COLORS[Np], lw=3.5) for Np in shown], [fr"$N={Np}$" for Np in shown],
                        loc="lower center", ncol=5, columnspacing=0.8, handletextpad=0.4, handlelength=1.3, fontsize=21))
handles = [Line2D([], [], color="k", lw=3.5), Line2D([], [], color="0.4", ls="--", lw=2), Line2D([], [], marker="o", color="0.6", mec="k", ls="", ms=10)]
labels = [r"Bogoliubov $N'$, $N\to\infty$", r"$|V_0|_c=2\pi^2$", "DMC, cat"]
if SHOW_BRANCH:
    handles.append(Line2D([], [], marker="D", color="0.6", mec="k", mew=1.8, ls="", ms=12))
    labels.append(r"DMC, one branch: $N-\lambda_0$ (a, c)")
pb.legend(handles, labels, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.4, fontsize=20)
pb.set_ylim(-0.12, 0.08)
pc.text(0.03, 0.97, r"$N-\lambda_0$ for $|V_0|<2\pi^2N/(N-1)$," "\n" r"$N-\lambda_0-\lambda_1$ beyond", transform=pc.transAxes, va="top", fontsize=26,
        bbox=dict(boxstyle="round", fc="white", ec="0.7"))
fig.tight_layout()

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "quantum_depletion_several_N.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)      # optional PNG preview
print("Saved final_imag/quantum_depletion_several_N.pdf")

# poster: panel (a) only, styled as python/plots/plot_energy_poster.py (larger type), legends inside: the sizes in the upper right corner and the
# line types in a box just left of it, both over an empty strip V0 in (0, XMAX] added on the right (no tick labels there)
XMAX = 0.0
POSTER_W = 12                                                       # poster figure width (inches; height 11)
POSTER_BBOX = Bbox.from_bounds(-0.11, -0.04, 11.01, 9.82)          # fixed crop (inches): same size as plot_lambda_vs_V0 poster, 11.01 x 9.82
STYLE_H = [Line2D([], [], color="k", lw=4.5), Line2D([], [], color="0.4", ls="--", lw=2.5), Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=13)]
STYLE_L = ["Bogoliubov", r"$|V_0|_c=2\pi^2$", "DMC"]
SIZE_H = [Line2D([], [], color=COLORS[Np], lw=5) for Np in shown]
SIZE_L = [fr"${Np}$" for Np in shown]                               # legend title N, entries just the numbers
X2 = np.loadtxt(os.path.join("numpy_arrays_GP", "exact_N2.csv"), delimiter=",", skiprows=1)   # python/exact_N2.py: V0 (col 0), lambda_0 (col 15)
X2 = X2[np.argsort(X2[:, 0])]
LEG = dict(fontsize=27, framealpha=0.95, handlelength=1.4, handletextpad=0.4, labelspacing=0.25, columnspacing=0.9, borderaxespad=0.4)

with plt.rc_context({"font.size": 38, "axes.labelsize": 42, "xtick.labelsize": 34, "ytick.labelsize": 34, "figure.facecolor": POSTER_BG, "axes.facecolor": "white", "savefig.facecolor": POSTER_BG, "legend.facecolor": "white"}):
    fig, ax = plt.subplots(figsize=(POSTER_W, 11))
    for Np in sizes:
        if Np == 2:                                                    # N = 2: exact Mathieu line instead of DMC points
            ax.plot(X2[:, 0], 2 - X2[:, 15], "-", color=COLORS[2], lw=4, zorder=4)
            continue
        S = A[A[:, 0] == Np]
        S = S[np.argsort(S[:, 1])]
        ax.errorbar(S[:, 1], Np - S[:, 4], yerr=S[:, 6], fmt="o-", lw=2.6, color=COLORS[Np], mec="k", mew=1.3, ms=12, capsize=3, zorder=4)
    ax.plot(Vlo, Blo[:, 0], "k-", lw=4.5, zorder=5)
    ax.plot(Vhi, Bhi[:, 0], "k-", lw=4.5, zorder=5)
    ax.axvline(-VC_INF, color="0.4", ls="--", lw=2.5)
    ax.set_xlim(-52, XMAX)
    ax.set_xticks([-50, -40, -30, -20, -10, 0])
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 175)
    ax.set_yticks([1e-2, 1e-1, 1, 10, 100])
    ax.set_xlabel(r"$V_0/\varepsilon$")
    ax.set_ylabel(r"$N-\lambda_0$")
    ax.grid(True, ls="--", alpha=0.6)
    ax.add_artist(ax.legend(SIZE_H, SIZE_L, loc="upper right", ncol=1, title=r"$N$", title_fontsize=29, **LEG))
    ax.legend(STYLE_H, STYLE_L, loc="upper left", **LEG)              # line types in the upper left corner
    fig.savefig(os.path.join("final_imag", "quantum_depletion_poster.pdf"), bbox_inches=POSTER_BBOX)
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1].replace(".png", "_poster.png"), bbox_inches=POSTER_BBOX, dpi=40)
    plt.close(fig)
print("Saved final_imag/quantum_depletion_poster.pdf")


def gp_fraction(V0):
    """(1 - s)/2, s = <phi_A|phi_B> = sum_n (-1)^n c_n^2: fraction outside lambda_0 in the cat of the two GP branches, N -> infinity (0 below threshold)."""
    if V0 >= -VC_INF:
        return 0.0
    A_ = brentq(lambda A: A - V0 * _ground(A)[1], V0, -1e-8, xtol=1e-14, rtol=1e-14)
    c = _ground(A_)[0]
    return (1 - np.sum((-1.0) ** n * c ** 2)) / 2


# poster, same layout: the fraction (N - lambda_0)/N on a linear axis, against the GP cat (1 - s)/2 (no fitted parameters)
Vf = np.concatenate([np.linspace(-52, -VC_INF * 1.02, 150), np.linspace(-VC_INF * 1.02, -VC_INF, 100), [-VC_INF, XMAX]])
Fg = np.array([gp_fraction(v) for v in Vf])
with plt.rc_context({"font.size": 38, "axes.labelsize": 42, "xtick.labelsize": 34, "ytick.labelsize": 34, "figure.facecolor": POSTER_BG, "axes.facecolor": "white", "savefig.facecolor": POSTER_BG, "legend.facecolor": "white"}):
    fig, ax = plt.subplots(figsize=(POSTER_W, 11))
    for Np in sizes:
        if Np == 2:                                                    # N = 2: exact Mathieu line
            ax.plot(X2[:, 0], (2 - X2[:, 15]) / 2, "-", color=COLORS[2], lw=4, zorder=4)
            continue
        S = A[A[:, 0] == Np]
        S = S[np.argsort(S[:, 1])]
        ax.errorbar(S[:, 1], (Np - S[:, 4]) / Np, yerr=S[:, 6] / Np, fmt="o-", lw=2.6, color=COLORS[Np], mec="k", mew=1.3, ms=12, capsize=3, zorder=4)
    ax.plot(Vf, Fg, "k-", lw=4.5, zorder=5)
    ax.axvline(-VC_INF, color="0.4", ls="--", lw=2.5)
    ax.set_xlim(-52, XMAX)
    ax.set_xticks([-50, -40, -30, -20, -10, 0])
    ax.set_ylim(0, 0.5)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])                            # no 0.5 label: it would stick out of the fixed crop
    ax.set_xlabel(r"$V_0/\varepsilon$")
    ax.set_ylabel(r"$(N-\lambda_0)/N$")
    ax.grid(True, ls="--", alpha=0.6)
    leg_n = ax.legend(SIZE_H, SIZE_L, loc="upper right", ncol=1, title=r"$N$", title_fontsize=29, **LEG)
    ax.add_artist(leg_n)
    fig.canvas.draw()
    x0 = ax.transAxes.inverted().transform(leg_n.get_window_extent())[0, 0]
    ax.legend([STYLE_H[0]] + STYLE_H[1:], [r"GP, $N\to\infty$"] + STYLE_L[1:], loc="upper right", bbox_to_anchor=(x0 - 0.005, 1.0), **LEG)
    fig.savefig(os.path.join("final_imag", "quantum_depletion_fraction_poster.pdf"), bbox_inches=POSTER_BBOX)
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1].replace(".png", "_fraction_poster.png"), bbox_inches=POSTER_BBOX, dpi=40)
    plt.close(fig)
print("Saved final_imag/quantum_depletion_fraction_poster.pdf")
