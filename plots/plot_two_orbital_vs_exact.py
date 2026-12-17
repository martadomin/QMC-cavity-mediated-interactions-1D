"""
The two two-orbital (two-mode) solutions against exact diagonalisation, one panel per N, with an inset on the threshold region:
  LMG                  fixed orbitals phi_0 = 1/sqrt(L), phi_1 = sqrt(2/L) cos(k_L x)                       blue dashed
  branch orbitals      phi_A, phi_B = (phi_+ +- phi_-)/sqrt2, phi_+- = even / odd harmonics of the GP branch orbital at
                       the deep coupling V0_DEEP (same N), kept FIXED at every V0, as LMG keeps its orbitals fixed        red solid
  exact                python/exact_diag_cell.Cell(N, MODES[N])                                              black solid
Two figures: E_0/N and lambda_1/N against V0.
Data: numpy_arrays_GP/branch_two_mode.csv (python/branch_two_mode.py: LMG, exact); the fixed-orbital two-mode model is computed here
with the same solver (python/branch_two_mode.solve).

Usage (from the repository root):  python python/plots/plot_two_orbital_vs_exact.py
Output: final_imag/two_orbital_energy.pdf/.png, final_imag/two_orbital_lambda1.pdf/.png
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.two_mode import solve, scalars, gp_cell  # noqa: E402

plt.rcParams.update({
    "axes.titlesize": 36,  # was set as a side effect of importing analysis/dmc_gp_delta.py
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 32,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 28,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

SIZES = (2, 5, 10, 20, 30, 50)
ZOOM_V = (-30.0, -14.0)
WR = 2 * np.pi ** 2
V0_DEEP = -100.0
R = np.loadtxt(os.path.join("numpy_arrays_GP", "branch_two_mode.csv"), delimiter=",", skiprows=1)
# columns: N, V0, model (0 LMG, 1 GP, 2 opt, 3 exact), E_over_N, lambda0, lambda1, Theta, T, t
STY = {3: dict(color="k", ls="-", lw=3.0, zorder=5),
       2: dict(color="tab:red", ls="-", lw=2.6, zorder=4),
       0: dict(color="tab:blue", ls="--", lw=2.6, zorder=3)}
LAB = {3: "exact", 2: fr"two-mode, deep branch orbitals $\phi_A,\ \phi_B$ ($V_0={V0_DEEP:g}$)",
       0: r"two-mode, LMG: $1/\sqrt{L}$, $\sqrt{2/L}\cos k_Lx$"}
QUANT = {"energy": (3, False, r"$E_0/N$", [0.42, 0.06, 0.55, 0.50]),
         "lambda1": (5, True, r"$\lambda_1/N$", [0.14, 0.07, 0.42, 0.45])}


def fixed_deep(N):
    """Rows (N, V0, 2, E/N, lambda0, lambda1) of the two-mode model on the GP branch orbitals of V0_DEEP, at every V0 of the data."""
    T, t, Th = scalars(*gp_cell(V0_DEEP, N))
    out = []
    for V in np.unique(R[R[:, 0] == N, 1]):
        e, l0, l1 = solve(N, V, T, t, Th)
        out.append((N, V, 2, e / N, l0, l1))
    return np.array(out)


FIX = {N: fixed_deep(N) for N in SIZES}


def curve(N, m, col, per_n):
    X = FIX[N] if m == 2 else R[(R[:, 0] == N) & (R[:, 2] == m)]
    X = X[np.argsort(X[:, 1])]
    return X[:, 1], X[:, col] / (N if per_n else 1)


for name, (col, per_n, ylab, box) in QUANT.items():
    fig, axs = plt.subplots(2, 3, figsize=(27, 16))
    for a, N in zip(axs.ravel(), SIZES):
        ai = a.inset_axes(box)
        lo, hi = np.inf, -np.inf
        for m in (0, 2, 3):
            V, y = curve(N, m, col, per_n)
            a.plot(V, y, **STY[m])
            z = (V >= ZOOM_V[0]) & (V <= ZOOM_V[1])
            ai.plot(V[z], y[z], **{**STY[m], "lw": STY[m]["lw"] - 0.4})
            lo, hi = min(lo, y[z].min()), max(hi, y[z].max())
        pad = 0.05 * (hi - lo)
        ai.set_xlim(*ZOOM_V)
        ai.set_ylim(lo - pad, hi + pad)
        ai.set_xticks([-30, -25, -20, -15])
        ai.tick_params(labelsize=20)
        for b in (a, ai):
            b.axvline(-WR, color="0.5", ls=":", lw=2)
            b.grid(True, ls="--", alpha=0.5)
        ai.set_facecolor("white")
        ai.set_zorder(10)
        a.indicate_inset_zoom(ai, edgecolor="0.3")
        a.set_title(fr"$N={N}$")
        a.set_xlim(-101, 0)
    for a in axs[-1]:
        a.set_xlabel(r"$V_0$")
    for a in axs[:, 0]:
        a.set_ylabel(ylab)
    h = [Line2D([], [], **STY[m]) for m in (3, 2, 0)]
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, [LAB[m] for m in (3, 2, 0)], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False)
    os.makedirs("final_imag", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("final_imag", f"two_orbital_{name}.{ext}"), bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"Saved final_imag/two_orbital_{name}.pdf and .png")
