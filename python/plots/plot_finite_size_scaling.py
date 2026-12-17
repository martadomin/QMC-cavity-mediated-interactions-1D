"""
Finite-size scaling in the critical window, exact (single-cell diagonalisation, M = 4 modes) against the two-mode LMG model
(numpy_arrays_GP/finite_size_scaling.csv, python/finite_size_scaling.py).

t = 1 - |V0|/V_c, s = t N^(2/3) (s > 0 uniform side). V_c = 2 pi^2 (N -> infinity threshold) unless stated; "Hartree" means the finite-N
value V_c(N) = 2 pi^2 N/(N-1) used for the DMC exponent 0.47 (python/plots/plot_depletion_collapse.py).
(a) lambda_1 at s = 0 against N: exact and LMG, at both thresholds. Dotted: N^(1/3).
(b) gaps at s = 0 (V_c = 2 pi^2) against N: even-odd (tunnelling) splitting and lowest even excitation, exact and LMG. Dotted: N^(-1/3).
(c) collapse lambda_1 / N^(1/3) against s (V_c = 2 pi^2): exact (solid) and LMG (dashed), one colour per N; black dashed: LMG at the
    largest N (the scaling function).
(d) effective exponents d ln X / d ln N between consecutive N at s = 0: lambda_1 (exact, LMG; both thresholds) and N - lambda_0 (exact,
    Hartree threshold, the DMC quantity). Grey band: DMC 0.47 +- 0.03 (fit over N = 15 ... 50). Dotted: 1/3.
Printed: the same power-law fit as for the DMC (N = 15 ... 50, s_N = 0), exact/LMG amplitude ratios at s = 0, convergence M = 4 -> 5, 6.

Usage (from the repository root, after python/finite_size_scaling.py):  python python/plots/plot_finite_size_scaling.py [preview.png]
Output: final_imag/finite_size_scaling.pdf, final_imag/finite_size_scaling.png, numpy_arrays_GP/finite_size_scaling_exponents.csv
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 30,
    "axes.titlesize": 30,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 22,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

A = np.loadtxt(os.path.join("numpy_arrays_GP", "finite_size_scaling.csv"), delimiter=",", skiprows=1)
# columns: model, N, M, thr, s, V0, E0/N, lambda0, lambda1, lambda2, gap_eo, gap_even
MODEL, NN, MM, THR, S, V, E, L0, L1, L2, GEO, GEV = range(12)
M_MAIN = 4
DMC_X, DMC_DX = 0.472, 0.029
FIT_N = (15, 20, 30, 40, 50)
C_EX, C_LMG = "k", "#1f77b4"


def sel(model, thr, M=None):
    B = A[(A[:, MODEL] == model) & (A[:, THR] == thr)]
    if model == 1:
        B = B[B[:, MM] == (M_MAIN if M is None else M)]
    return B


def at_s(B, s0, col):
    """(N, value) at s = s0 for every N."""
    Ns = np.unique(B[:, NN])
    out = []
    for n in Ns:
        r = B[(B[:, NN] == n) & np.isclose(B[:, S], s0)]
        if len(r):
            out.append((n, r[0, col] if col != "dep" else n - r[0, L0]))
    return np.array(out)


def eff(P):
    """Local log-derivative between consecutive N: (geometric mean N, exponent)."""
    x, y = np.log(P[:, 0]), np.log(P[:, 1])
    return np.column_stack([np.exp((x[1:] + x[:-1]) / 2), np.diff(y) / np.diff(x)])


def fit(P, Ns):
    m = np.isin(P[:, 0], Ns)
    b, a = np.polyfit(np.log(P[m, 0]), np.log(P[m, 1]), 1)
    return b, np.exp(a)


ex0, ex1, lm0, lm1 = sel(1, 0), sel(1, 1), sel(0, 0), sel(0, 1)

# ---------------- printed numbers ----------------
print("Convergence in M (max over s, both thresholds): relative change of lambda_1, gap_eo, gap_even, and |dE/N|")
for M in (5, 6):
    for n in np.unique(A[(A[:, MODEL] == 1) & (A[:, MM] == M), NN]):
        d = []
        for thr in (0, 1):
            a, b = sel(1, thr, M_MAIN), sel(1, thr, M)
            a, b = a[a[:, NN] == n], b[b[:, NN] == n]
            a, b = a[np.argsort(a[:, S])], b[np.argsort(b[:, S])]
            d.append([np.max(np.abs(b[:, c] / a[:, c] - 1)) for c in (L1, GEO, GEV)] + [np.max(np.abs(b[:, E] - a[:, E]))])
        d = np.max(d, axis=0)
        print(f"  N={int(n):3d}  M={M_MAIN}->{M}:  lambda1 {d[0]:.1e}  gap_eo {d[1]:.1e}  gap_even {d[2]:.1e}  E/N {d[3]:.1e}")

rows = []
print("\nPower-law fit X = a N^x over N = 15...50 at s = 0 (as for the DMC 0.47):")
for name, B, col in (("exact N-lambda0, Hartree", ex1, "dep"), ("exact lambda1,   Hartree", ex1, L1),
                     ("LMG   N-lambda0, Hartree", lm1, "dep"), ("exact lambda1,   2pi^2  ", ex0, L1), ("LMG   lambda1,   2pi^2  ", lm0, L1)):
    b, a = fit(at_s(B, 0.0, col), FIT_N)
    print(f"  {name}:  x = {b:.3f}   a = {a:.3f}")
    rows.append((name, b, a))

print("\nEffective exponents at s = 0 (local log-derivatives), N_mid: exact lambda1 (2pi^2, Hartree) | LMG lambda1 (2pi^2, Hartree) | "
      "exact gap_eo, gap_even (2pi^2) | LMG gap_eo, gap_even")
E1a, E1b = eff(at_s(ex0, 0.0, L1)), eff(at_s(ex1, 0.0, L1))
Ga, Gb = eff(at_s(ex0, 0.0, GEO)), eff(at_s(ex0, 0.0, GEV))
for k in range(len(E1a)):
    print(f"  N~{E1a[k, 0]:6.1f}:  {E1a[k, 1]:.3f} {E1b[k, 1]:.3f}  |  "
          f"{np.interp(E1a[k, 0], *eff(at_s(lm0, 0.0, L1)).T):.3f} {np.interp(E1a[k, 0], *eff(at_s(lm1, 0.0, L1)).T):.3f}  |  "
          f"{Ga[k, 1]:.3f} {Gb[k, 1]:.3f}  |  {np.interp(E1a[k, 0], *eff(at_s(lm0, 0.0, GEO)).T):.3f} "
          f"{np.interp(E1a[k, 0], *eff(at_s(lm0, 0.0, GEV)).T):.3f}")

print("\nAmplitude ratio exact / LMG at s = 0 (V_c = 2 pi^2):  N, lambda1, gap_eo, gap_even")
for n in np.unique(ex0[:, NN]):
    r = [at_s(ex0, 0.0, c)[at_s(ex0, 0.0, c)[:, 0] == n, 1][0] / at_s(lm0, 0.0, c)[at_s(lm0, 0.0, c)[:, 0] == n, 1][0]
         for c in (L1, GEO, GEV)]
    print(f"  N={int(n):3d}:  {r[0]:.4f}  {r[1]:.4f}  {r[2]:.4f}")

with open(os.path.join("numpy_arrays_GP", "finite_size_scaling_exponents.csv"), "w") as fh:
    fh.write("quantity,exponent_fit_N15_50,amplitude\n")
    for name, b, a in rows:
        fh.write(f"{name.strip()},{b:.5f},{a:.5f}\n")

# ---------------- figure ----------------
fig, ((pa, pb), (pc, pd)) = plt.subplots(2, 2, figsize=(26, 21))
NS_EX = np.unique(ex0[:, NN])
NS_LMG = np.unique(lm0[:, NN])
Nline = np.logspace(1, np.log10(NS_LMG.max()), 50)

for B, col, mk, fill, ls in ((ex0, C_EX, "o", True, "-"), (ex1, C_EX, "s", False, "--"), (lm0, C_LMG, "o", True, "-"), (lm1, C_LMG, "s", False, "--")):
    P = at_s(B, 0.0, L1)
    pa.plot(P[:, 0], P[:, 1], ls, color=col, lw=2, marker=mk, ms=11, mfc=col if fill else "w", mec=col, mew=2)
P = at_s(lm0, 0.0, L1)
pa.plot(Nline, P[-1, 1] * (Nline / P[-1, 0]) ** (1 / 3), ":", color="0.4", lw=2)
pa.set_xscale("log"); pa.set_yscale("log")
pa.set_xlabel(r"$N$"); pa.set_ylabel(r"$\lambda_1$ at threshold ($s=0$)")
pa.legend([Line2D([], [], color=C_EX, marker="o", ms=11, lw=2), Line2D([], [], color=C_EX, marker="s", mfc="w", ms=11, ls="--", lw=2),
           Line2D([], [], color=C_LMG, marker="o", ms=11, lw=2), Line2D([], [], color=C_LMG, marker="s", mfc="w", ms=11, ls="--", lw=2),
           Line2D([], [], color="0.4", ls=":", lw=2)],
          [r"exact, $V_c=2\pi^2$", r"exact, $V_c=2\pi^2N/(N-1)$", r"LMG, $V_c=2\pi^2$", r"LMG, $V_c=2\pi^2N/(N-1)$", r"$\propto N^{1/3}$"],
          loc="upper left", frameon=False)
pa.set_title("(a)")

for B, col, mk in ((ex0, C_EX, "o"), (lm0, C_LMG, "o")):
    for g, ls, m in ((GEO, "-", mk), (GEV, "--", "D")):
        P = at_s(B, 0.0, g)
        pb.plot(P[:, 0], P[:, 1], ls, color=col, lw=2, marker=m, ms=10, mfc=col if g == GEO else "w", mec=col, mew=2)
P = at_s(lm0, 0.0, GEO)
pb.plot(Nline, P[-1, 1] * (Nline / P[-1, 0]) ** (-1 / 3), ":", color="0.4", lw=2)
pb.set_xscale("log"); pb.set_yscale("log")
pb.set_xlabel(r"$N$"); pb.set_ylabel(r"gap at threshold ($s=0$, $V_c=2\pi^2$)")
pb.legend([Line2D([], [], color=C_EX, marker="o", ms=10, lw=2), Line2D([], [], color=C_EX, marker="D", mfc="w", ms=10, ls="--", lw=2),
           Line2D([], [], color=C_LMG, marker="o", ms=10, lw=2), Line2D([], [], color=C_LMG, marker="D", mfc="w", ms=10, ls="--", lw=2),
           Line2D([], [], color="0.4", ls=":", lw=2)],
          ["exact, even--odd splitting", "exact, lowest even excitation", "LMG, even--odd splitting", "LMG, lowest even excitation",
           r"$\propto N^{-1/3}$"], loc="lower left", frameon=False)
pb.set_title("(b)")

cmap = {n: plt.cm.viridis(i / (len(NS_EX) - 1)) for i, n in enumerate(NS_EX)}
for n in NS_EX:
    for B, ls in ((ex0, "-"), (lm0, "--")):
        r = B[B[:, NN] == n]
        r = r[np.argsort(r[:, S])]
        pc.plot(r[:, S], r[:, L1] / n ** (1 / 3), ls, color=cmap[n], lw=2.5 if ls == "-" else 1.8)
r = lm0[lm0[:, NN] == NS_LMG.max()]
r = r[np.argsort(r[:, S])]
pc.plot(r[:, S], r[:, L1] / NS_LMG.max() ** (1 / 3), "--", color="k", lw=2.5)
pc.set_yscale("log")
pc.set_xlabel(r"$s=t\,N^{2/3}$, $\;t=1-|V_0|/2\pi^2$"); pc.set_ylabel(r"$\lambda_1/N^{1/3}$")
pc.legend([Line2D([], [], color=cmap[n], lw=4) for n in NS_EX] +
          [Line2D([], [], color="0.3", lw=2.5), Line2D([], [], color="0.3", ls="--", lw=1.8),
           Line2D([], [], color="k", ls="--", lw=2.5)],
          [fr"$N={int(n)}$" for n in NS_EX] + ["exact", "LMG", fr"LMG, $N={int(NS_LMG.max())}$"],
          loc="upper right", frameon=False, ncol=2)
pc.set_title("(c)")

pd.axhspan(DMC_X - DMC_DX, DMC_X + DMC_DX, color="0.85", zorder=0)
pd.axhline(1 / 3, color="0.4", ls=":", lw=2)
for P, col, mk, fill, ls in ((eff(at_s(ex0, 0.0, L1)), C_EX, "o", True, "-"), (eff(at_s(ex1, 0.0, L1)), C_EX, "s", False, "--"),
                             (eff(at_s(ex1, 0.0, "dep")), "#d62728", "^", True, "-"),
                             (eff(at_s(lm0, 0.0, L1)), C_LMG, "o", True, "-"), (eff(at_s(lm1, 0.0, L1)), C_LMG, "s", False, "--")):
    pd.plot(P[:, 0], P[:, 1], ls, color=col, lw=2, marker=mk, ms=11, mfc=col if fill else "w", mec=col, mew=2)
pd.set_xscale("log")
pd.set_xlabel(r"$N$"); pd.set_ylabel(r"effective exponent $d\ln X/d\ln N$ at $s=0$")
pd.legend([Line2D([], [], color=C_EX, marker="o", ms=11, lw=2), Line2D([], [], color=C_EX, marker="s", mfc="w", ms=11, ls="--", lw=2),
           Line2D([], [], color="#d62728", marker="^", ms=11, lw=2),
           Line2D([], [], color=C_LMG, marker="o", ms=11, lw=2), Line2D([], [], color=C_LMG, marker="s", mfc="w", ms=11, ls="--", lw=2),
           Line2D([], [], color="0.85", lw=12), Line2D([], [], color="0.4", ls=":", lw=2)],
          [r"exact $\lambda_1$, $V_c=2\pi^2$", r"exact $\lambda_1$, Hartree $V_c$", r"exact $N-\lambda_0$, Hartree $V_c$",
           r"LMG $\lambda_1$, $V_c=2\pi^2$", r"LMG $\lambda_1$, Hartree $V_c$", r"DMC, $N-\lambda_0$ ($N=15$--$50$)", r"$1/3$"],
          loc="upper right", frameon=False)
pd.set_title("(d)")

for a in (pa, pb, pc, pd):
    a.grid(True, ls="--", alpha=0.5, which="major")
fig.tight_layout()
os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "finite_size_scaling.pdf"), bbox_inches="tight")
fig.savefig(os.path.join("final_imag", "finite_size_scaling.png"), bbox_inches="tight", dpi=150)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=50)
print("Saved final_imag/finite_size_scaling.pdf and .png")
