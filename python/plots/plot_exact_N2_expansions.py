"""
Exact N = 2 solution against the small-q and large-|q| expansions of the Mathieu problem (q = V0 / 8 pi^2 < 0, z = pi u, u = x1 + x2).

Exact: a_0 and ce_0 from scipy (ce_0(z, -|q|) = ce_0(pi/2 - z, |q|) [DLMF 28.2.34], normalised as in DLMF: int_0^{2 pi} ce_0^2 dz = pi).
  small q  [DLMF 28.6.1, 28.6.21]: a_0 = -q^2/2 + 7q^4/128 - 29q^6/2304 + 68687q^8/18874368,
           ce_0 = 2^{-1/2}[1 - (q/2)cos2z + q^2(cos4z - 2)/32 - q^3(cos6z/9 - 11cos2z)/128]   (series as is, not renormalised).
  large |q| [DLMF 28.8.1, 28.8.3-5], h = sqrt|q|, xi = 2 h^{1/2} sin z (minimum moved to z = 0 for q < 0):
           a_0 ~ -2h^2 + 2h - 1/4 - 1/(32h),   ce_0 ~ C [D_0 - D_2/(16h) - D_4/(64h)],  D_m = e^{-xi^2/4} He_m(xi)  (C fixed numerically).
  <cos 2pi x1 cos 2pi x2> = 2 dE/dV0 = -a_0'(|q|)/2  (Hellmann-Feynman): small |q| |q|/2 - 7|q|^3/64 + 29|q|^5/768, large 1 - 1/(2h) - 1/(128 h^3).

Panels: (a) E/N, exact and partial sums; (b) |error of E/N|; (c) max |error of ce_0| over z; (d) ce_0 against the small-q series;
(e) ce_0 against the large-|q| forms; (f) <cos cos>. The radius of convergence of the small-q series of a_0 is |q| = 1.4688 [DLMF 28.7], |V0| = 116.

Usage (from the repository root):  python python/plots/plot_exact_N2_expansions.py [preview.png]
Output: final_imag/exact_N2_expansions.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import mathieu_a, mathieu_cem

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 32,
    "xtick.labelsize": 27,
    "ytick.labelsize": 27,
    "legend.fontsize": 21,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

COL = ["#1f5fa8", "#d1495b", "#2e8b57", "#e09f3e", "#7b4ea3"]
PI2 = np.pi ** 2
QC = 1.4688                                                        # radius of convergence of the small-q series of a_0 [DLMF 28.7]
V = -np.unique(np.concatenate([np.linspace(0.25, 30, 120), np.linspace(30, 400, 300)]))[::-1]
Q = V / (8 * PI2)
A = np.abs(Q)
H = np.sqrt(A)

# energy
E = PI2 * mathieu_a(0, A)
SMALL = [(-0.5, 2), (7 / 128, 4), (-29 / 2304, 6), (68687 / 18874368, 8)]
Es = np.cumsum([PI2 * c * A ** p for c, p in SMALL], axis=0)      # partial sums up to q^2, q^4, q^6, q^8
LARGE = [-2 * H ** 2 + 2 * H, -0.25 + 0 * H, -1 / (32 * H)]
El = np.cumsum([PI2 * t for t in LARGE], axis=0)                  # up to sqrt|q|, |q|^0, |q|^{-1/2}

# wave functions on z = pi u in [-pi/2, pi/2)
z = np.linspace(-np.pi / 2, np.pi / 2, 721)


def ce0_exact(a):
    y = mathieu_cem(0, a, np.degrees(np.pi / 2 - z))[0]
    return y * np.sign(y[len(z) // 2])


def ce0_small(q, order):
    t = [1, -q / 2 * np.cos(2 * z), q ** 2 / 32 * (np.cos(4 * z) - 2), -q ** 3 / 128 * (np.cos(6 * z) / 9 - 11 * np.cos(2 * z))]
    return sum(t[:order + 1]) / np.sqrt(2)


def ce0_large(a, corr):
    h = np.sqrt(a)
    xi = 2 * np.sqrt(h) * np.sin(z)
    y = np.exp(-xi ** 2 / 4) * (1 - corr * ((xi ** 2 - 1) / 16 + (xi ** 4 - 6 * xi ** 2 + 3) / 64) / h)
    return y / np.sqrt(np.trapz(y ** 2, z) / (np.pi / 2))           # DLMF normalisation over one period pi


dS = np.array([[np.abs(ce0_small(q, o) - ce0_exact(a)).max() for q, a in zip(Q, A)] for o in (1, 2, 3)])
dL = np.array([[np.abs(ce0_large(a, c) - ce0_exact(a)).max() for a in A] for c in (0, 1)])

# <cos cos>
cc = 2 * np.gradient(E * 2, V)                                     # E is per particle: total 2E; 2 dE_tot/dV0
ccs = A / 2 - 7 * A ** 3 / 64 + 29 * A ** 5 / 768
ccl = 1 - 1 / (2 * H) - 1 / (128 * H ** 3)

fig, axs = plt.subplots(2, 3, figsize=(42, 23))
(pa, pb, pc), (pd, pe, pf) = axs
lab_s = [r"$O(q^2)$", r"$O(q^4)$", r"$O(q^6)$", r"$O(q^8)$"]
lab_l = [r"$-2|q|+2\sqrt{|q|}$", r"$\ldots-\frac14$", r"$\ldots-\frac{1}{32\sqrt{|q|}}$"]

pa.plot(V, E, "k-", lw=4, label=r"exact, $\pi^2 a_0(q)$")
for i in (0, 3):
    pa.plot(V, Es[i], "--", color=COL[i], lw=3, label="small $q$, " + lab_s[i])
for i, c in zip((0, 2), (COL[1], COL[2])):
    pa.plot(V[A > 0.15], El[i][A > 0.15], ":", color=c, lw=3.5, label="large $|q|$, " + lab_l[i])
pa.set_ylim(-62, 3)
pa.set_ylabel(r"$E/N\,[\varepsilon]$")
pa.legend(loc="lower right")

for i in range(4):
    pb.plot(V, np.abs(Es[i] - E), "--", color=COL[i], lw=3, label="small $q$, " + lab_s[i])
for i, ls in zip(range(3), ("-.", ":", "-")):
    pb.plot(V, np.abs(El[i] - E), ls, color="0.25", lw=3, label="large $|q|$, " + lab_l[i])
pb.set_yscale("log")
pb.set_ylim(1e-6, 1e2)
pb.set_ylabel(r"$|\Delta E/N|\,[\varepsilon]$")
pb.legend(loc="lower left", ncol=2, fontsize=19)

for i in range(3):
    pc.plot(V, dS[i], "--", color=COL[i], lw=3, label=fr"small $q$, $O(q^{i + 1})$")
pc.plot(V, dL[0], ":", color="0.25", lw=3.5, label=r"large $|q|$, $D_0$ (Gaussian)")
pc.plot(V, dL[1], "-", color="0.25", lw=3, label=r"large $|q|$, $D_0-\frac{D_2}{16h}-\frac{D_4}{64h}$")
pc.set_yscale("log")
pc.set_ylim(1e-6, 3)
pc.set_ylabel(r"$\max_z|\Delta\,\mathrm{ce}_0|$")
pc.legend(loc="lower left", fontsize=20)

for j, v in enumerate((-10, -40, -80)):
    q, a = v / (8 * PI2), abs(v) / (8 * PI2)
    pd.plot(z / np.pi, ce0_exact(a), "-", color=COL[j], lw=4, label=fr"exact, $V_0={v}$")
    pd.plot(z / np.pi, ce0_small(q, 1), ":", color=COL[j], lw=3)
    pd.plot(z / np.pi, ce0_small(q, 3), "--", color=COL[j], lw=3)
pd.plot([], [], "k:", lw=3, label=r"series to $O(q)$")
pd.plot([], [], "k--", lw=3, label=r"series to $O(q^3)$")
pd.set_ylabel(r"$\mathrm{ce}_0(\pi u)$")
pd.legend(loc="upper right", fontsize=20)

for j, v in enumerate((-80, -200, -400)):
    a = abs(v) / (8 * PI2)
    pe.plot(z / np.pi, ce0_exact(a), "-", color=COL[j + 2], lw=4, label=fr"exact, $V_0={v}$")
    pe.plot(z / np.pi, ce0_large(a, 0), ":", color=COL[j + 2], lw=3)
    pe.plot(z / np.pi, ce0_large(a, 1), "--", color=COL[j + 2], lw=3)
pe.plot([], [], "k:", lw=3, label=r"$D_0=e^{-\sqrt{|q|}\sin^2 z}$")
pe.plot([], [], "k--", lw=3, label=r"$D_0-\frac{D_2}{16h}-\frac{D_4}{64h}$")
pe.set_ylabel(r"$\mathrm{ce}_0(\pi u)$")
pe.legend(loc="upper right", fontsize=20)
for a in (pd, pe):
    a.set_xlabel(r"$u=x_1+x_2\ [\lambda]$")
    a.set_xlim(-0.5, 0.5)

pf.plot(V, cc, "k-", lw=4, label=r"exact, $2\,dE/dV_0$")
pf.plot(V[A < QC], ccs[A < QC], "--", color=COL[0], lw=3, label=r"small $q$: $\frac{|q|}{2}-\frac{7|q|^3}{64}+\frac{29|q|^5}{768}$")
pf.plot(V[A > 0.15], ccl[A > 0.15], ":", color="0.25", lw=3.5, label=r"large $|q|$: $1-\frac{1}{2\sqrt{|q|}}-\frac{1}{128|q|^{3/2}}$")
pf.set_ylim(0, 1.05)
pf.set_ylabel(r"$\langle\cos 2\pi x_1\cos 2\pi x_2\rangle$")
pf.legend(loc="lower left", fontsize=20)

for a in (pa, pb, pc, pf):
    a.set_xlim(-400, 0)
    a.set_xlabel(r"$V_0/\varepsilon\quad(q=V_0/8\pi^2)$")
    a.axvline(-8 * PI2 * QC, color="0.5", ls="--", lw=1.8)            # radius of convergence of the small-q series
for a, t in zip(axs.ravel(), "abcdef"):
    a.grid(True, ls="--", alpha=0.5)
    a.set_title(f"({t})", loc="left", fontsize=34)
fig.tight_layout()
os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "exact_N2_expansions.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], bbox_inches="tight", dpi=35)

# numbers for the text
print(" V0      q      E/N exact   err q^2    err q^8    err large(3 terms) | ce0 err O(q) O(q^3) Gauss Gauss+corr | cc exact")
for v in (-10, -20, -40, -80, -116, -200, -400):
    i = np.argmin(np.abs(V - v))
    print(f"{V[i]:6.0f} {Q[i]:7.3f} {E[i]:11.5f} {Es[0][i] - E[i]:10.2e} {Es[3][i] - E[i]:10.2e} {El[2][i] - E[i]:10.2e}       |"
          f" {dS[0][i]:.1e} {dS[2][i]:.1e} {dL[0][i]:.1e} {dL[1][i]:.1e} | {cc[i]:.4f}")
beyond = lambda err, tol: -V[err >= tol].min()                     # |V0| past which err < tol stays true
for tol in (1.0, 0.1):
    print(f"|Delta E/N| < {tol}: large-|q| 3 terms for |V0| > {beyond(np.abs(El[2] - E), tol):.0f};",
          f"small-q O(q^8) up to |V0| = {-V[np.abs(Es[3] - E) >= tol].max():.0f}")
for tol in (0.05, 0.02):
    print(f"max|Delta ce0| < {tol}: O(q^3) series up to |V0| = {-V[dS[2] >= tol].max():.0f};  Gaussian+corr for |V0| > {beyond(dL[1], tol):.0f}")
for v in (-10, -40, -80):
    i = np.argmin(np.abs(V - v))
    print(f"V0={v}: relative error of E/N, O(q^2) {abs(Es[0][i] / E[i] - 1):.1e}, O(q^8) {abs(Es[3][i] / E[i] - 1):.1e}, large-|q| {abs(El[2][i] / E[i] - 1):.1e}")
print("Saved final_imag/exact_N2_expansions.pdf")
