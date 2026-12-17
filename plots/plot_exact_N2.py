"""
Exact N = 2 solution from the Mathieu equation (python/exact_N2.py), exact results only, against V0 (q = V0 / 8 pi^2).

exact_N2_observables.pdf, six panels:
  (a) E/N = pi^2 a_0(q); grey: small-q series -q^2/2 + 7q^4/128 [DLMF 28.6.1] and large-|q| expansion
      -2|q| + 2 sqrt|q| - 1/4 - 1/(32 sqrt|q|) [DLMF 28.8.1].
  (b) the Mathieu characteristic values that build the spectrum: a_0, a_1 (= b_1(|q|)), alpha_1/2 (Floquet exponent 1/2), b_2, b_1 (= a_1(|q|)).
      a_0, alpha_1/2 and a_1 are the bottom, middle and top of the lowest Mathieu band; they merge as the band flattens (tunnelling).
  (c) two-atom excitation energies E - E0 by sector (see python/exact_N2.py); grey: B0 from the tunnelling asymptote
      2 pi^2 (b_1 - a_0)(|q|) ~ 2 pi^2 32 sqrt(2/pi) h^{3/2} e^{-4h}, h = sqrt|q| [DLMF 28.8.2].
  (d) one-body density matrix, fractions: 1 - lambda_0/N, lambda_1/N, 1 - (lambda_0 + lambda_1)/N.
  (e) correlations: <cos 2 pi x1 cos 2 pi x2>, probability of both atoms in the same kind of well, mu_1/mu_0 (= 1: cat).
  (f) the Mathieu ground function ce_0(pi u) in u = x1 + x2 (the same function in w = x1 - x2).
exact_N2_wavefunction.pdf: |Psi(x1, x2)|^2 = [ce_0(pi(x1 + x2)) ce_0(pi(x1 - x2))]^2 at five couplings and the natural orbitals chi_0, chi_1.

Usage (from the repository root, after python/exact_N2.py):  python python/plots/plot_exact_N2.py [preview_prefix]
Output: final_imag/exact_N2_observables.pdf, final_imag/exact_N2_wavefunction.pdf
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 30,
    "axes.labelsize": 32,
    "xtick.labelsize": 27,
    "ytick.labelsize": 27,
    "legend.fontsize": 22,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

N = 2
COL = ["#1f5fa8", "#d1495b", "#2e8b57", "#e09f3e", "#7b4ea3"]   # fixed order: series 1..5 of every panel
GREY = dict(color="0.45", lw=2.2)
X = np.loadtxt(os.path.join("numpy_arrays_GP", "exact_N2.csv"), delimiter=",", skiprows=1)
names = ("V0,q,E,Escipy,a0,a1,b1,b2,ahalf,A1,B0,B1,D0,E0p,C0,l0,l1,rest,mu,cc,same").split(",")
col = {nm: X[:, i] for i, nm in enumerate(names)}
V, q = col["V0"], col["q"]
h = np.sqrt(np.abs(q))
pi2 = np.pi ** 2

fig, axs = plt.subplots(2, 3, figsize=(42, 23))
(pa, pb, pc), (pd, pe, pf) = axs

# (a) energy
pa.plot(V, col["E"], "k-", lw=3.5, label=r"exact, $\pi^2 a_0(q)$")
s = np.abs(q) < 1.2
pa.plot(V[s], pi2 * (-q[s] ** 2 / 2 + 7 * q[s] ** 4 / 128), "--", **GREY, label=r"small $q$: $-q^2/2+7q^4/128$")
l = np.abs(q) > 0.8
pa.plot(V[l], pi2 * (-2 * h[l] ** 2 + 2 * h[l] - 0.25 - 1 / (32 * h[l])), ":", color="0.45", lw=3, label=r"large $|q|$: $-2|q|+2\sqrt{|q|}-\frac14-\frac{1}{32\sqrt{|q|}}$")
pa.set_ylabel(r"$E/N\,[\varepsilon]$")
pa.legend(loc="lower right")

# (b) Mathieu characteristic values
for k, lab, c in (("a0", r"$a_0$", COL[0]), ("ahalf", r"$a_{1/2}$ (Floquet $\frac12$)", COL[2]), ("a1", r"$a_1=b_1(|q|)$", COL[1]),
                  ("b2", r"$b_2$", COL[3]), ("b1", r"$b_1=a_1(|q|)$", COL[4])):
    pb.plot(V, col[k], "-", color=c, lw=3, label=lab)
pb.set_ylabel(r"characteristic value")
pb.legend(loc="lower left")

# (c) spectrum
for k, lab, c in (("B0", r"$B_0=2\pi^2(a_1-a_0)$", COL[1]), ("D0", r"$D_0=E_0'=\pi^2(a_1-a_0)$", COL[4]), ("C0", r"$C_0=2\pi^2(a_{1/2}-a_0)$", COL[2]),
                  ("B1", r"$B_1$", COL[3]), ("A1", r"$A_1$", COL[0])):
    pc.plot(V, col[k], "-", color=c, lw=3, label=lab)
t = np.abs(q) > 1.5
pc.plot(V[t], 2 * pi2 * 32 * np.sqrt(2 / np.pi) * h[t] ** 1.5 * np.exp(-4 * h[t]), "--", **GREY, label=r"$B_0$, large $|q|$ asymptote")
pc.set_yscale("log")
pc.set_ylim(5e-2, 150)
pc.set_ylabel(r"$E-E_0\,[\varepsilon]$")
pc.legend(loc="lower left", ncol=2, fontsize=20)

# (d) OBDM
pd.plot(V, 1 - col["l0"] / N, "-", color=COL[0], lw=3, label=r"$1-\lambda_0/N$")
pd.plot(V, col["l1"] / N, "--", color=COL[1], lw=3, label=r"$\lambda_1/N$")
pd.plot(V, col["rest"] / N, "-", color=COL[2], lw=3, label=r"$1-(\lambda_0+\lambda_1)/N$")
pd.set_yscale("log")
pd.set_ylim(5e-7, 1.5)
pd.set_ylabel("occupation fraction")
pd.legend(loc="lower right")

# (e) correlations
pe.plot(V, col["cc"], "-", color=COL[0], lw=3, label=r"$\langle\cos 2\pi x_1\cos 2\pi x_2\rangle$")
pe.plot(V, col["same"], "-", color=COL[3], lw=3, label=r"$P$(same kind of well)")
pe.plot(V, col["mu"], "-", color=COL[1], lw=3, label=r"$\mu_1/\mu_0$ ($=1$: cat)")
pe.set_ylim(0, 1.05)
pe.set_ylabel("correlation")
pe.legend(loc="upper right")

for a, tl in zip(axs.ravel()[:5], ("(a)", "(b)", "(c)", "(d)", "(e)")):
    a.set_xlim(-400, 0)
    a.set_xlabel(r"$V_0/\varepsilon\quad(q=V_0/8\pi^2)$")
    a.grid(True, ls="--", alpha=0.5)
    a.set_title(tl, loc="left", fontsize=34)

# (f) ce_0
W = np.load(os.path.join("numpy_arrays_GP", "exact_N2_wavefunctions.npz"))
for j, v in enumerate(W["V0"]):
    pf.plot(W["u"], W[f"V{v:g}_ce0"], "-", color=plt.cm.viridis(j / (len(W["V0"]) - 1)), lw=3, label=fr"$V_0={v:g}\,\varepsilon$")
pf.set_xlabel(r"$u=x_1+x_2\ [\lambda]$")
pf.set_ylabel(r"$\mathrm{ce}_0(\pi u)$ (normalised)")
pf.set_xlim(-0.5, 0.5)
pf.grid(True, ls="--", alpha=0.5)
pf.legend(loc="upper right")
pf.set_title("(f)", loc="left", fontsize=34)
pf.set_title(r"$\Psi(x_1,x_2)=\mathrm{ce}_0(\pi u)\,\mathrm{ce}_0(\pi w)$", loc="right", fontsize=28)
fig.tight_layout()
os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", "exact_N2_observables.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1] + "_obs.png", bbox_inches="tight", dpi=35)

# wave functions
x = W["x"]
Vs = W["V0"]
ext = (x[0], x[-1] + x[1] - x[0], x[0], x[-1] + x[1] - x[0])
fig, axs = plt.subplots(2, len(Vs), figsize=(8 * len(Vs), 15), gridspec_kw=dict(height_ratios=(1, 0.75)))
for j, v in enumerate(Vs):
    kk = f"V{v:g}"
    a = axs[0, j]
    P = W[f"{kk}_Psi"] ** 2
    P = P / (P.sum() * (x[1] - x[0]) ** 2)                           # pair density, integral over one lambda x lambda cell = 1
    im = a.imshow(P.T, origin="lower", extent=ext, cmap="Blues", aspect="equal", vmin=0)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=20)
    if j == len(Vs) - 1:
        cb.set_label(r"$|\Psi(x_1,x_2)|^2\ [\lambda^{-2}]$", fontsize=26)
    a.set_title(fr"$V_0={v:g}\,\varepsilon$")
    a.set_xlabel(r"$x_1/\lambda$")
    if j == 0:
        a.set_ylabel(r"$x_2/\lambda$")
    a.set_xticks([0, 0.5]); a.set_yticks([0, 0.5])
    b = axs[1, j]
    r = np.argmin(np.abs(V - v))                                       # occupations at this coupling
    b.plot(x, W[f"{kk}_chi0"], "-", color=COL[0], lw=3, label=fr"$\chi_0$, $\lambda_0/N={col['l0'][r] / N:.3f}$")
    b.plot(x, W[f"{kk}_chi1"], "-", color=COL[1], lw=3, label=fr"$\chi_1$, $\lambda_1/N={col['l1'][r] / N:.3f}$")
    b.set_xlabel(r"$x/\lambda$")
    b.set_xticks([0, 0.5])
    b.set_ylim(-1.4, 1.4)
    b.grid(True, ls="--", alpha=0.5)
    b.legend(loc="lower left", fontsize=21)
    if j == 0:
        b.set_ylabel("natural orbital")
fig.tight_layout()
fig.savefig(os.path.join("final_imag", "exact_N2_wavefunction.pdf"), bbox_inches="tight")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1] + "_wf.png", bbox_inches="tight", dpi=40)
print("Saved final_imag/exact_N2_observables.pdf, final_imag/exact_N2_wavefunction.pdf")
