"""
lambda_0, lambda_1 and lambda_2 against N (log-log, same tick style), side by side, at V0 = -10 (uniform), -20 (threshold), -30 (shallow cat), -50 (cat), -100 (deep cat).
Lines: exact diagonalisation in one cell (python/exact_diag_cell.py, converged in the number of orbitals). Filled dots: DMC.
lambda_2 (log scale): exact values as lines; the DMC lambda_2 (open dots) is the statistical noise of the density matrix, an upper bound only
(N = 2: exact lambda_2 <= 1.4e-3, DMC ~ 1e-2).

Usage (from the repository root, after python/lambda012_vs_N.py):  python python/plots/plot_lambda012_vs_N.py [--linear] [preview.png]
Output: final_imag/lambda012_vs_N_log.png (default) or final_imag/lambda012_vs_N_linear.png (--linear)
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from critical_window_two_mode import bogoliubov  # noqa: E402  finite-N one-mode N' = (A/omega - 1)/2, below threshold
from dmc_gp_delta import _ground, EPSK, NMAX  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

_n = np.arange(-NMAX, NMAX + 1)
_M = len(_n)
_COS = 0.5 * (np.eye(_M, k=1) + np.eye(_M, k=-1))                      # cos(2 pi x) in the plane-wave basis


def bogoliubov_out(V0, N):
    """Bogoliubov depletion outside the two cat modes phi_+, phi_- (N'_out), around one GP branch at finite N (V0 -> V0 (N-1)/N); same
    construction as bogoliubov_inf in plot_quantum_depletion.py. Above threshold this is the prediction for lambda_2 (the soft mode lies in
    span{phi_+, phi_-}, i.e. inside lambda_0 + lambda_1); below threshold it is 0 at this order."""
    V = V0 * (N - 1) / N
    f = lambda A: A - V * _ground(A)[1]
    A = brentq(f, V, -1e-8, xtol=1e-14, rtol=1e-14) if V < -VC_INF else 0.0
    h = np.diag(EPSK * _n.astype(float) ** 2) + A * _COS
    w, v = np.linalg.eigh(h)
    c, mu = v[:, 0] * np.sign(v[NMAX, 0]), w[0]
    Q = np.eye(_M) - np.outer(c, c)
    g = _COS @ c
    X = V * np.outer(g, g)
    Lp, Xp = Q @ (h - mu * np.eye(_M) + X) @ Q, Q @ X @ Q
    w, Vv = np.linalg.eig(np.block([[Lp, Xp], [-Xp, -Lp]]))
    rho = np.zeros((_M, _M))
    for k in np.where(w.real > 1e-7)[0]:
        u, vv = Vv[:_M, k].real, Vv[_M:, k].real
        nrm = u @ u - vv @ vv
        if nrm > 1e-12:
            rho += np.outer(vv, vv) / nrm
    cp, cm = c * (_n % 2 == 0), c * (_n % 2 != 0)
    cp /= np.linalg.norm(cp)
    cm = cm / np.linalg.norm(cm) if np.linalg.norm(cm) > 1e-12 else np.where(np.abs(_n) == 1, 1 / np.sqrt(2), 0.0)
    P = np.outer(cp, cp) + np.outer(cm, cm)
    return np.trace(rho) - np.trace(P @ rho)


G = np.loadtxt(os.path.join("numpy_arrays_GP", "gp_dense.csv"), delimiter=",", skiprows=1)
lm_gp = lambda V: np.interp(V, G[::-1, 0], G[::-1, 10])               # GP cat lambda_- / N = (1 - s) / 2 at coupling V

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 34,
    "axes.labelsize": 34,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 24,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

V0S = (-10.0, -20.0, -30.0, -50.0, -100.0)
REGIME = {-10.0: "uniform", -20.0: "threshold", -30.0: "shallow cat", -50.0: "cat", -100.0: "deep cat"}
COLORS = {V: plt.cm.viridis(i / (len(V0S) - 1)) for i, V in enumerate(V0S)}
SHOW_EXACT = False                                                      # exact-diagonalisation lines: off, DMC only
SHOW_BOGOLIUBOV = True                                                  # finite-N soft-mode Bogoliubov below threshold: lambda_1 = N', lambda_0 = N - N'
SHOW_VMC = True                                                         # VMC eigenvalues (open squares) on top of DMC
LOG = "--linear" not in sys.argv                                        # default log-log; --linear for linear axes
PREVIEW = next((x for x in sys.argv[1:] if not x.startswith("--")), None)
OUT = "lambda012_vs_N_" + ("log" if LOG else "linear")
SHOW_ABOVE = False                                                    # above threshold: MF cat N(1 - s)/2 for lambda_1, Bogoliubov N'_out for lambda_2 (off)
VC_INF = 2 * np.pi ** 2

FIT_NMIN = 10


def powerfit(N, y, e):
    """weighted least squares of log y = log A + b log N (sigma of log y = e / y); error of b scaled by sqrt(chi2_red) when > 1."""
    w = (y / e) ** 2
    X = np.column_stack([np.ones_like(N), np.log(N)])
    cov = np.linalg.inv(X.T @ (w[:, None] * X))
    p = cov @ X.T @ (w * np.log(y))
    chi = (w * (np.log(y) - X @ p) ** 2).sum() / max(len(y) - 2, 1)
    return np.exp(p[0]), p[1], np.sqrt(cov[1, 1] * max(chi, 1.0))


fits = []
labels_at = {}                                                          # panel -> [(y at N = 50, text, colour)]
R = np.loadtxt(os.path.join("numpy_arrays_OBDM", "lambda012_vs_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, source (0 exact, 1 DMC), lambda0, lambda1, lambda2, noise, M, dlambda2

fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(36, 11))
for V in V0S:
    c = COLORS[V]
    E = R[(R[:, 1] == V) & (R[:, 2] == 0)]
    E = E[np.argsort(E[:, 0])]
    D = R[(R[:, 1] == V) & (R[:, 2] == 1)]
    D = D[np.argsort(D[:, 0])]
    if SHOW_EXACT:
        a0.plot(E[:, 0], E[:, 3], "-", color=c, lw=3, zorder=3)
        a1.plot(E[:, 0], E[:, 4], "-", color=c, lw=3, zorder=3)
        a2.plot(E[:, 0], E[:, 5], "-", color=c, lw=3, zorder=3)
    dot = dict(color=c, mec="k", mew=1.2, ms=11, lw=2.2, capsize=3, zorder=4)
    fmt = "o" if SHOW_EXACT else "o-"
    a0.errorbar(D[:, 0], D[:, 3], yerr=D[:, 6], fmt=fmt, **dot)
    a1.errorbar(D[:, 0], D[:, 4], yerr=D[:, 6], fmt=fmt, **dot)
    if SHOW_EXACT:
        a2.plot(D[:, 0], D[:, 5], "o", mfc="white", mec=c, mew=2, ms=11, zorder=4)
    else:
        a2.errorbar(D[:, 0], D[:, 5], yerr=D[:, 6], fmt=fmt, **dot)
    if SHOW_VMC:                                                       # VMC (trial wave function), open squares on top
        Vm = R[(R[:, 1] == V) & (R[:, 2] == 2)]
        Vm = Vm[np.argsort(Vm[:, 0])]
        for a, col in ((a0, 3), (a1, 4), (a2, 5)):
            a.plot(Vm[:, 0], Vm[:, col], "s", mfc="none", mec=c, mew=2.2, ms=13, zorder=6)
    if SHOW_BOGOLIUBOV:                                               # soft-mode Bogoliubov depletion N' = lambda_1, only below the finite-N threshold
        Nc = -V / (-V - VC_INF) if -V > VC_INF else np.inf              # |V0| < 2 pi^2 N / (N - 1)  <=>  N < Nc
        Nb = np.geomspace(2, min(Nc * 0.999, 50), 300)
        if len(Nb) and Nb[-1] > 3:
            nb = np.array([bogoliubov(V, n)[0] for n in Nb])
            keep = nb < 50
            a1.plot(Nb[keep], nb[keep], ":", color=c, lw=3.5, zorder=3)
            a0.plot(Nb[keep], Nb[keep] - nb[keep], ":", color=c, lw=3.5, zorder=3)   # lambda_0 = N - N' (all the depletion is in the soft mode)
        if SHOW_ABOVE and Nc < 50:                                                  # above the finite-N threshold: mean-field cat for lambda_1, Bogoliubov N'_out for lambda_2
            Na = np.geomspace(max(2.0, Nc * 1.05), 50, 25)
            a1.plot(Na, Na * lm_gp(V * (Na - 1) / Na), "-.", color=c, lw=3, zorder=3)
            a2.plot(Na, [bogoliubov_out(V, x) for x in Na], ":", color=c, lw=3.5, zorder=3)
    k = D[:, 0] >= FIT_NMIN                                           # power-law fit lambda_i = A N^b on N >= FIT_NMIN
    for i, (a, col) in enumerate(((a0, 3), (a1, 4), (a2, 5))):
        A_, b, db = powerfit(D[k, 0], D[k, col], D[k, 6])
        fits.append((V, i, A_, b, db))
        Nf = np.geomspace(FIT_NMIN, 50, 50)
        a.plot(Nf, A_ * Nf ** b, "--", color="k", lw=1.8, zorder=5)
        labels_at.setdefault(i, []).append((A_ * 50 ** b, fr"$N^{{{b:.2f}}}$", c))
for a in (a0, a1, a2):
    a.set_xlabel(r"$N$")
    a.grid(True, which="major", ls="--", alpha=0.5)
    if LOG:                                                            # log-log, the same tick style in all three panels
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks([2, 3, 5, 10, 20, 30, 50])
        a.set_xticklabels(["2", "3", "5", "10", "20", "30", "50"])
        a.xaxis.set_minor_locator(mticker.NullLocator())
        a.set_xlim(1.8, 95)                                               # room on the right for the fitted exponents
        a.yaxis.set_major_locator(mticker.LogLocator(base=10))
        a.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
        a.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
        a.yaxis.set_minor_formatter(mticker.NullFormatter())
        a.tick_params(axis="y", which="major", length=10, width=1.5)
        a.tick_params(axis="y", which="minor", length=5, width=1.0)
        a.grid(True, which="minor", axis="y", ls=":", alpha=0.3)
    else:                                                              # linear axes, room on the right for the fitted exponents
        a.set_xticks([0, 10, 20, 30, 40, 50])
        a.set_xlim(0, 62)
if LOG:
    a0.set_ylim(1, 100)
    a1.set_ylim(5e-3, 50)
    a2.set_ylim(3e-4 if SHOW_ABOVE else 5e-3, 0.2)
else:
    a0.set_ylim(0, 52)
    a1.set_ylim(0, 24)
    a2.set_ylim(min(0.0, a2.get_ylim()[0]), a2.get_ylim()[1])
a0.set_ylabel(r"$\lambda_0$")
a1.set_ylabel(r"$\lambda_1$")
a2.set_ylabel(r"$\lambda_2$")

h = [Line2D([], [], color=COLORS[V], lw=3.5) for V in V0S]
lab = [fr"$V_0={V:g}$ ({REGIME[V]})" for V in V0S]
if SHOW_EXACT:
    h += [Line2D([], [], color="0.3", lw=3), Line2D([], [], marker="o", color="0.55", mec="k", ls="", ms=11),
          Line2D([], [], marker="o", mfc="white", mec="0.3", mew=2, ls="", ms=11)]
    lab += ["exact diagonalisation", "DMC", r"DMC $\lambda_2$ (noise floor)"]
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=26, frameon=False, columnspacing=1.8)

for i, a in enumerate((a0, a1, a2)):                                   # exponent labels at the right end, pushed apart to avoid overlaps
    tr = np.log10 if LOG else (lambda y: y)
    lo, hi = tr(np.array(a.get_ylim()))
    items = sorted(labels_at[i], key=lambda t: t[0])
    pos = [(tr(y) - lo) / (hi - lo) for y, _, _ in items]
    for j in range(1, len(pos)):
        pos[j] = max(pos[j], pos[j - 1] + 0.075)
    pos[-1] = min(pos[-1], 0.95)                                        # keep the top one inside the axes, push the others down
    for j in range(len(pos) - 2, -1, -1):
        pos[j] = min(pos[j], pos[j + 1] - 0.075)
    for p, (_, txt, c) in zip(pos, items):
        a.text(0.875 if LOG else 0.83, p, txt, transform=a.transAxes, color=tuple(0.7 * np.array(c[:3])), fontsize=27, va="center", ha="left",
               bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))
if not SHOW_EXACT:
    h += [Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="-", lw=2.2, ms=11)]
    lab += ["DMC"]
if SHOW_VMC:
    h += [Line2D([], [], marker="s", mfc="none", mec="0.3", mew=2.2, ls="", ms=13)]
    lab += ["VMC"]
h += [Line2D([], [], color="k", ls="--", lw=1.8)]
lab += [fr"fit $AN^b$, $N\ge{FIT_NMIN}$"]
if SHOW_BOGOLIUBOV:
    h += [Line2D([], [], color="0.3", ls=":", lw=3.5)]
    lab += [r"Bogoliubov"]
if SHOW_ABOVE:
    h += [Line2D([], [], color="0.3", ls="-.", lw=3)]
    lab += [r"MF cat $N(1-s)/2$"]
fig.legends[0].remove()
fig.legend(h, lab, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.0), fontsize=24, frameon=False, columnspacing=1.2,
           handlelength=1.6, handletextpad=0.4)
np.savetxt(os.path.join("numpy_arrays_OBDM", "lambda012_fits.csv"), np.array(fits), delimiter=",", comments="", fmt="%.6g",
           header=f"V0,i,A,b,db  (lambda_i = A N^b, DMC, N >= {FIT_NMIN})")
for V, i, A_, b, db in fits:
    print(f"V0={V:g} lambda_{int(i)}: b = {b:.3f} +- {db:.3f}")

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", OUT + ".png"), bbox_inches="tight", dpi=200)
if PREVIEW:
    fig.savefig(PREVIEW, bbox_inches="tight", dpi=50)
print(f"Saved final_imag/{OUT}.png")
