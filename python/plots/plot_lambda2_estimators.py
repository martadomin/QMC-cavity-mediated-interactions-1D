"""
lambda_2 (third one-body density-matrix eigenvalue) against N, linear axes, points only, for the three estimators of the same runs:
left  VMC <Psi_T|rho|Psi_T> (2 mixed - extrapolated) and DMC mixed <Psi_T|rho|Phi_0>;
right DMC extrapolated 2 mixed - VMC (the estimator used in the other lambda figures).
Same y axis in both panels. V0 = -10 (uniform), -20 (threshold), -30 (shallow cat), -50 (cat), -100 (deep cat), colours as in
plot_lambda012_vs_N.py. Error bars: noise of one mode occupation of that matrix.
For reference (not drawn): the physical lambda_2 from exact diagonalisation / Bogoliubov is <= 3e-3 at all these couplings.

Default: n2 = <phi2|rho|phi2>, the occupation of the exact lambda_2 natural orbital (python/lambda012_vs_N.py, column n2). Linear in rho,
so it has no eigenvalue bias: it scatters around the true value with the plotted error bars. --eigen: the old quantity, the third
eigenvalue of rho in 17 plane waves, which the noise biases upwards (always positive, growing with N, the same for every V0).

--tau32: only the higher-statistics tau = 32 runs (N <= 20), with the exact lambda_2 of each V0 drawn as a line.
--no-exact: with --tau32, leave out the exact lambda_2 lines.

Usage (from the repository root, after python/lambda012_vs_N.py):  python python/plots/plot_lambda2_estimators.py [--eigen] [--tau32] [--no-exact] [preview.png]
Output: final_imag/lambda2_occupation.png (default), final_imag/lambda2_estimators.png (--eigen), *_tau32.png (--tau32)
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
    "legend.fontsize": 24,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amssymb}",
})

V0S = (-10.0, -20.0, -30.0, -50.0, -100.0)
REGIME = {-10.0: "uniform", -20.0: "threshold", -30.0: "shallow cat", -50.0: "cat", -100.0: "deep cat"}
COLORS = {V: plt.cm.viridis(i / (len(V0S) - 1)) for i, V in enumerate(V0S)}
EST = {2: ("VMC", "s"), 3: ("DMC mixed", "^"), 1: ("DMC extrapolated", "o")}     # source code in lambda012_vs_N.csv: (label, marker)
EIGEN = "--eigen" in sys.argv
COL = 5 if EIGEN else 10                                                # lambda_2 eigenvalue (17 plane waves) or n2 occupation
OUT = "lambda2_estimators" if EIGEN else "lambda2_occupation"
TAU32 = "--tau32" in sys.argv                                           # only the tau = 32 runs (N <= 20), with the exact lambda_2 as lines
NMAX_PLOT = 20 if TAU32 else 50
if TAU32:
    OUT += "_tau32"
EXACT = TAU32 and "--no-exact" not in sys.argv                         # draw the exact lambda_2 lines
PREVIEW = next((x for x in sys.argv[1:] if not x.startswith("--")), None)

R = np.loadtxt(os.path.join("numpy_arrays_OBDM", "lambda012_vs_N.csv"), delimiter=",", skiprows=1)
# columns: N, V0, source (0 exact, 1 DMC extrapolated, 2 VMC, 3 DMC mixed), lambda0, lambda1, lambda2, noise, M/steps, dlambda2,
#          lambda2_cos3, n2

fig, (al, ar) = plt.subplots(1, 2, figsize=(26, 11), sharey=True)
for j, V in enumerate(V0S):
    c = COLORS[V]
    dx = (j - 2) * (0.15 if TAU32 else 0.35)                                                 # small horizontal offset per V0 so points do not hide each other
    for src, a in ((2, al), (3, al), (1, ar)):
        S = R[(R[:, 1] == V) & (R[:, 2] == src) & (R[:, 0] <= NMAX_PLOT)]
        if TAU32:
            S = S[S[:, 7] == 32000]
        S = S[np.argsort(S[:, 0])]
        _, mk = EST[src]
        face = "none" if src == 2 else c
        a.errorbar(S[:, 0] + dx, S[:, COL], yerr=S[:, 6], fmt=mk, color=c, mfc=face, mec=c if src == 2 else "k", mew=2 if src == 2 else 1.2,
                   ms=12, capsize=3, elinewidth=1.5, zorder=4)
    if EXACT:                                                            # exact lambda_2 (exact diagonalisation), same in both panels
        E = R[(R[:, 1] == V) & (R[:, 2] == 0) & (R[:, 0] <= NMAX_PLOT)]
        E = E[np.argsort(E[:, 0])]
        for a in (al, ar):
            a.plot(E[:, 0], E[:, 5], "-", color=c, lw=2.5, zorder=3)
for a, title in ((al, "VMC and DMC mixed"), (ar, "DMC extrapolated")):
    a.set_title(title)
    a.set_xlabel(r"$N$")
    a.set_xticks([0, 5, 10, 15, 20] if TAU32 else [0, 10, 20, 30, 40, 50])
    a.set_xlim(0, 21.5 if TAU32 else 53)
    a.grid(True, ls="--", alpha=0.5)
    a.axhline(0, color="0.3", lw=1.2)
al.set_ylabel(r"$\lambda_2$" if EIGEN else r"$n_2=\langle\phi_2|\rho|\phi_2\rangle$")

h = [Line2D([], [], color=COLORS[V], lw=4) for V in V0S]
lab = [fr"$V_0={V:g}$ ({REGIME[V]})" for V in V0S]
h += [Line2D([], [], marker="s", mfc="none", mec="0.3", mew=2, ls="", ms=12),
      Line2D([], [], marker="^", color="0.55", mec="k", mew=1.2, ls="", ms=12),
      Line2D([], [], marker="o", color="0.55", mec="k", mew=1.2, ls="", ms=12)]
lab += ["VMC", "DMC mixed", "DMC extrapolated"]
if EXACT:
    h.append(Line2D([], [], color="0.3", lw=2.5))
    lab.append("exact diagonalisation")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=25, frameon=False, columnspacing=1.5)

os.makedirs("final_imag", exist_ok=True)
fig.savefig(os.path.join("final_imag", OUT + ".png"), bbox_inches="tight", dpi=200)
if PREVIEW:
    fig.savefig(PREVIEW, bbox_inches="tight", dpi=50)
print(f"Saved final_imag/{OUT}.png")
