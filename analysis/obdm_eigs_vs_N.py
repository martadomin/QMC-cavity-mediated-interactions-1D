"""
lambda_0 and lambda_1 of the one-body density matrix for every final-trial DMC run (N = 2 ... 50), no new runs.

Same estimator as python/plots/plot_critical_window.py (N = 40): rho^(1) symmetrised and averaged over translations by lambda, projected on the
lambda-periodic plane waves |n| <= 8 (the only modes the interaction couples to the condensate), bin averaging divided out (element (n, m) / (s_n s_m),
s_n = sinc(n dx)), no trace rescaling. The ground state is even under x -> x + 1/2, so the block splits into even n and odd n:
    lambda_0 = top eigenvalue of the even block   (phi_+ of the cat; the uniform condensate below threshold)
    lambda_1 = top eigenvalue of the odd block    (phi_- of the cat; the soft cos(2 pi x) Bogoliubov mode below threshold)
The half-lambda shift multiplies element (n, m) by (-1)^(n - m), so the blocks of a single-branch matrix are those of the cat rebuilt from it; the
rebuild ignores the overlap of the two branches, so branch runs are used only where the cat run is missing or V0 <= -29 (well separated branches).

noise = rms occupation of plane waves that are not lambda-periodic (zero in the ground state): the noise of one mode occupation, used as error bar.
closure = N - lambda_0 - lambda_1: depletion outside the two modes (not an error).

Second output: the single-branch runs as they are (no cat rebuild, no parity split), N - lambda_0 of the whole lambda-periodic block. Deep in the
phase the walkers stay on one branch, so this is the depletion of the symmetry-broken state, the quantity Bogoliubov theory around one branch
computes. (In the cat the even-odd blocks cancel and that depletion is absorbed into lambda_0 + lambda_1.) Both the tau = 8 runs and the longer
tau = 32 runs (VMC 800000 sweeps, half the noise) are listed, with a tau column.

Usage (from the repository root):  python python/obdm_eigs_vs_N.py
Output: numpy_arrays_OBDM/obdm_eigs_vs_N.csv, numpy_arrays_OBDM/branch_depletion.csv
"""

import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.obdm import symmetrize  # noqa: E402

NMAX = 8
BRANCH_FROM = -29.0
SIZES = (2, 3, 5, 7, 10, 15, 20, 30, 40, 50)
ESTIMATORS = {1: "obdm_", 2: "obdm_extrap_"}          # 1 = DMC mixed, 2 = 2 DMC - VMC; 0 = VMC, recovered as 2 mixed - extrapolated


def runs(base, N, steps=8000):
    """{V0: file of the extrapolated matrix} of the 1200-walker, dtau = 0.001 runs at this N with this many steps (8000: tau = 8)."""
    out = {}
    for f in glob.glob(os.path.join(base, "constant_density_1.0", "obdm", "V0=*", f"obdm_extrap_1200_0.0010_{N}_{steps}_*_{float(N):.1f}_IS.npy")):
        m = re.match(rf"obdm_extrap_1200_0\.0010_{N}_{steps}_(-[\d.]+)_", os.path.basename(f))
        out[round(float(m[1]) * N * 2) / 2] = f
    return out


def measure(M, N):
    L = float(N)
    S = symmetrize(M, L)
    nb = S.shape[0]
    dx = L / nb
    x = (np.arange(nb) + 0.5) * dx
    ns = np.arange(-NMAX, NMAX + 1)
    P = np.column_stack([np.sqrt(1 / L) * np.exp(2j * np.pi * k * x) for k in ns])
    s = np.sinc(ns * dx)
    C = (P.conj().T @ S @ P).real * dx * dx / np.outer(s, s)
    even = ns % 2 == 0
    l0 = np.linalg.eigvalsh(C[np.ix_(even, even)])[-1]
    l1 = np.linalg.eigvalsh(C[np.ix_(~even, ~even)])[-1]
    occ = lambda g: (g @ S @ g) * dx * dx * 2 / L
    ms = [m for m in range(max(1, N // 2), 2 * N) if m % N]          # wavelengths around lambda, not lambda-periodic
    noise = np.sqrt(np.mean([occ(f(2 * np.pi * m * x / L)) ** 2 for m in ms for f in (np.cos, np.sin)]))
    return l0, l1, noise, np.linalg.eigvalsh(C)[-1]                    # last: top eigenvalue of the whole block, no parity split


def main():
    rows, brows = [], []
    for N in SIZES:
        cat, br = runs("numpy_arrays_DMC_cat", N), runs("numpy_arrays_DMC_branch", N)
        for V in sorted(set(cat) | set(br), reverse=True):
            use_branch = V in br and (V not in cat or V <= BRANCH_FROM)
            f = br[V] if use_branch else cat[V]
            M = {code: np.load(f.replace("obdm_extrap_", prefix)) for code, prefix in ESTIMATORS.items()}
            M[0] = 2 * M[1] - M[2]
            for code in (0, 1, 2):
                l0, l1, noise, _ = measure(M[code], N)
                rows.append((N, V, int(use_branch), code, l0, l1, noise, N - l0 - l1))
        for tau, steps in ((8, 8000), (32, 32000)):                    # one branch as it is (no cat rebuild): its own depletion
            brt = runs("numpy_arrays_DMC_branch", N, steps)
            for V in sorted(brt, reverse=True):
                for code, prefix in ESTIMATORS.items():
                    *_, noise, top = measure(np.load(brt[V].replace("obdm_extrap_", prefix)), N)
                    brows.append((N, V, tau, code, top, noise, N - top))
        print(f"N={N}: {len(cat)} cat, {len(br)} branch runs", flush=True)
    np.savetxt(os.path.join("numpy_arrays_OBDM", "branch_depletion.csv"), np.array(brows), delimiter=",", comments="", fmt="%.8g",
               header="N,V0,tau,estimator_1mixed_2extrap,lambda0_branch,noise,N_minus_lambda0_branch")
    print("Saved numpy_arrays_OBDM/branch_depletion.csv")
    A = np.array(rows)
    np.savetxt(os.path.join("numpy_arrays_OBDM", "obdm_eigs_vs_N.csv"), A, delimiter=",", comments="", fmt="%.8g",
               header="N,V0,trial_0cat_1branch,estimator_0VMC_1mixed_2extrap,lambda0,lambda1,noise,N_minus_l0_minus_l1")
    print("Saved numpy_arrays_OBDM/obdm_eigs_vs_N.csv")


if __name__ == "__main__":
    main()
