"""
Natural occupations lambda_0, lambda_1, lambda_2 from the mode-resolved OBDM of the DMC runs (julia accumulate_obdm_modes!), against exact
diagonalisation.

Input: numpy_arrays_DMC_cat_modes/constant_density_1.0/obdm_modes/V0=.../ (julia/dmc/run_dmc.jl --cat --outdir numpy_arrays_DMC_cat_modes):
  obdm_modes_vmc_<N>_<V0>_<L>.npy          VMC mode matrix rho_ab (atoms), basis 1, sqrt2 cos kx, sqrt2 sin kx, sqrt2 cos 2kx, ...
  obdm_modes_blocks_vmc_...npy             the same per block of VMC measurements (n_blocks x D x D)
  obdm_modes_<core>.npy, obdm_modes_series_<core>.npy   DMC mixed matrix and its per-step series
Estimators: VMC, DMC mixed, extrapolated 2 mixed - VMC. For each: the three largest eigenvalues of the mode matrix, and
n2 = <phi2|rho|phi2>, the occupation of the exact lambda_2 natural orbital phi2 (python/exact_diag_cell.Cell), linear in rho.
Errors: jackknife over NJACK blocks of the DMC step series and of the VMC block series (independent runs, added in quadrature for
the extrapolation).

Usage (from the repository root):  python python/obdm_modes_analysis.py
Output: numpy_arrays_OBDM/lambda012_modes.csv
"""

import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell, MODES  # noqa: E402

BASE = os.path.join("numpy_arrays_DMC_cat_modes", "constant_density_1.0", "obdm_modes")
NJACK = 20
OUT = os.path.join("numpy_arrays_OBDM", "lambda012_modes.csv")


def top3(R):
    return np.sort(np.linalg.eigvalsh(R))[::-1][:3]


def jack_blocks(S):
    """Leave-one-block-out means of a series S (n, D, D)."""
    parts = np.array_split(np.arange(len(S)), NJACK)
    tot, n = S.sum(axis=0), len(S)
    return np.array([(tot - S[p].sum(axis=0)) / (n - len(p)) for p in parts])


def jack_err(vals):
    vals = np.asarray(vals)
    return np.sqrt((len(vals) - 1) * np.mean((vals - vals.mean(axis=0)) ** 2, axis=0))


def exact(N, V0kac, D):
    """Exact lambda_0..2 and the exact lambda_2 orbital in the julia mode basis (length D)."""
    c = Cell(N, MODES.get(N, 6))
    c.ground(V0kac)
    w, U = np.linalg.eigh(c.obdm())
    w, U = w[::-1], U[:, ::-1]
    u = np.zeros(D)
    nmax = (D - 1) // 2
    u[0] = U[0, 2]
    for n in range(1, min(nmax, c.M - 1) + 1):
        u[2 * n - 1] = U[n, 2]                                          # sqrt2 cos(n k x) sits at index 2n - 1 (0-based)
    return w[:3], u / np.linalg.norm(u)


rows = []
for f in sorted(glob.glob(os.path.join(BASE, "V0=*", "obdm_modes_series_*.npy"))):
    core = os.path.basename(f)[len("obdm_modes_series_"):-4]
    m = re.match(r"(\d+)_([\d.]+)_(\d+)_(\d+)_(-?[\d.]+)_([\d.]+)", core)
    walkers, dtau, N, steps, V0, L = int(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5]), float(m[6])
    d = os.path.dirname(f)
    tag = f"{N}_{V0:.3f}_{L:.1f}"
    Sm = np.load(f)
    Bv = np.load(os.path.join(d, f"obdm_modes_blocks_vmc_{tag}.npy"))
    Mm = np.load(os.path.join(d, f"obdm_modes_{core}.npy"))
    Mv = np.load(os.path.join(d, f"obdm_modes_vmc_{tag}.npy"))
    V0kac = round(V0 * N, 6)
    lam_ex, u = exact(N, V0kac, Mm.shape[0])
    Jm, Jv = jack_blocks(Sm), jack_blocks(Bv)
    for src, R, jm, jv in ((2, Mv, None, Jv), (3, Mm, Jm, None), (1, 2 * Mm - Mv, Jm, Jv)):
        lam, n2 = top3(R), u @ R @ u
        var_l, var_n = np.zeros(3), 0.0
        if jm is not None:                                               # vary the mixed matrix, VMC fixed
            Rs = [2 * J - Mv if src == 1 else J for J in jm]
            var_l += jack_err([top3(x) for x in Rs]) ** 2
            var_n += jack_err([u @ x @ u for x in Rs]) ** 2
        if jv is not None:                                               # vary the VMC matrix, mixed fixed
            Rs = [2 * Mm - J if src == 1 else J for J in jv]
            var_l += jack_err([top3(x) for x in Rs]) ** 2
            var_n += jack_err([u @ x @ u for x in Rs]) ** 2
        el, en = np.sqrt(var_l), np.sqrt(var_n)
        rows.append([N, V0kac, src, *lam, *el, n2, en, *lam_ex, steps, walkers])
        name = {1: "extrap", 2: "VMC   ", 3: "mixed "}[src]
        print(f"N={N:2d} V0={V0kac:6.0f} {name} lam = {lam[0]:.4f}({el[0]:.4f}) {lam[1]:.4f}({el[1]:.4f}) {lam[2]:.3e}({el[2]:.1e})  "
              f"n2 = {n2:+.3e}({en:.1e})   exact {lam_ex[0]:.4f} {lam_ex[1]:.4f} {lam_ex[2]:.3e}")

os.makedirs("numpy_arrays_OBDM", exist_ok=True)
np.savetxt(OUT, np.array(rows), delimiter=",", comments="", fmt="%.10g",
           header="N,V0,source_1extrap_2VMC_3mixed,lambda0,lambda1,lambda2,err0,err1,err2,n2,err_n2,"
                  "lambda0_exact,lambda1_exact,lambda2_exact,steps,walkers")
print(f"Saved {OUT}")
