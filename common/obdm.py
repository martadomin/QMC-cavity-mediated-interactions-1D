"""
One-body density matrix helpers: load the raw VMC / DMC matrices, symmetrise, quadratic extrapolation, 1/N fits.
Moved unchanged from analysis/obdm_analysis.py.
"""

import glob
import os

import numpy as np

def load_raw(base, N, V0kac, which, density=1.0):
    """Raw ρ₁ matrix: which = "VMC" or "DMC" (mixed). Returns (matrix or None, L)."""
    V0 = V0kac / N
    L = N / density
    d = os.path.join(base, "obdm", f"V0={V0:.3f}")
    if which == "VMC":
        f = os.path.join(d, f"obdm_vmc_{N}_{V0:.3f}_{L:.1f}.npy")
        files = [f] if os.path.isfile(f) else []
    else:
        files = [f for f in glob.glob(os.path.join(d, f"obdm_*_{N}_*_{V0:.3f}_{L:.1f}_IS.npy"))
                 if "extrap" not in os.path.basename(f)]
    if not files:
        return None, L
    return np.load(max(files, key=os.path.getmtime)), L


def symmetrize(rho, L):
    """ρ₁ → ½(ρ₁ + ρ₁ᵀ), averaged over translations by λ = 1."""
    nb = rho.shape[0]
    rho = 0.5 * (rho + rho.T)
    n_cells = int(round(L))
    shift = nb // n_cells
    if shift * n_cells == nb:
        rho = np.mean([np.roll(np.roll(rho, k * shift, 0), k * shift, 1) for k in range(n_cells)], axis=0)
    return rho


def quadratic(o_dmc, o_vmc):
    """⟨O⟩_DMC² / ⟨O⟩_VMC (elementwise for arrays; 2·DMC − VMC where |⟨O⟩_VMC| ≈ 0)."""
    o_dmc, o_vmc = np.asarray(o_dmc, float), np.asarray(o_vmc, float)
    small = np.abs(o_vmc) < 1e-12
    return np.where(small, 2 * o_dmc - o_vmc, o_dmc ** 2 / np.where(small, 1.0, o_vmc))


def fit_inverse_N(N, y):
    """Unweighted fit y = y_inf + a/N; returns (y_inf, error from residuals, slope)."""
    x = 1.0 / np.asarray(N, float)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = len(y) - 2
    s2 = (np.sum((y - A @ coef) ** 2) / dof) if dof > 0 else np.nan
    cov = s2 * np.linalg.inv(A.T @ A)
    return coef[0], np.sqrt(cov[0, 0]), coef[1]
