"""
Gross-Pitaevskii (Hartree) ground state of the 1D cavity gas, g = 0, in the plane-wave basis n = -NMAX..NMAX of one cell.

    _ground(A)        lowest eigenvector of the single-particle problem with potential A cos(2 pi x), and <cos> overlap
    gp_energy(V0, N)  E_GP/N at finite N (Hartree, V0 -> V0 (N-1)/N), N = np.inf for the thermodynamic limit
    gp_orbital(V0, N) self-consistent GP orbital coefficients (uniform at and below threshold)

Moved unchanged from analysis/dmc_gp_delta.py (EPSK, NMAX, _ground, gp_energy) and theory/critical_window_two_mode.py (n, COS, gp_orbital).
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

EPSK = 2 * np.pi ** 2


NMAX = 40


def _ground(A):
    n = np.arange(-NMAX, NMAX + 1)
    _, v = eigh_tridiagonal(EPSK * n.astype(float) ** 2, np.full(2 * NMAX, A / 2), select="i", select_range=(0, 0))
    c = v[:, 0] * np.sign(v[NMAX, 0])
    return c, np.sum(c[:-1] * c[1:])


def gp_energy(V0, N):
    """E_GP/N at finite N (N = np.inf for the thermodynamic limit)."""
    r = 1.0 if np.isinf(N) else (N - 1) / N
    f = lambda A: A - V0 * r * _ground(A)[1]
    lo, hi = V0 * r, -1e-8
    if V0 >= 0 or f(lo) * f(hi) > 0:
        return 0.0                                     # uniform state
    A = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14)
    c, th = _ground(A)
    n = np.arange(-NMAX, NMAX + 1)
    return EPSK * np.sum(n ** 2 * c ** 2) + V0 / 2 * r * th ** 2


n = np.arange(-NMAX, NMAX + 1)


COS = 0.5 * (np.eye(len(n), k=1) + np.eye(len(n), k=-1))


def gp_orbital(V0, N):
    """GP orbital coefficients at (V0, N); uniform at and below threshold."""
    R = (N - 1) / N
    f = lambda A: A - V0 * R * _ground(A)[1]
    lo, hi = V0 * R, -1e-8
    A = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14) if (V0 < 0 and f(lo) * f(hi) < 0) else 0.0
    w, v = np.linalg.eigh(np.diag(EPSK * n.astype(float) ** 2) + A * COS)
    return v[:, 0] * np.sign(v[NMAX, 0])
