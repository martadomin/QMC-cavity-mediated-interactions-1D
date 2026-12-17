"""
Two-mode models of the cavity gas. All three diagonalise the same two-mode Hamiltonian, on different pairs of orbitals:

  1. LMG            fixed orbitals phi_0 = 1, phi_1 = sqrt2 cos(2 pi x)        lmg_hamiltonian, lmg_ground          (was theory/lmg_two_mode.py)
  2. GP orbitals    the even / odd parts of the GP orbital at (V0, N)          two_mode_state, two_mode, bogoliubov (was in theory/critical_window_two_mode.py)
  3. any orbitals   c+ (even harmonics), c- (odd harmonics) in the cell basis  scalars, solve, gp_cell              (was in theory/branch_two_mode.py)
With c+ = (1), c- = (0, 1), model 3 reproduces LMG (theory/branch_two_mode.py, check_lmg). Functions moved unchanged; the LMG ones got an lmg_ prefix.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .gp import EPSK, NMAX, n, COS, gp_orbital


# ------------------------------------------------------------------ 1. LMG (fixed orbitals)
# Two-mode (LMG) model of the cavity gas: psi(x) = phi_0 c_0 + phi_1 c_1, phi_0 = 1/sqrt(N), phi_1 = sqrt(2/N) cos(2 pi x), omega_R = 2 pi^2,
#   H_2 = omega_R n_1 + V0/(2N) [C^2 - N/2],   C = sqrt2 J_x,  n_1 = J_z + N/2,
# exact diagonalisation in the basis n_1 = 0..N, all terms kept (same zero of energy as the DMC).
# The pair term is the two-mode projection of sum_{i<j} cos(2 pi x_i) cos(2 pi x_j) = (1/2)[C_P^2 - sum_i (P cos P)_i^2], and (P cos P)^2 = 1/2 on
# the two modes, hence N/2. (Subtracting P cos^2 P = N/2 + n_1/4 instead would add the virtual cos(4 pi x) state that is not in the two-mode space.)
# Same Hamiltonian as python/exact_diag_cell.Cell(N, M=2).
# The ground state has even n_1 parity, so <c_0^+ c_1> = 0 and the two-mode OBDM is diagonal: lambda_0 = <n_0> (phi_0, even under x -> x + 1/2),
# lambda_1 = <n_1> (phi_1 = cos(2 pi x), odd), the same parity blocks as lambda_0, lambda_1 of the full problem (python/obdm_eigs_vs_N.py).

WR = 2 * np.pi ** 2


def lmg_hamiltonian(N, V0):
    n = np.arange(N + 1)
    a = 0.5 * np.sqrt((n[:-1] + 1) * (N - n[:-1]))                    # <n+1|J_x|n>
    Jx = np.diag(a, 1) + np.diag(a, -1)
    return np.diag(WR * n - V0 / 4.0) + V0 / N * Jx @ Jx


def lmg_ground(N, V0):
    """(E_0, lambda_0, lambda_1) of the two-mode ground state."""
    w, v = np.linalg.eigh(lmg_hamiltonian(N, V0))
    p = v[:, 0] ** 2
    n1 = p @ np.arange(N + 1)
    return w[0], N - n1, n1


# ------------------------------------------------------------------ 2. two-mode model on the GP orbitals
EPS = 2 * np.pi ** 2


Vc = lambda N: EPS * N / (N - 1)


def two_mode_state(V0, N, V_int=None):
    """Even ground state psi(n_A) of H2 on the GP orbitals at V0 (interaction strength V_int, default V0), hop, diagonal, t.
    N even. Even sector: basis (|k> + |N-k>)/sqrt(2), k < N/2, plus |N/2>; tridiagonal, so stable when the branches decouple."""
    c = gp_orbital(V0, N)
    cp, cm = c * (n % 2 == 0), c * (n % 2 != 0)
    cp /= np.linalg.norm(cp)
    cm = cm / np.linalg.norm(cm) if np.linalg.norm(cm) > 1e-12 else np.where(np.abs(n) == 1, 1 / np.sqrt(2), 0.0)
    a, b = (cp + cm) / np.sqrt(2), (cp - cm) / np.sqrt(2)
    Tk = EPSK * n.astype(float) ** 2
    T, t, Th = a @ (Tk * a), a @ (Tk * b), a @ COS @ a
    k = np.arange(N + 1)
    hop = np.sqrt((k[:-1] + 1) * (N - k[:-1]))
    d = N * T + (V0 if V_int is None else V_int) / (2 * N) * Th ** 2 * ((2 * k - N) ** 2 - N)
    m = N // 2
    de, oe = d[:m + 1].copy(), t * hop[:m].copy()
    oe[-1] *= np.sqrt(2)
    w, v = eigh_tridiagonal(de, oe, select="i", select_range=(0, 2))
    p = np.abs(v[:, 0])
    psi = np.concatenate([p[:-1] / np.sqrt(2), [p[-1]], p[:-1][::-1] / np.sqrt(2)])
    return psi, hop, d, t, w


def two_mode(V0, N):
    """(N - lambda_0, first gap in the even sector, first gap, <(n_A - N/2)^2>) of the two-mode ground state, N even."""
    psi, hop, d, t, w = two_mode_state(V0, N)
    k = np.arange(N + 1)
    g = psi[:-1] @ (psi[1:] * hop)
    w_all = eigh_tridiagonal(d, t * hop, eigvals_only=True, select="i", select_range=(0, 1))
    return N / 2 - g, w[1] - w[0], w_all[1] - w_all[0], (psi ** 2) @ (k - N / 2) ** 2


def bogoliubov(V0, N):
    """Analytic one-mode N' and frequency, below threshold (V0 > -Vc(N))."""
    R = (N - 1) / N
    A, om2 = EPS + V0 * R / 2, EPS * (EPS + V0 * R)
    return 0.5 * (A / np.sqrt(om2) - 1), np.sqrt(om2)


def two_mode_quartic(M=400):
    """<q^2>, gaps of H = p^2/2 + q^4/4, in a harmonic-oscillator basis."""
    a = np.diag(np.sqrt(np.arange(1, M)), 1)
    q = (a + a.T) / np.sqrt(2)
    p2 = -((a - a.T) @ (a - a.T)) / 2
    H = 0.5 * p2 + 0.25 * np.linalg.matrix_power(q, 4)
    H = H[:M - 6, :M - 6]
    w, v = np.linalg.eigh(H)
    q2 = (q @ q)[:M - 6, :M - 6]
    return v[:, 0] @ q2 @ v[:, 0], w[1] - w[0], w[2] - w[0]


# ------------------------------------------------------------------ 3. general two-mode solver (any pair of even / odd orbitals)
K = 12                                                                   # cell harmonics n = 0..K-1 for the orbitals


NN = np.arange(K)


EV, OD = NN[NN % 2 == 0], NN[NN % 2 == 1]


CM = np.zeros((K, K))                                                    # cos 2 pi x in the cell basis


for m in range(K - 1):
    CM[m, m + 1] = CM[m + 1, m] = 1 / np.sqrt(2) if m == 0 else 0.5


def scalars(cp, cm):
    cp, cm = cp / np.linalg.norm(cp), cm / np.linalg.norm(cm)
    Tp, Tm = EPS * np.sum(EV[:len(cp)] ** 2 * cp ** 2), EPS * np.sum(OD[:len(cm)] ** 2 * cm ** 2)
    up, um = np.zeros(K), np.zeros(K)
    up[EV[:len(cp)]], um[OD[:len(cm)]] = cp, cm
    return (Tp + Tm) / 2, (Tp - Tm) / 2, up @ CM @ um


def solve(N, V0, T, t, Th):
    """Even-sector ground state of the two-mode H: (E, lambda_0, lambda_1)."""
    k = np.arange(N + 1)
    hop = t * np.sqrt((k[:-1] + 1) * (N - k[:-1]))
    d = N * T + V0 / (2 * N) * Th ** 2 * ((2 * k - N) ** 2 - N)
    h = N // 2
    if N % 2 == 0:                                                       # (|k> + |N-k>)/sqrt2, k < N/2, and |N/2>
        de, oe = d[:h + 1].copy(), hop[:h].copy()
        oe[-1] *= np.sqrt(2)
    else:                                                                # (|k> + |N-k>)/sqrt2, k <= (N-1)/2
        de, oe = d[:h + 1].copy(), hop[:h].copy()
        de[-1] += hop[h]
    w, v = eigh_tridiagonal(de, oe, select="i", select_range=(0, 0))
    p = v[:, 0]
    if N % 2 == 0:
        psi = np.concatenate([p[:-1] / np.sqrt(2), [p[-1]], p[:-1][::-1] / np.sqrt(2)])
    else:
        psi = np.concatenate([p / np.sqrt(2), p[::-1] / np.sqrt(2)])
    g = psi[:-1] @ (psi[1:] * np.sqrt((k[:-1] + 1) * (N - k[:-1])))
    l0 = N / 2 + g
    return w[0], l0, N - l0


def gp_cell(V0, N):
    """GP orbital at (V0, N) split into even / odd harmonics, in the cell basis; uniform GP -> (1), (0, 1)."""
    c = gp_orbital(V0, N)
    pos = c[NMAX:NMAX + K].copy()
    pos[1:] *= np.sqrt(2)
    cp, cm = pos[EV], pos[OD]
    if np.linalg.norm(cm) < 1e-12:
        cm = np.zeros(len(OD)); cm[0] = 1.0
    return cp, cm
