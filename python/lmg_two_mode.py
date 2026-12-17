"""
Two-mode (LMG) model of the cavity gas: psi(x) = phi_0 c_0 + phi_1 c_1, phi_0 = 1/sqrt(N), phi_1 = sqrt(2/N) cos(2 pi x), omega_R = 2 pi^2,
  H_2 = omega_R n_1 + V0/(2N) [C^2 - N/2],   C = sqrt2 J_x,  n_1 = J_z + N/2,
exact diagonalisation in the basis n_1 = 0..N, all terms kept (same zero of energy as the DMC).
The pair term is the two-mode projection of sum_{i<j} cos(2 pi x_i) cos(2 pi x_j) = (1/2)[C_P^2 - sum_i (P cos P)_i^2], and (P cos P)^2 = 1/2 on
the two modes, hence N/2. (Subtracting P cos^2 P = N/2 + n_1/4 instead would add the virtual cos(4 pi x) state that is not in the two-mode space.)
Same Hamiltonian as python/exact_diag_cell.Cell(N, M=2).
The ground state has even n_1 parity, so <c_0^+ c_1> = 0 and the two-mode OBDM is diagonal: lambda_0 = <n_0> (phi_0, even under x -> x + 1/2),
lambda_1 = <n_1> (phi_1 = cos(2 pi x), odd), the same parity blocks as lambda_0, lambda_1 of the full problem (python/obdm_eigs_vs_N.py).
"""

import numpy as np

WR = 2 * np.pi ** 2


def hamiltonian(N, V0):
    n = np.arange(N + 1)
    a = 0.5 * np.sqrt((n[:-1] + 1) * (N - n[:-1]))                    # <n+1|J_x|n>
    Jx = np.diag(a, 1) + np.diag(a, -1)
    return np.diag(WR * n - V0 / 4.0) + V0 / N * Jx @ Jx


def ground(N, V0):
    """(E_0, lambda_0, lambda_1) of the two-mode ground state."""
    w, v = np.linalg.eigh(hamiltonian(N, V0))
    p = v[:, 0] ** 2
    n1 = p @ np.arange(N + 1)
    return w[0], N - n1, n1
