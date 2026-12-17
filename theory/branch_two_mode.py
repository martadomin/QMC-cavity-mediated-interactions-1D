"""
Two-mode model on the two cat-branch orbitals, against LMG (uniform + cos 2 pi x) and exact diagonalisation.

Orbitals (cell basis phi_0 = 1, phi_n = sqrt2 cos 2 pi n x, as python/exact_diag_cell.Cell):
  phi_+ = sum_{n even} c+_n phi_n   (even under x -> x + 1/2),   phi_- = sum_{n odd} c-_n phi_n   (odd),
  phi_A = (phi_+ + phi_-)/sqrt2,  phi_B = (phi_+ - phi_-)/sqrt2   (the two branches, density peaked at x = 0 and x = 1/2).
Exact projection of H on span{phi_A, phi_B} (<A|cos|B> = 0, (P cos P)^2 = Theta^2 on the two modes), basis |n_A, N - n_A>:
  H(n_A, n_A)   = N T + V0/(2N) Theta^2 [(2 n_A - N)^2 - N],     H(n_A + 1, n_A) = t sqrt((n_A + 1)(N - n_A)),
  T = (T_++ + T_--)/2,  t = (T_++ - T_--)/2,  Theta = <phi_+|cos 2 pi x|phi_->,  T_nn = 2 pi^2 n^2.
Ground state in the Z2-even sector (symmetric under n_A <-> N - n_A); lambda_0 = <n_+> = N/2 + <a_A^+ a_B>, lambda_1 = N - lambda_0.
Same Hamiltonian as julia/gp/two_mode.jl and python/critical_window_two_mode.py, there only on the GP orbitals.
  c+ = (1), c- = (0, 1)   ->  LMG (python/lmg_two_mode.py), checked.
Models:
  LMG    uniform + cos 2 pi x;
  GP     phi_+ / phi_- = even / odd harmonics of the GP (Hartree) orbital at (V0, N); uniform GP below the Hartree threshold = LMG;
  opt    c+ and c- minimise the two-mode energy (best two-mode state, variational: E_exact <= E_opt <= E_GP, E_LMG);
  exact  Cell(N, M), M = MODES[N] (N = 50: M = 5, 5e-5 from converged at V0 = -100, numpy_arrays_GP/exact_cell_convergence_deep.csv).

Usage (from the repository root):  python python/branch_two_mode.py
Output: numpy_arrays_GP/branch_two_mode.csv
  columns: N, V0, model (0 LMG, 1 GP, 2 opt, 3 exact), E_over_N, lambda0, lambda1, Theta, T, t
"""

import os
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_diag_cell import Cell, MODES, EPS  # noqa: E402
from critical_window_two_mode import gp_orbital, n as NPW, NMAX  # noqa: E402
from lmg_two_mode import ground as lmg  # noqa: E402

SIZES = (2, 5, 10, 20, 30, 50)
V0S = tuple(np.unique(np.concatenate([np.arange(-2.0, -14.0, -2.0), np.arange(-14.0, -30.25, -0.5), np.arange(-32.0, -50.0, -2.0),
                                      np.arange(-50.0, -100.5, -5.0)])))     # dense near threshold, for the insets
K = 12                                                                   # cell harmonics n = 0..K-1 for the orbitals
OUT = os.path.join("numpy_arrays_GP", "branch_two_mode.csv")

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


def optimise(N, V0, cp0, cm0):
    np_ = len(cp0)
    f = lambda x: solve(N, V0, *scalars(x[:np_], x[np_:]))[0]
    best = None
    for x0 in (np.concatenate([cp0, cm0]), np.concatenate([np.eye(len(EV))[0], np.eye(len(OD))[0]])):
        r = minimize(f, x0, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:np_], best.x[np_:]


def check_lmg():
    for N in (2, 5, 10, 21):
        for V in (-10.0, -25.0, -60.0):
            e, l0, l1 = solve(N, V, *scalars(np.array([1.0]), np.array([1.0])))
            E, L0, L1 = lmg(N, V)
            assert abs(e - E) < 1e-9 * max(1, abs(E)) and abs(l1 - L1) < 1e-8, (N, V, e, E, l1, L1)
    print("two-mode solver with c+ = (1), c- = (0, 1) reproduces LMG")


def main():
    check_lmg()
    rows = []
    for N in SIZES:
        cell = Cell(N, MODES[N])
        prev = None
        for V in sorted(V0S, reverse=True):                              # from weak coupling: warm starts
            E, L0, L1 = lmg(N, V)
            rows.append((N, V, 0, E / N, L0, L1, 1 / np.sqrt(2), EPS / 2, -EPS / 2))
            cp, cm = gp_cell(V, N)
            T, t, Th = scalars(cp, cm)
            e, l0, l1 = solve(N, V, T, t, Th)
            rows.append((N, V, 1, e / N, l0, l1, Th, T, t))
            if prev is not None and solve(N, V, *scalars(*prev))[0] < e:
                cp, cm = prev
            cp, cm = optimise(N, V, cp, cm)
            prev = (cp, cm)
            T, t, Th = scalars(cp, cm)
            e, l0, l1 = solve(N, V, T, t, Th)
            rows.append((N, V, 2, e / N, l0, l1, Th, T, t))
            ex = cell.ground(V)
            lam = np.sort(np.linalg.eigvalsh(cell.obdm()))[::-1]
            rows.append((N, V, 3, ex / N, lam[0], lam[1], np.nan, np.nan, np.nan))
            r = rows[-4:]
            print(f"N={N:2d} V0={V:6.0f}  E/N: LMG {r[0][3]:9.5f} GP {r[1][3]:9.5f} opt {r[2][3]:9.5f} exact {r[3][3]:9.5f}   "
                  f"lam1: LMG {r[0][5]:7.4f} GP {r[1][5]:7.4f} opt {r[2][5]:7.4f} exact {r[3][5]:7.4f}", flush=True)
        del cell
        np.savetxt(OUT, np.array(rows), delimiter=",", comments="", fmt="%.12g",
                   header="N,V0,model_0LMG_1GP_2opt_3exact,E_over_N,lambda0,lambda1,Theta,T,t")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
