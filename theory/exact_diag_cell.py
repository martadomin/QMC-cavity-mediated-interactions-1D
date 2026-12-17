"""
Exact ground-state energy at g = 0 by diagonalisation in a single cell.

H depends on each x_i only through x_i mod lambda and is even in each x_i separately, so every atom has its own translation and reflection symmetry and the nodeless ground state
lives in the even, lambda-periodic orbitals phi_0 = 1, phi_n = sqrt(2) cos(2 pi n x), n = 0..M-1. The energy does not depend on L = N. With N bosons in these M modes,
    H = sum_n e n^2 a+_n a_n + V0/(2N) (C^2 - sum_i c_i^2),   e = 2 pi^2,   C = sum_i c_i,   c = cos(2 pi x) projected on the M orbitals.
The truncation is variational. Only g = 0 has this structure: a contact term couples the atoms' cells and breaks the symmetry per atom.

Usage (from the repository root):  python python/exact_diag_cell.py          full table, numpy_arrays_GP/exact_cell_energies.csv
                                   python python/exact_diag_cell.py --check  energy against the number of modes at the strongest coupling
"""

import itertools
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import EPS, MODES, basis, _op, Cell  # noqa: E402  (moved to common/)

VGRID = np.unique(np.concatenate([np.arange(-85.0, -30.0, 2.5), np.arange(-30.0, -15.0, 0.5), np.arange(-15.0, 0.0, 1.0)]))


def table(N):
    cell = Cell(N, MODES[N])
    t = time.time()
    rows = [(N, V, cell.ground(V) / N, MODES[N]) for V in VGRID[::-1]]                  # from weak coupling, each point starting from the last
    print(f"N={N} M={MODES[N]} dim={cell.dim} {time.time() - t:.0f} s", flush=True)
    return rows


CHECK = {2: (3, 4, 5, 6, 8), 10: (3, 4, 5, 6, 7, 8), 20: (3, 4, 5, 6, 7), 40: (3, 4, 5, 6), 100: (3, 4, 5)}
CHECK_V = (-10.0, -20.0, -25.0, -50.0, -85.0)


def check_one(N):
    """Energy, N - lambda_0 and the population of the highest orbital against the number of orbitals M."""
    rows = []
    for M in CHECK[N]:
        c = Cell(N, M)
        for V in CHECK_V:
            E = c.ground(V)
            rho = c.obdm()
            rows.append((N, V, M, c.dim, E, N - np.linalg.eigvalsh(rho)[-1], rho[M - 1, M - 1]))
        print(f"N={N} M={M} done", flush=True)
    return rows


if __name__ == "__main__":
    if "--check" in sys.argv:
        with mp.Pool(5) as p:
            res = p.map(check_one, list(CHECK), chunksize=1)
        A = np.array([r for rr in res for r in rr])
        np.savetxt(os.path.join("numpy_arrays_GP", "exact_cell_convergence.csv"), A, delimiter=",", comments="", fmt="%.12g", header="N,V0,M,dim,E,N_minus_lambda0,n_highest_orbital")
        print("Saved numpy_arrays_GP/exact_cell_convergence.csv")
    else:
        with mp.Pool(8) as p:
            res = p.map(table, list(MODES), chunksize=1)
        A = np.array([r for rr in res for r in rr])
        A = A[np.lexsort((-A[:, 1], A[:, 0]))]
        np.savetxt(os.path.join("numpy_arrays_GP", "exact_cell_energies.csv"), A, delimiter=",", comments="", fmt="%.10g", header="N,V0,E_over_N,modes")
        print("Saved numpy_arrays_GP/exact_cell_energies.csv")
