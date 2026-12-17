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

EPS = 2 * np.pi ** 2
MODES = {2: 8, 3: 8, 5: 8, 7: 8, 10: 7, 15: 7, 20: 6, 25: 6, 30: 6, 35: 5, 40: 5, 50: 5, 100: 4, 200: 4}
VGRID = np.unique(np.concatenate([np.arange(-85.0, -30.0, 2.5), np.arange(-30.0, -15.0, 0.5), np.arange(-15.0, 0.0, 1.0)]))


def basis(N, M):
    bars = np.array(list(itertools.combinations(range(N + M - 1), M - 1)), dtype=np.int64)
    edges = np.column_stack([-np.ones(len(bars), dtype=np.int64), bars, np.full(len(bars), N + M - 1, dtype=np.int64)])
    return np.diff(edges, axis=1) - 1


def _op(S, keys, order, pw, m, n):
    """a+_m a_n, m != n."""
    src = np.where(S[:, n] > 0)[0]
    amp = np.sqrt(S[src, n] * (S[src, m] + 1.0))
    dst = order[np.searchsorted(keys[order], keys[src] + pw[m] - pw[n])]
    return csr_matrix((amp, (dst, src)), shape=(len(S), len(S)))


class Cell:
    """Operators for N bosons in M modes; ground(V0) restarts Lanczos from the previous vector."""

    def __init__(self, N, M):
        self.N, S = N, basis(N, M)
        self.dim = len(S)
        pw = (N + 1) ** np.arange(M, dtype=np.int64)
        keys = S @ pw
        order = np.argsort(keys)
        c = np.zeros((M, M))
        for m in range(M - 1):
            c[m, m + 1] = c[m + 1, m] = 1 / np.sqrt(2) if m == 0 else 0.5
        c2 = c @ c
        R = [_op(S, keys, order, pw, m + 1, m) for m in range(M - 1)]
        self.C = sum((c[m, m + 1] * (R[m] + R[m].T) for m in range(M - 1)), csr_matrix((self.dim, self.dim)))
        B = diags(S @ np.diag(c2)).tocsr()
        for m in range(M - 2):
            A = _op(S, keys, order, pw, m + 2, m)
            B = B + c2[m, m + 2] * (A + A.T)
        self.B = B
        self.D = EPS * (S @ (np.arange(M, dtype=float) ** 2))
        self.S, self.keys, self.order, self.pw, self.M = S, keys, order, pw, M
        self.even = (S[:, 1::2].sum(axis=1) % 2 == 0)                                   # Z2 (x -> x + 1/2) even sector: phi_n -> (-1)^n phi_n
        self.v = None

    def ground(self, V0):
        """Lowest energy in the Z2-even sector, where the nodeless ground state lives; the odd sector is pushed to the top of the spectrum, so the vector is the cat, not a mixture."""
        f = V0 / (2 * self.N)
        shift = self.D.max()

        def matvec(v):
            v = v.ravel()
            e = v * self.even
            return (self.D * e + f * (self.C @ (self.C @ e) - self.B @ e)) * self.even + shift * (v - e)

        H = LinearOperator((self.dim, self.dim), dtype=float, matvec=matvec)
        v0 = self.even / np.sqrt(self.even.sum()) if self.v is None else self.v
        w, v = eigsh(H, k=1, which="SA", tol=1e-9, ncv=min(40, self.dim - 1), v0=v0)
        self.v = v[:, 0]
        return w[0]

    def obdm(self):
        """<a+_m a_n> of the last ground state. The other orbitals (odd in x, or not lambda-periodic) are empty by symmetry, so this block is the whole one-body density matrix."""
        S, v, M = self.S, self.v, self.M
        rho = np.diag((v ** 2) @ S.astype(float))
        for m in range(M):
            for n in range(m + 1, M):
                rho[m, n] = rho[n, m] = v @ (_op(S, self.keys, self.order, self.pw, m, n) @ v)
        return rho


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
