"""
Exact diagonalisation of N bosons in M cell modes (phi_0 = 1, phi_n = sqrt2 cos 2 pi n x), g = 0, Z2-even sector.
Moved unchanged from theory/exact_diag_cell.py, which keeps the tables and convergence checks.
"""

import itertools

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh

EPS = 2 * np.pi ** 2


MODES = {2: 8, 3: 8, 5: 8, 7: 8, 10: 7, 15: 7, 20: 6, 25: 6, 30: 6, 35: 5, 40: 5, 50: 5, 100: 4, 200: 4}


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
