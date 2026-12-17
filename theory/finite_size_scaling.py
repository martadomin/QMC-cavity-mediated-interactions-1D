"""
Finite-size scaling in the critical window: exact many-body (single-cell diagonalisation, python/exact_diag_cell.Cell) against the
two-mode LMG model (python/lmg_two_mode.py).

Thresholds (both recorded): V_c = 2 pi^2 (N -> infinity, the LMG critical point and the mean-field threshold, threshold 0) and the finite-N
Hartree value V_c(N) = 2 pi^2 N/(N-1) (threshold 1, as in python/plots/plot_depletion_collapse.py, where the DMC exponent 0.47 was fitted).
    t = 1 - |V0| / V_c,   s = t N^(2/3)   (s > 0: uniform side, s < 0: ordered side).
Observables per (N, threshold, s):
  E0/N, lambda_0, lambda_1, lambda_2 of the Z2-even ground state (the cat);
  gap_eo   = E_odd,0 - E_even,0   (even-odd, tunnelling splitting of the cat doublet; the parity is (-1)^{sum of odd-n occupations},
                                    in LMG (-1)^{n_1});
  gap_even = E_even,1 - E_even,0   (lowest excitation in the even sector).
Exact: M = 4 modes for every N; checked against M + 1 (and M + 2 for small N), see column M and python/plots/plot_finite_size_scaling.py.
LMG: even and odd n_1 blocks diagonalised separately (no mixing of the nearly degenerate cat doublet).

Runs at below-normal priority with 2 BLAS threads, to leave the CPU to the DMC batch.

Usage (from the repository root):  python python/finite_size_scaling.py
Output: numpy_arrays_GP/finite_size_scaling.csv
  columns: model (0 LMG, 1 exact), N, M, threshold (0: 2 pi^2, 1: Hartree), s, V0, E0_over_N, lambda0, lambda1, lambda2, gap_eo, gap_even
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigsh  # noqa: E402

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:  # noqa: BLE001
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell  # noqa: E402
from common.two_mode import lmg_hamiltonian as hamiltonian, WR  # noqa: E402

S_GRID = np.round(np.linspace(-3.0, 3.0, 25), 4)
N_EXACT = (10, 15, 20, 30, 40, 50, 70, 100, 140, 200)
M_EXACT = 4
CHECK = [(N, 5) for N in (10, 15, 20, 30, 40, 50, 70)] + [(N, 6) for N in (10, 15, 20)]
N_LMG = (10, 15, 20, 30, 40, 50, 70, 100, 140, 200, 300, 500, 700, 1000, 1500, 2000, 3000)
OUT = os.path.join("numpy_arrays_GP", "finite_size_scaling.csv")
HEADER = "model_0LMG_1exact,N,M,threshold_0inf_1Hartree,s,V0,E0_over_N,lambda0,lambda1,lambda2,gap_eo,gap_even"


def v0_of(s, N, thr):
    Vc = WR if thr == 0 else WR * N / (N - 1)
    return -Vc * (1 - s * N ** (-2.0 / 3.0))


def sector(cell, V0, even, k, v0=None):
    """Lowest k energies of one Z2 sector (same operators as Cell.ground)."""
    f, mask = V0 / (2 * cell.N), cell.even if even else ~cell.even
    shift = cell.D.max() + abs(V0) * cell.N

    def matvec(v):
        v = v.ravel()
        o = v * mask
        return (cell.D * o + f * (cell.C @ (cell.C @ o) - cell.B @ o)) * mask + shift * (v - o)

    H = LinearOperator((cell.dim, cell.dim), dtype=float, matvec=matvec)
    start = mask / np.sqrt(mask.sum()) if v0 is None else v0
    w, v = eigsh(H, k=k, which="SA", tol=1e-11, ncv=min(40, cell.dim - 1), v0=start)
    o = np.argsort(w)
    return w[o], v[:, o]


def save(rows):
    np.savetxt(OUT, np.array(rows), delimiter=",", comments="", fmt="%.12g", header=HEADER)


rows = []
for N in N_LMG:
    n = np.arange(N + 1)
    for thr in (0, 1):
        for s in S_GRID:
            V = v0_of(s, N, thr)
            H = hamiltonian(N, V)
            ie, io = n % 2 == 0, n % 2 == 1
            we, Ue = np.linalg.eigh(H[np.ix_(ie, ie)])
            wo = np.linalg.eigvalsh(H[np.ix_(io, io)])
            n1 = Ue[:, 0] ** 2 @ n[ie]
            rows.append((0, N, 2, thr, s, V, we[0] / N, N - n1, n1, 0.0, wo[0] - we[0], we[1] - we[0]))
    print(f"LMG N={N} done", flush=True)
save(rows)

for N, M in [(N, M_EXACT) for N in N_EXACT] + CHECK:
    t = time.time()
    cell = Cell(N, M)
    for thr in (0, 1):
        ve = vo = None
        for s in S_GRID[::-1]:                                          # from the uniform side inwards (warm starts)
            V = v0_of(s, N, thr)
            we, Ve = sector(cell, V, True, 2, ve)
            wo, Vo = sector(cell, V, False, 1, vo)
            ve, vo = Ve[:, 0], Vo[:, 0]
            cell.v = ve
            lam = np.sort(np.linalg.eigvalsh(cell.obdm()))[::-1]
            rows.append((1, N, M, thr, s, V, we[0] / N, lam[0], lam[1], lam[2], wo[0] - we[0], we[1] - we[0]))
    print(f"exact N={N} M={M} dim={cell.dim} ({time.time() - t:.0f} s)", flush=True)
    save(rows)
    del cell
print(f"Saved {OUT}")
