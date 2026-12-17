"""
Convergence of the single-cell exact diagonalisation (python/exact_diag_cell.Cell) in the number of modes M, deep in the ordered phase.

For each (N, M): ground-state E/N, the natural occupations lambda_0, lambda_1, lambda_2, and the population of the highest mode
<n_{M-1}> (a direct measure of the truncation), at V0 in VGRID (swept from weak to strong coupling, each point starting Lanczos
from the previous one). The truncation is variational: E/N decreases monotonically with M towards the exact value.

Usage (from the repository root):  python python/exact_cell_convergence_deep.py
Output: numpy_arrays_GP/exact_cell_convergence_deep.csv
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell  # noqa: E402

VGRID = (-30.0, -50.0, -70.0, -100.0)
RUNS = [(20, M) for M in range(3, 9)] + [(50, M) for M in range(3, 7)]
OUT = os.path.join("numpy_arrays_GP", "exact_cell_convergence_deep.csv")
HEADER = "N,M,dim,V0,E_over_N,lambda0,lambda1,lambda2,n_highest_mode"

rows = []
for N, M in RUNS:
    t = time.time()
    c = Cell(N, M)
    for V in VGRID:
        E = c.ground(V)
        rho = c.obdm()
        lam = np.sort(np.linalg.eigvalsh(rho))[::-1]
        rows.append((N, M, c.dim, V, E / N, lam[0], lam[1], lam[2], rho[M - 1, M - 1]))
        print(f"N={N:3d} M={M} dim={c.dim:9d} V0={V:6.0f}  E/N={E / N:.8f}  lam={lam[0]:.4f} {lam[1]:.4f} {lam[2]:.3e}  "
              f"n_top={rho[M - 1, M - 1]:.2e}", flush=True)
    print(f"  ({time.time() - t:.0f} s)", flush=True)
    del c
    np.savetxt(OUT, np.array(rows), delimiter=",", header=HEADER, comments="", fmt="%.12g")   # saved after every (N, M)
print(f"Saved {OUT}")
