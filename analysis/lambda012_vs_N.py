"""
lambda_0, lambda_1, lambda_2 (the three largest one-body density-matrix eigenvalues) against N at V0 = -10, -20, -30, -50, -100.

  exact: exact diagonalisation in one cell (common/exact_cell.Cell, M = MODES[N] even cell orbitals phi_n = sqrt2 cos(2 pi n x), the
         Z2-even ground state = the cat). Odd-in-x orbitals are empty by symmetry, so the M x M matrix rho is the whole OBDM block. The ground
         state has even parity, so rho does not mix even and odd n: lambda_0 = top of the even-n block (phi_+), lambda_1 = top of the odd-n
         block (phi_-), lambda_2 = the next largest of either block. Variational in M; checked against M + 1 where cheap (column dM).
  DMC:   the same three from the extrapolated DMC matrices (same files and projection as analysis/obdm_eigs_vs_N.py: cat runs, single-branch runs
         for V0 <= -29). lambda_2 there is at the statistical noise of the matrix (N = 2: exact lambda_2 < 1.4e-3, DMC gives ~0.01), so it is
         only an upper bound / noise floor; the noise of one mode occupation is saved with it.

Usage (from the repository root):  python analysis/lambda012_vs_N.py
  VMC:   the same from the VMC matrix, 2 (DMC mixed) - (extrapolated), as estimator 0 in analysis/obdm_eigs_vs_N.py.
  mixed: the same from the DMC mixed matrix <Psi_T|rho|Phi_0> (obdm_ files).

DMC/VMC rows use the tau = 32 cat runs (32000 steps) where they exist, else the tau = 8 runs; column M holds their number of steps.

lambda2_cos3: lambda_2 of the DMC/VMC matrix projected on cos(2 pi n x), n <= 3 (the sine orbitals are empty by symmetry; keeping them,
  and high n, adds pure-noise eigenvalues that bias lambda_2 upwards). n2: <phi2|rho|phi2>, occupation of the exact lambda_2 natural
  orbital, linear in rho (no eigenvalue bias), error = noise. For the exact rows both equal lambda_2.

Output: results/obdm/lambda012_vs_N.csv   (N, V0, source 0 exact / 1 DMC extrapolated / 2 VMC / 3 DMC mixed, lambda0, lambda1, lambda2,
        noise, M or steps, dM, lambda2_cos3, n2)
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell, MODES  # noqa: E402
from analysis.obdm_eigs_vs_N import runs, BRANCH_FROM, NMAX, measure  # noqa: E402
from common.obdm import symmetrize  # noqa: E402

V0S = (-10.0, -20.0, -30.0, -50.0, -100.0)
SIZES = (2, 3, 5, 7, 10, 15, 20, 30, 40, 50)
LONG_STEPS = 32000                                                     # higher-statistics runs (tau = 32), preferred where present
CHECK_M = (2, 3, 5, 7, 10, 15, 20)                                    # sizes where M + 1 is cheap enough to check convergence


K_COS = 3                                                              # cosine-only projection: cos(2 pi n x), n = 0..K_COS


def split(rho_even, rho_odd):
    e = np.sort(np.linalg.eigvalsh(rho_even))[::-1]
    o = np.sort(np.linalg.eigvalsh(rho_odd))[::-1]
    rest = np.concatenate([e[1:], o[1:]])
    return e[0], o[0], rest.max() if len(rest) else 0.0


def lambda2_vector(rho):
    """Natural orbital of lambda_2 in the cosine basis n = 0..M-1 (rho M x M, parity blocks n even / odd): eigenvector of the second
    eigenvalue of the block where it is largest."""
    M = len(rho)
    n = np.arange(M)
    best, vec = -np.inf, None
    for par in (0, 1):
        idx = np.where(n % 2 == par)[0]
        w, v = np.linalg.eigh(rho[np.ix_(idx, idx)])
        if len(w) > 1 and w[-2] > best:
            best, vec = w[-2], np.zeros(M)
            vec[idx] = v[:, -2]
    return vec


def exact(N, M):
    """{V0: (lambda0, lambda1, lambda2, phi2)}, phi2 = lambda_2 natural orbital in the cosine basis phi_n = sqrt2 cos(2 pi n x)."""
    c = Cell(N, M)
    out = {}
    for V in sorted(V0S, reverse=True):                                # from weak coupling, each Lanczos run starts from the last vector
        c.ground(V)
        rho = c.obdm()
        n = np.arange(M)
        out[V] = (*split(rho[np.ix_(n % 2 == 0, n % 2 == 0)], rho[np.ix_(n % 2 == 1, n % 2 == 1)]), lambda2_vector(rho))
    return out


def cosine_block(C, ns, K):
    """C (plane waves e^{2 pi i k x}, k = ns) projected on the even-in-x orbitals 1, sqrt2 cos(2 pi n x), n = 1..K (normalised as the plane
    waves); the odd (sine) orbitals are empty by the reflection symmetry of each atom, so dropping them removes pure-noise eigenvalues."""
    U = np.zeros((len(ns), K + 1))
    U[ns == 0, 0] = 1.0
    for n in range(1, K + 1):
        U[ns == n, n] = U[ns == -n, n] = 1 / np.sqrt(2)
    return U.T @ C @ U


def dmc(N, phi2, vmc=False, mixed=False):
    """{V0: (lambda0, lambda1, lambda2, noise, steps, lambda2_cos, n2)} of the extrapolated DMC matrix, with vmc=True of the VMC matrix
    2 mixed - extrapolated (as estimator 0 in analysis/obdm_eigs_vs_N.py), with mixed=True of the DMC mixed matrix.
    lambda2_cos: lambda_2 of the matrix projected on cos(2 pi n x), n <= K_COS. n2 = <phi2|rho|phi2>, the occupation of the exact lambda_2
    natural orbital (phi2[V0], cosine basis): linear in rho, so no eigenvalue bias; its error is the noise of one mode occupation."""
    cat, br = runs("data/numpy_arrays_DMC_cat", N), runs("data/numpy_arrays_DMC_branch", N)
    cat32 = runs("data/numpy_arrays_DMC_cat", N, LONG_STEPS)                   # higher-statistics cat runs (tau = 32), used where they exist
    out = {}
    for V in V0S:
        if V in cat32:
            f, steps = cat32[V], LONG_STEPS
        else:
            use_branch = V in br and (V not in cat or V <= BRANCH_FROM)
            f, steps = (br if use_branch else cat).get(V), 8000
        if f is None:
            continue
        Mx = np.load(f)
        if vmc:
            Mx = 2 * np.load(f.replace("obdm_extrap_", "obdm_")) - Mx
        elif mixed:
            Mx = np.load(f.replace("obdm_extrap_", "obdm_"))
        L = float(N)
        S = symmetrize(Mx, L)
        nb = S.shape[0]
        dx = L / nb
        x = (np.arange(nb) + 0.5) * dx
        ns = np.arange(-NMAX, NMAX + 1)
        P = np.column_stack([np.sqrt(1 / L) * np.exp(2j * np.pi * k * x) for k in ns])
        s = np.sinc(ns * dx)
        C = (P.conj().T @ S @ P).real * dx * dx / np.outer(s, s)
        ev = ns % 2 == 0
        Kc = max(K_COS, len(phi2[V]) - 1)
        Cc = cosine_block(C, ns, Kc)
        m = np.arange(Kc + 1)
        small = m <= K_COS
        Cs = Cc[np.ix_(small, small)]
        l2c = split(Cs[np.ix_(m[small] % 2 == 0, m[small] % 2 == 0)], Cs[np.ix_(m[small] % 2 == 1, m[small] % 2 == 1)])[2]
        g = np.zeros(Kc + 1)
        g[:len(phi2[V])] = phi2[V]
        out[V] = (*split(C[np.ix_(ev, ev)], C[np.ix_(~ev, ~ev)]), measure(Mx, N)[2], steps, l2c, g @ Cc @ g)
    return out


if __name__ == "__main__":
    rows = []
    for N in SIZES:
        t = time.time()
        M = MODES[N]
        ex = exact(N, M)
        ex1 = exact(N, M + 1) if N in CHECK_M else {}
        for V, (l0, l1, l2, _) in ex.items():
            dM = abs(ex1[V][2] - l2) if V in ex1 else np.nan                 # change of lambda_2 with one more orbital
            rows.append((N, V, 0, l0, l1, l2, 0.0, M, dM, l2, l2))
        phi2 = {V: r[3] for V, r in ex.items()}
        for src, kw in ((1, {}), (2, {"vmc": True}), (3, {"mixed": True})):       # column M holds the DMC steps for these rows
            for V, (l0, l1, l2, noise, steps, l2c, n2) in dmc(N, phi2, **kw).items():
                rows.append((N, V, src, l0, l1, l2, noise, steps, np.nan, l2c, n2))
        print(f"N={N} M={M} {time.time() - t:.0f} s", flush=True)
    np.savetxt(os.path.join("results", "obdm", "lambda012_vs_N.csv"), np.array(rows), delimiter=",", comments="", fmt="%.10g",
               header="N,V0,source_0exact_1DMCextrap_2VMC_3DMCmixed,lambda0,lambda1,lambda2,noise,M,dlambda2_M+1,lambda2_cos3,n2")
    print("Saved results/obdm/lambda012_vs_N.csv")
