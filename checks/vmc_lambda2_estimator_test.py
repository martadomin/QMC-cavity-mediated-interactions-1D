"""
VMC test of OBDM mode-occupation estimators for lambda_2 (g = 0), before touching the DMC code.

Trial: the exact M-mode ground state of python/exact_diag_cell.Cell(N, M) (cat sector), written in real space as
    Psi(x_1..x_N) = sum_n v_n sqrt(prod_k n_k! / N!) e_n(x),   e_n = coefficient of prod_k t_k^{n_k} in prod_i (sum_k t_k phi_k(x_i)),
phi_0 = 1, phi_k = sqrt2 cos(2 pi k x) (one cell; Psi has period 1 in every x_i, so positions are sampled in [0, 1)).
With this trial VMC must reproduce the Cell natural occupations exactly: any deviation is estimator bias.

Occupation of a known orbital u (cell-normalised):  n_u = < sum_i u(x_i) avg_{x'} [u(x') Psi(..x'..)/Psi(..x_i..)] >_{|Psi|^2}
with x' uniform in one cell. Four ways to do the x' average, on the same configurations:
  A1: one random x' per particle (as julia/src/sampler.jl accumulate_obdm!, but projected directly instead of binned),
  A8: K = 8 random x' per particle (same cost as Q8),
  Q4, Q8, Q16: 4-, 8- or 16-point uniform grid with a random offset (unbiased for any periodic trial; Q8 is exact for the mode trial, whose integrand is a
      trigonometric polynomial of degree <= 2M - 2 < 8).
u = the three natural orbitals of the exact Cell(N, M) rho (mode trial) or of the Q8 average (Jastrow trial).
Second trial: Psi = exp(b C^2/(2N)), C = sum_i cos(2 pi x_i), a Jastrow-type cat trial outside any finite mode space, where the grid is not exact.

Error bars: 20 blocks of the series of walker-averaged measurements. sigma_1 = standard deviation of one measurement of one walker
(the noise per sample, compared at equal configurations); "eff" = variance x cost relative to A1 (cost = Psi ratios per particle).

Usage (from the repository root):  python python/vmc_lambda2_estimator_test.py
Output: numpy_arrays_OBDM/vmc_lambda2_estimator_test.csv
"""

import itertools
import os
import sys
import time
from math import lgamma

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell  # noqa: E402

CASES = [(10, -20.0), (10, -30.0), (10, -50.0), (20, -30.0)]
JASTROW = [(10, 2.0), (20, 2.0)]                                  # (N, b) for the Jastrow-type trial
M = 3
K = 8
WALKERS = 400
SWEEPS, BURN, NBLOCK = 900, 100, 20
rng = np.random.default_rng(12345)


def phi(x):
    k = np.arange(M)
    return np.where(k == 0, 1.0, np.sqrt(2) * np.cos(2 * np.pi * k * x[..., None]))


class ModeTrial:
    def __init__(self, N, V0):
        cell = Cell(N, M)
        cell.ground(V0)
        w, U = np.linalg.eigh(cell.obdm())
        self.lam, self.nat = w[::-1], U[:, ::-1]                        # natural occupations / orbitals (mode basis), descending
        self.N = N
        C = [np.array([c for c in itertools.product(range(j + 1), repeat=M) if sum(c) == j]) for j in range(N + 1)]
        idx = [{tuple(c): a for a, c in enumerate(Cj)} for Cj in C]
        E = np.eye(M, dtype=int)
        self.up = [[np.array([idx[j + 1][tuple(c + E[k])] for c in C[j]]) for k in range(M)] for j in range(N)]
        self.size = [len(Cj) for Cj in C]
        self.w = np.zeros(self.size[N])
        for s, c in zip(cell.S, cell.v):
            self.w[idx[N][tuple(s)]] = c * np.exp(0.5 * (sum(lgamma(n + 1) for n in s) - lgamma(N + 1)))

    def psi(self, X):
        """X: (B, N) positions -> (B,) amplitudes."""
        P = np.ones((len(X), 1))
        for j in range(self.N):
            F = phi(X[:, j])
            Pn = np.zeros((len(X), self.size[j + 1]))
            for k in range(M):
                Pn[:, self.up[j][k]] += F[:, k, None] * P
            P = Pn
        return P @ self.w


def blocks(series):
    b = np.array([s.mean(axis=0) for s in np.array_split(series, NBLOCK)])
    return series.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(NBLOCK)


class CollectiveJastrow:
    """Psi = exp(b C^2 / (2N)), C = sum_i cos(2 pi x_i): a Jastrow-type cat trial, not in any finite mode space (the K-point grid is not exact)."""

    def __init__(self, N, b):
        self.N, self.b = N, b
        self.lam, self.nat = None, None                                  # no exact reference: natural orbitals from the Q8 average

    def psi(self, X):
        C = np.cos(2 * np.pi * X).sum(axis=1)
        return np.exp(self.b * C ** 2 / (2 * self.N))


def run(T, N, MP, label):
    """VMC with trial T; per-sample estimators of the MP x MP mode matrix rho_kl = <sum_i phi_k(x_i) avg[phi_l(x') R]>."""
    t0 = time.time()
    W = WALKERS
    X = rng.random((W, N))
    ps = T.psi(X)
    est = (("A1", "rand", 1), ("A8", "rand", K), ("Q4", "grid", 4), ("Q8", "grid", K), ("Q16", "grid", 16))
    S = {e[0]: [] for e in est}
    acc_tot = 0.0
    k = np.arange(MP)
    ph = lambda x: np.where(k == 0, 1.0, np.sqrt(2) * np.cos(2 * np.pi * k * x[..., None]))
    for sweep in range(SWEEPS):
        for i in range(N):
            Xn = X.copy()
            Xn[:, i] = rng.random(W)
            pn = T.psi(Xn)
            acc = rng.random(W) < (pn / ps) ** 2
            X[acc], ps[acc] = Xn[acc], pn[acc]
            acc_tot += acc.mean()
        if sweep < BURN:
            continue
        val = {e[0]: np.zeros((W, MP, MP)) for e in est}
        for i in range(N):
            pi = ph(X[:, i])                                              # (W, MP)
            xr = rng.random((W, K))
            for name, kind, kk in est:
                if name == "A1":
                    continue
                xp = xr[:, :kk] if kind == "rand" else (rng.random((W, 1)) + np.arange(kk)) / kk % 1.0
                Xr = np.repeat(X, kk, axis=0)
                Xr[:, i] = xp.ravel()
                R = (T.psi(Xr) / np.repeat(ps, kk)).reshape(W, kk)
                g = ph(xp) * R[:, :, None]                                # (W, kk, MP)
                val[name] += pi[:, :, None] * g.mean(axis=1)[:, None, :]
                if name == "A8":
                    val["A1"] += pi[:, :, None] * g[:, 0, None, :]
        for name in S:
            S[name].append(0.5 * (val[name] + val[name].transpose(0, 2, 1)))
    S = {e: np.array(v) for e, v in S.items()}                          # (sweeps, W, MP, MP)
    if T.nat is None:
        w, U = np.linalg.eigh(S["Q8"].mean(axis=(0, 1)))
        lam_ref, U = w[::-1], U[:, ::-1]
    else:
        lam_ref, U = T.lam, np.vstack([T.nat, np.zeros((MP - len(T.nat), T.nat.shape[1]))])
    print(f"\n{label}  reference lambda = {lam_ref[0]:.5f} {lam_ref[1]:.5f} {lam_ref[2]:.3e}   "
          f"acceptance {acc_tot / (SWEEPS * N):.2f}   {time.time() - t0:.0f} s")
    sig_A1 = None
    for name, kind, kk in est:
        L = np.einsum("swkl,kj,lj->swj", S[name], U[:, :3], U[:, :3])   # occupations of the three natural orbitals, per sample
        mean, err = blocks(L.mean(axis=1))
        sig1 = L.reshape(-1, 3).std(axis=0)
        sig_A1 = sig1[2] if sig_A1 is None else sig_A1
        eff = sig1[2] ** 2 * kk / sig_A1 ** 2
        print(f"  {name}:  lam0 {mean[0]:.4f}+-{err[0]:.4f}  lam1 {mean[1]:.4f}+-{err[1]:.4f}  "
              f"lam2 {mean[2]:+.3e}+-{err[2]:.1e}  sigma_1(lam2) {sig1[2]:.2e}  var*cost/A1 {eff:.2e}")
        rows.append([N, V0, B, ["A1", "A8", "Q4", "Q8", "Q16"].index(name), kk, lam_ref[2], mean[2], err[2], sig1[2], mean[0], err[0],
                     mean[1], err[1]])


rows = []
for N, V0 in CASES:
    B = np.nan
    run(ModeTrial(N, V0), N, M, f"N={N} V0={V0}, exact {M}-mode trial")
for N, B in JASTROW:
    V0 = np.nan
    run(CollectiveJastrow(N, B), N, 4, f"N={N}, Jastrow trial exp(b C^2/2N), b={B}")

os.makedirs("numpy_arrays_OBDM", exist_ok=True)
np.savetxt(os.path.join("numpy_arrays_OBDM", "vmc_lambda2_estimator_test.csv"), np.array(rows), delimiter=",",
           header="N,V0,b_jastrow,estimator_0A1_1A8_2Q4_3Q8_4Q16,cost,lambda2_ref,lambda2_vmc,err,sigma1,lambda0_vmc,err0,lambda1_vmc,err1",
           comments="", fmt="%.8g")
print("\nSaved numpy_arrays_OBDM/vmc_lambda2_estimator_test.csv")
