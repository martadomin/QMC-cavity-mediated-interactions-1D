"""
Exact two-atom problem (N = 2, L = 2, g = 0) from the Mathieu equation. No GP, Bogoliubov or DMC input.

    H = -1/2 (d1^2 + d2^2) + (V0/2) cos(2 pi x1) cos(2 pi x2)            (units eps, x in lambda)

With u = x1 + x2, w = x1 - x2 and cos a cos b = [cos(a + b) + cos(a - b)]/2,
    H = h(u) + h(w),    h(u) = -d^2/du^2 + (V0/4) cos(2 pi u),
and with z = pi u, h = pi^2 [-d^2/dz^2 + 2 q cos 2z], q = V0 / (8 pi^2): Mathieu's equation y'' + (a - 2q cos 2z) y = 0 [DLMF 28.2.1].
Every level is E = pi^2 (alpha_u + alpha_w) with alpha a Mathieu characteristic value of the right Floquet class.

Floquet classes. A plane wave e^{i pi (m1 x1 + m2 x2)} on L = 2 is e^{i(mu z_u + nu z_w)}, mu = (m1 + m2)/2, nu = (m1 - m2)/2, and cos 2z shifts mu by 2:
    mu, nu even     -> pi-periodic solutions        (beta = 0: a_0, b_2, a_2, ...)
    mu, nu odd      -> 2 pi-periodic solutions      (beta = 1: a_1, b_1, a_3, ...)
    mu, nu in Z+1/2 -> Floquet exponent 1/2         (one atom with odd m: momentum pi = 2 pi / L)
m1, m2 integers requires mu, nu both integers or both half-integers. Bose symmetry (x1 <-> x2) is w -> -w: for integer classes the w factor is
even (ce-type, a_n only); for the half-integer class one symmetric state per Floquet level. Symmetries used to label the levels:
    shift of both atoms by lambda/2 (exchanges the two density-wave branches): (-1)^mu.
Sectors (lowest level each, relative to E0 = 2 pi^2 a_0):
    A  mu even, nu even   E0 (ground state ce_0(z_u) ce_0(z_w)) and A1 (first excitation inside the sector)
    B  mu odd,  nu odd    branch-odd, both atoms in lambda-periodic orbitals;           B0 = 2 pi^2 (a_1 - a_0) for q < 0
    D  mu odd,  nu even   branch-odd, both atoms with odd m;                             D0 = pi^2 (a_1 - a_0)
    E  mu even, nu odd    branch-even, both atoms with odd m;                            E0' = pi^2 (a_1 - a_0) (degenerate with D)
    C  mu, nu in Z+1/2    one atom with odd m;                                           C0 = 2 pi^2 (alpha_1/2 - a_0)
For q < 0, a_1(q) = b_1(|q|) and a_1 - a_0 is the tunnelling splitting of the lowest Mathieu band [DLMF 28.8.2]:
    b_1(h^2) - a_0(h^2) ~ 32 sqrt(2/pi) h^{3/2} e^{-4h},  h = sqrt|q|.   Energy:  a_0 ~ -2|q| + 2 sqrt|q| - 1/4 - 1/(32 sqrt|q|)   [DLMF 28.8.1];
    small q: a_0 = -q^2/2 + 7 q^4/128 + ...   [DLMF 28.6.1].

Ground state: ce_0(z) = sum_k alpha_k e^{2ikz} (alpha_{-k} = alpha_k), so
    Psi(x1, x2) = ce_0(pi (x1 + x2)) ce_0(pi (x1 - x2)) = sum C[n1, n2] e^{2 pi i (n1 x1 + n2 x2)},   C[n1, n2] = alpha_{(n1+n2)/2} alpha_{(n1-n2)/2}
on lambda-periodic orbitals (n1 + n2 even). OBDM rho = 2 C C (C symmetric, normalised), C = sum_i mu_i chi_i chi_i, lambda_i = 2 mu_i^2:
    lambda_0 = top of the even-n block, lambda_1 = top of the odd-n block (as python/obdm_eigs_vs_N.py), mu_1/mu_0 -> 1: cat.
Correlations: <cos 2 pi x1 cos 2 pi x2> (= 2 dE/dV0, checked), P(both atoms in the same kind of well, sign cos 2 pi x1 = sign cos 2 pi x2).

Usage (from the repository root):  python python/exact_N2.py
Output: numpy_arrays_GP/exact_N2.csv, numpy_arrays_GP/exact_N2_wavefunctions.npz
"""

import os

import numpy as np
from scipy.special import mathieu_a, mathieu_b

N = 2
K = 40                                       # Fourier modes e^{i(2k + beta) z}, |k| <= K (characteristic values match scipy to 1e-15)
VGRID = np.unique(np.concatenate([np.arange(0.0, -30.0, -1.0), np.arange(-30.0, -60.0, -0.5), np.arange(-60.0, -400.01, -2.5)]))[::-1]
VMAPS = (-10.0, -40.0, -100.0, -200.0, -400.0)
NG = 200                                     # real-space grid per lambda
k = np.arange(-K, K + 1)


def mathieu(q, beta):
    """Characteristic values and Fourier vectors (basis e^{i(2k + beta) z}) of Mathieu's equation for Floquet exponent beta."""
    H = np.diag((2.0 * k + beta) ** 2) + q * (np.eye(len(k), k=1) + np.eye(len(k), k=-1))
    return np.linalg.eigh(H)


def split_parity(q, beta):
    """(a-type, b-type) characteristic values for beta = 0 or 1, from the standard cosine / sine Fourier series [DLMF 28.4]:
    a_2r: {1/sqrt2, cos 2z, cos 4z, ...}   b_2r: {sin 2z, sin 4z, ...}   a_2r+1: {cos z, cos 3z, ...}   b_2r+1: {sin z, sin 3z, ...}."""
    r = np.arange(K + 1)
    off = q * np.ones(K)
    if beta == 0:
        Ha = np.diag((2.0 * r) ** 2) + np.diag(off, 1) + np.diag(off, -1)
        Ha[0, 1] = Ha[1, 0] = np.sqrt(2) * q
        Hb = np.diag((2.0 * r[1:]) ** 2) + np.diag(off[1:], 1) + np.diag(off[1:], -1)
    else:
        d = (2.0 * r + 1) ** 2
        Ha = np.diag(d) + np.diag(off, 1) + np.diag(off, -1); Ha[0, 0] += q
        Hb = np.diag(d) + np.diag(off, 1) + np.diag(off, -1); Hb[0, 0] -= q
    return np.linalg.eigvalsh(Ha), np.linalg.eigvalsh(Hb)


def analyse(V0, maps):
    q = V0 / (8 * np.pi ** 2)
    a_e, b_e = split_parity(q, 0)                # beta = 0: a_0, a_2, ... / b_2, b_4, ...
    a_o, b_o = split_parity(q, 1)                # beta = 1: a_1, a_3, ... / b_1, b_3, ...
    half = mathieu(q, 0.5)[0]                    # beta = 1/2
    pi2 = np.pi ** 2
    a0 = a_e[0]
    E0 = 2 * pi2 * a0
    all_e, all_o = np.sort(np.concatenate([a_e, b_e])), np.sort(np.concatenate([a_o, b_o]))
    lev = {                                      # (u values) x (w values), Bose-allowed
        "A": np.sort(np.add.outer(all_e[:6], a_e[:6]).ravel()),
        "B": np.sort(np.add.outer(all_o[:6], a_o[:6]).ravel()),
        "D": np.sort(np.add.outer(all_o[:6], a_e[:6]).ravel()),
        "E": np.sort(np.add.outer(all_e[:6], a_o[:6]).ravel()),
        "C": np.sort(np.add.outer(half[:6], half[:6]).ravel()),
    }
    gaps = (pi2 * lev["A"][1] - E0, pi2 * lev["B"][0] - E0, pi2 * lev["B"][1] - E0, pi2 * lev["D"][0] - E0, pi2 * lev["E"][0] - E0,
            pi2 * lev["C"][0] - E0)
    # ground state ce_0: alpha_k on e^{2ikz}
    w, v = mathieu(q, 0)
    al = v[:, 0] * np.sign(v[K, 0])
    n = np.arange(-K, K + 1)
    C = np.zeros((len(n), len(n)))
    for i, n1 in enumerate(n):
        for j, n2 in enumerate(n):
            if (n1 + n2) % 2 == 0 and abs((n1 + n2) // 2) <= K and abs((n1 - n2) // 2) <= K:
                C[i, j] = al[(n1 + n2) // 2 + K] * al[(n1 - n2) // 2 + K]
    C /= np.linalg.norm(C)
    even = n % 2 == 0
    m0, X0 = np.linalg.eigh(C[np.ix_(even, even)])
    m1, X1 = np.linalg.eigh(C[np.ix_(~even, ~even)])
    i0, i1 = np.argmax(np.abs(m0)), np.argmax(np.abs(m1))
    l0, l1 = 2 * m0[i0] ** 2, 2 * m1[i1] ** 2
    x = -0.25 + np.arange(NG) / NG
    ce0 = lambda z: np.real(np.exp(2j * np.outer(z, k)) @ al)
    Psi = ce0(np.pi * (x[:, None] + x[None, :]).ravel()).reshape(NG, NG) * ce0(np.pi * (x[:, None] - x[None, :]).ravel()).reshape(NG, NG)
    P2 = Psi ** 2 / np.sum(Psi ** 2)
    cs = np.cos(2 * np.pi * x)
    coscos = cs @ P2 @ cs
    same = np.sum(P2 * (np.sign(cs)[:, None] * np.sign(cs)[None, :] > 0))
    row = (V0, q, E0 / N, pi2 * mathieu_a(0, abs(q)), a0, a_o[0], b_o[0], b_e[0], half[0], *gaps, l0, l1, N - l0 - l1, m1[i1] / m0[i0], coscos, same)
    if maps is not None:
        E = np.exp(2j * np.pi * np.outer(x, n))
        chi0 = (E[:, even] @ X0[:, i0]).real / np.sqrt(2)
        chi1 = (E[:, ~even] @ X1[:, i1]).real / np.sqrt(2)
        chi0 *= np.sign(chi0[NG // 4]); chi1 *= np.sign(chi1[NG // 4])
        uu = np.linspace(-0.5, 0.5, 401)
        f = ce0(np.pi * uu)
        maps[f"V{V0:g}"] = dict(Psi=Psi, chi0=chi0, chi1=chi1, ce0=f / np.sqrt(np.trapz(f ** 2, uu)))
    return row, x


def main():
    for q in (0.5, 2.0, 5.0):                    # check against scipy (q > 0)
        a_e, b_e = split_parity(q, 0); a_o, b_o = split_parity(q, 1)
        err = max(abs(a_e[0] - mathieu_a(0, q)), abs(b_e[0] - mathieu_b(2, q)), abs(a_o[0] - mathieu_a(1, q)), abs(b_o[0] - mathieu_b(1, q)))
        assert err < 1e-10, (q, err)
    rows, maps = [], {}
    for V0 in VGRID:
        row, x = analyse(V0, maps if V0 in VMAPS else None)
        rows.append(row)
    A = np.array(rows)
    dE = np.gradient(N * A[:, 2], A[:, 0])                            # Hellmann-Feynman: dE/dV0 = <cos cos>/2
    print(f"max |E/N - pi^2 a_0(|q|) scipy| = {np.max(np.abs(A[:, 2] - A[:, 3])):.1e}, "
          f"max |<cos cos> - 2 dE/dV0| = {np.max(np.abs(A[2:-2, -2] - 2 * dE[2:-2])):.1e}")
    np.savetxt(os.path.join("numpy_arrays_GP", "exact_N2.csv"), A, delimiter=",", comments="", fmt="%.12g",
               header="V0,q,E_over_N,E_over_N_scipy,a0,a1,b1,b2,alpha_half,gap_A1,gap_B0,gap_B1,gap_D0,gap_E0,gap_C0,"
                      "lambda0,lambda1,N_minus_l0_minus_l1,mu1_over_mu0,coscos,P_same_wells")
    np.savez(os.path.join("numpy_arrays_GP", "exact_N2_wavefunctions.npz"), x=x, u=np.linspace(-0.5, 0.5, 401), V0=np.array(VMAPS),
             **{f"{kk}_{qq}": vv[qq] for kk, vv in maps.items() for qq in vv})
    print("Saved numpy_arrays_GP/exact_N2.csv, numpy_arrays_GP/exact_N2_wavefunctions.npz")
    for V0 in (0, -10, -40, -100, -200, -400):
        r = A[np.argmin(np.abs(A[:, 0] - V0))]
        print(f"V0={r[0]:6.0f} q={r[1]:6.3f} E/N={r[2]:9.4f}  gaps A1,B0,B1,D0,E0,C0 = {' '.join(f'{g:7.3f}' for g in r[9:15])}  "
              f"l0={r[15]:.4f} l1={r[16]:.4f} rest={r[17]:.1e} mu1/mu0={r[18]:.3f} <cc>={r[19]:.3f} Psame={r[20]:.3f}")


if __name__ == "__main__":
    main()
