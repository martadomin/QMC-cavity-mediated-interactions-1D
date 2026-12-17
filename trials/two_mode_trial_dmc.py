"""
Test of a two-mode (LMG-type) cat trial function for lambda_2, with a small self-contained VMC / DMC (no change to the Julia code).

g = 0: every atom only feels x mod 1, so the whole calculation is done in one cell, x in [0, 1) (exact for the lambda-periodic ground
state, as in python/exact_diag_cell.py).  H = sum_i -1/2 d^2/dx_i^2 + V0/(2N) (C^2 - sum_i c_i^2),  c = cos 2 pi x,  C = sum_i c_i.

Trial:  Psi_T = Psi_2M(x_1..x_N) * exp(sum_k p_k O_k)
  Psi_2M = sum_n A_n E_n,  E_n = coefficient of t^n in prod_j (e(x_j) + t o(x_j)),  A_n = a_n / sqrt(binom(N, n))
           e, o = lambda_0 and lambda_1 natural orbitals of exact diagonalisation (even / odd under x -> x + 1/2); a_n = ground state of
           the two-mode Hamiltonian in these orbitals (|N - n, n>, n even: the Z2-even cat). E_n by a recursion, O(N^2) per particle.
  Jastrow, linear in its parameters (h_m = cos 2 pi m x, T_m = sum_i h_m(x_i); every term even in x and under x -> x + 1/2):
           one-body O = sum_i h_m(x_i), m in ONE;   pair O = (T_m T_n - sum_i h_m h_n(x_i)) / N, (m, n) in PAIRS, m + n even.
           --jastrow small: ONE = (2,), PAIRS = (1,1), (1,3), (3,3), (2,2)          (5 parameters, the first test)
           --jastrow big:   ONE = (2, 4, 6), PAIRS = all m <= n <= 5 with m + n even  (12 parameters)
  The parameters minimise the VMC energy: correlated sampling on a fixed sample (~10^5 configurations), analytic gradient (the Jastrow
  is linear in p, so E_L(p) and dE/dp are closed forms on the sample), L-BFGS; the step is halved while the effective sample size of the
  reweighting is below 1/2; new sample, repeat (rounds).
Psi_2M alone has no phi_2 component, so n2 = <phi2|rho|phi2> is exactly 0 in VMC *and* in the DMC mixed estimator (n2 Psi_T = 0);
the Jastrow is what puts the beyond-two-mode correlations (lambda_2) into the trial.

Estimators: rho_mn in the cell cosine basis (m, n < M) from Psi_T(x_i -> x') / Psi_T(x) on a grid of x' (VMC and DMC mixed),
extrapolated = 2 mixed - VMC. n2 = phi2.rho.phi2 with phi2 the exact lambda_2 natural orbital. Errors by blocking (20 blocks).
DMC: drift-diffusion with Metropolis accept/reject, weights exp(-dt (E_L + E_L')/2 - E_T)), comb resampling every step (fixed W).

Usage (from the repository root):  python python/two_mode_trial_dmc.py [--N 5] [--V0kac -30 -50 -100] [--steps 16000] [--jastrow big]
                                   [--with-2m]   (also the bare two-mode trial)
Output: numpy_arrays_OBDM/two_mode_trial_test_<jastrow>.csv
"""

import argparse
import os
import sys
import time
from math import comb

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.exact_cell import Cell, MODES, EPS  # noqa: E402

TP = 2 * np.pi
NG = 64                                                                     # x' grid for the OBDM estimator
XG = (np.arange(NG) + 0.5) / NG
HM = np.arange(1, 7, dtype=float)                                          # harmonics cos(2 pi m x), m = 1..6
BASES = {"small": ((2,), ((1, 1), (1, 3), (3, 3), (2, 2))),
         "big": ((2, 4, 6), tuple((m, n) for m in range(1, 6) for n in range(m, 6) if (m + n) % 2 == 0))}


def cosb(x, M):
    """phi_n(x) = 1, sqrt2 cos(2 pi n x) and first and second derivatives, shape x.shape + (M,)."""
    n = np.arange(M)
    k = TP * n
    a = np.multiply.outer(x, k)
    nm = np.where(n == 0, 1.0, np.sqrt(2.0))
    c, s = np.cos(a), np.sin(a)
    return c * nm, -s * nm * k, -c * nm * k ** 2


def split(rho):
    n = np.arange(len(rho))
    e = np.linalg.eigvalsh(rho[np.ix_(n % 2 == 0, n % 2 == 0)])[::-1]
    o = np.linalg.eigvalsh(rho[np.ix_(n % 2 == 1, n % 2 == 1)])[::-1]
    return e[0], o[0], max(e[1], o[1])


class Trial:
    def __init__(self, N, V0, M, basis="big"):
        self.N, self.V0, self.M = N, V0, M
        self.one, self.pairs = BASES[basis]
        self.K = len(self.one) + len(self.pairs)
        cell = Cell(N, M)
        self.E_exact = cell.ground(V0)
        rho = cell.obdm()
        self.rho_exact = rho
        n = np.arange(M)
        vecs, sec = [], []
        for par in (0, 1):
            idx = np.where(n % 2 == par)[0]
            w, v = np.linalg.eigh(rho[np.ix_(idx, idx)])
            ve = np.zeros(M)
            ve[idx] = v[:, -1] * np.sign(v[0, -1])
            vecs.append(ve)
            sec.append((w[-2], v[:, -2], idx))
        self.ve, self.vo = vecs
        lam, v2, idx = max(sec, key=lambda t: t[0])
        self.phi2 = np.zeros(M)
        self.phi2[idx] = v2
        self.l2_exact = lam
        # two-mode Hamiltonian in (e, o): t_aa n_a + V0/(2N) (C^2 - c_eo^2 N),  C = c_eo (a_e+ a_o + h.c.)
        cm = np.zeros((M, M))
        for m in range(M - 1):
            cm[m, m + 1] = cm[m + 1, m] = 1 / np.sqrt(2) if m == 0 else 0.5
        kin = EPS * n ** 2
        tee, too, ceo = self.ve @ (kin * self.ve), self.vo @ (kin * self.vo), self.ve @ cm @ self.vo
        k = np.arange(N + 1)
        Cop = np.diag(ceo * np.sqrt((N - k[:-1]) * (k[:-1] + 1.0)), 1)
        Cop = Cop + Cop.T
        H = np.diag(tee * (N - k) + too * k) + V0 / (2 * N) * (Cop @ Cop - ceo ** 2 * N * np.eye(N + 1))
        ev = k % 2 == 0
        w, v = np.linalg.eigh(H[np.ix_(ev, ev)])
        a = np.zeros(N + 1)
        a[ev] = v[:, 0] * np.sign(v[0, 0])
        self.E_2M = w[0]
        self.A = a / np.sqrt([comb(N, j) for j in k])
        self.bg = cosb(XG, M)[0]                                           # (NG, M)
        self.eg, self.og = self.bg @ self.ve, self.bg @ self.vo
        self.hg = np.cos(TP * np.multiply.outer(XG, HM))                   # (NG, 6)

    def basis(self, h, dh, d2h, T):
        """O (S, K), dO/dx_i and d2O/dx_i^2 (S, N, K) of the Jastrow terms."""
        N = self.N
        O, dO, d2O = [], [], []
        for m in self.one:
            O.append(h[:, :, m - 1].sum(1))
            dO.append(dh[:, :, m - 1])
            d2O.append(d2h[:, :, m - 1])
        for m, n in self.pairs:
            a, b = m - 1, n - 1
            Ra, Rb = T[:, None, a] - h[:, :, a], T[:, None, b] - h[:, :, b]
            O.append((T[:, a] * T[:, b] - (h[:, :, a] * h[:, :, b]).sum(1)) / N)
            dO.append((dh[:, :, a] * Rb + dh[:, :, b] * Ra) / N)
            d2O.append((d2h[:, :, a] * Rb + d2h[:, :, b] * Ra) / N)
        return np.stack(O, -1), np.stack(dO, -1), np.stack(d2O, -1)

    def eval(self, X, p, parts=False):
        """lnPsi, sign, drift F, local energy E_L, and what the OBDM needs; with parts=True also the pieces for the optimisation."""
        N = self.N
        b, db, d2b = cosb(X, self.M)
        e, de, d2e = b @ self.ve, db @ self.ve, d2b @ self.ve
        o, do, d2o = b @ self.vo, db @ self.vo, d2b @ self.vo
        S = X.shape[0]
        P = np.zeros((S, N, N + 1))
        P[:, :, 0] = 1.0
        eye = np.eye(N, dtype=bool)
        for j in range(N):
            ej = np.where(eye[j][None, :], 1.0, e[:, j:j + 1])
            oj = np.where(eye[j][None, :], 0.0, o[:, j:j + 1])
            Pn = P * ej[:, :, None]
            Pn[:, :, 1:] += P[:, :, :-1] * oj[:, :, None]
            P = Pn
        Pi = P @ self.A
        Qi = P[:, :, :-1] @ self.A[1:]
        psi = e[:, 0] * Pi[:, 0] + o[:, 0] * Qi[:, 0]
        g2m = (de * Pi + do * Qi) / psi[:, None]
        l2m = (d2e * Pi + d2o * Qi) / psi[:, None]
        ang = TP * np.multiply.outer(X, HM)
        h, dh, d2h = np.cos(ang), -TP * HM * np.sin(ang), -(TP * HM) ** 2 * np.cos(ang)
        T = h.sum(axis=1)
        O, dO, d2O = self.basis(h, dh, d2h, T)
        lnJ, gJ, lJ = O @ p, dO @ p, d2O @ p
        F = g2m + gJ
        lap = l2m + 2 * g2m * gJ + lJ + gJ ** 2
        c = h[:, :, 0]
        V = self.V0 / (2 * N) * (c.sum(1) ** 2 - (c ** 2).sum(1))
        EL = -0.5 * lap.sum(1) + V
        st = dict(ln=np.log(np.abs(psi)) + lnJ, sgn=np.sign(psi), F=F, EL=EL, P=Pi, Q=Qi, psi=psi, h=h, T=T, X=X)
        if parts:
            st.update(O=O, dO=dO, d2O=d2O, gTM=g2m, lTM=l2m, V=V)
        return st

    def obdm(self, st, p):
        """rho_mn (walker average) from Psi_T(x_i -> x') / Psi_T(x), x' on the grid."""
        N = self.N
        X, h, T = st["X"], st["h"], st["T"]
        tm = (self.eg[None, None, :] * st["P"][:, :, None] + self.og[None, None, :] * st["Q"][:, :, None]) / st["psi"][:, None, None]
        D = self.hg[None, None, :, :] - h[:, :, None, :]                     # (S, N, G, 6)
        dln = np.zeros(D.shape[:3])
        k = 0
        for m in self.one:
            dln += p[k] * D[..., m - 1]
            k += 1
        for m, n in self.pairs:
            a, b = m - 1, n - 1
            dln += p[k] / N * (T[:, None, None, a] * D[..., b] + T[:, None, None, b] * D[..., a] + D[..., a] * D[..., b]
                               - (self.hg[None, None, :, a] * self.hg[None, None, :, b] - (h[:, :, a] * h[:, :, b])[:, :, None]))
            k += 1
        Rr = tm * np.exp(dln)
        bx = cosb(X, self.M)[0]
        rho = np.einsum("sim,sig,gn->mn", bx, Rr, self.bg) / NG / X.shape[0]
        return 0.5 * (rho + rho.T)


def blockerr(y, nb=20):
    y = np.asarray(y)
    m = len(y) // nb
    bl = y[:m * nb].reshape(nb, m, *y.shape[1:]).mean(1)
    return bl.mean(0), bl.std(0, ddof=1) / np.sqrt(nb)


def walk(tr, p, W, dt, nsteps, neq, dmc, every, rng, X=None):
    N = tr.N
    if X is None:
        X = rng.random((W, N))
    st = tr.eval(X, p)
    ET = st["EL"].mean()
    Es, rhos, acc_tot, nodes = [], [], 0.0, 0
    for step in range(neq + nsteps):
        X = st["X"]
        Xn = X + dt * st["F"] + np.sqrt(dt) * rng.standard_normal(X.shape)
        sn = tr.eval(Xn, p)
        lnA = (2 * (sn["ln"] - st["ln"]) - ((X - Xn - dt * sn["F"]) ** 2).sum(1) / (2 * dt)
               + ((Xn - X - dt * st["F"]) ** 2).sum(1) / (2 * dt))
        cross = sn["sgn"] != st["sgn"]
        nodes += cross.sum()
        acc = (np.log(rng.random(W)) < lnA) & ~cross
        ELold = st["EL"]
        st = {k: (np.where(acc.reshape((-1,) + (1,) * (v.ndim - 1)), sn[k], v) if isinstance(v, np.ndarray) and v.shape[0] == W else v)
              for k, v in st.items()}
        acc_tot += acc.mean()
        if dmc:
            wt = np.exp(-dt * (0.5 * (ELold + st["EL"]) - ET))
            E = (wt * st["EL"]).sum() / wt.sum()
            cum = np.cumsum(wt / wt.sum())
            idx = np.minimum(np.searchsorted(cum, (rng.random() + np.arange(W)) / W), W - 1)
            st = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[0] == W else v) for k, v in st.items()}
            ET = 0.99 * ET + 0.01 * E if step < neq else ET + 0.001 * (E - ET)
        else:
            E = st["EL"].mean()
        if step >= neq:
            Es.append(E)
            if (step - neq) % every == 0:
                rhos.append(tr.obdm(st, p))
    return np.array(Es), np.array(rhos), acc_tot / (neq + nsteps), nodes, st["X"]


def optimise(tr, rng, W=4000, rounds=4, nsnap=25):
    """VMC energy minimisation of the (linear) Jastrow parameters by correlated sampling with an analytic gradient."""
    p = np.zeros(tr.K)
    X = None
    for r in range(rounds):
        _, _, _, _, X = walk(tr, p, W, 0.01, 0, 400, False, 10 ** 9, rng, X)
        Xs = []
        for _ in range(nsnap):
            _, _, _, _, X = walk(tr, p, W, 0.01, 0, 20, False, 10 ** 9, rng, X)
            Xs.append(X)
        s = tr.eval(np.concatenate(Xs), p, parts=True)
        O, dO, d2O, gTM, lTM, V = (s[k] for k in ("O", "dO", "d2O", "gTM", "lTM", "V"))
        p0 = p.copy()

        def weights(q):
            lw = 2 * O @ (q - p0)
            w = np.exp(lw - lw.max())
            return w / w.sum()

        def f(q):
            w = weights(q)
            gJ, lJ = dO @ q, d2O @ q
            EL = -0.5 * (lTM + 2 * gTM * gJ + lJ + gJ ** 2).sum(1) + V
            E = w @ EL
            dEL = -0.5 * (2 * np.einsum("si,sik->sk", gTM + gJ, dO) + d2O.sum(1))
            grad = 2 * w @ ((O - w @ O) * (EL - E)[:, None]) + w @ dEL
            return E, grad

        E0 = f(p0)[0]
        res = minimize(f, p0, jac=True, method="L-BFGS-B")
        q = res.x
        for _ in range(20):
            w = weights(q)
            if 1 / (w ** 2).sum() / len(w) >= 0.5:
                break
            q = p0 + 0.5 * (q - p0)
        p = q
        print(f"   opt round {r}: E(sample) {E0:.5f} -> {f(p)[0]:.5f}  ESS {1 / (weights(p) ** 2).sum() / len(O):.2f}", flush=True)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=5)
    ap.add_argument("--V0kac", type=float, nargs="+", default=[-30.0, -50.0, -100.0])
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--walkers", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--jastrow", choices=list(BASES), default="big")
    ap.add_argument("--with-2m", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    N, M = a.N, MODES[a.N]
    rows = []
    for V in a.V0kac:
        t0 = time.time()
        tr = Trial(N, V, M, a.jastrow)
        print(f"N={N} V0={V}: E_exact = {tr.E_exact:.5f}, E_2M = {tr.E_2M:.5f}, exact lambda2 = {tr.l2_exact:.5f}, "
              f"Jastrow {a.jastrow} ({tr.K} parameters)", flush=True)
        for name, p in ((("2M", np.zeros(tr.K)),) if a.with_2m else ()) + (("2M+J", None),):
            if p is None:
                p = optimise(tr, rng)
                print(f"   p = {np.round(p, 4)}", flush=True)
            Ev, rv, accv, nv, _ = walk(tr, p, a.walkers, 0.01, a.steps, 1000, False, 20, rng)
            Ed, rd, accd, nd, _ = walk(tr, p, a.walkers, a.dt, a.steps, 2000, True, 20, rng)
            n2 = lambda r: np.einsum("kmn,m,n->k", r, tr.phi2, tr.phi2)
            ev, sev = blockerr(Ev)
            ed, sed = blockerr(Ed)
            nv_, snv = blockerr(n2(rv))
            nd_, snd = blockerr(n2(rd))
            L = min(len(rv), len(rd))
            ne_, sne = blockerr(2 * n2(rd)[:L] - n2(rv)[:L])
            lv = split(rv.mean(0))
            ld = split(rd.mean(0))
            print(f"  {name:5s} VMC  E = {ev:.4f} +- {sev:.4f}   n2 = {nv_:+.5f} +- {snv:.5f}   l0,l1 = {lv[0]:.4f},{lv[1]:.4f}  acc {accv:.3f} nodes {nv}")
            print(f"  {name:5s} DMC  E = {ed:.4f} +- {sed:.4f}   n2 = {nd_:+.5f} +- {snd:.5f}   l0,l1 = {ld[0]:.4f},{ld[1]:.4f}  acc {accd:.4f} nodes {nd}")
            print(f"  {name:5s} extrapolated n2 = {ne_:+.5f} +- {sne:.5f}   (exact {tr.l2_exact:.5f})   {time.time() - t0:.0f} s", flush=True)
            rows.append((N, V, tr.K if name != "2M" else 0, tr.E_exact, ev, sev, ed, sed, tr.l2_exact, nv_, snv, nd_, snd, ne_, sne))
    os.makedirs("numpy_arrays_OBDM", exist_ok=True)
    out = os.path.join("numpy_arrays_OBDM", f"two_mode_trial_test_{a.jastrow}.csv")
    np.savetxt(out, np.array(rows), delimiter=",", comments="", fmt="%.8g",
               header="N,V0,n_jastrow_params,E_exact,E_VMC,dE_VMC,E_DMC,dE_DMC,lambda2_exact,n2_VMC,dn2_VMC,n2_mixed,dn2_mixed,"
                      "n2_extrap,dn2_extrap")
    print(f"Saved {out}")
