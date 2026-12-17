"""
N - lambda_0 of the exact two-mode ground state across the critical window, against the one-mode Bogoliubov N'.

H2 as in julia/gp/two_mode.jl, on the GP orbitals at each (V0, N):
    H2(n_A, n_A) = N T + V0/(2N) Theta'^2 [(2 n_A - N)^2 - N],   H2(n_A+1, n_A) = t sqrt((n_A+1)(N-n_A))
The ground state is even under n_A <-> N - n_A, so rho^(1) is diagonal in phi_+, phi_-:
    lambda_0 = N/2 + g,  lambda_- = N - lambda_0 = N/2 - g,  g = <a_A^dag a_B>.
Below threshold N - lambda_0 is the depletion (all in phi_- = sqrt(2) cos 2 pi x); above it, it also counts the two-branch
structure of the cat (-> N (1 - s)/2 deep in the phase), so it is not a depletion.
Bogoliubov (below threshold): N' = (A / omega - 1) / 2, A = eps + V0 R / 2, omega = sqrt(eps (eps + V0 R)), R = (N-1)/N.
Large N at threshold: quartic oscillator, N - lambda_0 -> (1/2) <q^2> N^(1/3), with H = p^2/2 + q^4/4 (see two_mode_quartic).

Usage (from the repository root):  python python/critical_window_two_mode.py
Output: numpy_arrays_GP/critical_window_two_mode_N40.csv, numpy_arrays_GP/critical_window_threshold_vs_N.csv
"""

import os
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gp import _ground, NMAX, EPSK  # noqa: E402
from common.gp import EPSK, NMAX, _ground, n, COS, gp_orbital  # noqa: E402  (moved to common/)
from common.two_mode import EPS, Vc, two_mode_state, two_mode, bogoliubov, two_mode_quartic  # noqa: E402  (moved to common/)


def main():
    N = 40
    VC = Vc(N)
    win = N ** (-2 / 3)
    x = np.unique(np.concatenate([np.linspace(0.02, 0.8, 79), np.linspace(0.8, 1.2, 401), np.linspace(1.2, 3.0, 181)]))
    rows = []
    for xx in x:
        V = -xx * VC
        lm, ge, g1, j2 = two_mode(V, N)
        nb = bogoliubov(V, N)[0] if xx < 1 else np.nan
        rows.append((xx, V, lm, nb, ge, g1, j2))
    R = np.array(rows)
    np.savetxt(os.path.join("numpy_arrays_GP", "critical_window_two_mode_N40.csv"), R, delimiter=",", comments="", fmt="%.10g",
               header="V0_over_Vc,V0,N_minus_lambda0,Bogoliubov_Nprime,gap_even_sector,gap_lowest,Jz2")

    print(f"N = {N}: |V0|_c = {VC:.4f}, window |t| < {win:.4f}: {VC * (1 - win):.2f} < |V0| < {VC * (1 + win):.2f}")
    print("    V0    V0/Vc      t     N-l0(2 mode)  N'(Bog)    even gap   lowest gap")
    for V in (-10, -15, -17, -18, -18.5, -19, -19.5, -20, -VC, -20.5, -21, -21.5, -22, -23, -25, -30, -40):
        lm, ge, g1, _ = two_mode(float(V), N)
        nb = bogoliubov(V, N)[0] if -V < VC * (1 - 1e-12) else np.nan
        print(f"  {V:7.3f}  {-V / VC:.4f}  {-V / VC - 1:+.4f}  {lm:10.4f}  {nb:9.4f}  {ge:9.3f}  {g1:9.3e}")

    q2, g1q, g2q = two_mode_quartic()
    print(f"\nQuartic oscillator p^2/2 + q^4/4: <q^2> = {q2:.5f} -> N - l0 -> {q2 / 2:.5f} N^(1/3) (offset of the Bogoliubov vacuum not included); "
          f"gaps {g1q:.4f} (odd), {g2q:.4f} (even), times eps N^(-1/3)")

    # at threshold
    Ns = np.array([20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480])
    T = np.array([(M, *two_mode(-Vc(M), M)) for M in Ns])
    np.savetxt(os.path.join("numpy_arrays_GP", "critical_window_threshold_vs_N.csv"), T, delimiter=",", comments="", fmt="%.10g",
               header="N,N_minus_lambda0,gap_even_sector,gap_lowest,Jz2")
    print("\nAt V0 = -|V0|_c(N):    N    N-l0      local slope    N-l0 / N^(1/3)   gap_even    gap_even N^(1/3) / eps")
    for i, r in enumerate(T):
        sl = np.log(T[i, 1] / T[i - 1, 1]) / np.log(T[i, 0] / T[i - 1, 0]) if i else np.nan
        print(f"  {int(r[0]):7d}  {r[1]:9.4f}  {sl:7.4f}  {r[1] / r[0] ** (1 / 3):9.4f}   {r[2]:9.4f}   {r[2] * r[0] ** (1 / 3) / EPS:.4f}")
    sel = T[T[:, 0] <= 320]
    p, cov = np.polyfit(np.log(sel[:, 0]), np.log(sel[:, 1]), 1, cov=True)
    print(f"Fit N = 20..320: exponent = {p[0]:.4f} (+- {np.sqrt(cov[0, 0]):.4f} from residuals), prefactor {np.exp(p[1]):.4f}")
    lg = T[T[:, 0] >= 1280]
    p2 = np.polyfit(np.log(lg[:, 0]), np.log(lg[:, 1]), 1)
    print(f"Fit N >= 1280: exponent = {p2[0]:.4f}")
    # with the leading correction a N^(1/3) + b
    A = np.vstack([sel[:, 0] ** (1 / 3), np.ones(len(sel))]).T
    print("Fit N = 20..320 of a N^(1/3) + b: a, b =", np.linalg.lstsq(A, sel[:, 1], rcond=None)[0])
    # the threshold shift t ~ 1/N is N^(-1/3) in the scaling variable t N^(2/3), so N^(1/3) f(t N^(2/3)) has a constant offset
    f3 = lambda M, a, e, b: a * M ** e + b
    for lab, s in (("20..320", T[:, 0] <= 320), ("20..20480", T[:, 0] > 0), ("160..20480", T[:, 0] >= 160)):
        q, c3 = curve_fit(f3, T[s, 0], T[s, 1], p0=(0.2, 0.33, -0.3), maxfev=20000)
        print(f"Fit N = {lab} of a N^p + b: a = {q[0]:.4f}, p = {q[1]:.4f} +- {np.sqrt(c3[1, 1]):.4f}, b = {q[2]:.4f}")
    print("Offset N - l0 - (analytic a) N^(1/3):", np.round(T[:, 1] - q2 / 2 * T[:, 0] ** (1 / 3), 3))


if __name__ == "__main__":
    main()
