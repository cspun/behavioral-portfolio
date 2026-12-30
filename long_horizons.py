"""Section 3.6 of the paper: critical costs of long horizons and under frequent trading (alpha = beta = delta = c).

  python long_horizons.py frequency      one-year critical cost with 4 to 416 trading dates
  python long_horizons.py horizon        critical costs of the base case with annual trading, up to 60 years
  python long_horizons.py bound          the bound c_bar of Theorem 3.15, which holds at every trading frequency
  python long_horizons.py check          the solver against the critical costs of Table 1

The solver is the recursion of Theorem 3.1 on a grid of angles, as in bps_tc_prototype.py, but it finds the best
purchase and the best sale from every angle by running maxima along the lines of trade (Proposition 4.1), so that one
date costs one pass over the grid. That makes hundreds of dates affordable. Each command writes a CSV file to
output/long_horizons/ and uses one core."""
import csv, os, sys, time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

OUT = os.path.join("output", "long_horizons")
R_F, E_R, SIGMA, THETA, LAM = 1.02, 1.07, 0.18, 0.88, 2.25          # base case, annual
MU = np.log(E_R / R_F) - SIGMA**2 / 2                               # drift of the log excess return, a year


def well_posed_horizon(c, mu, sig, k_max, th=THETA, lam=LAM, n_psi=2001, n_q=1000):
    """Largest k <= k_max such that C(psi_B) <= 0 with 1, ..., k periods to go."""
    R = np.exp(mu + sig * ndtri((np.arange(n_q) + 0.5) / n_q))       # equiprobable return nodes
    psi_B, psi_S = np.pi - np.arctan(1 / (1 + c)), np.pi - np.arctan(1 / (1 - c))
    fine = np.geomspace(1e-7, 0.05, 150)
    psi = np.unique(np.concatenate([np.linspace(0, np.pi, n_psi), fine, np.pi - fine, [psi_B, psi_S],
                                    psi_B - fine, psi_B + fine, psi_S - fine, psi_S + fine]))
    cs, sn = np.cos(psi), np.sin(psi)
    sn[0] = sn[-1] = 0.0
    jB, jS = int(np.argmin(np.abs(psi - psi_B))), int(np.argmin(np.abs(psi - psi_S)))
    x_a, x_b = cs + (1 + c) * sn, cs + (1 - c) * sn                  # wealth marked at the ask and at the bid
    x_a[jB] = x_b[jS] = 0.0
    a_th, b_th = np.abs(x_a) ** th, np.abs(x_b) ** th

    def U(x):
        return np.where(x >= 0, 1.0, -lam) * np.abs(x) ** th

    angle, scale = np.arctan2(sn[:, None] * R, cs[:, None]), np.hypot(sn[:, None] * R, cs[:, None]) ** th
    i = np.clip(np.searchsorted(psi, angle) - 1, 0, len(psi) - 2)
    w = (angle - psi[i]) / (psi[i + 1] - psi[i])
    V = None
    up, down = (lambda h: np.maximum.accumulate(h)), (lambda h: np.maximum.accumulate(h[::-1])[::-1])
    for k in range(1, k_max + 1):
        if V is None:
            C = U(cs[:, None] + (1 - c) * sn[:, None] * R).mean(1)
        else:
            C = (scale * ((1 - w) * V[i] + w * V[i + 1])).mean(1)
        if C[jB] > 0:
            return k - 1
        V = C.copy()
        g, l = slice(0, jB), slice(jB + 1, None)                     # buying moves the angle towards psi_B
        V[g] = np.maximum(V[g], a_th[g] * down(C[g] / a_th[g]))
        V[l] = np.maximum(V[l], a_th[l] * up(C[l] / a_th[l]))
        g, l = slice(0, jS), slice(jS + 1, None)                     # selling moves it away from psi_S
        V[g] = np.maximum(V[g], b_th[g] * up(C[g] / b_th[g]))
        V[l] = np.maximum(V[l], b_th[l] * down(C[l] / b_th[l]))
        V[jS] = max(C[jS], 0.0)
    return k_max


def upsilon(c):
    return np.log((1 + c) / (1 - c))


def critical_cost(k, mu, sig, hi, tol, **grid):
    """Bisection on the log of the round trip; hi is a cost at which k periods are well-posed."""
    lo, hi = 0.0, upsilon(hi)
    assert well_posed_horizon(np.tanh(hi / 2), mu, sig, k, **grid) == k
    while np.tanh(hi / 2) - np.tanh(lo / 2) > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if well_posed_horizon(np.tanh(mid / 2), mu, sig, k, **grid) == k else (mid, hi)
    return np.tanh((lo + hi) / 4)


def omega(th=THETA, lam=LAM):
    return th * ((1 - th) * lam / (1 + lam)) ** (1 / th)


def c_bar(tau, mu=MU, sig=SIGMA, th=THETA, lam=LAM):
    """Smallest cost that passes (3.1) for a lognormal return over tau years (Black-Scholes formula on a grid of iota)."""
    iota = np.concatenate([np.geomspace(1e-5, 1e-2, 400), np.linspace(1e-2, 1, 4001)[1:-1]])
    s, mean = sig * np.sqrt(tau), np.exp(max(mu + sig**2 / 2, 0) * tau)

    def excess(c):
        m = (1 - c) / (1 + c) * mean
        d = np.log(m / (1 - iota)) / s + s / 2
        call = m * ndtr(d) - (1 - iota) * ndtr(d - s)
        return min((call / iota).min(), m) - omega(th, lam)          # m is the case iota = 1

    return brentq(excess, 1e-6, 1 - 1e-9)


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def main(command):
    t0, rows = time.time(), []
    if command == "frequency":
        for n in (4, 12, 26, 52, 104, 208, 416):
            c = [100 * critical_cost(n, MU / n, SIGMA / np.sqrt(n), 0.01, 1e-5, n_psi=p, n_q=q)
                 for p, q in ((2001, 1000), (4001, 1000), (2001, 2000))]
            rows.append([n] + [f"{x:.4f}" for x in c])
            print(f"{n:4d} dates a year: c* = {c[0]:.4f}%, {c[1]:.4f}% (4001 angles), {c[2]:.4f}% (2000 return nodes)"
                  f"   ({time.time() - t0:.0f} s)", flush=True)
        write("one_year_frequency.csv", ["dates", "c_star_pct", "c_star_pct_4001_angles", "c_star_pct_2000_nodes"], rows)
    elif command == "horizon":
        from wellposed_horizon import c_bh
        base = SimpleNamespace(r=R_F, Ep=E_R, sigma=SIGMA, theta=THETA, lam=LAM)
        rate = MU + THETA * SIGMA**2 / 2
        print(f"growth rate of Theorem 3.17(i): {rate:.4f} a year")
        for k in (2, 4, 6, 10, 15, 20, 30, 40, 60):
            low = c_bh(k, base, hi=0.9999)
            c = critical_cost(k, MU, SIGMA, np.tanh((k * rate + 6 / THETA) / 2), 2e-5)
            rows.append([k, f"{100 * low:.3f}", f"{100 * c:.3f}", f"{upsilon(low):.4f}", f"{upsilon(c):.4f}"])
            print(f"k = {k:2d}: c_bh = {100 * low:6.2f}%, c* = {100 * c:6.2f}%, Upsilon = {upsilon(c):.4f}"
                  f"   ({time.time() - t0:.0f} s)", flush=True)
        write("base_case_horizons.csv", ["k", "c_bh_pct", "c_star_pct", "Upsilon_c_bh", "Upsilon_c_star"], rows)
    elif command == "bound":
        print(f"Omega = {omega():.5f}")
        for tau in (0.25, 0.5, 1, 2, 3, 5, 10):
            rows.append([tau, f"{100 * c_bar(tau):.3f}"])
            print(f"{tau:5.2f} years: c_bar = {rows[-1][1]}%")
        write("c_bar.csv", ["years", "c_bar_pct"], rows)
    elif command == "check":
        for k, table in ((2, 0.65), (3, 1.95), (4, 3.40), (5, 4.96), (6, 6.60)):
            c = critical_cost(k, MU, SIGMA, 0.1, 5e-6, n_q=2000)
            print(f"k = {k}: c* = {100 * c:.3f}%, Table 1 {table:.2f}%", flush=True)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
