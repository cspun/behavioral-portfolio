"""One-period single-peakedness of the ray functions (Section 4.5).

At one period to go, the value of a post-trade point on the buy ray through (y, z) is
E U(x_a + s q_a), with x_a = y + (1+alpha) z and q_a = (1-delta) R - (1+alpha); on the sell
ray it is E U(x_b + s q_b), with x_b = y + (1-beta) z and q_b = (1-delta) R - (1-beta).
By homogeneity everything reduces to the four scalar functions

    f(kappa) = E U(e + kappa q),   e in {+1, -1},  q in {q_a, q_b},  kappa >= 0.

Theorem 4.6 of the paper gives one buy band and one sell band in each domain
when these functions are single-peaked (at most one local maximum, counting a supremum
approached as kappa -> infinity). This script counts local maxima of f for the lognormal
model over a wide parameter grid, by Gauss-Legendre quadrature in the standard normal
variable split at the kink (where e + kappa q = 0), with nodes clustered at the kink.

Output: output/c2/unimodality.csv (one row per parameter set and function).
"""
import csv
import itertools
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "c2")
os.makedirs(OUT, exist_ok=True)

ZMAX = 9.0
t_gl, w_gl = np.polynomial.legendre.leggauss(160)
t01, w01 = 0.5 * (t_gl + 1.0), 0.5 * w_gl  # nodes on (0, 1)


def U(x, theta, lam):
    a = np.abs(x) ** theta
    return np.where(x >= 0, a, -lam * a)


def f_vals(e, mark, kap, r, Ep, sigma, theta, lam, delta):
    """E U(e + kap q) with q = (1-delta) R - mark, R = p/r lognormal. kap: 1-D array (> 0)."""
    m = np.log(Ep) - 0.5 * sigma ** 2
    # kink: e + kap ((1-delta) R - mark) = 0  ->  R0 = (mark - e/kap) / (1-delta)
    R0 = (mark - e / kap) / (1.0 - delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        z0 = np.where(R0 > 0, (np.log(np.maximum(R0, 1e-300) * r) - m) / sigma, -np.inf)
    z0 = np.clip(z0, -ZMAX, ZMAX)
    tot = np.zeros_like(kap)
    for lo_side in (True, False):
        # piece [-ZMAX, z0] (lo_side) or [z0, ZMAX]; zeta = z0 -/+ L t^2, t in (0, 1)
        L = (z0 + ZMAX) if lo_side else (ZMAX - z0)
        sgn = -1.0 if lo_side else 1.0
        zeta = z0[:, None] + sgn * L[:, None] * t01[None, :] ** 2
        jac = 2.0 * L[:, None] * t01[None, :]
        R = np.exp(m + sigma * zeta) / r
        q = (1.0 - delta) * R - mark
        dens = np.exp(-0.5 * zeta ** 2) / np.sqrt(2 * np.pi)
        tot += (U(e + kap[:, None] * q, theta, lam) * dens * jac) @ w01
    return tot


def tail_sign(mark, r, Ep, sigma, theta, lam, delta):
    """sign of E U(q): the slope of f at infinity is kappa^theta E U(q)."""
    return float(np.sign(f_vals(0.0, mark, np.array([1.0]), r, Ep, sigma, theta, lam, delta)[0]))


def count_peaks(v, rel_tol=1e-9):
    """Number of local maxima of v on the grid, merging those separated by a dip
    smaller than rel_tol * (range of v)."""
    tol = rel_tol * max(1e-300, float(np.max(v) - np.min(v)))
    peaks, i, n = [], 0, len(v)
    # walk: record a peak whenever v rises then falls by more than tol
    run_max, run_arg, rising = v[0], 0, True
    run_min = v[0]
    for i in range(1, n):
        if rising:
            if v[i] > run_max:
                run_max, run_arg = v[i], i
            elif v[i] < run_max - tol:
                peaks.append(run_arg)
                rising, run_min = False, v[i]
        else:
            if v[i] < run_min:
                run_min = v[i]
            elif v[i] > run_min + tol:
                rising, run_max, run_arg = True, v[i], i
    if rising and run_arg == n - 1:
        peaks.append(n - 1)  # still rising at the right end: supremum at infinity
    elif rising and run_arg < n - 1:
        peaks.append(run_arg)
    return peaks


def main():
    kap = np.concatenate([np.linspace(1e-4, 0.5, 400), np.geomspace(0.5, 2e3, 2600)[1:]])
    grid = dict(theta=[0.5, 0.75, 0.88, 0.95], lam=[1.25, 2.25, 3.0, 5.0],
                cost=[0.0025, 0.01, 0.03, 0.06], sigma=[0.08, 0.18, 0.35], Ep=[1.03, 1.07, 1.15])
    r = 1.02
    rows = []
    for theta, lam, c, sigma, Ep in itertools.product(*grid.values()):
        alpha = beta = delta = c
        for name, e, mark in (("buy_gain", 1.0, 1 + alpha), ("buy_loss", -1.0, 1 + alpha),
                              ("sell_gain", 1.0, 1 - beta), ("sell_loss", -1.0, 1 - beta)):
            v = f_vals(e, mark, kap, r, Ep, sigma, theta, lam, delta)
            pk = count_peaks(v)
            ts = tail_sign(mark, r, Ep, sigma, theta, lam, delta)
            i0 = pk[0]
            rows.append(dict(theta=theta, lam=lam, cost=c, sigma=sigma, Ep=Ep, function=name,
                             tail_EU_q=ts, n_peaks=len(pk),
                             first_peak_kappa=float(kap[i0]) if i0 < len(kap) - 1 else float("inf"),
                             peaks=";".join(f"{kap[i]:.4g}" for i in pk)))
    with open(os.path.join(OUT, "unimodality.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    multi = [rw for rw in rows if rw["n_peaks"] > 1]
    print(f"{n} functions; {len(multi)} with more than one local maximum")
    by_tail = {}
    for rw in multi:
        by_tail.setdefault((rw["function"], rw["tail_EU_q"]), []).append(rw)
    for k, v in sorted(by_tail.items()):
        print(k, len(v), v[0])
    wp = [rw for rw in rows if rw["tail_EU_q"] < 0]
    print(f"with E U(q) < 0: {len(wp)} functions, {sum(rw['n_peaks'] > 1 for rw in wp)} not single-peaked")


if __name__ == "__main__":
    main()
