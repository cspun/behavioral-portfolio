"""Sensitivity of the critical costs to the period length, lambda and theta (alpha = beta = delta = c).

For each scenario and each horizon k (periods to go) it computes
  c_bh(k)   necessary bound, Proposition 3.6 (closed form; R_1...R_k is lognormal);
  c_even(k) sufficient bound, Theorem 3.10 with even marks (frictionless_comparison.py);
  c_star(k) exact critical cost, Theorem 3.1, by bisection on c in [c_bh, c_even] with the angle-grid solver
            (the horizon is nondecreasing in c by Proposition 3.8, so bisection is valid).

Scenarios (annual figures: r = 1.02, E p = 1.07, sigma = 0.18, theta = 0.88, lambda = 2.25 unless changed):
  base      annual periods, k = 1..6
  quarterly quarterly periods, k = 1..8 (two years)
  monthly   monthly periods, k = 1..12 (one year)
  biweekly, weekly   26 or 52 periods a year, k up to one year (run with --kmin = --kmax = 26 or 52; used
            only for the continuous-trading conjecture in the conclusion)
  lam1.5, lam3.0, theta0.6, theta0.75   annual periods, k = 1..6

Usage: python sensitivity.py --scenario monthly [--kmin 1 --kmax 8] [--n_psi 2001] [--nq_even 4000] [--it 12]
Writes output/sensitivity/{scenario}_k{kmin}-{kmax}.csv. One core. Timing on a desktop PC: annual scenario about
80 s; monthly k = 1..8 about 150 s, k = 9..12 about 170 s. Then run summarize_sensitivity.py.
"""
import argparse
import csv
import os
import time
from types import SimpleNamespace

import numpy as np

import frictionless_comparison as fc
from bps_tc_prototype import solve
from wellposed_horizon import c_bh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output", "sensitivity")

BASE = dict(r=1.02, Ep=1.07, sigma=0.18, theta=0.88, lam=2.25)


def scenario(name):
    p = dict(BASE)
    if name == "base":
        return p, 1.0, 6
    if name in ("quarterly", "monthly", "biweekly", "weekly"):
        n = {"quarterly": 4, "monthly": 12, "biweekly": 26, "weekly": 52}[name]
        p.update(r=BASE["r"] ** (1 / n), Ep=BASE["Ep"] ** (1 / n), sigma=BASE["sigma"] / np.sqrt(n))
        return p, 1.0 / n, 8 if n == 4 else n
    if name.startswith("lam"):
        p.update(lam=float(name[3:]))
        return p, 1.0, 6
    if name.startswith("theta"):
        p.update(theta=float(name[5:]))
        return p, 1.0, 6
    raise ValueError(name)


def horizon_at_least(k, c, p, n_psi):
    res, _, _ = solve(k, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c, c, c, n_psi=n_psi)
    cb = [res[k - j]["CB"] for j in range(1, k + 1)]  # j periods to go
    return all(v <= 0 for v in cb), cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--kmin", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=None)
    ap.add_argument("--n_psi", type=int, default=2001)
    ap.add_argument("--nq_even", type=int, default=4000)
    ap.add_argument("--it", type=int, default=12)
    a = ap.parse_args()
    p, years, K = scenario(a.scenario)
    kmax = a.kmax or K
    os.makedirs(OUT, exist_ok=True)
    # configure the frictionless-comparison module for this scenario
    fc.P.update(p)
    fc.TH = p["theta"]
    model = fc.Model(a.nq_even)
    ns = SimpleNamespace(**p)
    t0 = time.time()
    rows = []
    tag = "" if a.n_psi == 2001 else f"_psi{a.n_psi}"
    fn = os.path.join(OUT, f"{a.scenario}_k{a.kmin}-{kmax}{tag}.csv")
    for k in range(a.kmin, kmax + 1):
        cbh = c_bh(k, ns, hi=0.5)
        ceven = fc.threshold(model, fc.even_f(k), hi=0.5, it=24)
        lo, hi = cbh, ceven
        if not horizon_at_least(k, hi, p, a.n_psi)[0]:  # cannot happen by Theorem 3.10; widen and flag
            print(f"  WARNING k={k}: exact solver ill-posed at c_even={hi:.5f}", flush=True)
            hi = min(0.5, 2 * hi + 0.01)
        if horizon_at_least(k, lo, p, a.n_psi)[0]:  # c* = c_bh (always so for k = 1)
            c_star = lo
        else:
            for _ in range(a.it):
                mid = 0.5 * (lo + hi)
                if horizon_at_least(k, mid, p, a.n_psi)[0]:
                    hi = mid
                else:
                    lo = mid
            c_star = hi
        rows.append(dict(scenario=a.scenario, period_years=years, k=k, horizon_years=k * years,
                         c_bh=cbh, c_star=c_star, c_star_lo=lo if c_star != cbh else cbh, c_even=ceven,
                         theta=p["theta"], lam=p["lam"]))
        print(f"{a.scenario} k={k}: c_bh={rows[-1]['c_bh']:.5f} c*={c_star:.5f} c_even={rows[-1]['c_even']:.5f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        with open(fn, "w", newline="") as fh:  # rewrite after every k, so a killed run keeps what it finished
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {fn} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
