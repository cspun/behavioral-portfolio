"""Checks for the long-only section of the paper (Section 5).

1. Exact last-period target ratios of the borrowing model (Theorem 4.6) for the
   base case, by quadrature (c2_unimodality.f_vals) and a scalar optimizer, and the identity
   hat-kappa^b_e = kappa^0_e / (1 - beta) when delta = beta (kappa^0_e: frictionless target).
2. Proposition 5.3 (last period, long-only): the long-only solver's last-period regions and targets
   (output_longonly/regions.csv, from bps_longonly.py) against the borrowing policy capped at
   zero cash. Reports mismatching grid points and the largest target difference.
3. Table 4 of the paper: for each cost and number of periods to go, the range of wealth
   (relative to the discounted reference point) in which some state sells or buys to a stock share
   below one, over all starting shares (output_longonly/LO_T4_cost*.npz); outside it every state
   buys up to a share of one or holds. Also whether every state with share < 1 buys to one.

Run:  python longonly_check.py      (one core, a few seconds)
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar

from c2_unimodality import f_vals

HERE = os.path.dirname(os.path.abspath(__file__))
r, Ep, sig, th, lam = 1.02, 1.07, 0.18, 0.88, 2.25


def target(e, mark, delta):
    """Global maximizer of kappa -> E U(e + kappa ((1-delta) R - mark)) on (0, 1e3]."""
    kap = np.geomspace(1e-4, 1e3, 6000)
    v = f_vals(e, mark, kap, r, Ep, sig, th, lam, delta)
    i = int(np.argmax(v))
    if i == len(kap) - 1:
        return np.inf
    lo, hi = kap[max(i - 1, 0)], kap[min(i + 1, len(kap) - 1)]
    res = minimize_scalar(lambda k: -f_vals(e, mark, np.array([k]), r, Ep, sig, th, lam, delta)[0],
                          bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    return float(res.x)


def targets(c):
    return dict(a_p=target(1.0, 1 + c, c), a_m=target(-1.0, 1 + c, c),
                b_p=target(1.0, 1 - c, c), b_m=target(-1.0, 1 - c, c))


def predicted(w, pi, c, T):
    """Action and post-trade pi' of the capped borrowing policy at paper wealth w, stock share pi
    (units of the discounted reference point; y = excess cash, z = stock, time-T dollars / B)."""
    z = pi * w
    y = w - z - 1.0
    xa, xb = y + (1 + c) * z, y + (1 - c) * z
    if xa != 0:
        ka = T["a_p"] if xa > 0 else T["a_m"]
        if z < ka * abs(xa) - 1e-15:
            s = min(ka * abs(xa), (xa + 1.0) / (1 + c))      # borrowing target, capped at zero cash
            if s > z + 1e-12:                                # no cash left: holding is the only purchase
                return "buy", s / (xa + 1.0 - c * s)
            return "no-trade", pi
    if xb != 0:
        kb = T["b_p"] if xb > 0 else T["b_m"]
        if z > kb * abs(xb) + 1e-15:
            s = kb * abs(xb)
            return "sell", s / (xb + 1.0 + c * s)
    return "no-trade", pi


def main():
    k0p, k0m = target(1.0, 1.0, 0.0), target(-1.0, 1.0, 0.0)
    print(f"frictionless one-period targets: kappa0_+ = {k0p:.5f}, kappa0_- = {k0m:.5f}")
    rows = list(csv.DictReader(open(os.path.join(HERE, "output_longonly", "regions.csv"))))
    grid = np.round(np.linspace(0, 1, 201), 10)
    for c in (0.005, 0.01, 0.02):
        T = targets(c)
        print(f"\ncost {c:.3f}: a+ {T['a_p']:.5f}  b+ {T['b_p']:.5f}  b- {T['b_m']:.5f}  a- {T['a_m']:.5f}"
              f"   (1-beta) b+ = {(1 - c) * T['b_p']:.5f}, (1-beta) b- = {(1 - c) * T['b_m']:.5f}")
        byw = defaultdict(list)
        for rw in rows:
            if abs(float(rw["cost"]) - c) < 1e-12 and rw["periods_to_go"] == "1":
                byw[float(rw["w"])].append(rw)
        n_pts = n_bad = 0
        worst_cells, worst_target = 0, 0.0
        for w, rr in sorted(byw.items()):
            solver = {}
            for rw in rr:
                lo, hi = float(rw["pi_from"]), float(rw["pi_to"])
                for p in grid[(grid >= lo - 1e-9) & (grid <= hi + 1e-9)]:
                    solver[p] = (rw["action"], float(rw["target_min"]), float(rw["target_max"]))
            pred = {p: predicted(w, p, c, T) for p in grid}
            for p in grid:
                if p not in solver:
                    continue
                n_pts += 1
                act, tmin, tmax = solver[p]
                pa, pt = pred[p]
                if act != pa:
                    n_bad += 1
                    # distance (in grid cells) to the nearest grid point where the prediction is `act`
                    same = [q for q in grid if pred[q][0] == act]
                    d = min(abs(q - p) for q in same) / 0.005 if same else np.inf
                    worst_cells = max(worst_cells, d)
                elif act != "no-trade":
                    worst_target = max(worst_target, max(0.0, tmin - pt, pt - tmax))
        print(f"  last period, {len(byw)} wealth levels, {n_pts} grid points: {n_bad} action mismatches,"
              f" all within {worst_cells:.0f} grid cell(s) of a predicted boundary;"
              f" largest target gap outside the solver's target range {worst_target:.4f}")


def allin_ranges():
    print("\nwealth range where some state sells or buys to a share below one (all starting shares),"
          " periods to go 1 | 2 | 3 | 4:")
    pattern = os.path.join(glob.escape(os.path.join(HERE, "output_longonly")), "LO_T4_cost*.npz")
    for f in sorted(glob.glob(pattern)):
        c = re.search(r"cost([0-9.]+)\.npz$", f).group(1)
        d = np.load(f)
        om, pi = d["om"], d["pi"]
        w = 1 / np.where(om > 0, om, np.nan) - 1
        n = len(pi) - 1
        ok = np.isfinite(w) & (w > 0)
        cells = []
        for h in range(1, 5):
            act, tgt = d[f"act_{4 - h}"], d[f"tgt_{4 - h}"]
            rows = ok & ((act == 2) | ((act == 1) & (tgt < n))).any(axis=1)
            allbuy = bool(((act[ok][:, :n] == 1) & (tgt[ok][:, :n] == n)).all())
            cells.append(f"[{w[rows].min():.3f}, {w[rows].max():.3f}]" if rows.any()
                         else ("empty, all buy to 1" if allbuy else "empty"))
        print(f"  cost {c}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
    allin_ranges()
