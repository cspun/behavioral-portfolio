"""Return-node check of the critical costs c*(k) of the base case (referee point D7).

Recomputes c*(k), k = 1..6, by bisection with the angle solver of bps_tc_prototype.py on
  (n_psi, nq) = (2001, 400), (2001, 3000), (2001, 6000) [the grid of the paper], (4001, 6000),
bracketing each c* within +-0.4 percentage points of a first estimate (widened if needed; column `paper`).
Writes output/sensitivity/return_nodes_check.csv.
Usage: python check_return_nodes.py [--it 16]
"""
import argparse
import csv
import os
import time

from bps_tc_prototype import solve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output", "sensitivity")
P = dict(r=1.02, Ep=1.07, sigma=0.18, theta=0.88, lam=2.25)
# first estimates: c*(k) on 2001 angles and 400 nodes (output/sensitivity/base_k*.csv)
PAPER = {1: 0.0, 2: 0.0064836787, 3: 0.0194578285, 4: 0.0339685418, 5: 0.0495554861, 6: 0.0659176763}


def ok(k, c, n_psi, nq):
    res, _, _ = solve(k, P["r"], P["Ep"], P["sigma"], P["theta"], P["lam"], c, c, c, n_psi=n_psi, nq=nq)
    return all(res[k - j]["CB"] <= 0 for j in range(1, k + 1))


def c_star(k, n_psi, nq, it):
    if ok(k, 0.0, n_psi, nq):
        return 0.0
    lo, hi = max(0.0, PAPER[k] - 0.004), PAPER[k] + 0.004
    while lo > 0 and ok(k, lo, n_psi, nq):
        lo = max(0.0, lo - 0.004)
    while not ok(k, hi, n_psi, nq):
        hi += 0.004
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if ok(k, mid, n_psi, nq):
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    grids = [(2001, 400), (2001, 3000), (2001, 6000), (4001, 6000)]
    rows, t0 = [], time.time()
    fn = os.path.join(OUT, "return_nodes_check.csv")
    for k in range(1, 7):
        row = dict(k=k, paper=PAPER[k])
        for n_psi, nq in grids:
            row[f"psi{n_psi}_nq{nq}"] = c_star(k, n_psi, nq, a.it)
        rows.append(row)
        print({kk: (round(100 * v, 4) if isinstance(v, float) else v) for kk, v in row.items()},
              f"({time.time() - t0:.0f}s)", flush=True)
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {fn} in {time.time() - t0:.0f}s")
