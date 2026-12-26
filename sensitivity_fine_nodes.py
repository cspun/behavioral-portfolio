"""Critical costs c*(k) of Section 3.5 on 6000 equiprobable return nodes (2001 angles).

sensitivity.py finds c*(k) with 400 return nodes. This script repeats the bisection with 6000 nodes for every
scenario and horizon in output/sensitivity/summary.csv and for one year of biweekly and weekly trading, starting
from the 400-node value. These are the values of c* in Table 2 and in the text of Section 3.5; the base case is
also in check_return_nodes.py (Tables 1 and S1). c_bh and c_even do not use the return nodes and are not repeated.

Where c* = 0 with 400 nodes, the script checks that the problem is also well-posed at c = 0 with 6000 nodes.
It also prints C_{T-2}(psi_B) of the base case at c = 0.5% (Section 3.4) on two grids.

Usage: python sensitivity_fine_nodes.py [--workers 4] [--nq 6000] [--it 12]
Writes output/sensitivity/summary_nq6000.csv. About 0.7 GB of memory per worker.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

from bps_tc_prototype import solve
from sensitivity import BASE, OUT, scenario

EXTRA = [("biweekly", 26, "biweekly_k26-26.csv"), ("weekly", 52, "weekly_k52-52.csv")]


def ok(name, k, c, nq):
    p = scenario(name)[0]
    res, _, _ = solve(k, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c, c, c, n_psi=2001, nq=nq)
    return all(r["CB"] <= 0 for r in res)


def job(task):
    name, k, c400, nq, it = task
    t0 = time.time()
    if c400 == 0.0 and ok(name, k, 0.0, nq):
        return name, k, c400, 0.0, time.time() - t0
    h = 5e-4  # bracket: 0.05 percentage points on each side, widened if needed
    lo, hi = max(0.0, c400 - h), c400 + h
    while lo > 0 and ok(name, k, lo, nq):
        lo = max(0.0, lo - h)
    while not ok(name, k, hi, nq):
        hi += h
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if ok(name, k, mid, nq):
            hi = mid
        else:
            lo = mid
    return name, k, c400, hi, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nq", type=int, default=6000)
    ap.add_argument("--it", type=int, default=12)
    a = ap.parse_args()
    tasks = []
    with open(os.path.join(OUT, "summary.csv")) as fh:
        for r in csv.DictReader(fh):
            tasks.append((r["scenario"], int(r["k"]), float(r["c_star_pct"]) / 100, a.nq, a.it))
    for name, k, fn in EXTRA:
        with open(os.path.join(OUT, fn)) as fh:
            tasks.append((name, k, float(next(csv.DictReader(fh))["c_star"]), a.nq, a.it))
    tasks.sort(key=lambda t: -t[1] * (t[2] > 0))  # longest first
    t0, rows = time.time(), []
    with mp.Pool(a.workers) as pool:
        for name, k, c4, c6, dt in pool.imap_unordered(job, tasks):
            rows.append(dict(scenario=name, k=k, c_star_nq400_pct=round(100 * c4, 4),
                             c_star_fine_pct=round(100 * c6, 4), change_pct=round(100 * (c6 - c4), 4)))
            print(rows[-1], f"{dt:.0f}s, total {time.time() - t0:.0f}s", flush=True)
            fn = os.path.join(OUT, f"summary_nq{a.nq}.csv")
            with open(fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(sorted(rows, key=lambda r: (r["scenario"], r["k"])))
    p = BASE
    for n_psi, nq in ((2001, 400), (2001, a.nq), (4001, a.nq)):
        res, _, _ = solve(2, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], .005, .005, .005, n_psi=n_psi, nq=nq)
        print(f"base, c = 0.5%, {n_psi} angles, {nq} nodes: C_(T-2)(psi_B) = {res[0]['CB']:+.6f}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
