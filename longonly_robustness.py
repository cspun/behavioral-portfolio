"""Robustness of the long-only findings of Section 5 to the loss aversion and the trading frequency.

Reads LO_T{T}_cost*.npz from each run folder (written by bps_longonly.py) and reports, for every cost and
number of periods to go, the three findings of Section 5:
  1. last period: the policy at chosen wealth levels (buy up to / hold / sell from, sell target), against
     the optimal share without costs (with --detail);
  2. whether any state sells, and the wealth range in which some state sells;
  3. the wealth range in which some state, over all starting shares, sells or buys to a share below one
     (Table 4), or whether every state buys up to a share of one or holds.
Runs (folders under output_longonly/):
  base          output_longonly/                       lambda = 2.25, annual periods (Section 5), T = 4
  lam3          output_longonly/robust_lam3/           bps_longonly.py --T 4 --lam 3.0
  lam3_T8       output_longonly/robust_lam3_T8/        bps_longonly.py --T 8 --lam 3.0
  quarterly     output_longonly/robust_quarterly/      bps_longonly.py --T 4 --r 1.0049629 --Ep 1.0170585 --sigma 0.09
  quarterly_T16 output_longonly/robust_quarterly_T16/  the same with --T 16
Usage: python longonly_robustness.py [run ...] [--detail]   (default: every run whose folder exists)
Writes robustness_summary.csv in each folder. A few seconds per run, one core.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {"base": "output_longonly",
        "lam3": os.path.join("output_longonly", "robust_lam3"),
        "lam3_T8": os.path.join("output_longonly", "robust_lam3_T8"),
        "quarterly": os.path.join("output_longonly", "robust_quarterly"),
        "quarterly_T16": os.path.join("output_longonly", "robust_quarterly_T16")}
NAMES = {0: "no-trade", 1: "buy", 2: "sell"}
W_SHOW = [0.95, 0.98, 1.02, 1.05, 1.10, 1.20]


def load(folder):
    runs, T = {}, None
    for f in glob.glob(os.path.join(glob.escape(folder), "LO_T*_cost*.npz")):
        m = re.search(r"LO_T(\d+)_cost([0-9.]+)\.npz$", f)
        if T is not None and int(m.group(1)) != T:
            raise SystemExit(f"{folder}: runs with different horizons")
        T = int(m.group(1))
        runs[float(m.group(2))] = np.load(f)
    return dict(sorted(runs.items())), T


def intervals(act_row, tgt_row, pi):
    segs, s = [], 0
    for j in range(1, len(pi) + 1):
        if j == len(pi) or act_row[j] != act_row[s]:
            tg = pi[tgt_row[s:j]]
            segs.append((NAMES[int(act_row[s])], pi[s], pi[j - 1], float(tg.min()), float(tg.max())))
            s = j
    return segs


def describe(segs):
    out = []
    for a, lo, hi, tmin, tmax in segs:
        tg = f"{tmin:.3f}" + ("" if tmax - tmin < 1e-9 else f"-{tmax:.3f}")
        out.append(f"hold [{lo:.3f},{hi:.3f}]" if a == "no-trade" else f"{a} [{lo:.3f},{hi:.3f}] to {tg}")
    return "; ".join(out)


def analyse(name, folder, detail):
    runs, T = load(folder)
    if not runs:
        print(f"{name}: no runs in {folder}")
        return
    d0 = next(iter(runs.values()))
    om, pi = d0["om"], d0["pi"]
    w = 1 / np.where(om > 0, om, np.nan) - 1
    ok = np.isfinite(w) & (w > 0)
    n = len(pi) - 1
    rows = []
    print(f"\n=== {name} (T = {T})")
    for c, d in runs.items():
        for h in range(1, T + 1):
            act, tgt = d[f"act_{T - h}"], d[f"tgt_{T - h}"]
            sell = ok & (act == 2).any(axis=1)
            some = ok & ((act == 2) | ((act == 1) & (tgt < n))).any(axis=1)
            allbuy = bool(((act[ok][:, :n] == 1) & (tgt[ok][:, :n] == n)).all())
            srng = (f"[{w[sell].min():.3f}, {w[sell].max():.3f}] ({int(sell.sum())} wealth points)"
                    if sell.any() else "none")
            rng = (f"[{w[some].min():.3f}, {w[some].max():.3f}]" if some.any()
                   else ("empty, all buy to 1" if allbuy else "empty"))
            rows.append(dict(cost=c, periods_to_go=h, sell_range=srng, range_below_one=rng))
            print(f"cost {c:.3f}, {h:2d} to go: sells for w in {srng}; sales or targets below one for w in {rng}")
    if detail:
        fr = runs.get(0.0)
        for c in [c for c in runs if c > 0]:
            for h in (1, 2):
                act, tgt = runs[c][f"act_{T - h}"], runs[c][f"tgt_{T - h}"]
                for wv in W_SHOW:
                    i = int(np.nanargmin(np.abs(w - wv)))
                    star = pi[fr[f"tgt_{T - h}"][i, 0]] if fr is not None else float("nan")
                    print(f"  cost {c:.3f}, {h} to go, w={w[i]:.3f} (no-cost share {star:.3f}): "
                          + describe(intervals(act[i], tgt[i], pi)))
    with open(os.path.join(folder, "robustness_summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    detail = "--detail" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(RUNS)
    for nm in names:
        folder = os.path.join(HERE, RUNS[nm])
        if os.path.isdir(folder) and glob.glob(os.path.join(glob.escape(folder), "LO_T*_cost*.npz")):
            analyse(nm, folder, detail)
