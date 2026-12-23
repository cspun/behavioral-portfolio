"""Compare the long-only solution on the default grid (output_longonly/LO_T4_cost*.npz: 400 return nodes,
1,101 omega points, 201 pi points) with a refined run:
  --fine refined_nq2000 (default): 2000 return nodes, 2,201 omega points; run with
      bps_longonly.py --T 4 --cost c --nq 2000 --n_base 401 --n_dense 2001 --out output_longonly/refined_nq2000
  --fine refined_npi401: 401 pi points (step 0.0025); run with
      bps_longonly.py --T 4 --cost c --n_pi 401 --out output_longonly/refined_npi401

The default omega and pi grids are subsets of the refined ones, so the two solutions are compared at common grid
points: actions, targets (in steps of the default pi grid, 0.005) and values. Also reports, for both runs, the wealth range
of Table 4 of the paper (some state sells or buys to a share below one), whether any state sells with two or
more periods to go, the last-period regions at selected wealth levels, and the narrow band near w = 1 with
two periods to go at 0.5% cost: for a state with no stock, the wealth range in which the objective of a purchase
has two local maxima, and the target share across that range (Section 5 of the paper).
Values are compared by max|dphi| / max|phi| and by the relative difference where |phi| exceeds 5% of its
maximum (phi crosses zero near w = 1, so a plain relative difference is not informative there).

Run:  python longonly_refine_compare.py [--fine refined_npi401]      (one core, a minute or two)
"""
import glob
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "output_longonly")
FINE = os.path.join(HERE, "output_longonly", "refined_nq2000")


def load(folder):
    runs = {}
    for f in glob.glob(os.path.join(glob.escape(folder), "LO_T4_cost*.npz")):
        runs[float(re.search(r"cost([0-9.]+)\.npz$", f).group(1))] = np.load(f)
    return dict(sorted(runs.items()))


def wealth(om):
    return 1 / np.where(om > 0, om, np.nan) - 1


def table4(d, h):
    om, pi = d["om"], d["pi"]
    w, n = wealth(om), len(pi) - 1
    act, tgt = d[f"act_{4 - h}"], d[f"tgt_{4 - h}"]
    ok = np.isfinite(w) & (w > 0)
    rows = ok & ((act == 2) | ((act == 1) & (tgt < n))).any(axis=1)
    return f"[{w[rows].min():.3f}, {w[rows].max():.3f}]" if rows.any() else "empty"


def segments(d, h, wv):
    om, pi = d["om"], d["pi"]
    w = wealth(om)
    i = int(np.nanargmin(np.abs(w - wv)))
    act, tgt = d[f"act_{4 - h}"][i], d[f"tgt_{4 - h}"][i]
    name = {0: "N", 1: "B", 2: "S"}
    out, s = [], 0
    for j in range(1, len(pi) + 1):
        if j == len(pi) or act[j] != act[s]:
            tg = pi[tgt[s:j]]
            out.append(f"{name[int(act[s])]}[{pi[s]:.3f},{pi[j - 1]:.3f}]->{tg.min():.3f}"
                       + (f"-{tg.max():.3f}" if tg.max() > tg.min() else ""))
            s = j
    return f"w={w[i]:.4f}: " + " ".join(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine", default="refined_nq2000",
                    help="subfolder of output_longonly with the refined run (refined_nq2000: more return nodes and"
                         " omega points; refined_npi401: 401 pi points, run with --T 4 --cost c --n_pi 401)")
    a = ap.parse_args()
    base, fine = load(BASE), load(os.path.join(BASE, a.fine))
    print(f"default: {BASE}\nrefined: {os.path.join(BASE, a.fine)}")
    for c in base:
        if c not in fine:
            print(f"cost {c}: refined run missing")
            continue
        b, f = base[c], fine[c]
        idx = np.searchsorted(np.round(f["om"], 10), np.round(b["om"], 10))
        jdx = np.searchsorted(np.round(f["pi"], 10), np.round(b["pi"], 10))
        assert np.allclose(f["om"][idx], b["om"]) and np.allclose(f["pi"][jdx], b["pi"])
        step = b["pi"][1] - b["pi"][0]
        w = wealth(b["om"])
        mask = np.isfinite(w) & (w > 0.5) & (w < 2.0)
        print(f"\n=== cost {c}")
        for h in range(1, 5):
            t = 4 - h
            sub = np.ix_(idx[mask], jdx)
            ab, af = b[f"act_{t}"][mask], f[f"act_{t}"][sub]
            tb, tf = b["pi"][b[f"tgt_{t}"][mask]], f["pi"][f[f"tgt_{t}"][sub]]
            pb, pf = b[f"phi_{t}"][mask], f[f"phi_{t}"][sub]
            same = ab == af
            scale = np.abs(pf).max()
            big = np.abs(pf) > 0.05 * scale
            rel = np.abs(pb - pf)[big] / np.abs(pf)[big]
            tgap = (np.abs(tb - tf) / step)[same & (ab != 0)]
            print(f" {h} period(s) to go, 0.5 < w < 2: actions agree at {same.mean() * 100:.2f}% of {same.size} points;"
                  f" targets differ by at most {tgap.max() if tgap.size else 0:.1f} default pi-steps where both trade"
                  f" the same way ({int((tgap > 2 + 1e-9).sum())} points by more than 2);"
                  f" max |dphi| / max |phi| = {np.abs(pb - pf).max() / scale:.1e},"
                  f" max relative difference where |phi| > 5% of max = {rel.max():.1e}")
            print(f"    Table 4 range: default {table4(b, h)}, refined {table4(f, h)};"
                  f" any sale: default {bool((b[f'act_{t}'] == 2).any())}, refined {bool((f[f'act_{t}'] == 2).any())}")
        for h in (1, 2):
            for wv in (0.98, 1.05, 1.10):
                print(f"    h={h} default {segments(b, h, wv)}")
                print(f"    h={h} refined {segments(f, h, wv)}")
        if abs(c - 0.005) < 1e-12:
            print("  narrow band near w = 1, two periods to go:")
            for wv in (1.002, 1.005, 1.01, 1.02):
                print(f"    default {segments(b, 2, wv)}")
                print(f"    refined {segments(f, 2, wv)}")
        for name, d in (("default", b), ("refined", f)):
            print(f"  two periods to go, {name}: {buy_from_zero(d, c)}")


def buy_from_zero(d, c, theta=0.88):
    """For a state with no stock and two periods to go, the objective of buying to a share pi' (the hold value
    after the purchase, as in bps_longonly.trade_step): the wealth range near w = 1 where it has two local
    maxima, and the target share from zero at selected wealth levels."""
    from bps_longonly import _omega_index
    om, pi, psi = d["om"], d["pi"], d["psi_2"]
    w = wealth(om)
    cols = np.arange(len(pi))
    two, tgt = [], {}
    for i0 in np.where(np.isfinite(w) & (w > 0.95) & (w < 1.05))[0]:
        O = om[i0]
        den = O + (1 - c * pi / (1 + c * pi)) * (1 - O)
        i, wx = _omega_index(om, O / den)
        val = den ** theta * (psi[i, cols] * (1 - wx) + psi[i + 1, cols] * wx)
        lm = [k for k in range(1, len(pi) - 1) if val[k] >= val[k - 1] and val[k] > val[k + 1]]
        if val[0] > val[1]:
            lm = [0] + lm
        if len(lm) >= 2:
            two.append(w[i0])
    for wv in (0.97, 0.99, 0.995, 1.0, 1.003, 1.006, 1.007, 1.01, 1.02):
        i = int(np.nanargmin(np.abs(w - wv)))
        tgt[round(w[i], 4)] = pi[d["tgt_2"][i, 0]]
    rng = f"[{min(two):.4f}, {max(two):.4f}]" if two else "none"
    return (f"buy objective from pi = 0 has two local maxima for w in {rng}; target from pi = 0: "
            + " ".join(f"{k:.4f}:{v:.3f}" for k, v in tgt.items()))


if __name__ == "__main__":
    main()
