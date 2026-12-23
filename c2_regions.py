"""Trade regions of the multi-period problem and the four-ratio representation (Section 4.5, Table 3).

For each scenario and cost, the angle-grid solver of bps_tc_prototype.py is run for up to
6 periods. At every date with k periods to go that is well posed (C_j(psi_B) < 0 for all
j <= k), this script

  1. reads off the solver's regions by angle (buy / no trade / sell, liquidation counted as
     sell) and counts the bands;
  2. evaluates the four ray functions of Section 4 from the continuation value
     H_t(y, z) = rho^theta C_t(psi):
         buy rays  h_a^{+-}(kappa) = H_t(+-1 - (1+alpha) kappa, kappa)   (x_a = +-1)
         sell rays h_b^{+-}(kappa) = H_t(+-1 - (1-beta) kappa, kappa)    (x_b = +-1)
     counts their local maxima, and finds the four target ratios
         kappa_a^{+-} = argmax h_a^{+-},  kappa_b^{+-} = argmax h_b^{+-};
  3. predicts the action at every grid angle in two ways and counts the angles where the
     solver disagrees: (i) the exact rule, which compares H_t at the state with the running
     maxima of the ray functions (no assumption); (ii) the four-ratio rule, valid when the ray
     functions are single-peaked (buy if z < kappa_a |x_a|, sell if z > kappa_b |x_b|).
Returns are discretised with 3000 equiprobable nodes; 400 nodes made the ray functions
spuriously multi-peaked for theta = 0.6.

Output: output/c2/regions.csv (one row per scenario, cost and horizon) and
output/c2/regions_detail.csv (bands with angles and ratios).
"""
import csv
import os
import time

import numpy as np

from bps_tc_prototype import solve
from c2_unimodality import count_peaks

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "c2")
os.makedirs(OUT, exist_ok=True)

BASE = dict(r=1.02, Ep=1.07, sigma=0.18, theta=0.88, lam=2.25)
SCEN = {
    "base": {},
    "lam1.5": dict(lam=1.5),
    "lam3.0": dict(lam=3.0),
    "theta0.6": dict(theta=0.6),
    "quarterly": dict(r=1.02 ** 0.25, Ep=1.07 ** 0.25, sigma=0.18 * 0.5),
}
COSTS = [0.005, 0.01, 0.02, 0.04, 0.07, 0.10]
KAP = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 6001)])


def ray_values(C, psi, theta, e, mark):
    y = e - mark * KAP
    z = KAP
    rho = np.hypot(y, z)
    ang = np.arctan2(z, y)
    return rho ** theta * np.interp(ang, psi, C)


def bands(act):
    lab = np.where(act == 3, 2, act)
    segs, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            segs.append((int(lab[s]), s, i - 1))
            s = i
    return segs


def analyse(res_t, p, c, k, scen):
    psi, C, act, tgt = res_t["psi"], res_t["C"], res_t["act"], res_t["tgt"]
    th = p["theta"]
    alpha = beta = c
    cs, sn = np.cos(psi), np.sin(psi)
    xa = cs + (1 + alpha) * sn
    xb = cs + (1 - beta) * sn
    out = dict(scenario=scen, cost=c, k=k)
    kap = {}
    for name, e, mark in (("a+", 1.0, 1 + alpha), ("a-", -1.0, 1 + alpha),
                          ("b+", 1.0, 1 - beta), ("b-", -1.0, 1 - beta)):
        h = ray_values(C, psi, th, e, mark)
        pk = count_peaks(h, rel_tol=1e-7)
        i = int(np.argmax(h))
        kap[name] = np.inf if i == len(KAP) - 1 else float(KAP[i])
        out[f"peaks_{name}"] = len(pk)
        out[f"kappa_{name}"] = kap[name]
    # prediction from the four ratios
    pred = np.zeros_like(act)
    with np.errstate(divide="ignore", invalid="ignore"):
        ka = sn / np.abs(xa)
        kb = sn / np.abs(xb)
    buy = ((xa > 0) & (ka < kap["a+"])) | ((xa < 0) & (ka < kap["a-"]))
    sell = (sn > 0) & (((xb > 0) & (kb > kap["b+"])) | ((xb < 0) & (kb > kap["b-"])))
    pred[buy] = 1
    pred[sell] = 2
    lab = np.where(act == 3, 2, act)
    # exact rule (Proposition 4.1): compare H at p with the running maxima of the ray functions
    Hp = C  # H_t at the unit vector of each grid angle
    gain_b = np.zeros(len(psi))
    gain_s = np.zeros(len(psi))
    for e in (1.0, -1.0):
        ha = ray_values(C, psi, th, e, 1 + alpha)
        right_max = np.maximum.accumulate(ha[::-1])[::-1]       # max over kappa' >= kappa
        sel = (np.sign(xa) == e) & (np.abs(xa) > 1e-12)
        # compare on the same kappa grid, so that interpolation error cancels
        gain_b[sel] = np.abs(xa[sel]) ** th * (np.interp(ka[sel], KAP, right_max) - np.interp(ka[sel], KAP, ha))
        hb = ray_values(C, psi, th, e, 1 - beta)
        left_max = np.maximum.accumulate(hb)                     # max over kappa' <= kappa
        sel = (np.sign(xb) == e) & (np.abs(xb) > 1e-12) & (sn > 0)
        gain_s[sel] = np.abs(xb[sel]) ** th * (np.interp(kb[sel], KAP, left_max) - np.interp(kb[sel], KAP, hb))
    tol = 1e-9 * np.maximum(1.0, np.abs(Hp))
    ex = np.zeros_like(act)
    ex[(gain_b > tol) & (gain_b >= gain_s)] = 1
    ex[(gain_s > tol) & (gain_s > gain_b)] = 2
    out["both_improve"] = int(np.sum((gain_b > tol) & (gain_s > tol)))
    out["mismatch_exact"] = int(np.sum(ex != lab))
    out["mismatch_exact_max_cells"] = 0
    if out["mismatch_exact"]:
        bnd = np.where(np.diff(ex) != 0)[0]
        mm = np.where(ex != lab)[0]
        out["mismatch_exact_max_cells"] = (
            int(np.max(np.min(np.abs(mm[:, None] - bnd[None, :]), axis=1))) if len(bnd) else -1)
    out["slope0_a+"] = float(np.sign(ray_values(C, psi, th, 1.0, 1 + alpha)[1] - C[0]))
    out["slope0_a-"] = float(np.sign(ray_values(C, psi, th, -1.0, 1 + alpha)[1] - C[-1]))
    out["mismatch"] = int(np.sum(pred != lab))
    dpsi = psi[1] - psi[0]
    out["mismatch_max_cells_from_boundary"] = 0
    if out["mismatch"]:
        bnd = np.where(np.diff(pred) != 0)[0]
        mm = np.where(pred != lab)[0]
        out["mismatch_max_cells_from_boundary"] = (
            int(np.max(np.min(np.abs(mm[:, None] - bnd[None, :]), axis=1))) if len(bnd) else -1)
    segs = bands(act)
    out["bands"] = "".join({0: "N", 1: "B", 2: "S"}[a] for a, _, _ in segs)
    # targets of trades lie in the no-trade set?
    bad = 0
    for i in np.where(act > 0)[0]:
        j = int(round(tgt[i] / dpsi))  # liquidation targets angle 0 or pi
        if act[j] != 0:
            bad += 1
    out["targets_not_in_NT"] = bad
    detail = []
    for a, i0, i1 in segs:
        detail.append(dict(scenario=scen, cost=c, k=k, action={0: "N", 1: "B", 2: "S"}[a],
                           psi_from_deg=np.degrees(psi[i0]), psi_to_deg=np.degrees(psi[i1]),
                           target_deg=np.degrees(np.median(tgt[i0:i1 + 1])) if a else np.nan))
    out["psi_S_deg"] = np.degrees(np.arctan2(1, -(1 - beta)))
    out["psi_0_deg"] = np.degrees(np.arctan2(1, -(1 - c)))
    out["psi_B_deg"] = np.degrees(np.arctan2(1, -(1 + alpha)))
    out["C_psiS"] = float(np.interp(np.arctan2(1, -(1 - beta)), psi, C))
    out["C_psiB"] = res_t["CB"]
    return out, detail


def main(n_psi=3001, nq=3000):
    rows, details = [], []
    for scen, upd in SCEN.items():
        p = dict(BASE, **upd)
        for c in COSTS:
            t0 = time.time()
            res, _, _ = solve(6, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c, c, c, n_psi=n_psi, nq=nq)
            for rr in reversed(res):  # t = T-1 first, i.e. k = 1, 2, ...
                k = 6 - rr["t"]
                if rr["CB"] >= 0:
                    break
                o, d = analyse(rr, p, c, k, scen)
                rows.append(o)
                details += d
            print(f"{scen} cost {c}: k up to {rows[-1]['k'] if rows and rows[-1]['cost'] == c else 0}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    for name, rr in (("regions.csv", rows), ("regions_detail.csv", details)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader()
            w.writerows(rr)
    for o in rows:
        print(o["scenario"], o["cost"], o["k"], o["bands"], "peaks", o["peaks_a+"], o["peaks_a-"], o["peaks_b+"],
              o["peaks_b-"], "kap", round(o["kappa_a+"], 3), round(o["kappa_b+"], 3), round(o["kappa_b-"], 3),
              "exact", o["mismatch_exact"], o["mismatch_exact_max_cells"], "both", o["both_improve"],
              "CpsiS", round(o["C_psiS"], 4), "s0", o["slope0_a+"], o["slope0_a-"],
              round(o["kappa_a-"], 3), "mism", o["mismatch"], o["mismatch_max_cells_from_boundary"],
              "badtgt", o["targets_not_in_NT"])


if __name__ == "__main__":
    main()
