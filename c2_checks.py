"""Checks for Remark 4.9, Section 4.5 and Supplement S2 of the paper; one core, about 2 minutes in all.

  refine  refined maximizers of the base one-period ray functions (1% cost) and the angles psi_1..psi_4
  nonsp   location and depth of the extra local maxima in the 12 non-SP cases where the four ratios still match
  robust  sign of C_t(psi_S) for quarterly periods, k = 5, at 3000 and 6000 return nodes
Run as: python c2_checks.py refine|nonsp|robust
"""
import os, sys, time
import numpy as np
NUM = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NUM)
from c2_unimodality import f_vals, count_peaks
from c2_regions import ray_values, analyse, KAP, BASE, SCEN
from bps_tc_prototype import solve
from scipy.optimize import minimize_scalar

part = sys.argv[1]
if part == "refine":
    p, c = BASE, 0.01
    kg = np.concatenate([np.linspace(1e-4, 0.5, 400), np.geomspace(0.5, 2e3, 2600)[1:]])
    out = {}
    for name, e, mark in (("a+", 1., 1 + c), ("a-", -1., 1 + c), ("b+", 1., 1 - c), ("b-", -1., 1 - c)):
        v = f_vals(e, mark, kg, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c)
        i = int(np.argmax(v))
        f = lambda k: -f_vals(e, mark, np.array([k]), p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c)[0]
        r = minimize_scalar(f, bounds=(kg[max(i - 1, 0)], kg[min(i + 1, len(kg) - 1)]), method="bounded",
                            options=dict(xatol=1e-10))
        out[name] = r.x
        print(name, "grid", kg[i], "refined", r.x, "value", -r.fun)
    a, b = 1 + c, 1 - c
    ang = lambda cot: np.degrees(np.arctan2(1.0, cot))
    psi = [ang(1 / out["a+"] - a), ang(1 / out["b+"] - b), ang(-1 / out["b-"] - b), ang(-1 / out["a-"] - a)]
    print("psi1..4", psi, "psiS", ang(-b), "psiB", ang(-a))
    print("kappa widths gain", out["b+"] - out["a+"], "loss", out["b-"] - out["a-"],
          "ratios", out["b+"] / out["a+"], out["b-"] / out["a-"], "angle widths", psi[1] - psi[0], psi[3] - psi[2])
elif part == "nonsp":
    cases = {("lam1.5", 0.10): [4], ("lam3.0", 0.01): [3], ("lam3.0", 0.02): [4], ("quarterly", 0.005): [4],
             ("quarterly", 0.02): [3, 5], ("quarterly", 0.04): [5], ("quarterly", 0.07): [4, 5, 6],
             ("quarterly", 0.10): [5, 6]}
    for (scen, c), ks in cases.items():
        p = dict(BASE, **SCEN[scen])
        res, _, _ = solve(6, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c, c, c, n_psi=3001, nq=3000)
        for rr in res:
            k = 6 - rr["t"]
            if k not in ks:
                continue
            for name, e, mark in (("a+", 1., 1 + c), ("a-", -1., 1 + c), ("b+", 1., 1 - c), ("b-", -1., 1 - c)):
                h = ray_values(rr["C"], rr["psi"], p["theta"], e, mark)
                pk = count_peaks(h, rel_tol=1e-7)
                if len(pk) < 2:
                    continue
                if name[0] == "a":
                    i0 = int(np.argmax(h))  # smallest maximizer
                    rel = [j for j in pk if j > i0]
                else:
                    i0 = len(h) - 1 - int(np.argmax(h[::-1]))  # largest maximizer
                    rel = [j for j in pk if j < i0]
                # depth of the dip that separates each relevant peak from the main one
                info = []
                for j in rel:
                    lo, hi = sorted((i0, j))
                    dip = h[j] - h[lo:hi + 1].min()
                    info.append((round(float(KAP[j]), 3), float(h[j]), float(dip)))
                print(scen, c, k, name, "peaks at", [round(float(KAP[j]), 3) for j in pk], "main", round(float(KAP[i0]), 3),
                      "relevant(kap, value, dip)", info, "scale", float(np.max(np.abs(h[:3000]))), flush=True)
elif part == "robust":
    p = dict(BASE, **SCEN["quarterly"])
    for c in (0.02, 0.04, 0.07, 0.10):
        for nq in (3000, 6000):
            t0 = time.time()
            res, _, _ = solve(6, p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], c, c, c, n_psi=3001, nq=nq)
            rr = [x for x in res if 6 - x["t"] == 5][0]
            o, _ = analyse(rr, p, c, 5, "quarterly")
            print(c, nq, "CpsiS", o["C_psiS"], "bands", o["bands"], "kap_b-", o["kappa_b-"], "kap_b+", o["kappa_b+"],
                  f"{time.time() - t0:.0f}s", flush=True)
