"""Sufficient condition by comparison with a frictionless market (Theorem 3.10 of the paper).

Pick deterministic marks a_t in the bid-ask band, 1-beta <= a_t <= 1+alpha for t < T and a_T >= 1-delta.
Trading at the mark is free, so the costly value is bounded by the frictionless value with per-period
excess returns rho_t R, rho_t = a_{t+1}/a_t:

    V_t(y, z) <= Phi_t(y + a_t z),  Phi_t(x) = A_t x^theta (x >= 0), -L_t (-x)^theta (x < 0).

With the induced loss aversion lam_t = L_t / A_t, lam_T = lam, the bound is finite iff, for every step,
g(rho_t) := E[((rho_t R - 1)^+)^theta] / E[((rho_t R - 1)^-)^theta] < lam_{t+1}, and then
lam_t = F(lam_{t+1}, rho_t) with
    A = sup_{w>=0} E[U_kappa(1 + w X)],  L = -sup_{w>=0} E[U_kappa(-1 + w X)],  X = rho R - 1.

For alpha = beta = delta = c this script finds
  * c_even(k): the smallest c that passes with marks spread evenly in log scale;
  * c_explicit(k): the smallest c passing the explicit condition g(rho_(k)) <= kappa_k (Corollary 3.12(ii));
  * for k = 2, 3, the best c over a grid of intermediate marks (it is within 0.01 percentage points of
    c_even, so the even split is reported);
and checks the value bound V_{T-k} <= Phi_{T-k}(y + a z) against the exact angle-grid solver.

Usage: python frictionless_comparison.py [--kmax 6] [--nsearch 1000] [--nfinal 20000] [--skip_value_check]
Writes output/frictionless_comparison.csv, output/frictionless_split_probe.csv and
output/frictionless_value_check.csv. Single core, about 3 minutes.
"""
import argparse
import csv
import os
import time

import numpy as np
from scipy.optimize import minimize_scalar

from bps_tc_prototype import return_nodes, solve

P = dict(r=1.02, Ep=1.07, sigma=0.18, theta=0.88, lam=2.25)
TH = P["theta"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def Ut(x, kap):
    a = np.abs(x) ** TH
    return np.where(x >= 0, a, -kap * a)


class Model:
    def __init__(self, nq):
        self.R, _ = return_nodes(P["r"], P["Ep"], P["sigma"], nq)
        self.nw = 300 if nq > 5000 else 400

    def moments(self, rho):
        X = rho * self.R - 1.0
        return np.mean(np.maximum(X, 0) ** TH), np.mean(np.maximum(-X, 0) ** TH), X

    def g(self, rho):
        mp, mm, _ = self.moments(rho)
        return mp / mm

    def supw(self, s, kap, X, m):
        """sup over w >= 0 of E[U_kap(s + w X)], given m = E[U_kap(X)] < 0."""
        f = lambda w: float(np.mean(Ut(s + w * X, kap)))
        # E[U(s + wX)] <= w^theta m + (1 + 2 kap) |s|^theta, so the maximiser is below wmax
        wmax = ((1 + 2 * kap) / abs(m)) ** (1 / TH)
        ws = np.concatenate([[0.0], np.geomspace(wmax * 1e-7, wmax, self.nw)])
        vals = np.empty(len(ws))
        for i0 in range(0, len(ws), 50):
            vals[i0:i0 + 50] = Ut(s + np.outer(ws[i0:i0 + 50], X), kap).mean(axis=1)
        i = int(np.argmax(vals))
        best = vals[i]
        lo, hi = ws[max(i - 1, 0)], ws[min(i + 1, len(ws) - 1)]
        if hi > lo:
            res = minimize_scalar(lambda w: -f(w), bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-12 * max(1.0, hi)})
            best = max(best, -res.fun)
        return best

    def step(self, kap, rho):
        """One backward step with A_{t+1} = 1. Returns (A_t, L_t) or None if ill-posed."""
        mp, mm, X = self.moments(rho)
        m = mp - kap * mm
        if m >= 0:
            return None
        return self.supw(1.0, kap, X, m), -self.supw(-1.0, kap, X, m)

    def recursion(self, rhos):
        """rhos[0] = first period (t = T-k), rhos[-1] = last period. Returns (ok, A, L, margins), A, L
        listed from t = T backward, margins[j] = lam_{t+1} / g(rho_t) - 1 for t = T-1, T-2, ..."""
        A, L = [1.0], [P["lam"]]
        margins = []
        for j in range(len(rhos) - 1, -1, -1):
            kap = L[-1] / A[-1]
            gj = self.g(rhos[j])
            margins.append(kap / gj - 1.0 if gj > 0 else np.inf)
            if margins[-1] <= 0:
                return False, A, L, margins
            a, l = self.step(kap, rhos[j])
            A.append(A[-1] * a)
            L.append(A[-2] * l)
        return True, A, L, margins


def marks(c, f):
    """Marks a_{T-k..T} for alpha = beta = delta = c; f = intermediate positions in [0, 1] (1 = ask, 0 = bid)."""
    f = np.concatenate([[1.0], np.asarray(f, float), [0.0]])
    return (1 - c) ** (1 - f) * (1 + c) ** f


def rhos_of(c, f):
    a = marks(c, f)
    return a[1:] / a[:-1]


def threshold(model, f, hi=0.3, it=22):
    """Smallest c (bisection) at which the recursion passes with intermediate positions f."""
    ok = lambda c: model.recursion(rhos_of(c, f))[0]
    if not ok(hi):
        return np.nan
    lo = 0.0
    if ok(lo):
        return 0.0
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def c_explicit(model, k, it=40):
    """Smallest c with g(rho_(k)) <= kappa_k (Corollary 3.12(ii)): kappa_0 = lam, kappa_{j+1} = kappa_j/(2(1+kappa_j))."""
    kap = P["lam"]
    for _ in range(k):
        kap = kap / (2 * (1 + kap))
    lo, hi = 0.0, 0.999
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if model.g(((1 - mid) / (1 + mid)) ** (1.0 / k)) <= kap:
            hi = mid
        else:
            lo = mid
    return hi, kap


def even_f(k):
    return 1.0 - np.arange(1, k) / k


def value_check(cases, nq=400, n_psi=2001):
    """Compare V_{T-k} on the unit half-circle with the bound Phi_{T-k}(y + a_{T-k} z), even marks."""
    model = Model(nq)  # same return nodes as the solver
    rows = []
    for k, c in cases:
        out, _, _ = solve(k, P["r"], P["Ep"], P["sigma"], TH, P["lam"], c, c, c, n_psi=n_psi, nq=nq)
        V0 = out[0]["Phi"]
        psi = out[0]["psi"]
        ok, A, L, _ = model.recursion(rhos_of(c, even_f(k)))
        assert ok, (k, c)
        x = np.cos(psi) + (1 + c) * np.sin(psi)
        bound = np.where(x >= 0, A[-1] * np.abs(x) ** TH, -L[-1] * np.abs(x) ** TH)
        gap = bound - V0
        rows.append(dict(k=k, cost=c, min_gap=float(gap.min()), max_V=float(V0.max()),
                         max_bound=float(bound.max()), rel_gap_at_buy_ray=float(
                             np.interp(np.arctan2(1, -(1 + c)), psi, gap) /
                             abs(np.interp(np.arctan2(1, -(1 + c)), psi, V0)))))
        print(f"  value check k={k} c={c}: min(bound - V) = {gap.min():.3e}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--nsearch", type=int, default=1000)
    ap.add_argument("--nfinal", type=int, default=20000)
    ap.add_argument("--skip_value_check", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    ms, mf = Model(a.nsearch), Model(a.nfinal)
    rows = []
    for k in range(1, a.kmax + 1):
        c_even = threshold(mf, even_f(k))
        ok, A, L, margins = mf.recursion(rhos_of(c_even, even_f(k)))
        lams = [l / x for l, x in zip(L, A)]
        c_ex, kap_k = c_explicit(mf, k)
        rows.append(dict(k=k, c_even=c_even, c_explicit=c_ex, kappa_k=kap_k, marks=" ".join(f"{v:.5f}" for v in marks(c_even, even_f(k))),
                         induced_lam_T_backward=" ".join(f"{v:.4f}" for v in lams)))
        print(f"k={k}: c_even={c_even:.5f} c_explicit={c_ex:.4f} lam_t (from T backward)={np.round(lams, 3)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, "frictionless_comparison.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # does an uneven split of the marks help? grid over intermediate positions (1 = ask, 0 = bid)
    prows = []
    grids = {2: [[f] for f in np.linspace(0, 1, 21)],
             3: [[f1, f2] for f1 in np.linspace(0.2, 1, 9) for f2 in np.linspace(0, 0.8, 9)]}
    for k, grid in grids.items():
        if k > a.kmax:
            continue
        cs = [threshold(ms, f, hi=0.06, it=16) for f in grid]
        i = int(np.nanargmin(cs))
        best_final = threshold(mf, grid[i])
        even_search = threshold(ms, even_f(k), hi=0.06, it=16)
        prows.append(dict(k=k, best_positions=" ".join(f"{v:.2f}" for v in grid[i]), c_best_search=cs[i],
                          c_even_search=even_search, c_best_final=best_final,
                          c_even_final=rows[k - 1]["c_even"]))
        print(f"split probe k={k}: best positions {np.round(grid[i], 2)} c={best_final:.5f} "
              f"(even {rows[k - 1]['c_even']:.5f})", flush=True)
    with open(os.path.join(OUT, "frictionless_split_probe.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prows[0]))
        w.writeheader()
        w.writerows(prows)
    if not a.skip_value_check:
        vrows = value_check([(1, 0.01), (2, 0.02), (2, 0.05), (3, 0.04), (3, 0.08)])
        with open(os.path.join(OUT, "frictionless_value_check.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(vrows[0]))
            w.writeheader()
            w.writerows(vrows)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
