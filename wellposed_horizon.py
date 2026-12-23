"""Well-posed horizon of the borrowing model (no shorting, proportional costs alpha = beta = delta = c).

Exact: T*(c) = number of consecutive periods, counted back from T, with C_t(psi_B) < 0
       (angle solver of bps_tc_prototype.py).
Bound: k_bh(c) = largest k with b^(k)_{c,c} < lambda, where b^(k) is the gain/loss ratio of buying one unit
       on credit and holding it for k periods: q = (1-delta) R_1...R_k - (1+alpha).
       T*(c) <= k_bh(c) always (buy-and-hold necessary condition).
Writes output/wellposed_horizon.csv, output/critical_cost.csv and output/fig_wellposed_horizon.png.
Usage: python wellposed_horizon.py [--n_psi 2001] [--Tmax 6] [--confirm 0.005 --confirm_npsi 4001 8001]
"""
import argparse
import csv
import os

import numpy as np
from scipy.stats import norm

from bps_tc_prototype import solve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def b_k(k, c, r, Ep, sigma, theta, nq=20000):
    z = norm.ppf((np.arange(nq) + 0.5) / nq)
    R = np.exp(k * (np.log(Ep) - sigma ** 2 / 2) + sigma * np.sqrt(k) * z) / r ** k
    q = (1 - c) * R - (1 + c)
    return float((np.clip(q, 0, None) ** theta).mean() / (np.clip(-q, 0, None) ** theta).mean())


def exact_horizon(c, Tmax, n_psi, p):
    res, _, _ = solve(Tmax, p.r, p.Ep, p.sigma, p.theta, p.lam, c, c, c, n_psi=n_psi)
    cb = [res[Tmax - k]["CB"] for k in range(1, Tmax + 1)]  # k periods to go
    h = 0
    for v in cb:
        if v < 0:
            h += 1
        else:
            break
    return h, cb


def c_bh(T, p, hi=0.2):
    """Smallest c with b^(T)_{c,c} <= lambda (bisection; b is decreasing in c)."""
    lo = 0.0
    if b_k(T, 0.0, p.r, p.Ep, p.sigma, p.theta) <= p.lam:
        return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if b_k(T, mid, p.r, p.Ep, p.sigma, p.theta) <= p.lam:
            hi = mid
        else:
            lo = mid
    return hi


def plot(p):
    """Figure from output/wellposed_horizon.csv and output/critical_cost.csv; adds the sufficient bound of
    Theorem 3.10 (even marks) when output/frictionless_comparison.csv exists."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(OUT, "wellposed_horizon.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(OUT, "critical_cost.csv")) as f:
        crit = list(csv.DictReader(f))
    x = 100 * np.array([float(r_["cost"]) for r_ in rows])
    ex = np.array([int(r_["exact_horizon"]) for r_ in rows])
    bh = np.array([int(r_["buyhold_bound"]) for r_ in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    # bounds: exact thresholds c(T) of each closed-form condition; exact horizon: on the cost grid
    thr = [100 * float(cc["c_buyhold"]) for cc in crit if float(cc["c_buyhold"]) <= x[-1] / 100]
    xb = np.array(thr + [x[-1]])
    yb = np.arange(1, len(thr) + 1).tolist() + [len(thr)]
    ax.step(xb, yb, where="post", color="#f47230", lw=2, ls="--",
            label="buy-and-hold bound: horizon at most")
    ax.step(x, ex, where="post", color="#257de0", lw=2, label=f"exact (recursion, cost grid {x[1] - x[0]:g}%)")
    fc = os.path.join(OUT, "frictionless_comparison.csv")
    if os.path.exists(fc):
        with open(fc) as f:
            ce = [100 * float(r_["c_even"]) for r_ in csv.DictReader(f)]
        ce = [c for c in ce if c <= x[-1]]
        xs = np.array(ce + [x[-1]])
        ys = np.arange(1, len(ce) + 1).tolist() + [len(ce)]
        ax.step(xs, ys, where="post", color="#00b894", lw=2, ls=":",
                label="frictionless-comparison bound: horizon at least")
    ax.set_xlabel("proportional cost  $\\alpha=\\beta=\\delta$  (%)", fontsize=10, color="#1f1f1f")
    ax.set_ylabel("longest well-posed horizon (periods)", fontsize=10, color="#1f1f1f")
    ax.set_yticks(range(0, int(max(bh.max(), ex.max())) + 2))
    ax.grid(axis="y", color="#e3e3e3", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9, colors="#4a4a4a")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(os.path.join(OUT, "fig_wellposed_horizon.png"), dpi=170)
    with plt.rc_context({"pdf.fonttype": 42}):  # TrueType fonts in the PDF
        fig.savefig(os.path.join(OUT, "fig_wellposed_horizon.pdf"))
    print("figure written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, default=1.02)
    ap.add_argument("--Ep", type=float, default=1.07)
    ap.add_argument("--sigma", type=float, default=0.18)
    ap.add_argument("--theta", type=float, default=0.88)
    ap.add_argument("--lam", type=float, default=2.25)
    ap.add_argument("--n_psi", type=int, default=2001)
    ap.add_argument("--Tmax", type=int, default=6)
    ap.add_argument("--cmax", type=float, default=0.05)
    ap.add_argument("--dc", type=float, default=0.0025)
    ap.add_argument("--confirm", type=float, default=None, help="only re-check this cost at finer grids")
    ap.add_argument("--confirm_npsi", type=int, nargs="+", default=[4001, 8001])
    ap.add_argument("--plot_only", action="store_true", help="redraw the figure from the saved CSVs")
    p = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if p.plot_only:
        plot(p)
        raise SystemExit

    if p.confirm is not None:
        for n in p.confirm_npsi:
            h, cb = exact_horizon(p.confirm, 3, n, p)
            print(f"cost {p.confirm}: n_psi={n}  horizon={h}  CB(1..3 periods to go)={['%.5f' % v for v in cb]}")
        raise SystemExit

    costs = np.round(np.arange(0, p.cmax + 1e-12, p.dc), 6)
    rows = []
    for c in costs:
        h, cb = exact_horizon(c, p.Tmax, p.n_psi, p)
        bks = [b_k(k, c, p.r, p.Ep, p.sigma, p.theta) for k in range(1, p.Tmax + 2)]
        kbh = max([k for k in range(1, p.Tmax + 2) if bks[k - 1] < p.lam], default=0)
        rows.append(dict(cost=c, exact_horizon=h, exact_capped=h == p.Tmax, buyhold_bound=kbh,
                         **{f"CB_{k}": cb[k - 1] for k in range(1, p.Tmax + 1)},
                         **{f"b_{k}": bks[k - 1] for k in range(1, p.Tmax + 2)}))
        print(f"cost {c:.4f}: exact {h}  buy-and-hold bound {kbh}", flush=True)
    with open(os.path.join(OUT, "wellposed_horizon.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    crit = []
    for T in range(1, p.Tmax + 1):
        ok = [r_["cost"] for r_ in rows if r_["exact_horizon"] >= T]
        crit.append(dict(T=T, c_exact_grid=(min(ok) if ok else None), c_buyhold=c_bh(T, p)))
        print(crit[-1])
    with open(os.path.join(OUT, "critical_cost.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crit[0].keys()))
        w.writeheader()
        w.writerows(crit)

    plot(p)
