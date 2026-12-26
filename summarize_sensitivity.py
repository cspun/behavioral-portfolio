"""Merge output/sensitivity/*_k*.csv into summary.csv and draw fig_sensitivity.png.

Panels: (a) period length (exact c* against the horizon in years: annual, quarterly, monthly);
(b) loss aversion lambda; (c) theta. The base case (annual, lambda = 2.25, theta = 0.88) is blue in every
panel. Dashed thin lines are the sufficient bound c_even of Theorem 3.10 in the same colour.

summary.csv holds the values with 400 return nodes. When summary_nq6000.csv exists (sensitivity_fine_nodes.py,
which starts from summary.csv), the figure uses its values of c*, the ones reported in the paper.
"""
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "output", "sensitivity")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f1f1f", "#4a4a4a", "#e3e3e3"


# Scenarios of Table 2 and Figure S1. The one-year runs `biweekly` and `weekly` (Conclusion) and the
# angle-grid checks (files ending in _psi{n}) are left out of summary.csv.
MAIN = {"base", "quarterly", "monthly", "lam1.5", "lam3.0", "theta0.6", "theta0.75"}


def load():
    rows = []
    for fn in sorted(glob.glob(os.path.join(glob.escape(SD), "*_k*-*.csv"))):
        if "_psi" in os.path.basename(fn):
            continue
        with open(fn) as fh:
            rows += list(csv.DictReader(fh))
    data = {}
    for r in rows:
        if r["scenario"] not in MAIN:
            continue
        d = data.setdefault(r["scenario"], {})
        d[int(r["k"])] = {key: float(r[key]) for key in ("period_years", "horizon_years", "c_bh", "c_star", "c_even")}
    return data


def series(data, name):
    d = data.get(name, {})
    ks = sorted(d)
    return (np.array([d[k]["horizon_years"] for k in ks]), np.array([100 * d[k]["c_star"] for k in ks]),
            np.array([100 * d[k]["c_even"] for k in ks]), np.array(ks))


def main():
    data = load()
    with open(os.path.join(SD, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "k", "horizon_years", "c_bh_pct", "c_star_pct", "c_even_pct", "c_even_over_c_star"])
        for name in sorted(data):
            for k in sorted(data[name]):
                v = data[name][k]
                ratio = v["c_even"] / v["c_star"] if v["c_star"] > 0 else ""
                w.writerow([name, k, round(v["horizon_years"], 4), round(100 * v["c_bh"], 4),
                            round(100 * v["c_star"], 4), round(100 * v["c_even"], 4),
                            round(ratio, 3) if ratio != "" else ""])

    fine = os.path.join(SD, "summary_nq6000.csv")
    if os.path.exists(fine):
        with open(fine) as fh:
            for r in csv.DictReader(fh):
                if r["scenario"] in data:
                    data[r["scenario"]][int(r["k"])]["c_star"] = float(r["c_star_fine_pct"]) / 100

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), constrained_layout=True)
    panels = [
        ("(a) period length", "horizon (years)", True,
         [("base", "annual", BLUE), ("quarterly", "quarterly", ORANGE), ("monthly", "monthly", AQUA)]),
        ("(b) loss aversion $\\lambda$", "periods to go $k$ (annual)", False,
         [("base", "$\\lambda=2.25$", BLUE), ("lam1.5", "$\\lambda=1.5$", ORANGE), ("lam3.0", "$\\lambda=3$", AQUA)]),
        ("(c) curvature $\\theta$", "periods to go $k$ (annual)", False,
         [("base", "$\\theta=0.88$", BLUE), ("theta0.75", "$\\theta=0.75$", ORANGE), ("theta0.6", "$\\theta=0.6$", AQUA)]),
    ]
    for ax, (title, xlabel, by_years, specs) in zip(axes, panels):
        for name, label, col in specs:
            if name not in data:
                continue
            yrs, cs, ce, ks = series(data, name)
            x = yrs if by_years else ks
            if by_years:
                keep = yrs <= 3.0 + 1e-9
                x, cs, ce = x[keep], cs[keep], ce[keep]
            ax.plot(x, cs, color=col, lw=2, marker="o", ms=4.5, label=label + " exact $c^*$")
            ax.plot(x, ce, color=col, lw=1, ls="--", alpha=0.9)
        ax.plot([], [], color=MUTED, lw=1, ls="--", label="dashed: sufficient bound $c_{even}$")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=MUTED)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("critical cost  $\\alpha=\\beta=\\delta$  (%)", fontsize=9.5, color=INK)
    fig.savefig(os.path.join(SD, "fig_sensitivity.png"), dpi=170)
    print("wrote summary.csv and fig_sensitivity.png")


if __name__ == "__main__":
    main()
