"""Trading regions of the long-only model from the saved runs (output_longonly/LO_T4_cost*.npz).

Writes output_longonly/regions.csv (action intervals in pi at selected wealth levels),
output_longonly/summary.csv (all-in thresholds and band widths) and
output_longonly/fig_longonly_regions.png (region maps, rows = periods to go, columns = cost).
w = wealth / discounted reference point (paper wealth, before liquidation costs).
"""
import csv
import glob
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output_longonly")
T = 4
NAMES = {0: "no-trade", 1: "buy", 2: "sell"}
W_SHOW = [0.5, 0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2.0]
COL = {"buy": "#257de0", "sell": "#f47230", "no-trade": "#e3e3e3"}


def load():
    runs = {}
    for f in glob.glob(os.path.join(glob.escape(OUT), f"LO_T{T}_cost*.npz")):
        c = float(re.search(r"cost([0-9.]+)\.npz$", f).group(1))
        runs[c] = np.load(f)
    return dict(sorted(runs.items()))


def intervals(act_row, tgt_row, pi):
    segs, s = [], 0
    for j in range(1, len(pi) + 1):
        if j == len(pi) or act_row[j] != act_row[s]:
            tg = pi[tgt_row[s:j]]
            segs.append(dict(action=NAMES[int(act_row[s])], pi_from=pi[s], pi_to=pi[j - 1],
                             target_min=float(tg.min()), target_max=float(tg.max())))
            s = j
    return segs


def active_zone(tgt, pi, w):
    """Wealth range in which an all-cash investor (pi = 0) does NOT go all-in (target < 1).
    Outside it the policy is simply 'buy to pi = 1'. Returns (w_lo, w_hi), or (nan, nan) if empty."""
    pb = pi[tgt[:, 0]]
    ok = np.isfinite(w) & (w > 0) & (pb < 1.0)
    if not ok.any():
        return float("nan"), float("nan")
    return float(w[ok].min()), float(w[ok].max())


def main():
    runs = load()
    om = next(iter(runs.values()))["om"]
    pi = next(iter(runs.values()))["pi"]
    w = 1 / np.where(om > 0, om, np.nan) - 1
    rows, summ = [], []
    for c, d in runs.items():
        for h in range(1, T + 1):
            t = T - h
            act, tgt = d[f"act_{t}"], d[f"tgt_{t}"]
            lo, hi = active_zone(tgt, pi, w)
            nt = act == 0
            # no-trade width at w = 1.05 and w = 0.97 (in pi)
            def ntw(wv):
                i = int(np.nanargmin(np.abs(w - wv)))
                return float(nt[i].sum() * (pi[1] - pi[0]))
            summ.append(dict(cost=c, periods_to_go=h, not_allin_from_cash_w_lo=round(lo, 4),
                             not_allin_from_cash_w_hi=round(hi, 4),
                             nt_width_w097=round(ntw(0.97), 3), nt_width_w105=round(ntw(1.05), 3),
                             any_sell=bool((act == 2).any())))
            for wv in W_SHOW:
                i = int(np.nanargmin(np.abs(w - wv)))
                for sg in intervals(act[i], tgt[i], pi):
                    rows.append(dict(cost=c, periods_to_go=h, w=round(float(w[i]), 4), **sg))
    with open(os.path.join(OUT, "regions.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        wr.writeheader()
        wr.writerows(summ)
    for s in summ:
        print(s)

    # ---------------- figure: region maps
    costs = [c for c in runs if c > 0][:3]
    hs = [1, 2]
    fric = runs.get(0.0)
    sel = (w >= 0.85) & (w <= 1.45)
    ws = w[sel][::-1]
    cmap = ListedColormap([COL["no-trade"], COL["buy"], COL["sell"]])
    fig, axes = plt.subplots(len(hs), len(costs), figsize=(3.0 * len(costs), 2.6 * len(hs)),  # text prints at about 6-7 pt
                             sharex=True, sharey=True, constrained_layout=True)
    for r, h in enumerate(hs):
        t = T - h
        for k, c in enumerate(costs):
            ax = axes[r, k]
            A = runs[c][f"act_{t}"][sel][::-1]
            ax.pcolormesh(ws, pi, A.T, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True)
            if fric is not None:
                pstar = pi[fric[f"tgt_{t}"][sel][::-1][:, 0]]
                ax.plot(ws, pstar, color="#1f1f1f", lw=1.6, ls="--")
            ax.axvline(1.0, color="#6b6b6b", lw=0.8)
            ax.set_xlim(0.85, 1.45)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=10, colors="#4a4a4a")
            for sp in ax.spines.values():
                sp.set_color("#9a9a9a")
                sp.set_linewidth(0.6)
            if r == 0:
                ax.set_title(f"cost {c * 100:g}%", fontsize=12, color="#1f1f1f")
            if k == 0:
                ax.set_ylabel(f"{h} period{'s' if h > 1 else ''} to go\nstock share $\\pi$", fontsize=11, color="#1f1f1f")
    fig.supxlabel("wealth / discounted reference point", fontsize=11, color="#1f1f1f")
    handles = [Patch(facecolor=COL["buy"], label="buy"), Patch(facecolor=COL["no-trade"], edgecolor="#9a9a9a", lw=0.5, label="no trade"),
               Patch(facecolor=COL["sell"], label="sell"),
               Line2D([], [], color="#1f1f1f", ls="--", lw=1.6, label="optimal share without costs")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=11)
    fig.savefig(os.path.join(OUT, "fig_longonly_regions.png"), dpi=170)
    with plt.rc_context({"pdf.fonttype": 42}):  # TrueType fonts in the PDF
        fig.savefig(os.path.join(OUT, "fig_longonly_regions.pdf"), dpi=600)  # region maps at 600 dpi
    print("figure written")


if __name__ == "__main__":
    main()
