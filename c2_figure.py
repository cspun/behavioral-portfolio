"""Figure 2 of the paper: the trade regions.

(a) Annual periods, alpha = beta = delta = 1%, one period to go: the cones in the plane of
    excess wealth w = y + z and stock z (a linear image of the (y, z) plane), with four
    example trades to the edge of the no-trade cones.
(b) Quarterly periods, 0.5% cost: the regions against the number of quarters to go.
(c) Annual periods, 2% cost: the regions against the number of years to go.
In (b) and (c) the vertical axis is excess wealth per dollar of stock, m = (y + z) / z,
a decreasing function of the angle (m = 1 + cot psi); pure cash is m = +inf and pure
debt m = -inf, both in buy regions outside the window.
Uses the angle-grid solver with 3001 angles and 3000 return nodes.
Output: output/c2/fig_regions.png and fig_regions.pdf
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch

from bps_tc_prototype import solve

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "c2")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#d9d9d9"
TXT, TXT2 = "#191919", "#666666"
COL = {0: GREY, 1: BLUE, 2: ORANGE}
BASE = dict(r=1.02, Ep=1.07, sigma=0.18, theta=0.88, lam=2.25)
QUART = dict(r=1.02 ** 0.25, Ep=1.07 ** 0.25, sigma=0.09, theta=0.88, lam=2.25)
MLIM = (-0.35, 0.65)


def segments(act):
    lab = np.where(act == 3, 2, act)
    segs, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            segs.append((int(lab[s]), s, i - 1))
            s = i
    return segs


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TXT2)


def ray_hit(p, d, ang):
    """Point where p + u d meets the ray at angle ang (u >= 0)."""
    e = np.array([np.cos(ang), np.sin(ang)])
    # solve p + u d = nu e
    A = np.array([[d[0], -e[0]], [d[1], -e[1]]])
    u, nu = np.linalg.solve(A, -p)
    return p + u * d


def panel_cones(ax, rr, c):
    """Regions in the (w, z) plane, w = y + z (excess wealth at mid price): a linear map of
    (y, z), so cones stay cones, the zero-wealth ray is vertical, and trades are nearly
    vertical moves (buying one unit costs alpha of wealth, selling one unit costs beta)."""
    psi, act, tgt = rr["psi"], rr["act"], rr["tgt"]
    phi = np.degrees(np.arctan2(np.sin(psi), np.cos(psi) + np.sin(psi)))  # angle in the (w, z) plane
    phi[-1] = 180.0
    for a, i0, i1 in segments(act):
        lo = 0.5 * (phi[i0] + phi[i0 - 1]) if i0 else 0.0
        hi = 0.5 * (phi[i1] + phi[i1 + 1]) if i1 < len(phi) - 1 else 180.0
        ax.add_patch(Wedge((0, 0), 3.0, lo, hi, facecolor=COL[a], edgecolor="white", linewidth=0.8))
    top = 1.22
    for slope, lab, ha in ((c, r"$\psi_S$", "left"), (-c, r"$\psi_B$", "right")):
        ax.plot([0, slope * top], [0, top], color=TXT, lw=0.7)
        ax.text(slope * top + (0.015 if ha == "left" else -0.015), top - 0.02, lab, color=TXT, fontsize=12,
                ha=ha, va="top")
    # example trades in (y, z) coordinates, target ray from the solver, then mapped to (w, z)
    dB, dS = np.array([-(1 + c), 1.0]), np.array([1 - c, -1.0])
    for w0, z0 in ((0.3, 0.4), (0.15, 1.1), (-0.045, 1.1), (-0.1, 0.3)):
        p = np.array([w0 - z0, z0])
        ang = np.arctan2(p[1], p[0])
        i = int(np.argmin(np.abs(psi - ang)))
        if act[i] == 1:
            q = ray_hit(p, dB, tgt[i])
        elif act[i] == 2:
            q = ray_hit(p, dS, tgt[i])
        else:
            continue
        P, Q = (p[0] + p[1], p[1]), (q[0] + q[1], q[1])
        ax.annotate("", xy=Q, xytext=P, arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.0, shrinkA=0, shrinkB=0))
        ax.plot(*P, "o", ms=3.5, color=TXT)
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.set_xlim(-0.45, 0.75)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel(r"excess wealth $w=y+z$", color=TXT)
    ax.set_ylabel(r"stock $z$", color=TXT)
    ax.set_title("(a) annual, 1% cost, one year to go", fontsize=13, color=TXT)
    style(ax)


def panel_horizon(ax, res, T, title, xlabel, c):
    for rr in res:
        k = T - rr["t"]
        psi = rr["psi"]
        h = 0.5 * (psi[1] - psi[0])
        for a, i0, i1 in segments(rr["act"]):
            lo_psi = psi[i0] - (h if i0 else 0)
            hi_psi = psi[i1] + (h if i1 < len(psi) - 1 else 0)
            # m = 1 + cot(psi), decreasing in psi
            with np.errstate(divide="ignore"):
                m_hi = 1 + np.cos(lo_psi) / np.sin(lo_psi) if np.sin(lo_psi) > 0 else 1e9
                m_lo = 1 + np.cos(hi_psi) / np.sin(hi_psi) if np.sin(hi_psi) > 0 else -1e9
            m_lo, m_hi = max(m_lo, MLIM[0] - 1), min(m_hi, MLIM[1] + 1)
            if m_hi <= m_lo:
                continue
            ax.bar(k, m_hi - m_lo, bottom=m_lo, width=0.62, color=COL[a], edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=TXT, lw=0.6, ls=":")
    ax.text(T + 0.45, 0.012, "zero\nwealth", color=TXT2, fontsize=11, va="bottom")
    ax.set_xlim(0.4, T + 1.1)
    ax.set_ylim(*MLIM)
    ax.set_xticks(range(1, T + 1))
    ax.set_xlabel(xlabel, color=TXT)
    ax.set_ylabel("excess wealth per dollar\nof stock, $(y+z)/z$", color=TXT)
    ax.set_title(title, fontsize=13, color=TXT)
    style(ax)


def main():
    c = 0.01
    res1, _, _ = solve(1, BASE["r"], BASE["Ep"], BASE["sigma"], BASE["theta"], BASE["lam"], c, c, c, n_psi=3001, nq=3000)
    cq, Tq = 0.005, 5
    resq, _, _ = solve(Tq, QUART["r"], QUART["Ep"], QUART["sigma"], QUART["theta"], QUART["lam"], cq, cq, cq,
                       n_psi=3001, nq=3000)
    ca, Ta = 0.02, 3
    resa, _, _ = solve(Ta, BASE["r"], BASE["Ep"], BASE["sigma"], BASE["theta"], BASE["lam"], ca, ca, ca,
                       n_psi=3001, nq=3000)
    # sized so that, scaled to the text width, the text prints at about 6-7 pt
    plt.rcParams.update({"xtick.labelsize": 11, "ytick.labelsize": 11, "axes.labelsize": 12, "legend.fontsize": 12})
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 4.0), gridspec_kw=dict(width_ratios=[1.05, 1, 0.8]))
    panel_cones(axs[0], res1[0], c)
    panel_horizon(axs[1], resq, Tq, "(b) quarterly, 0.5% cost", "quarters to go", cq)
    panel_horizon(axs[2], resa, Ta, "(c) annual, 2% cost", "years to go", ca)
    handles = [Patch(color=BLUE, label="buy"), Patch(color=GREY, label="no trade"), Patch(color=ORANGE, label="sell")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_regions.png"), dpi=200)
    with plt.rc_context({"pdf.fonttype": 42}):  # TrueType fonts in the PDF
        fig.savefig(os.path.join(OUT, "fig_regions.pdf"))
    for name, rl, TT in (("annual 1%", res1, 1), ("quarterly 0.5%", resq, Tq), ("annual 2%", resa, Ta)):
        for rr in rl:
            d = np.degrees(rr["psi"])
            print(name, "k =", TT - rr["t"], [({0: "N", 1: "B", 2: "S"}[a], round(d[i0], 1), round(d[i1], 1))
                                             for a, i0, i1 in segments(rr["act"])])


if __name__ == "__main__":
    main()
