"""Compare no-trade boundaries at 1% cost: pi grid 201 (LO_T4, t = 2, 3) vs 401 (conv_npi401/LO_T2, t = 0, 1)."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
a = np.load(os.path.join(HERE, "output_longonly", "LO_T4_cost0.01.npz"))
b = np.load(os.path.join(HERE, "output_longonly", "conv_npi401", "LO_T2_cost0.01.npz"))
w = 1 / a["om"][1:] - 1


def edges(d, t, i):
    pi, act = d["pi"], d[f"act_{t}"][i]
    nt = np.where(act == 0)[0]
    lo, hi = (pi[nt.min()], pi[nt.max()]) if len(nt) else (np.nan, np.nan)
    return lo, hi, float(d[f"phi_{t}"][i, 0])


worst = 0.0
for h in (1, 2):
    print(f"--- {h} period(s) to go: w, NT edges (201) | NT edges (401) | phi(.,0) rel diff")
    for wv in (0.9, 0.95, 0.98, 1.02, 1.05, 1.1, 1.2, 1.3):
        i = 1 + int(np.argmin(np.abs(w - wv)))
        l1, h1, p1 = edges(a, 4 - h, i)
        l2, h2, p2 = edges(b, 2 - h, i)
        worst = max(worst, abs(l1 - l2), abs(h1 - h2))
        print(f"{wv:5.2f}  [{l1:.4f}, {h1:.4f}] | [{l2:.4f}, {h2:.4f}] | {abs(p1 - p2) / max(abs(p2), 1e-12):.1e}")
print("largest edge difference:", worst)
