"""Trade regions over several periods, with the return law integrated by quadrature and the kinks
of the value function as breakpoints (Table 3 and Section 4.5 of the paper; Supplement S2).

With equiprobable return nodes (c2_regions.py) the continuation value C_t has one small kink per
node, and the ray functions get small spurious local maxima (Supplement S2, "Discretization"). Here

    H_t(y, z) = E V_{t+1}(y, R z),   R = p / r,  log p ~ N(log E[p] - sigma^2/2, sigma^2),

is computed by Gauss-Legendre quadrature in the standard normal variable zeta on [-9, 9],
split at the values of zeta where the next state crosses a kink of V_{t+1}: the angle psi_z
where V_{t+1} = 0 (a cusp |x|^theta at T, and before T whenever psi_z lies in a trade region)
and the boundaries of the trade regions of date t+1. Each piece is split at its midpoint and
the nodes are clustered at both ends (zeta = a + L t^2). Between grid angles V_{t+1} is
interpolated as rho^theta |sin(psi - psi_z)|^theta g(psi), with g interpolated on each side of psi_z
(shape-preserving cubic, PCHIP; --interp linear for linear), so that the cusp is kept; at t = T-1,
V_T = U(y + (1-delta) z) is used exactly.

The trade step (best purchase, sale or liquidation from each grid angle, targets on the grid)
is that of bps_tc_prototype.solve. The four ray functions are evaluated directly by quadrature
at each kappa, without interpolating C_t in the angle. The angle grid is that of c2_regions.py
(3001 angles) plus the angles psi_S, psi_B and psi_0, where the kinks lie.

Usage:  python c2_regions_quad.py            (all five scenarios, about 5 minutes on one core)
        python c2_regions_quad.py --test     (convergence in the number of nodes, one-period check)
Output: output/c2/quad_breakpoints/regions_quad.csv, regions_quad_detail.csv, and compare.txt
        (case by case against output/c2/regions.csv of c2_regions.py, 3000 return nodes)
"""
import argparse
import csv
import os
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from c2_regions import BASE, COSTS, KAP, SCEN, bands
from c2_unimodality import count_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output", "c2", "quad_breakpoints")
ZMAX = 9.0
CHUNK = 1500  # points per quadrature batch (memory)
INTERP = "pchip"  # interpolation of g between grid angles: "pchip" or "linear"


def U(x, theta, lam):
    a = np.abs(x) ** theta
    return np.where(x >= 0, a, -lam * a)


class NextValue:
    """V_{t+1}(y, z) = rho^theta Phi_{t+1}(psi), z >= 0, with the cusp at the zero angle kept."""

    def __init__(self, theta, lam, delta, psi=None, Phi=None, act=None, special_grid=()):
        self.theta, self.lam, self.delta = theta, lam, delta
        self.exact = Phi is None
        if self.exact:  # V_T
            self.psi_z = float(np.arctan2(1.0, -(1.0 - delta)))
            self.special = np.array([self.psi_z])
            return
        scale = float(np.max(np.abs(Phi)))
        psi_z = None
        for j in special_grid:  # a zero at psi_S, psi_B or psi_0 (trade to zero liquidation value)
            if abs(Phi[j]) < 1e-7 * scale:
                psi_z = float(psi[j])
        if psi_z is None:
            i = np.where((Phi[:-1] > 0) & (Phi[1:] <= 0))[0]
            assert len(i) == 1, "Phi must change sign once"
            i = int(i[0])
            psi_z = float(psi[i] + (psi[i + 1] - psi[i]) * Phi[i] / (Phi[i] - Phi[i + 1]))
        self.psi_z = psi_z
        th = theta
        left = psi < psi_z - 1e-12
        right = psi > psi_z + 1e-12
        self.psiL, self.psiR = psi[left], psi[right]
        self.gL = Phi[left] / np.abs(np.sin(psi[left] - psi_z)) ** th
        self.gR = Phi[right] / np.abs(np.sin(psi[right] - psi_z)) ** th
        if INTERP == "pchip":  # shape-preserving cubic: C^1 between grid angles, no overshoot
            self.fL = PchipInterpolator(self.psiL, self.gL, extrapolate=False)
            self.fR = PchipInterpolator(self.psiR, self.gR, extrapolate=False)
        lab = np.where(act == 3, 2, act)
        bnd = np.where(np.diff(lab) != 0)[0]
        self.special = np.unique(np.concatenate([[psi_z], 0.5 * (psi[bnd] + psi[bnd + 1])]))

    def phi(self, ang):
        if self.exact:
            return U(np.cos(ang) + (1.0 - self.delta) * np.sin(ang), self.theta, self.lam)
        s = np.abs(np.sin(ang - self.psi_z)) ** self.theta
        if INTERP == "pchip":
            g = np.empty_like(ang)
            lt = ang < self.psi_z
            aL = np.clip(ang[lt], self.psiL[0], self.psiL[-1])  # constant beyond the last grid angle
            aR = np.clip(ang[~lt], self.psiR[0], self.psiR[-1])
            g[lt] = self.fL(aL)
            g[~lt] = self.fR(aR)
        else:
            g = np.where(ang < self.psi_z, np.interp(ang, self.psiL, self.gL), np.interp(ang, self.psiR, self.gR))
        return s * g

    def V(self, y, z):
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        return np.hypot(y, z) ** self.theta * self.phi(np.arctan2(z, y))


class Quad:
    """E V(y, R z) by Gauss-Legendre in zeta, split at the kinks of V."""

    def __init__(self, r, Ep, sigma, ng):
        self.r, self.sigma = r, sigma
        self.mlog = np.log(Ep) - 0.5 * sigma ** 2
        t, w = np.polynomial.legendre.leggauss(ng)
        t01, w01 = 0.5 * (t + 1.0), 0.5 * w
        self.t2 = t01 ** 2
        self.jw = 2.0 * t01 * w01  # d zeta = 2 L t dt

    def H(self, nv, y, z):
        y = np.atleast_1d(np.asarray(y, float))
        z = np.atleast_1d(np.asarray(z, float))
        out = np.empty(y.size)
        tsp = np.tan(nv.special)
        for i0 in range(0, y.size, CHUNK):
            yy, zz = y[i0:i0 + CHUNK], z[i0:i0 + CHUNK]
            n = yy.size
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                Rk = yy[:, None] * tsp[None, :] / zz[:, None]
                ok = (Rk > 0) & np.isfinite(Rk)
                zk = np.where(ok, (np.log(np.where(ok, Rk, 1.0) * self.r) - self.mlog) / self.sigma, ZMAX)
            zk = np.sort(np.clip(zk, -ZMAX, ZMAX), axis=1)
            edges = np.concatenate([np.full((n, 1), -ZMAX), zk, np.full((n, 1), ZMAX)], axis=1)
            a, b = edges[:, :-1], edges[:, 1:]
            L = 0.5 * (b - a)
            zeta = np.concatenate([a[:, :, None] + L[:, :, None] * self.t2,
                                   b[:, :, None] - L[:, :, None] * self.t2], axis=2).reshape(n, -1)
            wts = np.concatenate([L[:, :, None] * self.jw, L[:, :, None] * self.jw], axis=2).reshape(n, -1)
            R = np.exp(self.mlog + self.sigma * zeta) / self.r
            dens = np.exp(-0.5 * zeta ** 2) / np.sqrt(2.0 * np.pi)
            vals = nv.V(np.broadcast_to(yy[:, None], R.shape), zz[:, None] * R)
            out[i0:i0 + n] = np.sum(vals * dens * wts, axis=1)
        return out


def trade_step(psi, C, theta, alpha, beta, chunk=250):
    """Best of no trade, buy, partial sale and liquidation at each grid angle (as bps_tc_prototype.solve)."""
    n_psi = len(psi)
    c, s = np.cos(psi), np.sin(psi)
    s[0] = 0.0
    s[-1] = 0.0
    best = C.copy()
    act = np.zeros(n_psi, dtype=int)
    tgt = psi.copy()
    for i0 in range(0, n_psi, chunk):
        i1 = min(i0 + chunk, n_psi)
        y0 = c[i0:i1, None]
        z0 = s[i0:i1, None]
        sj, cj, Cj = s[None, :], c[None, :], C[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            vb = (y0 * sj - z0 * cj) / ((1 + alpha) * sj + cj)
            okb = (vb > 1e-12) & (sj > 0) & np.isfinite(vb)
            valb = np.where(okb, ((z0 + vb) / sj) ** theta * Cj, -np.inf)
            vs = (z0 * cj - y0 * sj) / ((1 - beta) * sj + cj)
            oks = (vs > 1e-12) & (vs < z0 - 1e-12) & (sj > 0) & np.isfinite(vs)
            vals = np.where(oks, ((z0 - vs) / sj) ** theta * Cj, -np.inf)
        jb = np.argmax(valb, axis=1)
        js = np.argmax(vals, axis=1)
        vb_best = valb[np.arange(i1 - i0), jb]
        vs_best = vals[np.arange(i1 - i0), js]
        yend = (y0 + (1 - beta) * z0)[:, 0]
        vl = np.where(yend >= 0, np.abs(yend) ** theta * C[0], np.abs(yend) ** theta * C[-1])
        vl = np.where(z0[:, 0] > 0, vl, -np.inf)
        for k, i in enumerate(range(i0, i1)):
            cand = [(best[i], 0, psi[i]), (vb_best[k], 1, psi[jb[k]]),
                    (vs_best[k], 2, psi[js[k]]),
                    (vl[k], 3, 0.0 if yend[k] >= 0 else np.pi)]
            v, a, g = max(cand, key=lambda x: x[0])
            if a != 0 and v <= best[i] + 1e-12 * max(1.0, abs(best[i])):
                continue
            best[i], act[i], tgt[i] = v, a, g
    return best, act, tgt


def solve_quad(T, p, cost, n_psi=3001, ng=32):
    alpha = beta = delta = cost
    th, lam = p["theta"], p["lam"]
    q = Quad(p["r"], p["Ep"], p["sigma"], ng)
    sp = [np.arctan2(1.0, -(1 - beta)), np.arctan2(1.0, -(1 + alpha)), np.arctan2(1.0, -(1 - delta))]
    psi = np.unique(np.concatenate([np.linspace(0.0, np.pi, n_psi), sp]))
    jsp = [int(np.argmin(np.abs(psi - a))) for a in sp]
    jB = jsp[1]
    c, s = np.cos(psi), np.sin(psi)
    nv = NextValue(th, lam, delta)
    out = []
    for t in reversed(range(T)):
        C = np.empty(len(psi))
        C[0] = nv.V(1.0, 0.0)
        C[-1] = nv.V(-1.0, 0.0)
        C[1:-1] = q.H(nv, c[1:-1], s[1:-1])
        CB = float(C[jB])
        best, act, tgt = trade_step(psi, C, th, alpha, beta)
        out.append(dict(t=t, k=T - t, psi=psi, Phi=best, C=C, act=act, tgt=tgt, CB=CB, nv=nv, quad=q))
        if CB >= 0:  # ill-posed from here on
            break
        nv = NextValue(th, lam, delta, psi, best, act, special_grid=jsp)
    return out


def dips(v, pk):
    """Depth of the dip between consecutive local maxima, relative to the range of v."""
    rng = max(1e-300, float(np.max(v) - np.min(v)))
    return [float((min(v[a], v[b]) - np.min(v[a:b + 1])) / rng) for a, b in zip(pk[:-1], pk[1:])]


def ray_direct(res_t, e, mark):
    nv, q = res_t["nv"], res_t["quad"]
    h = np.empty(len(KAP))
    h[0] = nv.V(e, 0.0)
    h[1:] = q.H(nv, e - mark * KAP[1:], KAP[1:])
    return h


def analyse(res_t, p, c, scen):
    """As c2_regions.analyse, with the ray functions evaluated by quadrature."""
    psi, C, act, tgt = res_t["psi"], res_t["C"], res_t["act"], res_t["tgt"]
    th = p["theta"]
    alpha = beta = c
    cs, sn = np.cos(psi), np.sin(psi)
    xa = cs + (1 + alpha) * sn
    xb = cs + (1 - beta) * sn
    out = dict(scenario=scen, cost=c, k=res_t["k"])
    kap, H = {}, {}
    for name, e, mark in (("a+", 1.0, 1 + alpha), ("a-", -1.0, 1 + alpha),
                          ("b+", 1.0, 1 - beta), ("b-", -1.0, 1 - beta)):
        h = ray_direct(res_t, e, mark)
        H[name] = h
        pk = count_peaks(h, rel_tol=1e-7)
        pk9 = count_peaks(h, rel_tol=1e-10)
        i = int(np.argmax(h))
        kap[name] = np.inf if i == len(KAP) - 1 else float(KAP[i])
        out[f"peaks_{name}"] = len(pk)
        out[f"peaks1e-10_{name}"] = len(pk9)
        d = dips(h, pk9)
        out[f"maxdip_{name}"] = max(d) if d else 0.0
        out[f"kappa_{name}"] = kap[name]
    pred = np.zeros_like(act)
    with np.errstate(divide="ignore", invalid="ignore"):
        ka = sn / np.abs(xa)
        kb = sn / np.abs(xb)
    buy = ((xa > 0) & (ka < kap["a+"])) | ((xa < 0) & (ka < kap["a-"]))
    sell = (sn > 0) & (((xb > 0) & (kb > kap["b+"])) | ((xb < 0) & (kb > kap["b-"])))
    pred[buy] = 1
    pred[sell] = 2
    lab = np.where(act == 3, 2, act)
    gain_b = np.zeros(len(psi))
    gain_s = np.zeros(len(psi))
    for e, na, nb in ((1.0, "a+", "b+"), (-1.0, "a-", "b-")):
        ha = H[na]
        right_max = np.maximum.accumulate(ha[::-1])[::-1]
        sel = (np.sign(xa) == e) & (np.abs(xa) > 1e-12)
        gain_b[sel] = np.abs(xa[sel]) ** th * (np.interp(ka[sel], KAP, right_max) - np.interp(ka[sel], KAP, ha))
        hb = H[nb]
        left_max = np.maximum.accumulate(hb)
        sel = (np.sign(xb) == e) & (np.abs(xb) > 1e-12) & (sn > 0)
        gain_s[sel] = np.abs(xb[sel]) ** th * (np.interp(kb[sel], KAP, left_max) - np.interp(kb[sel], KAP, hb))
    tol = 1e-9 * np.maximum(1.0, np.abs(C))
    ex = np.zeros_like(act)
    ex[(gain_b > tol) & (gain_b >= gain_s)] = 1
    ex[(gain_s > tol) & (gain_s > gain_b)] = 2
    out["both_improve"] = int(np.sum((gain_b > tol) & (gain_s > tol)))

    def far(pr):
        mm = np.where(pr != lab)[0]
        if not len(mm):
            return 0, 0
        bnd = np.where(np.diff(pr) != 0)[0]
        return int(len(mm)), (int(np.max(np.min(np.abs(mm[:, None] - bnd[None, :]), axis=1))) if len(bnd) else -1)

    out["mismatch_exact"], out["mismatch_exact_max_cells"] = far(ex)
    out["mismatch"], out["mismatch_max_cells_from_boundary"] = far(pred)
    segs = bands(act)
    out["bands"] = "".join({0: "N", 1: "B", 2: "S"}[a] for a, _, _ in segs)
    bad = 0
    for i in np.where(act > 0)[0]:
        j = int(np.argmin(np.abs(psi - tgt[i])))
        if act[j] != 0:
            bad += 1
    out["targets_not_in_NT"] = bad
    out["C_psiS"] = float(np.interp(np.arctan2(1, -(1 - beta)), psi, C))
    out["C_psiB"] = res_t["CB"]
    detail = [dict(scenario=scen, cost=c, k=res_t["k"], action={0: "N", 1: "B", 2: "S"}[a],
                   psi_from_deg=np.degrees(psi[i0]), psi_to_deg=np.degrees(psi[i1]),
                   target_deg=np.degrees(np.median(tgt[i0:i1 + 1])) if a else np.nan) for a, i0, i1 in segs]
    return out, detail


def old_rows():
    path = os.path.join(HERE, "output", "c2", "regions.csv")
    with open(path, newline="") as f:
        return {(r["scenario"], float(r["cost"]), int(r["k"])): r for r in csv.DictReader(f)}


def test():
    """C_t and the ray functions with 16, 24 and 48 nodes per half-piece (theta = 0.6, cost 2%)."""
    p = dict(BASE, theta=0.6)
    res = {ng: solve_quad(3, p, 0.02, ng=ng) for ng in (16, 24, 48)}
    for j in range(len(res[48])):
        ref = res[48][j]
        line = [f"k={ref['k']}"]
        for ng in (16, 24):
            d = np.max(np.abs(res[ng][j]["C"] - ref["C"])) / np.max(np.abs(ref["C"]))
            line.append(f"ng={ng}: max rel diff C {d:.1e}, bands {''.join('NBS'[a] for a, _, _ in bands(res[ng][j]['act']))}")
        line.append(f"ng=48 bands {''.join('NBS'[a] for a, _, _ in bands(ref['act']))}")
        print("; ".join(line), flush=True)
    # one-period check against c2_unimodality.f_vals (exact quadrature of E U(e + kappa q))
    from c2_unimodality import f_vals
    r0 = res[24][0]
    for e, mark in ((1.0, 1.02), (-1.0, 1.02), (1.0, 0.98), (-1.0, 0.98)):
        h = ray_direct(r0, e, mark)[1:]
        f = f_vals(e, mark, KAP[1:], p["r"], p["Ep"], p["sigma"], p["theta"], p["lam"], 0.02)
        print(f"k=1 ray e={e:+.0f} mark={mark}: max rel diff to f_vals {np.max(np.abs(h - f)) / np.max(np.abs(f)):.1e}")


def main(scenarios):
    os.makedirs(OUT, exist_ok=True)
    rows, details = [], []
    t_all = time.time()
    for scen in scenarios:
        p = dict(BASE, **SCEN[scen])
        for c in COSTS:
            t0 = time.time()
            res = solve_quad(6, p, c)
            for rr in res:
                if rr["CB"] >= 0:
                    break
                o, d = analyse(rr, p, c, scen)
                rows.append(o)
                details += d
            kmax = max([o["k"] for o in rows if o["scenario"] == scen and o["cost"] == c], default=0)
            print(f"{scen} cost {c}: k up to {kmax} ({time.time() - t0:.0f}s)", flush=True)
    for name, rr in (("regions_quad.csv", rows), ("regions_quad_detail.csv", details)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader()
            w.writerows(rr)
    old = old_rows()
    lines = ["scenario cost k | bands old -> new | peaks a+ a- b+ b- old -> new (rel tol 1e-7) | "
             "kappa a+ a- b+ b- old / new | exact-rule mismatches (max cells) | both improve"]
    for o in rows:
        r = old.get((o["scenario"], o["cost"], o["k"]))
        pk_new = "".join(str(o[f"peaks_{n}"]) for n in ("a+", "a-", "b+", "b-"))
        if r is None:
            lines.append(f"{o['scenario']} {o['cost']} {o['k']} | (no old row) -> {o['bands']} | {pk_new}")
            continue
        pk_old = "".join(str(r[f"peaks_{n}"]) for n in ("a+", "a-", "b+", "b-"))
        ko = "/".join(f"{float(r['kappa_' + n]):.3g}" for n in ("a+", "a-", "b+", "b-"))
        kn = "/".join(f"{o['kappa_' + n]:.3g}" for n in ("a+", "a-", "b+", "b-"))
        flag = "" if (r["bands"] == o["bands"] and pk_old == pk_new) else "   <-- differs"
        lines.append(f"{o['scenario']} {o['cost']} {o['k']} | {r['bands']} -> {o['bands']} | {pk_old} -> {pk_new} | "
                     f"{ko} / {kn} | {o['mismatch_exact']} ({o['mismatch_exact_max_cells']}) | {o['both_improve']}{flag}")
    old_keys = {(s, c, k) for (s, c, k) in old if s in scenarios}
    new_keys = {(o["scenario"], o["cost"], o["k"]) for o in rows}
    for key in sorted(old_keys - new_keys):
        lines.append(f"{key}: in the old table only (well-posed there, not here)")
    lines.append(f"total time {time.time() - t_all:.0f}s")
    with open(os.path.join(OUT, "compare.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--scen", nargs="+", default=list(SCEN))
    ap.add_argument("--interp", default="pchip", choices=["pchip", "linear"])
    a = ap.parse_args()
    INTERP = a.interp
    if a.test:
        test()
    else:
        main(a.scen)
