"""Prototype: multi-period S-shaped (prospect-theory) portfolio selection with
proportional transaction costs and no shorting, one risky asset.

Model (all amounts in time-T dollars, i.e. compounded forward at the risk-free rate)
  y  = e_t * cash - B   (excess cash over the reference point B; may be negative = borrowing)
  z  = e_t * stock      (stock position, z >= 0: no shorting)
  buy  v > 0 : (y, z) -> (y - (1+alpha) v, z + v)
  sell v > 0 : (y, z) -> (y + (1-beta) v,  z - v),   v <= z
  next period: (y, z) -> (y, R z),  R = p / r  (excess gross return)
  terminal value V_T(y, z) = U(y + (1-delta) z),
  U(x) = x^theta (x >= 0),  -lam (-x)^theta (x < 0).

V_t is positively homogeneous of degree theta in (y, z), so V_t(y, z) = rho^theta Phi_t(psi)
with (y, z) = rho (cos psi, sin psi), psi in [0, pi]. We solve for Phi_t on a grid of psi.
From a state, the reachable post-trade points lie on the buy ray or the sell segment;
we parametrise them by their angle, so every candidate is a grid point.

Action codes: 0 = no trade, 1 = buy, 2 = sell (partial), 3 = liquidate (sell all).
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.stats import norm


def U(x, theta, lam):
    a = np.abs(x) ** theta
    return np.where(x >= 0, a, -lam * a)


def return_nodes(r, Ep, sigma, nq):
    """Equiprobable discretisation of R = p / r with log p ~ N(log Ep - sigma^2/2, sigma^2)."""
    zq = norm.ppf((np.arange(nq) + 0.5) / nq)
    p = np.exp(np.log(Ep) - 0.5 * sigma ** 2 + sigma * zq)
    return p / r, np.full(nq, 1.0 / nq)


def solve(T, r, Ep, sigma, theta, lam, alpha, beta, delta, n_psi=4001, nq=400, chunk=250):
    R, wq = return_nodes(r, Ep, sigma, nq)
    psi = np.linspace(0.0, np.pi, n_psi)
    c, s = np.cos(psi), np.sin(psi)
    s[0] = 0.0
    s[-1] = 0.0
    Phi = U(c + (1 - delta) * s, theta, lam)  # Phi_T
    psiB = np.arctan2(1.0, -(1 + alpha))       # direction of unbounded buying
    out = []
    for t in reversed(range(T)):
        # continuation value of holding (no trade) at each angle: C_t(psi)
        Yn = c[:, None] * np.ones_like(R)[None, :]
        Zn = s[:, None] * R[None, :]
        rho_n = np.hypot(Yn, Zn)
        ang_n = np.arctan2(Zn, Yn)
        C = (rho_n ** theta * np.interp(ang_n, psi, Phi)) @ wq
        CB = float(np.interp(psiB, psi, C))  # well-posedness needs CB < 0

        best = C.copy()
        act = np.zeros(n_psi, dtype=int)
        tgt = psi.copy()
        for i0 in range(0, n_psi, chunk):
            i1 = min(i0 + chunk, n_psi)
            y0 = c[i0:i1, None]
            z0 = s[i0:i1, None]
            sj, cj, Cj = s[None, :], c[None, :], C[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                # buy ray
                vb = (y0 * sj - z0 * cj) / ((1 + alpha) * sj + cj)
                okb = (vb > 1e-12) & (sj > 0) & np.isfinite(vb)
                valb = np.where(okb, ((z0 + vb) / sj) ** theta * Cj, -np.inf)
                # sell segment (partial)
                vs = (z0 * cj - y0 * sj) / ((1 - beta) * sj + cj)
                oks = (vs > 1e-12) & (vs < z0 - 1e-12) & (sj > 0) & np.isfinite(vs)
                vals = np.where(oks, ((z0 - vs) / sj) ** theta * Cj, -np.inf)
            jb = np.argmax(valb, axis=1)
            js = np.argmax(vals, axis=1)
            vb_best = valb[np.arange(i1 - i0), jb]
            vs_best = vals[np.arange(i1 - i0), js]
            # liquidation: (y0 + (1-beta) z0, 0)
            yend = (y0 + (1 - beta) * z0)[:, 0]
            vl = np.where(yend >= 0, np.abs(yend) ** theta * C[0], np.abs(yend) ** theta * C[-1])
            vl = np.where(z0[:, 0] > 0, vl, -np.inf)
            for k, i in enumerate(range(i0, i1)):
                cand = [(best[i], 0, psi[i]), (vb_best[k], 1, psi[jb[k]]),
                        (vs_best[k], 2, psi[js[k]]),
                        (vl[k], 3, 0.0 if yend[k] >= 0 else np.pi)]
                v, a, g = max(cand, key=lambda x: x[0])
                # prefer no trade on ties (within numerical tolerance)
                if a != 0 and v <= best[i] + 1e-12 * max(1.0, abs(best[i])):
                    continue
                best[i], act[i], tgt[i] = v, a, g
        Phi = best
        out.append(dict(t=t, psi=psi, Phi=Phi.copy(), C=C, act=act, tgt=tgt, CB=CB))
    out.reverse()
    return out, R, wq


def to_kappa(psi, delta):
    """Stock per unit of |liquidation excess|, and gain/loss label."""
    L = np.cos(psi) + (1 - delta) * np.sin(psi)
    with np.errstate(divide="ignore"):
        kap = np.sin(psi) / np.abs(L)
    return kap, np.where(L > 0, "gain", np.where(L < 0, "loss", "ref"))


def intervals(res, delta):
    psi, act, tgt = res["psi"], res["act"], res["tgt"]
    names = {0: "no-trade", 1: "buy", 2: "sell", 3: "liquidate"}
    kap, dom = to_kappa(psi, delta)
    rows = []
    start = 0
    for i in range(1, len(psi) + 1):
        if i == len(psi) or act[i] != act[start] or dom[i] != dom[start]:
            seg = slice(start, i)
            tk, _ = to_kappa(np.array([np.median(tgt[seg])]), delta)
            rows.append(dict(domain=str(dom[start]), action=names[act[start]],
                             psi_from=float(psi[start]), psi_to=float(psi[i - 1]),
                             kappa_from=float(kap[start]), kappa_to=float(kap[i - 1]),
                             target_psi=float(np.median(tgt[seg])),
                             target_kappa=float(tk[0]) if act[start] in (1, 2) else None,
                             n=int(i - start)))
            start = i
    return rows


def frictionless_check(T, r, Ep, sigma, theta, lam, nq=400, nk=20001, kmax=20.0):
    """Ch.3 / Shi et al. recursion for G_t, K_t with kappa = stock / |excess| (T-dollars)."""
    R, wq = return_nodes(r, Ep, sigma, nq)
    kap = np.linspace(0, kmax, nk)
    G, K = 1.0, -lam
    rows = []
    for t in reversed(range(T)):
        def Ut(x):
            a = np.abs(x) ** theta
            return np.where(x >= 0, G * a, K * a)
        mg = Ut(1 + kap[:, None] * (R[None, :] - 1)) @ wq
        mk = Ut(-1 + kap[:, None] * (R[None, :] - 1)) @ wq
        ig, ik = int(np.argmax(mg)), int(np.argmax(mk))
        G, K = float(mg[ig]), float(mk[ik])
        rows.append(dict(t=t, G=G, K=K, kappa_gain=float(kap[ig]), kappa_loss=float(kap[ik])))
    rows.reverse()
    return rows


def b_ratio(r, Ep, sigma, theta, alpha, delta, nq=400):
    R, wq = return_nodes(r, Ep, sigma, nq)
    q = (1 - delta) * R - (1 + alpha)
    return float((np.clip(q, 0, None) ** theta) @ wq / ((np.clip(-q, 0, None) ** theta) @ wq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--r", type=float, default=1.02)
    ap.add_argument("--Ep", type=float, default=1.07)
    ap.add_argument("--sigma", type=float, default=0.18)
    ap.add_argument("--theta", type=float, default=0.88)
    ap.add_argument("--lam", type=float, default=2.25)
    ap.add_argument("--cost", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
    ap.add_argument("--n_psi", type=int, default=4001)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = dict(params=vars(a), frictionless_check=frictionless_check(a.T, a.r, a.Ep, a.sigma, a.theta, a.lam), runs=[])
    for cst in a.cost:
        t0 = time.time()
        res, R, wq = solve(a.T, a.r, a.Ep, a.sigma, a.theta, a.lam, cst, cst, cst, n_psi=a.n_psi)
        run = dict(cost=cst, b_ratio=b_ratio(a.r, a.Ep, a.sigma, a.theta, cst, cst), seconds=round(time.time() - t0, 1), periods=[])
        for rr in res:
            run["periods"].append(dict(t=rr["t"], CB=rr["CB"], Phi0=float(rr["Phi"][0]), Phipi=float(rr["Phi"][-1]),
                                       intervals=intervals(rr, cst)))
        summary["runs"].append(run)
        np.savez(os.path.join(a.out, f"T{a.T}_cost{cst}.npz"),
                 **{f"{k}_{rr['t']}": rr[k] for rr in res for k in ("Phi", "C", "act", "tgt")}, psi=res[0]["psi"])
    with open(os.path.join(a.out, f"summary_T{a.T}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1)[:200])
