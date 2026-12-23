"""Long-only model: S-shaped (prospect-theory) utility, proportional transaction costs,
no borrowing and no shorting, one risky asset, T periods.

Normalisation (time-t money; B_t = B r^{-(T-t)} is the discounted reference point, set to 1):
  a = cash / B_t >= 0,  s = stock / B_t >= 0,  w = a + s,  pi = s / w,  omega = 1 / (1 + w).
  buy  m >= 0: (a, s) -> (a - (1+alpha) m, s + m)     (a' >= 0: no borrowing)
  sell n >= 0: (a, s) -> (a + (1-beta) n,  s - n)     (s' >= 0: no shorting)
  next period: (a, s) -> (a, R s),  R = p / r
  terminal:    v_T(a, s) = U(a + (1-delta) s - 1),  U(x) = x^theta (x >= 0), -lam (-x)^theta (x < 0).

V is homogeneous of degree theta in (cash, stock, B), so v_t(a, s) = omega^{-theta} phi_t(omega, pi)
with phi_t bounded on the unit square: omega = 0 is the B = 0 (pure power utility) limit and
omega = 1 is zero wealth (phi = -lam). With w = 1 the paper wealth equals the reference point.

Trading from (omega, pi) to a target pi' scales the paper wealth by a cost factor f:
  buy  (pi' > pi): f = 1 - alpha (pi' - pi) / (1 + alpha pi')
  sell (pi' < pi): f = 1 - beta  (pi - pi') / (1 - beta pi')
so omega' = omega / (omega + f (1 - omega)) and v = (omega + f (1 - omega))^theta psi(omega', pi') / omega^theta.
Every target pi' is a grid point, so the trade step needs only 1-D interpolation in omega.
Holding: w'' = w' g with g = 1 - pi' + pi' R, pi'' = pi' R / g.

Action codes: 0 = no trade, 1 = buy, 2 = sell (target pi' = 0 means sell everything).
"""
import argparse
import json
import os
import time

import numpy as np

from bps_tc_prototype import U, return_nodes, frictionless_check


def make_grids(n_pi=201, n_base=201, n_dense=1001, dense=(0.25, 0.75)):
    om = np.unique(np.round(np.concatenate([np.linspace(0.0, 1.0, n_base),
                                            np.linspace(dense[0], dense[1], n_dense)]), 12))
    pi = np.linspace(0.0, 1.0, n_pi)
    return om, pi


def _omega_index(om, x):
    i = np.clip(np.searchsorted(om, x, side="right") - 1, 0, len(om) - 2)
    wx = np.clip((x - om[i]) / (om[i + 1] - om[i]), 0.0, 1.0)
    return i, wx


def bilinear(om, pi, F, x, y):
    """F on the (om, pi) grid (pi uniform); x, y arrays of the same shape."""
    i, wx = _omega_index(om, x)
    dpi = pi[1] - pi[0]
    yy = y / dpi
    j = np.clip(yy.astype(int), 0, len(pi) - 2)
    wy = np.clip(yy - j, 0.0, 1.0)
    return ((F[i, j] * (1 - wx) + F[i + 1, j] * wx) * (1 - wy)
            + (F[i, j + 1] * (1 - wx) + F[i + 1, j + 1] * wx) * wy)


def hold_value(om, pi, R, wq, theta, lam, delta, phi_next=None):
    """psi_t(omega', pi') = omega'^theta E[v_{t+1}(a', R s')] on the grid (post-trade points)."""
    O = om[:, None]
    psi = np.empty((len(om), len(pi)))
    for j, p in enumerate(pi):
        if phi_next is None:  # last period: use U exactly, no interpolation
            x = (1 - O) * ((1 - p) + (1 - delta) * p * R[None, :]) - O
            psi[:, j] = U(x, theta, lam) @ wq
        else:
            g = 1 - p + p * R
            den = O + g[None, :] * (1 - O)
            om2 = O / den
            pi2 = np.broadcast_to(p * R / g, den.shape)
            psi[:, j] = (den ** theta * bilinear(om, pi, phi_next, om2, pi2)) @ wq
    return psi


def trade_step(om, pi, psi, theta, alpha, beta, tol=1e-10):
    n_om, n_pi = psi.shape
    phi = np.empty_like(psi)
    act = np.zeros(psi.shape, dtype=np.int8)
    tgt = np.empty(psi.shape, dtype=np.int16)
    O = om[:, None]
    cols = np.arange(n_pi)[None, :]
    rows = np.arange(n_om)
    for j, p in enumerate(pi):
        f = np.ones(n_pi)
        up, dn = pi > p, pi < p
        f[up] = 1 - alpha * (pi[up] - p) / (1 + alpha * pi[up])
        f[dn] = 1 - beta * (p - pi[dn]) / (1 - beta * pi[dn])
        den = O + f[None, :] * (1 - O)
        i, wx = _omega_index(om, O / den)
        val = den ** theta * (psi[i, cols] * (1 - wx) + psi[i + 1, cols] * wx)
        val[:, j] = psi[:, j]
        k = np.argmax(val, axis=1)
        best = val[rows, k]
        stay = best <= psi[:, j] + tol * np.maximum(1.0, np.abs(psi[:, j]))
        k = np.where(stay, j, k)
        phi[:, j] = np.where(stay, psi[:, j], best)
        act[:, j] = np.where(k > j, 1, np.where(k < j, 2, 0))
        tgt[:, j] = k
    return phi, act, tgt


def solve(T, r, Ep, sigma, theta, lam, alpha, beta, delta, grids=None, nq=400):
    R, wq = return_nodes(r, Ep, sigma, nq)
    om, pi = grids if grids is not None else make_grids()
    out, phi_next = [], None
    for t in reversed(range(T)):
        psi = hold_value(om, pi, R, wq, theta, lam, delta, phi_next)
        phi, act, tgt = trade_step(om, pi, psi, theta, alpha, beta)
        out.append(dict(t=t, psi=psi, phi=phi, act=act, tgt=tgt))
        phi_next = phi
    out.reverse()
    return out, om, pi


# ---------------------------------------------------------------- checks

def frictionless_1d(T, r, Ep, sigma, theta, lam, w, n_pi=1001, nq=400):
    """Independent long-only frictionless solver on a wealth grid w (w = wealth / B_t).
    Returns v_t(w) and the optimal pi_t(w) for t = 0..T-1 (continuous-ish pi search)."""
    R, wq = return_nodes(r, Ep, sigma, nq)
    pis = np.linspace(0, 1, n_pi)
    G = 1 + pis[:, None] * (R[None, :] - 1)          # (n_pi, nq)
    vals, pols = [None] * T, [None] * T
    v_next = None
    for t in reversed(range(T)):
        v = np.empty_like(w)
        pol = np.empty_like(w)
        for i, wi in enumerate(w):
            w2 = wi * G
            if v_next is None:
                e = U(w2 - 1, theta, lam) @ wq
            else:
                # v_{t+1} extrapolated beyond the grid by homogeneity-of-gains: v ~ c w^theta
                e = np.where(w2 <= w[-1], np.interp(w2, w, v_next),
                             v_next[-1] * (w2 / w[-1]) ** theta) @ wq
            k = int(np.argmax(e))
            v[i], pol[i] = e[k], pis[k]
        vals[t], pols[t] = v, pol
        v_next = v
    return vals, pols


def merton_factor(r, Ep, sigma, theta, nq=400, n_pi=4001):
    R, wq = return_nodes(r, Ep, sigma, nq)
    pis = np.linspace(0, 1, n_pi)
    m = ((1 + pis[:, None] * (R[None, :] - 1)) ** theta) @ wq
    k = int(np.argmax(m))
    return float(m[k]), float(pis[k])


def selftest(a):
    out = {}
    om, pi = make_grids(n_pi=a.n_pi)
    # (1) frictionless, T = 2: 2-D solver vs independent 1-D solver, and vs the Ch.3 kappas at T-1
    res, om, pi = solve(2, a.r, a.Ep, a.sigma, a.theta, a.lam, 0, 0, 0, grids=(om, pi))
    wtest = np.array([0.3, 0.6, 0.9, 0.97, 1.0, 1.03, 1.1, 1.2, 1.5, 2.0, 3.0])
    wfine = np.concatenate([np.linspace(0, 0.8, 161), np.linspace(0.8, 1.6, 801)[1:],
                            np.linspace(1.6, 30, 241)[1:]])
    v1d, p1d = frictionless_1d(2, a.r, a.Ep, a.sigma, a.theta, a.lam, wfine)
    rows = []
    for t in (0, 1):
        phi = res[t]["phi"]
        for wv in wtest:
            o = 1 / (1 + wv)
            i = int(np.argmin(np.abs(om - o)))
            w_grid = 1 / om[i] - 1
            v2d = om[i] ** (-a.theta) * phi[i, 0]
            spread = float(np.ptp(phi[i, :]))  # must be ~0 without costs
            k = res[t]["tgt"][i, 0]
            rows.append(dict(t=t, w=round(float(w_grid), 4), v2d=float(v2d),
                             v1d=float(np.interp(w_grid, wfine, v1d[t])),
                             pi2d=float(pi[k]), pi1d=float(np.interp(w_grid, wfine, p1d[t])),
                             phi_spread_over_pi=spread))
    out["frictionless_T2"] = rows
    fc = frictionless_check(1, a.r, a.Ep, a.sigma, a.theta, a.lam)[0]
    out["ch3_kappas_T1"] = fc
    # (2) B = 0 limit (omega = 0 row) without costs: phi_t(0, .) = M^(T-t)
    M, piM = merton_factor(a.r, a.Ep, a.sigma, a.theta)
    out["merton"] = dict(M=M, pi_merton=piM,
                         phi0_t0=float(res[0]["phi"][0, 0]), M_sq=M ** 2,
                         phi0_t1=float(res[1]["phi"][0, 0]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--r", type=float, default=1.02)
    ap.add_argument("--Ep", type=float, default=1.07)
    ap.add_argument("--sigma", type=float, default=0.18)
    ap.add_argument("--theta", type=float, default=0.88)
    ap.add_argument("--lam", type=float, default=2.25)
    ap.add_argument("--cost", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
    ap.add_argument("--n_pi", type=int, default=201)
    ap.add_argument("--nq", type=int, default=400, help="equiprobable return nodes")
    ap.add_argument("--n_base", type=int, default=201, help="uniform omega points on [0, 1]")
    ap.add_argument("--n_dense", type=int, default=1001, help="extra omega points on [0.25, 0.75]")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_longonly"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.selftest:
        t0 = time.time()
        rep = selftest(a)
        rep["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(a.out, "selftest.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print(json.dumps(rep, indent=1))
    else:
        grids = make_grids(n_pi=a.n_pi, n_base=a.n_base, n_dense=a.n_dense)
        for cst in a.cost:
            t0 = time.time()
            res, om, pi = solve(a.T, a.r, a.Ep, a.sigma, a.theta, a.lam, cst, cst, cst, grids=grids, nq=a.nq)
            np.savez_compressed(os.path.join(a.out, f"LO_T{a.T}_cost{cst}.npz"), om=om, pi=pi,
                                **{f"{k}_{rr['t']}": rr[k] for rr in res for k in ("phi", "psi", "act", "tgt")})
            print(f"T={a.T} cost={cst} done in {time.time() - t0:.1f}s", flush=True)
