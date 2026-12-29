"""Numerical check of Proposition 4.16 of the paper (lognormal returns, last period) and Remark A.5.
One core, about 30 seconds. Prints to the screen, writes no files.

  1. the weighted mean M(b) (written with a bar over S in Remark A.5) = b + theta Gamma(b)/|Gamma'(b)| computed directly agrees with the Gaussian representation
     (A/B) F(u)/F(u + sigma^2) of Step 3 (relative difference about 1e-4 or less, quadrature error).
  2. For 60 random (theta, lambda, sigma, mu) and many levels m, the sign pattern of M - m on (0, inf)
     is the one of Step 4 (+-+ if m < M0, -+ if M0 <= m <= E S, -+- if m > E S, blocks possibly missing).
  3. Whenever m <= E S and E U(S - m) <= 0, both kappa -> E U(+-1 + kappa (S - m)) are quasi-concave.
"""
import numpy as np, sys
t, w = np.polynomial.legendre.leggauss(200); t01 = 0.5 * (t + 1); w01 = 0.5 * w
ZMAX = 10.0
def moments(b, mu, sig, theta, lam):
    """E U(S-b), E U'(S-b) for S = exp(mu + sig Z)."""
    b = np.atleast_1d(b).astype(float)
    z0 = np.where(b > 0, (np.log(np.maximum(b, 1e-300)) - mu) / sig, -ZMAX)
    z0 = np.clip(z0, -ZMAX, ZMAX)
    G = np.zeros_like(b); D = np.zeros_like(b)
    for lo in (True, False):
        L = (z0 + ZMAX) if lo else (ZMAX - z0)
        sg = -1.0 if lo else 1.0
        zeta = z0[:, None] + sg * L[:, None] * t01[None, :] ** 2
        jac = 2 * L[:, None] * t01[None, :]
        x = np.exp(mu + sig * zeta) - b[:, None]
        dens = np.exp(-0.5 * zeta ** 2) / np.sqrt(2 * np.pi)
        a = np.abs(x)
        U = np.where(x >= 0, a ** theta, -lam * a ** theta)
        Up = np.where(x >= 0, theta * a ** (theta - 1), theta * lam * a ** (theta - 1))
        G += (U * dens * jac) @ w01
        D += (Up * dens * jac) @ w01
    return G, D   # Gamma, -Gamma'
def M_of(b, mu, sig, theta, lam):
    G, D = moments(b, mu, sig, theta, lam)
    return b + theta * G / D, G, D

def F(u, sig, theta, lam, ZM=10.0):
    u = np.atleast_1d(u).astype(float)
    z0 = np.clip(u / sig, -ZM, ZM)          # kink: u - sig z = 0
    tot = np.zeros_like(u)
    for lo in (True, False):
        L = (z0 + ZM) if lo else (ZM - z0); sg = -1.0 if lo else 1.0
        z = z0[:, None] + sg * L[:, None] * t01[None, :] ** 2
        jac = 2 * L[:, None] * t01[None, :]
        x = u[:, None] - sig * z
        k = np.abs(1 - np.exp(x)) ** (theta - 1) * np.where(x > 0, lam, 1.0)
        tot += (k * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi) * jac) @ w01
    return tot
def changes(v, tol):
    s = np.sign(np.where(np.abs(v) < tol, 0, v)); s = s[s != 0]
    return "".join("+" if x > 0 else "-" for x in s[np.r_[True, s[1:] != s[:-1]]])
rng = np.random.default_rng(1)
worst = 0; bad = []
for trial in range(60):
    theta = rng.uniform(0.2, 0.97); lam = rng.uniform(0.5, 5); sig = rng.uniform(0.03, 0.6); mu = rng.uniform(-0.1, 0.15)
    b = np.geomspace(1e-3, 50, 1500)
    Mdir, G, D = M_of(b, mu, sig, theta, lam)
    A = np.exp(theta * mu + theta ** 2 * sig ** 2 / 2); B = np.exp((theta - 1) * mu + (theta - 1) ** 2 * sig ** 2 / 2)
    u = np.log(b) - mu - theta * sig ** 2
    Mf = A / B * F(u, sig, theta, lam) / F(u + sig ** 2, sig, theta, lam)
    worst = max(worst, np.max(np.abs(Mf - Mdir) / np.abs(Mdir)))
    ES = np.exp(mu + sig ** 2 / 2); M0 = A / B
    for m in np.concatenate([np.linspace(0.5 * M0, 1.5 * ES, 40), [M0, ES]]):
        pat = changes(Mdir - m, 1e-10 * ES)
        ok = (len(pat) <= 3) and (pat in ("+-+", "+-", "-+", "+", "-") if m < M0 else
                                   pat in ("-+", "-", "+") if m <= ES else pat in ("-+-", "-+", "+-", "-", "+"))
        if not ok:
            bad.append((theta, lam, sig, mu, m, pat))
    # theorem check on the four-function analogue: random m satisfying the two conditions
    for m in np.linspace(0.3 * ES, ES, 12):
        if moments(np.array([m]), mu, sig, theta, lam)[0][0] > 0:
            continue
        for e in (1.0, -1.0):
            kap = np.geomspace(1e-3, 200, 2000)
            # E U(e + kap (S - m)) = kap^theta Gamma(m - e/kap)
            g = kap ** theta * moments(m - e / kap, mu, sig, theta, lam)[0]
            d = np.sign(np.diff(g)); d = d[d != 0]
            if np.any(np.diff(d) > 0):   # a - to + change in the slope: not quasi-concave
                bad.append(("QC", theta, lam, sig, mu, m, e))
print("max rel. diff M direct vs F-ratio:", worst)
print("violations:", len(bad)); print(bad[:10])
