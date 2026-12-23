"""Last-period target ratios quoted in Section 4 of the paper.

Reproduces, with one period to go:
  * Remark 4.14: the frictionless targets kappa^0_{+1}, kappa^0_{-1}; the four targets of the base case
    with alpha = beta = delta = c (c = 0.5%, 1%, 2%); the same with free liquidation (delta = 0,
    alpha = beta = c), including the sign of E[U(q_b)] and the conditions of Proposition 4.16;
    the loss-side buy target of the two-point example R in {1.25, 0.85}, eta = 1/2.
  * Example 4.15: the three-point example R in {0.80, 1.05, 1.20} with probabilities (0.2, 0.6, 0.2).

Ray functions: h^a_e(kappa) = E U(e + kappa q_a), h^b_e(kappa) = E U(e + kappa q_b), with
q_a = (1-delta) R - (1+alpha), q_b = (1-delta) R - (1-beta) and e = +1 (gain side) or -1 (loss side).
A target is the largest maximizer over kappa >= 0 (infinite if the supremum is not attained).

Lognormal expectations use 200,000 equiprobable quantile nodes; the targets agree to three decimals with
Gauss-Legendre quadrature split at the kink. Single core, about one minute.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar

THETA, LAM = 0.88, 2.25


def U(x):
    return np.where(x >= 0, np.abs(x) ** THETA, -LAM * np.abs(x) ** THETA)


def lognormal_R(r=1.02, mean_gross=1.07, sigma=0.18, n=200_000):
    u = (np.arange(n) + 0.5) / n
    return np.exp(np.log(mean_gross) - sigma ** 2 / 2 + sigma * norm.ppf(u)) / r, np.full(n, 1.0 / n)


def target(e, q, prob, kmax=60.0, ngrid=241):
    """Largest maximizer of kappa -> E U(e + kappa q); np.inf if E U(q) > 0 (h grows without bound)."""
    if prob @ U(q) > 0:
        return np.inf
    f = lambda k: -(prob @ U(e + k * q))
    ks = np.linspace(0.0, kmax, ngrid)
    vals = np.array([-f(k) for k in ks])
    i = int(np.flatnonzero(vals >= vals.max() - 1e-12)[-1])
    if i == 0:
        return 0.0
    lo, hi = ks[i - 1], ks[min(i + 1, ngrid - 1)]
    return minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7}).x


def four_targets(R, prob, alpha, beta, delta, kmax=60.0):
    qa = (1 - delta) * R - (1 + alpha)
    qb = (1 - delta) * R - (1 - beta)
    out = {f"{s}{e:+d}": target(e, q, prob, kmax) for s, q in (("a", qa), ("b", qb)) for e in (1, -1)}
    out["E q_a"] = prob @ qa
    out["E U(q_a)"] = prob @ U(qa)
    out["E U(q_b)"] = prob @ U(qb)
    return out


def show(label, d):
    print(label, "  ".join(f"{k}={v:.4f}" for k, v in d.items()))


if __name__ == "__main__":
    R, p = lognormal_R()
    print(f"base case: E R = {p @ R:.5f}, E log R = {p @ np.log(R):.5f}")
    show("frictionless       ", {"k0+1": target(1, R - 1, p), "k0-1": target(-1, R - 1, p)})
    for c in (0.005, 0.01, 0.02):
        show(f"alpha=beta=delta={c:.3f}", four_targets(R, p, c, c, c))
    for c in (0.005, 0.01, 0.02):
        show(f"alpha=beta={c:.3f}, delta=0", four_targets(R, p, c, c, 0.0))
    print("(Proposition 4.16 applies when E q_a >= 0 and E U(q_b) <= 0.)")

    R2, p2 = np.array([1.25, 0.85]), np.array([0.5, 0.5])
    for c in (0.0, 0.005, 0.01, 0.02):
        qa = (1 - c) * R2 - (1 + c)
        print(f"two-point, c={c:.3f}: loss-side buy target = {target(-1, qa, p2, kmax=20.0, ngrid=2001):.4f}")

    R3, p3 = np.array([0.80, 1.05, 1.20]), np.array([0.2, 0.6, 0.2])
    c = 0.01
    qa = (1 - c) * R3 - (1 + c)
    qb = (1 - c) * R3 - (1 - c)
    print(f"three-point: E q_a = {p3 @ qa:.4f}, E U(q_a) = {p3 @ U(qa):.4f}, E U(q_b) = {p3 @ U(qb):.4f}, "
          f"1/q_a(1.05) = {1 / qa[1]:.2f}")
    ks = np.linspace(1e-4, 60, 600_001)
    H = (p3[None, :] * U(-1 + ks[:, None] * qa[None, :])).sum(1)
    loc = np.flatnonzero((H[1:-1] > H[:-2]) & (H[1:-1] >= H[2:])) + 1
    print("three-point: local maxima of h^a_{-1}:", [(round(ks[i], 2), round(H[i], 3)) for i in loc])
    run = np.maximum.accumulate(H[::-1])[::-1]
    buy = H < run - 1e-12
    edges = np.flatnonzero(np.diff(buy.astype(int)))
    print("three-point: loss-side buy set boundaries (kappa_a):", [round(ks[i + 1], 2) for i in edges])
    fb = lambda k: -(p3 @ U(-1 + k * qb))
    print(f"three-point: maximizer of h^b_{{-1}} = {minimize_scalar(fb, bounds=(10, 30), method='bounded', options={'xatol': 1e-9}).x:.3f}")
