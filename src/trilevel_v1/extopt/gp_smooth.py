"""Gaussian-process assessment of stage-1 trials (docs/meta_ladder_plan.md, user 2026-12-15).

Assessment only: the value told to TPE and the ladder decisions use raw seed means; the GP gives a smoothed value
per trial (shown after each trial) and picks the top N for the final check.

Model as scripts/meta7_gp_rank.py (reports/meta7_gp_rank.json): inputs scaled to [0, 1] (log f, unlimited f -> 1.1,
h_min / 720, log tau, W / 60); constant mean + s^2 * Matern 5/2 with one length per input; the noise of each point is
known, not fitted: pooled single-seed variance / number of seeds of that trial. Hyper-parameters by maximum marginal
likelihood (L-BFGS from a fixed set of starts, so a refit is a pure function of the data).
"""
from __future__ import annotations

import math

import numpy as np

F_LO, F_HI, TAU_LO, TAU_HI, H_HI, W_HI = 0.01, 512.0, 1e-5, 0.1, 720, 60
MIN_POINTS = 10          # fewer admissible trials: no assessment
MIN_PAIRS = 5            # fewer trials with >= 2 seeds: the seed variance is not estimated, no assessment


def encode(p: dict) -> list[float]:
    f = 1.1 if p["f_mode"] != "finite" else math.log(p["f"] / F_LO) / math.log(F_HI / F_LO)
    return [f, p["h_min"] / H_HI, math.log(p["tau"] / TAU_LO) / math.log(TAU_HI / TAU_LO), p["W"] / W_HI]


def matern52(a: np.ndarray, b: np.ndarray, ls: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum((((a[:, None, :] - b[None, :, :]) / ls) ** 2).sum(-1), 0.0))
    r = math.sqrt(5.0) * d
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def pooled_seed_variance(seed_values: list[list[float]]) -> tuple[float, int]:
    """Unbiased within-trial variance pooled over trials with >= 2 admissible seed values."""
    num, dof = 0.0, 0
    for v in seed_values:
        if len(v) >= 2:
            a = np.asarray(v, float)
            num += float(((a - a.mean()) ** 2).sum())
            dof += len(a) - 1
    return (num / dof if dof else float("nan")), sum(1 for v in seed_values if len(v) >= 2)


def fit(X: np.ndarray, y: np.ndarray, noise: np.ndarray, starts: int = 20, seed: int = 0):
    from scipy.optimize import minimize
    n = len(y)

    def nll(th):
        s2, ls = math.exp(2 * th[0]), np.exp(th[1:])
        K = s2 * matern52(X, X, ls) + np.diag(noise)
        L = np.linalg.cholesky(K + 1e-10 * np.eye(n))
        one = np.ones(n)
        Ki = lambda v: np.linalg.solve(L.T, np.linalg.solve(L, v))
        mu = (one @ Ki(y)) / (one @ Ki(one))
        r = y - mu
        return 0.5 * r @ Ki(r) + np.log(np.diag(L)).sum() + 0.5 * n * math.log(2 * math.pi)

    best = None
    rng = np.random.default_rng(seed)
    bounds = [(math.log(1e-3), math.log(5.0))] + [(math.log(0.02), math.log(20.0))] * X.shape[1]
    for _ in range(int(starts)):
        th0 = np.concatenate([[math.log(0.5)], np.log(rng.uniform(0.05, 1.0, X.shape[1]))])
        r = minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    s2, ls = math.exp(2 * best.x[0]), np.exp(best.x[1:])
    K = s2 * matern52(X, X, ls) + np.diag(noise)
    Ki = np.linalg.inv(K)
    one = np.ones(n)
    mu = float((one @ Ki @ y) / (one @ Ki @ one))
    return s2, ls, mu, Ki


def assess(points: list[dict], starts: int = 20) -> dict | None:
    """points: [{name, params, seeds: [admissible seed values]}] of admissible trials. Returns {name: {mean, sd,
    rank}} plus the model, or None when there is too little data (MIN_POINTS, MIN_PAIRS)."""
    pts = [p for p in points if p["seeds"]]
    var, pairs = pooled_seed_variance([p["seeds"] for p in pts])
    if len(pts) < MIN_POINTS or pairs < MIN_PAIRS or not math.isfinite(var) or var <= 0:
        return None
    X = np.array([encode(p["params"]) for p in pts])
    y = np.array([float(np.mean(p["seeds"])) for p in pts])
    noise = np.array([var / len(p["seeds"]) for p in pts])
    s2, ls, mu, Ki = fit(X, y, noise, starts=starts)
    Ks = s2 * matern52(X, X, ls)
    post = mu + Ks @ (Ki @ (y - mu))
    sd = np.sqrt(np.maximum(s2 - np.einsum("ij,jk,ik->i", Ks, Ki, Ks), 0.0))
    order = sorted(range(len(pts)), key=lambda i: (-post[i], pts[i]["name"]))
    rank = {pts[i]["name"]: k + 1 for k, i in enumerate(order)}
    return {"trials": {p["name"]: {"mean": float(post[i]), "sd": float(sd[i]), "rank": rank[p["name"]],
                                   "raw": float(y[i]), "n_seeds": len(p["seeds"])} for i, p in enumerate(pts)},
            "seed_sd": math.sqrt(var), "signal_sd": math.sqrt(s2), "mean_level": mu,
            "length_scales": dict(zip(["log_f", "h_min", "log_tau", "W"], map(float, ls))), "n": len(pts)}
