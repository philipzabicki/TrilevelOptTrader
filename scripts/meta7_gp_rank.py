"""Meta-study v7: rank the evaluated trials by a Gaussian-process smoothed value instead of the raw 2-seed mean.

Written 2026-12-15 before the top-3 final check (seeds 39-41) finished, so the ranking is a prediction that the
check can test. Analysis only: it changes no study file.

Model: y = mean SQN of seeds 37, 38 (admissible trials only; the -1 of an inadmissible trial is a rule value, not
a measurement). Inputs scaled to [0, 1] in the units of the search space: log f (unlimited f -> 1.1, just above the
finite range), h_min / 720, log tau, W / 60. Kernel: constant mean + s^2 * Matern 5/2 with one length per input.
The noise of each point is known, not fitted: the pooled single-seed variance (from the seed 37 / 38 differences)
divided by 2. Hyper-parameters by maximum marginal likelihood (L-BFGS, several starts).

    python scripts/meta7_gp_rank.py   ->  reports/meta7_gp_rank.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data/results/trilevel/trilevel_meta_v7/trials.json"
OUT = ROOT / "reports/meta7_gp_rank.json"
F_LO, F_HI, TAU_LO, TAU_HI, H_HI, W_HI = 0.01, 512.0, 1e-5, 0.1, 720, 60


def encode(p: dict) -> list[float]:
    f = 1.1 if p["f_mode"] != "finite" else math.log(p["f"] / F_LO) / math.log(F_HI / F_LO)
    return [f, p["h_min"] / H_HI, math.log(p["tau"] / TAU_LO) / math.log(TAU_HI / TAU_LO), p["W"] / W_HI]


def matern52(a: np.ndarray, b: np.ndarray, ls: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum((((a[:, None, :] - b[None, :, :]) / ls) ** 2).sum(-1), 0.0))
    r = math.sqrt(5.0) * d
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def fit(X: np.ndarray, y: np.ndarray, noise: np.ndarray):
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
    rng = np.random.default_rng(0)
    for k in range(20):
        th0 = np.concatenate([[math.log(0.5)], np.log(rng.uniform(0.05, 1.0, X.shape[1]))])
        bounds = [(math.log(1e-3), math.log(5.0))] + [(math.log(0.02), math.log(20.0))] * X.shape[1]
        r = minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    s2, ls = math.exp(2 * best.x[0]), np.exp(best.x[1:])
    K = s2 * matern52(X, X, ls) + np.diag(noise)
    Ki = np.linalg.inv(K)
    one = np.ones(n)
    mu = (one @ Ki @ y) / (one @ Ki @ one)
    return s2, ls, mu, Ki, best.fun


def main() -> None:
    trials = json.loads(LEDGER.read_text())["trials"]
    adm = [t for t in trials if t.get("admissible")]
    X = np.array([encode(t["params"]) for t in adm])
    y = np.array([t["Y"] for t in adm])
    s = np.array([[t["seeds"]["37"], t["seeds"]["38"]] for t in adm])
    var_seed = float(np.mean((s[:, 0] - s[:, 1]) ** 2) / 2.0)
    noise = np.full(len(y), var_seed / 2.0)
    s2, ls, mu, Ki, nll = fit(X, y, noise)
    Ks = s2 * matern52(X, X, ls)
    alpha = Ki @ (y - mu)
    post = mu + Ks @ alpha
    psd = np.sqrt(np.maximum(s2 - np.einsum("ij,jk,ik->i", Ks, Ki, Ks), 0.0))
    # leave-one-out predictions (closed form), to see whether the smoothing predicts held-out trials at all
    loo = y - alpha / np.diag(Ki)
    rows = [{"name": t["name"], "origin": t["origin"], "raw": float(y[i]), "gp_mean": float(post[i]),
             "gp_sd": float(psd[i]), "loo_pred": float(loo[i]), "params": {k: t["params"][k] for k in
             ("f_mode", "f", "h_min", "tau", "W")}} for i, t in enumerate(adm)]
    raw_rank = {r["name"]: k + 1 for k, r in enumerate(sorted(rows, key=lambda r: -r["raw"]))}
    rows.sort(key=lambda r: -r["gp_mean"])
    for k, r in enumerate(rows):
        r["gp_rank"], r["raw_rank"] = k + 1, raw_rank[r["name"]]
    out = {"written": "2026-12-15, before the top-3 final check result", "n_admissible": len(y),
           "n_inadmissible_left_out": len(trials) - len(y),
           "seed_sd_single": math.sqrt(var_seed), "noise_sd_2seed_mean": math.sqrt(var_seed / 2.0),
           "gp": {"mean": float(mu), "signal_sd": math.sqrt(s2),
                  "length_scales": dict(zip(["log_f", "h_min", "log_tau", "W"], map(float, ls))),
                  "neg_log_marginal_likelihood": float(nll)},
           "loo_corr_pred_vs_raw": float(np.corrcoef(loo, y)[0, 1]),
           "trials": rows}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1))
    for r in rows[:12]:
        print(f"{r['gp_rank']:>3} {r['name']:>5} raw {r['raw']:+.3f} (raw rank {r['raw_rank']:>3}) "
              f"gp {r['gp_mean']:+.3f} +- {r['gp_sd']:.3f}  W {r['params']['W']} tau {r['params']['tau']:.1e} "
              f"h {r['params']['h_min']} f {r['params']['f']}")
    for nm in ("t20", "t00", "t01"):
        r = next(r for r in rows if r["name"] == nm)
        print(nm, f"raw {r['raw']:+.3f} gp {r['gp_mean']:+.3f} gp rank {r['gp_rank']}")


if __name__ == "__main__":
    main()
