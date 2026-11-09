"""Controls of score_v4 on the real development data (instruction v4 §10) -> data/results/featgen/v4/controls_<oracle>.json.
Case = Oracle + BASE (stage 0), the fixed shifts of that case. Every control candidate is scored like a configuration
(s0, s1..s3, penalty, score_v4):

  copies         exact copies of each BASE+ column (removed by the code dedup in s0 -> s0 = 0; the shifted copy is a
                 new column, so score_v4 = -max(0, s_k) <= 0) and sets {copy, 2x + 3, cube};
  noise_iid      single iid N(0, 1) columns and sets of 28;
  random_walk    single Gaussian random walks and sets of 28 (autocorrelated like indicators);
  shifted_base   the whole BASE block circularly shifted as one set;
  known_dep      x = r + k sd(r) noise (r = to_long residual at F0: uses the target - a control, never a feature):
                 score_v4 should fall with the noise factor k.
No requirement that every random column scores <= 0 in a finite sample: the distribution (share > 0, quantiles) is
reported together with the risk of fitting the three fixed shifts.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hlhist.io import atomic_write_json

from . import data, eval4, gen3


def _q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "share_pos": float(np.mean(v > 0)), "mean": float(v.mean()), "q50": float(np.median(v)),
            "q90": float(np.quantile(v, .9)), "max": float(v.max()), "min": float(v.min())}


def run(oracle: str, cfg=None, workers=8, seed=37) -> dict:
    cfg = cfg or gen3.config()
    t0 = time.perf_counter()
    case = eval4.Case(oracle, cfg, [], log=lambda *a: None, label="BASE")
    sm, ctx = case.sm, case.ctx
    n = ctx.n
    rng = np.random.default_rng([seed, 4])
    F0full = np.zeros((n, 3))
    for role in ("ranking1", "ranking2"):
        sc = sm.schemes[role]
        F0full[sc["CV"]] = sc["F0"]
    m1 = sm.m[:, 1] & (sm.block >= 0)
    r = np.zeros(n)
    r[m1] = (sm.y[:, 1] - F0full[:, 1])[m1]
    sd = float(np.std(r[m1]))
    X = np.column_stack([ctx.base_x, ctx.state_x])
    names = case.x_names
    jobs = {}

    def noise_col(k):
        x = r + k * sd * rng.normal(size=n)
        x[~m1] = sd * rng.normal(size=int((~m1).sum()))
        return x
    for k in (0.5, 1, 2, 4, 8, 16, 32):
        jobs[f"known_dep/{k}"] = noise_col(k)
    for j in range(len(ctx.base_names)):
        x = X[:, j]
        z = (x - np.nanmean(x)) / (np.nanstd(x) or 1.0)
        jobs[f"copies/set/{names[j]}"] = np.column_stack([x, 2 * x + 3, np.sign(z) * np.abs(z) ** 3])
        jobs[f"copies/exact/{names[j]}"] = x.copy()
    for i in range(30):
        jobs[f"noise_iid/single/{i}"] = rng.normal(size=n)
    for i in range(8):
        jobs[f"noise_iid/set28/{i}"] = rng.normal(size=(n, 28))
    for i in range(15):
        jobs[f"random_walk/single/{i}"] = np.cumsum(rng.normal(size=n))
    for i in range(6):
        jobs[f"random_walk/set28/{i}"] = np.cumsum(rng.normal(size=(n, 28)), axis=0)
    lo = int(0.1 * n)
    for i in range(6):
        jobs[f"shifted_base/{i}"] = np.roll(ctx.base_x, int(rng.integers(lo, n - lo)), axis=0)

    def ev(k):
        Z = np.asarray(jobs[k], float)
        Z = np.ascontiguousarray(Z[:, None] if Z.ndim == 1 else Z)
        o = sm.score_v4(Z, [f"{k}_{j}" for j in range(Z.shape[1])])
        return {"s": o["s"], "penalty": o["penalty"], "score_v4": o["score_v4"], "status": o["status"]}
    keys = list(jobs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = dict(zip(keys, ex.map(ev, keys)))
    rep = ev("known_dep/4")
    grp = lambda p: [res[k]["score_v4"] for k in keys if k.startswith(p)]       # noqa: E731
    grp_s0 = lambda p: [res[k]["s"][0] for k in keys if k.startswith(p)]        # noqa: E731
    kd = [res[f"known_dep/{k}"]["score_v4"] for k in (0.5, 1, 2, 4, 8, 16, 32)]
    out = {"oracle": oracle, "case": case.describe(), "raw": res, "seconds": None}
    out["summary"] = {
        "known_dep_score_v4": dict(zip(("0.5", "1", "2", "4", "8", "16", "32"), kd)),
        "known_dep_s": {k: res[f"known_dep/{k}"]["s"] for k in (0.5, 1, 2, 4, 8, 16, 32)},
        "known_dep_monotone": bool(all(a >= b for a, b in zip(kd[:-1], kd[1:]))),
        "copies_exact_score_v4_max": max(grp("copies/exact")), "copies_exact_s0_all_zero":
            bool(all(v == 0.0 for v in grp_s0("copies/exact"))),
        "copies_exact": _q(grp("copies/exact")), "copies_set": _q(grp("copies/set")),
        "noise_iid_single": _q(grp("noise_iid/single")), "noise_iid_set28": _q(grp("noise_iid/set28")),
        "random_walk_single": _q(grp("random_walk/single")), "random_walk_set28": _q(grp("random_walk/set28")),
        "shifted_base_set": _q(grp("shifted_base")),
        "s0_noise_iid_single": _q(grp_s0("noise_iid/single")), "s0_random_walk_single": _q(grp_s0("random_walk/single")),
        "s0_random_walk_set28": _q(grp_s0("random_walk/set28")), "s0_shifted_base": _q(grp_s0("shifted_base")),
        "repeat_identical": bool(rep == res["known_dep/4"]),
    }
    out["seconds"] = time.perf_counter() - t0
    atomic_write_json(out, data.ROOT / cfg["output"]["search_root_v4"] / f"controls_{oracle}.json")
    return out


if __name__ == "__main__":
    c = gen3.config()
    for o in (sys.argv[1:] or c["measurement"]["oracles"]):
        print(json.dumps(run(o, c)["summary"], indent=1, default=str), flush=True)
