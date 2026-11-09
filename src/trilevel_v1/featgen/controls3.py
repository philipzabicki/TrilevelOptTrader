"""Controls of the v3 set metric on the real development data (instruction v3 §8) -> data/results/featgen/
v3_controls_<oracle>.json. Stage-0 metric of the Oracle (X = BASE + context C, F0 per scheme from the cache).

  known_dependence  x = r + k sd(r) noise, r = residual of the to_long advantage at F0 of the ranking scheme
                    (uses the target: a control, never a feature); the score must fall with the noise factor k;
  copies            every X column copied exactly (must be removed: score exactly 0) and as a set {copy, 2x + 3, cube}:
                    increasing maps keep the codes unless floating-point rounding merges distinct values (then the
                    copy is genuinely coarser and is scored; reported with its score);
  redundant_group   5 noisy versions of one dependence column scored as one set vs one of them alone;
  noise_iid         single iid N(0,1) columns and sets of 28 (the VP / RP group size);
  random_walk       single Gaussian random walks and sets of 28 (autocorrelated like indicators);
  shifted_base      the whole BASE block circularly shifted as one set (relations between columns kept);
  interaction       (a) a dependence column whose sign flips with the reference side long / not long (context C): the depth-3
                    correction can condition on C; (b) XOR: u, v with v = [r > 0] xor u — each alone ~ uninformative,
                    the pair needs an interaction; measured against the 'oracle' column [r > 0];
  repeat            the same candidate twice -> identical score; thread count does not change scores.
The whole-search shift control (TPE replicas with jointly shifted Z) is part of the search (search3, technical RP
replicas) and reported with the pilot.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hlhist.io import atomic_write_json

from . import common, data, gen3, search3


def _q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "share_pos": float(np.mean(v > 0)), "mean": float(v.mean()),
            "q50": float(np.quantile(v, .5)), "q90": float(np.quantile(v, .9)), "max": float(v.max()),
            "min": float(v.min())}


def run(oracle: str, cfg=None, workers=8, seed=37) -> dict:
    cfg = cfg or gen3.config_v3()
    t0 = time.perf_counter()
    ctx = common.DevContext(oracle, cfg)
    s = search3.Search3(oracle, cfg, log=print, workers=workers)
    sm, names, bp, X = s.stage_metric(ctx, [])
    n = ctx.n
    rng = np.random.default_rng([seed, 3])
    sch = sm.schemes["ranking1"]
    r = np.zeros(n)
    F0full = np.zeros((n, 3))
    for role in ("ranking1", "ranking2"):
        sc = sm.schemes[role]
        F0full[sc["CV"]] = sc["F0"]
    m1 = sm.m[:, 1] & (sm.block >= 0)
    r[m1] = (sm.y[:, 1] - F0full[:, 1])[m1]
    sd = float(np.std(r[m1]))

    def ev(Z, nm):
        Z = np.asarray(Z, float)
        if Z.ndim == 1:
            Z = Z[:, None]
        res = sm.evaluate(np.ascontiguousarray(Z), [f"{nm}_{j}" for j in range(Z.shape[1])])
        return {"score": res["score"], "dL": res["dL"],
                "blocks": {k: v["score_block"] for k, v in res["schemes"].items()},
                "z_kept": {k: v["z_kept"] for k, v in res["schemes"].items()},
                "z_splits": {k: v["z_splits"] for k, v in res["schemes"].items()}}

    jobs = {}

    def noise_col(k):
        x = r + k * sd * rng.normal(size=n)
        x[~m1] = sd * rng.normal(size=int((~m1).sum()))
        return x
    for k in (0.5, 1, 2, 4, 8, 16, 32):
        jobs[f"known_dependence/{k}"] = noise_col(k)
    grp = np.column_stack([noise_col(4) for _ in range(5)])
    jobs["redundant_group/5x_k4"] = grp
    jobs["redundant_group/1x_k4"] = grp[:, 0]
    for j in range(len(names)):
        x = X[:, j]
        z = (x - np.nanmean(x)) / (np.nanstd(x) or 1.0)
        jobs[f"copies/{names[j]}"] = np.column_stack([x, 2 * x + 3, np.sign(z) * np.abs(z) ** 3])
        jobs[f"exact_copy/{names[j]}"] = x.copy()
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
    base = r + 2.0 * sd * rng.normal(size=n)
    side = ctx.dev["state_side"]
    long_ = side > 0                                   # balanced context (long vs flat/short reference side)
    jobs["interaction/flip_by_side/unflipped"] = base
    jobs["interaction/flip_by_side/flipped"] = np.where(long_, base, -base)
    u = (rng.random(n) > 0.5)
    v = (r > 0) ^ u
    jobs["interaction/xor/oracle_sign"] = (r > 0).astype(float)
    jobs["interaction/xor/v_alone"] = v.astype(float)
    jobs["interaction/xor/pair_u_v"] = np.column_stack([u.astype(float), v.astype(float)])
    keys = list(jobs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = dict(zip(keys, ex.map(lambda k: ev(jobs[k], k.replace("/", "_")), keys)))
    rep = ev(jobs["known_dependence/4"], "rep")
    with ThreadPoolExecutor(max_workers=1) as ex:
        rep1 = list(ex.map(lambda k: ev(jobs[k], "rep"), ["known_dependence/4"]))[0]
    out = {"oracle": oracle, "versions": s.versions(ctx), "metric": sm.summary(), "metric_key": sm.key,
           "x_columns": names, "raw": res}
    kd = [res[f"known_dependence/{k}"]["score"] for k in (0.5, 1, 2, 4, 8, 16, 32)]
    out["summary"] = {
        "known_dependence_scores": dict(zip(("0.5", "1", "2", "4", "8", "16", "32"), kd)),
        "known_dependence_monotone": bool(all(a >= b for a, b in zip(kd[:-1], kd[1:]))),
        "copies_all_zero": bool(all(res[k]["score"] == 0.0 for k in keys if k.startswith("copies/"))),
        "copies_nonzero": {k.split("/", 1)[1]: {"score": res[k]["score"], "z_kept": res[k]["z_kept"]}
                           for k in keys if k.startswith("copies/") and res[k]["score"] != 0.0},
        "copies_exact_all_zero": bool(all(res[k]["score"] == 0.0 for k in keys if k.startswith("exact_copy/"))),
        "copies_n": sum(1 for k in keys if k.startswith("copies/")),
        "redundant_group": {"5x": res["redundant_group/5x_k4"]["score"], "1x": res["redundant_group/1x_k4"]["score"]},
        "noise_iid_single": _q([res[k]["score"] for k in keys if k.startswith("noise_iid/single")]),
        "noise_iid_set28": _q([res[k]["score"] for k in keys if k.startswith("noise_iid/set28")]),
        "random_walk_single": _q([res[k]["score"] for k in keys if k.startswith("random_walk/single")]),
        "random_walk_set28": _q([res[k]["score"] for k in keys if k.startswith("random_walk/set28")]),
        "shifted_base_set": _q([res[k]["score"] for k in keys if k.startswith("shifted_base")]),
        "interaction_flip": {"unflipped": res["interaction/flip_by_side/unflipped"]["score"],
                             "flipped": res["interaction/flip_by_side/flipped"]["score"],
                             "share_context_true": float(np.mean(long_[sm.block >= 0])),
                             "context": "reference side long (state_side > 0)"},
        "interaction_xor": {k.split("/")[-1]: res[k]["score"] for k in keys if k.startswith("interaction/xor")},
        "repeat_identical": bool(rep["score"] == res["known_dependence/4"]["score"] == rep1["score"]),
    }
    out["seconds"] = time.perf_counter() - t0
    atomic_write_json(out, data.ROOT / cfg["output"]["root"] / f"v3_controls_{oracle}.json")
    return out


if __name__ == "__main__":
    c = gen3.config_v3()
    for o in (sys.argv[1:] or [c["comparison"]["oracle"]]):
        r = run(o, c)
        print(json.dumps(r["summary"], indent=1, default=str))
