"""Controls of the pseudo boost gain on the development data (instruction 2026-11-09 §7) -> controls_<oracle>.json.

All controls use the calibration table only, the fixed evaluation mask, the probe of the config and two references
of S = BASE + state: `hist_gbdt` (PROVISIONAL reference of the config) and `zero` (no model) — the comparison shows
how much of a score is reference mismatch rather than new information.

  redundancy   exact duplicates of every BASE / state column, an affine rescale (2x + 3) and a monotone
               non-linear transform (sign(z)|z|^3 of the standardised column): quantile bins make the score
               invariant to monotone maps, so the three must coincide; a large score of a duplicate under a
               reference means that the reference has not used that column fully (reference mismatch, not new data);
  dependence   synthetic columns with a KNOWN dependence on the target beyond S: x = r + k * std(r) * noise, r = the
               residual of the to_long advantage at the reference (uses the target: a control, never a feature);
               the score must decrease with the noise factor k;
  noise        iid N(0,1) columns, Gaussian random walks (autocorrelated like indicators) and circular shifts of the
               BASE columns: distribution of scores (share > 0, quantiles, max) = what pure selection noise earns;
  groups       noise groups of k columns scored as a candidate (best column): the max grows with k — the
               selection advantage of many outputs without complexity control;
  interaction  (a) a column whose relation to the residual flips sign with the reference side: global stump vs
               side-stratified variant vs the 'oracle' product column; (b) XOR of two columns: each alone vs the
               combined column — fraction of the information a single stump captures;
  numerics     repeated scoring identical; float32 storage of the column vs float64; 32 vs 64 bins.
"""
from __future__ import annotations

import json
import time

import numpy as np

from hlhist.io import atomic_write_json

from . import common, data, loss, probe, reference, registry


def _score(x, g, h, ctx, base_bl, pcfg):
    bp = np.where(ctx.block >= 1, ctx.block, -1)
    r = probe.score_column(np.ascontiguousarray(x, dtype=np.float64), g, h, bp, ctx.stratum, base_bl, pcfg)
    return {k: r.get(k) for k in ("score", "score_global", "score_strat", "confirm_score", "improved_global")}


def _q(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "share_pos": float(np.mean(v > 0)), "mean": float(v.mean()), "q50": float(np.quantile(v, .5)),
            "q95": float(np.quantile(v, .95)), "q99": float(np.quantile(v, .99)), "max": float(v.max()), "min": float(v.min())}


def run(oracle: str, cfg=None, n_noise=200, seed=37) -> dict:
    cfg = cfg or registry.config()
    t0 = time.perf_counter()
    ctx = common.DevContext(oracle, cfg)
    pcfg = dict(cfg["probe"])
    res = {"oracle": oracle, "versions": ctx.versions, "probe": pcfg, "references": {}}
    X = np.column_stack([ctx.base_x, ctx.state_x])
    names = ctx.base_names + ctx.state_names
    rng = np.random.default_rng([seed, 1])
    refs = {}
    for kind in ("hist_gbdt", "zero"):
        F, info = reference.oof_reference(kind, X, ctx.prob, ctx.block, ctx.block_edges, ctx.embargo,
                                          cfg["reference"]["params"])
        Fz = np.nan_to_num(F)
        g, h = loss.grad_hess(Fz, ctx.prob["y"], ctx.prob["m"])
        g[ctx.block < 1] = 0.0
        h[ctx.block < 1] = 0.0
        bl = np.array([loss.loss(Fz[ctx.block == b], ctx.prob["y"][ctx.block == b], ctx.prob["m"][ctx.block == b])
                       for b in range(ctx.B)])
        refs[kind] = (Fz, g, h, bl)
        res["references"][kind] = {"version": info["version"], "seconds": info["seconds"],
                                   "loss_rel_to_zero_blocks": [a / b if b else None for a, b in
                                                               zip(info["loss_blocks"], info["loss_zero_blocks"])]}
    out = {}
    for kind, (Fz, g, h, bl) in refs.items():
        o = {}
        # ---- redundancy
        red = []
        for j, nm in enumerate(names):
            x = X[:, j]
            z = (x - np.nanmean(x)) / (np.nanstd(x) or 1.0)
            red.append({"column": nm, "dup": _score(x, g, h, ctx, bl, pcfg)["score"],
                        "affine": _score(2 * x + 3, g, h, ctx, bl, pcfg)["score"],
                        "cube": _score(np.sign(z) * np.abs(z) ** 3, g, h, ctx, bl, pcfg)["score"]})
        o["redundancy"] = red
        o["redundancy_invariant_to_monotone_maps"] = bool(all(
            abs(r["dup"] - r["affine"]) <= 1e-12 and abs(r["dup"] - r["cube"]) <= 1e-12 for r in red))
        # ---- noise / shifts / random walks
        noise = [_score(rng.normal(size=ctx.n), g, h, ctx, bl, pcfg)["score"] for _ in range(n_noise)]
        rw = [_score(np.cumsum(rng.normal(size=ctx.n)), g, h, ctx, bl, pcfg)["score"] for _ in range(n_noise // 4)]
        sh = []
        for j in range(X.shape[1]):
            for _ in range(3):
                sh.append(_score(np.roll(X[:, j], int(rng.integers(int(0.1 * ctx.n), int(0.9 * ctx.n)))), g, h, ctx,
                                 bl, pcfg)["score"])
        o["noise_iid"] = _q(noise)
        o["noise_random_walk"] = _q(rw)
        o["noise_circular_shift_base"] = _q(sh)
        o["raw_scores"] = {"noise_iid": noise, "random_walk": rw, "circular_shift_base": sh}
        # ---- groups: best of k columns (iid noise and autocorrelated random walks)
        o["groups_best_of_k_noise"] = {str(k): _q([max(noise[i * k:(i + 1) * k]) for i in range(len(noise) // k)])
                                       for k in (1, 3, 7, 9)}
        o["groups_best_of_k_random_walk"] = {str(k): _q([max(rw[i * k:(i + 1) * k]) for i in range(len(rw) // k)])
                                             for k in (1, 3, 7)}
        # ---- known dependence (synthetic, uses the target)
        m = ctx.prob["m"][:, 1] & (ctx.block >= 0)
        r = np.where(m, ctx.prob["y"][:, 1] - Fz[:, 1], 0.0)
        sd = float(np.std(r[m]))
        dep = {}
        for k in (0.5, 1, 2, 4, 8, 16, 32):
            x = r + k * sd * rng.normal(size=ctx.n)
            x[~m] = rng.normal(size=int((~m).sum())) * sd
            dep[str(k)] = _score(x, g, h, ctx, bl, pcfg)
        o["known_dependence_noise_factor"] = dep
        o["known_dependence_monotone"] = bool(all(dep[a]["score"] >= dep[b]["score"] for a, b in
                                                  zip(list(dep)[:-1], list(dep)[1:])))
        # ---- interaction (a): the relation flips with a balanced context (reference side flat vs in position;
        # an independent BASE column): global stump vs side-stratified variant vs the unflipped 'oracle' column
        side = ctx.dev["state_side"]
        base = r + 2.0 * sd * rng.normal(size=ctx.n)
        inter = {"oracle_unflipped": _score(base, g, h, ctx, bl, pcfg)}
        ctxs = {"side_flat_vs_position": side != 0,
                "base_" + names[8]: np.nan_to_num(X[:, 8]) > np.nanmedian(X[:, 8])}
        for nm, cmask in ctxs.items():
            mm = ctx.block >= 1
            inter[nm] = {"context_share_true": float(cmask[mm].mean()),
                         "flipped": _score(np.where(cmask, base, -base), g, h, ctx, bl, pcfg)}
        o["interaction_flip"] = inter
        # (b) XOR of two columns
        u = rng.uniform(size=ctx.n)
        sig = (r > 0) ^ (u > 0.5)
        x2 = sig.astype(float) + 0.3 * rng.normal(size=ctx.n)
        comb = ((x2 > 0.5) ^ (u > 0.5)).astype(float)
        o["interaction_xor"] = {"u_alone": _score(u, g, h, ctx, bl, pcfg), "x2_alone": _score(x2, g, h, ctx, bl, pcfg),
                                "combined_oracle": _score(comb + 0.01 * rng.normal(size=ctx.n), g, h, ctx, bl, pcfg)}
        o["interaction_xor"]["captured_fraction_x2_alone"] = (
            o["interaction_xor"]["x2_alone"]["score"] / o["interaction_xor"]["combined_oracle"]["score"]
            if o["interaction_xor"]["combined_oracle"]["score"] > 0 else None)
        # ---- numerics
        x = r + 4 * sd * np.random.default_rng(5).normal(size=ctx.n)
        s64 = _score(x, g, h, ctx, bl, pcfg)["score"]
        o["numerics"] = {"repeat_identical": bool(s64 == _score(x, g, h, ctx, bl, pcfg)["score"]),
                         "float32_column_abs_diff": float(abs(s64 - _score(x.astype(np.float32), g, h, ctx, bl, pcfg)["score"])),
                         "score64": s64,
                         "bins32_score": _score(x, g, h, ctx, bl, dict(pcfg, bins=32))["score"]}
        o["bins32"] = {"noise_iid": _q([_score(rng.normal(size=ctx.n), g, h, ctx, bl, dict(pcfg, bins=32))["score"]
                                        for _ in range(n_noise // 4)]),
                       "known_dependence_4": _score(r + 4 * sd * np.random.default_rng(7).normal(size=ctx.n), g, h, ctx, bl,
                                                    dict(pcfg, bins=32))["score"],
                       "known_dependence_4_bins64": _score(r + 4 * sd * np.random.default_rng(7).normal(size=ctx.n), g, h,
                                                           ctx, bl, pcfg)["score"]}
        out[kind] = o
    res["controls"] = out
    res["seconds"] = time.perf_counter() - t0
    atomic_write_json(res, data.ROOT / cfg["output"]["root"] / f"controls_{oracle}.json")
    return res


if __name__ == "__main__":
    import sys
    c = registry.config()
    for o in (sys.argv[1:] or c["data"]["oracles_trial"]):
        r = run(o, c)
        print(o, json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("redundancy",)} for k, v in r["controls"].items()},
                            default=str)[:6000])
