"""Feature selector bake-off (docs/feature_selector_bakeoff_plan.md): alternative selectors built on the unchanged v5
engine (metric5.Stage / gbdt5 / select5.run_study). Nothing here changes the production selector: the v5 modules are
only imported, never patched, so select5.module_hash() and every saved study plan stay valid.

Selectors (configs/feature_selector_bakeoff_v1.json):
  greedy       the v5 sequence (fixed generator order, one TPE study per generator on the current BASE+) with its own
               reference / correction capacity and an optional noise gate on the study winner;
  pool_shadow  order free: every generator's study runs against BASE25 only and keeps its top k configurations;
               the pooled configurations and one day-permuted shadow copy of each enter one joint GBDT; a configuration
               stays when its grouped permutation loss beats the best shadow in enough repeats; one pruning refit.

Noise gate: the winner's columns permuted in whole days on the supervised range (distribution and intraday structure
kept, link to the labels broken) are scored n_draws times with the same Stage; the winner is accepted only when its
score is above the given quantile of those null scores (and above 0, as before)."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import gbdt5, metric5

BAKEOFF_VERSION = "selbake-1.0"
DAY = 1440


# ------------------------------------------------------------------------------------------------ helpers
def rng_of(material: dict) -> np.random.Generator:
    h = hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4)]))


def day_permutation(n: int, start: int, material: dict, chunk: int = DAY) -> np.ndarray:
    """Row index of a null copy: rows < start unchanged; [start, start + m * chunk) cut into whole chunks whose order
    is permuted; the trailing partial chunk stays in place. Z_null = Z[perm]."""
    perm = np.arange(n, dtype=np.int64)
    m = (n - int(start)) // int(chunk)
    if m < 2:
        raise ValueError("fewer than two whole chunks to permute")
    order = rng_of(dict(material, rule="selbake-day-perm-1.0", n=int(n), start=int(start), chunk=int(chunk))).permutation(m)
    src = (int(start) + order[:, None] * int(chunk) + np.arange(int(chunk))[None, :]).ravel()
    perm[int(start):int(start) + m * int(chunk)] = src
    return perm


def v5_cfg(base: dict, reference: dict | None, correction: dict | None) -> dict:
    c = copy.deepcopy(base)
    if reference:
        c["reference"] = dict(c["reference"], **reference)
    if correction:
        c["correction"] = dict(c["correction"], **correction)
    return c


def null_scores(stage: metric5.Stage, Z: np.ndarray, start: int, n_draws: int, material: dict,
                chunk: int = DAY, pool=None) -> list[float]:
    """Scores of n_draws day-permuted copies of Z on the same Stage (shifts already set)."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    perms = [day_permutation(Z.shape[0], start, dict(material, draw=d), chunk) for d in range(int(n_draws))]

    def one(p):
        r = stage.evaluate(np.ascontiguousarray(Z[p]))
        return float(r["score"]) if r.get("score") is not None else float("nan")
    if pool is None:
        return [one(p) for p in perms]
    return list(pool.map(one, perms))


def gate_decision(score: float, nulls: list[float], quantile: float) -> dict:
    """Accept when score > 0 and score > the quantile of the finite null scores (numpy 'linear')."""
    fin = np.asarray([x for x in nulls if np.isfinite(x)], np.float64)
    if fin.size == 0:
        return {"pass": False, "reason": "no finite null score", "threshold": None}
    thr = float(np.quantile(fin, float(quantile)))
    ok = bool(score > 0.0 and score > thr)
    return {"pass": ok, "threshold": thr, "null_max": float(fin.max()), "null_mean": float(fin.mean()),
            "n_null": int(fin.size), "reason": "score above the null threshold" if ok else "score not above the "
            "null threshold"}


# ------------------------------------------------------------------------------------------------ joint model
def _bin_matrix(M: np.ndarray, tr: np.ndarray, rows: list[np.ndarray], bins: int) -> list[np.ndarray]:
    """Column-major codes KT[col, row] for every row set in `rows`, edges from the train rows tr."""
    k = M.shape[1]
    outs = [np.empty((len(r), k), np.uint8) for r in rows]
    for j in range(k):
        e = gbdt5.column_edges(np.ascontiguousarray(M[tr, j]), bins)
        for r, o in zip(rows, outs):
            gbdt5.codes(np.ascontiguousarray(M[r, j]), e, bins, o, j)
    return [np.ascontiguousarray(o.T) for o in outs]


def grouped_permutation_loss(q: np.ndarray, folds: list[dict], M: np.ndarray, groups: list[list[int]],
                             params: dict, material: dict) -> dict:
    """One joint softmax-CE GBDT (gbdt5.f0_fit, params like the v5 reference) per fold on all columns of M; for each
    group the relative rise of the summed validation CE when the group's columns are permuted jointly over the
    validation rows (no refit). Returns {"L": base loss, "imp": [per group], "fit_s": seconds}."""
    bins = int(params["bins"])
    L0, Lg = 0.0, np.zeros(len(groups))
    t0 = time.perf_counter()
    for f in folds:
        tr, va = f["train"], f["val"]
        KTtr, KTv = _bin_matrix(M, tr, [tr, va], bins)
        qtr, qv = np.ascontiguousarray(q[tr]), np.ascontiguousarray(q[va])
        init = gbdt5.init_logits(qtr, float(params.get("init_pseudocount", 0.5)))
        mdl = gbdt5.f0_fit(KTtr, qtr, init, params)
        base = float(gbdt5.ce_sum(gbdt5.f0_predict(mdl, KTv), qv))
        L0 += base
        rng = rng_of(dict(material, fold=int(f["fold"])))
        for gi, cols in enumerate(groups):
            p = rng.permutation(len(va))
            K2 = KTv.copy()
            K2[cols] = KTv[cols][:, p]
            Lg[gi] += float(gbdt5.ce_sum(gbdt5.f0_predict(mdl, K2), qv)) - base
    imp = (Lg / L0).tolist() if L0 > 0 else [float("nan")] * len(groups)
    return {"L": L0, "imp": imp, "fit_s": time.perf_counter() - t0}


def shadow_selection(q: np.ndarray, folds_of_repeat, X: np.ndarray, cands: list[dict], params: dict, repeats: int,
                     need: int, start: int, material: dict, chunk: int = DAY, shadows: int = 1, log=print) -> dict:
    """Pool + shadows. cands: [{"name", "Z" (n, kz) full grid}]. folds_of_repeat(r) -> the inner folds of repeat r
    (different sample seeds). Every candidate gets `shadows` independent day-permuted copies per repeat. A candidate is
    kept when its importance beats the best shadow importance in >= need of `repeats` repeats; then one refit on
    X + kept and a drop of kept groups with importance <= 0."""
    kx = X.shape[1]
    hits = np.zeros(len(cands), np.int64)
    rec = []
    for r in range(int(repeats)):
        blocks, groups, sh_groups = [X], [], []
        col = kx
        for c in cands:
            kz = c["Z"].shape[1]
            blocks.append(c["Z"])
            groups.append(list(range(col, col + kz)))
            col += kz
        for i, c in enumerate(cands):
            for s in range(int(shadows)):
                p = day_permutation(c["Z"].shape[0], start, dict(material, repeat=r, cand=c["name"], shadow=s), chunk)
                blocks.append(c["Z"][p])
                sh_groups.append(list(range(col, col + c["Z"].shape[1])))
                col += c["Z"].shape[1]
        M = np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)
        res = grouped_permutation_loss(q, folds_of_repeat(r), M, groups + sh_groups, params,
                                       dict(material, repeat=r, part="importance"))
        imp = np.asarray(res["imp"])
        real, sh = imp[:len(cands)], imp[len(cands):]
        best_sh = float(np.nanmax(sh)) if sh.size else 0.0
        hits += (real > best_sh).astype(np.int64)
        rec.append({"repeat": r, "imp": real.tolist(), "shadow_imp": sh.tolist(), "best_shadow": best_sh,
                    "fit_s": res["fit_s"]})
        log(f"shadow repeat {r}: best shadow {best_sh:.6f}, above it {int((real > best_sh).sum())}/{len(cands)} "
            f"({res['fit_s']:.1f}s)")
    kept = [i for i in range(len(cands)) if hits[i] >= int(need)]
    prune = None
    final = list(kept)
    if kept:
        blocks, groups, col = [X], [], kx
        for i in kept:
            kz = cands[i]["Z"].shape[1]
            blocks.append(cands[i]["Z"])
            groups.append(list(range(col, col + kz)))
            col += kz
        M = np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)
        prune = grouped_permutation_loss(q, folds_of_repeat(0), M, groups, params, dict(material, part="prune"))
        final = [i for i, v in zip(kept, prune["imp"]) if v > 0.0]
    return {"hits": hits.tolist(), "repeats": rec, "kept_after_shadow": kept, "final": final,
            "prune": None if prune is None else {"imp": prune["imp"], "fit_s": prune["fit_s"]},
            "names": [c["name"] for c in cands]}
