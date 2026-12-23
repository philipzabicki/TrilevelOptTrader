"""All-pairs ES checkpoint & threshold selection benchmark on saved meta9 runs.

Reuses the saved Stage-1 v2 feature selections (`selection/rounds.json`) of `trilevel_meta_v9`, retrains the
Student per fold with the exact `meta9` / `rp-2.2` pipeline, and replays ALL `(checkpoint, theta)` pairs on BOTH
the 2-week ES window and the 1-month validation window. Saves compact compressed NPZ + JSON per `(trial, seed)`
under `.cache/es_rule_bench/` so any principled ES selection rule can be evaluated in seconds without retraining.

Usage (from `.worktrees/rl-hyperliquid-env/.venv-rl/Scripts/python.exe` with PYTHONPATH=.cache/pylib;src):
    python scripts/bench_es_rules.py --only t46:53
    python scripts/bench_es_rules.py --panel final7
    python scripts/bench_es_rules.py --panel indep10
    python scripts/bench_es_rules.py --eval
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.stats import norm, spearmanr, t as student_t

from hlhist.array_cache import write_npz
from trilevel_v1.extopt import common as C, meta5 as M, meta5_pnl_measures as PM, meta6 as B, meta9, run as R

OUT_ROOT = C.ROOT / ".cache" / "es_rule_bench"

PANEL_FINAL7: list[tuple[str, list[int]]] = [
    ("t46", [49, 50, 51, 52, 53, 54, 55]),
    ("t61", [49, 50, 51, 52, 53, 54, 55]),
    ("t69", [49, 50, 51, 52, 53, 54, 55]),
    ("t105", [49, 50, 51, 52, 53, 54, 55]),
    ("t29", [49, 50, 51, 52, 53, 54, 55]),
    ("t60", [49, 50, 53, 54, 55]),
    ("t04", [49, 50, 51, 52, 53, 54, 55]),
]

PANEL_INDEP10: list[tuple[str, list[int]]] = [
    ("t09", [49, 50]),   # meta8/t187 (HoF v2)
    ("t16", [49, 50]),   # random GP #4
    ("t02", [49, 50]),   # HoF v2/t19
    ("t03", [49, 50]),   # HoF v3/t24
    ("t10", [49, 50]),   # random 4/4+
    ("t34", [49, 50]),   # random 4/4+
    ("t37", [49, 50]),   # TPE 4/4+
    ("t123", [49, 50]),  # TPE high-f
    ("t142", [49, 50]),  # TPE high-f
    ("t00", [49, 50]),   # HoF v1.1/t06
]


def _block_se(ce: np.ndarray, block: int = 60) -> float:
    """Hourly block standard error of minute cross-entropy (accounts for short-range autocorrelation)."""
    n = len(ce) // block
    if n < 2:
        return float(ce.std(ddof=1) / math.sqrt(max(len(ce), 1))) if len(ce) > 1 else 0.0
    means = ce[: n * block].reshape(n, block).mean(axis=1)
    return float(means.std(ddof=1) / math.sqrt(n))


def collect(jobs: list[tuple[str, int]], threads: int = 12, device: str = "cuda") -> None:
    import torch
    from trilevel_v1.extopt import market5, teacher as T
    from trilevel_v1.featgen import rp_norm
    from trilevel_v1.rl import env as E, ppo_n155 as PB

    C.high_qos()
    B.keep_awake()
    meta9.configure()
    cfg = B.config()
    rules = B.pnl_rules()
    thetas = rules["theta_grid"]
    led = R.load_ledger(cfg)
    by = {t["name"]: t for t in led["trials"]}

    # Pre-load shared read-only market structures ONCE (main thread before worker pool)
    t_init = time.perf_counter()
    grid = market5.Grid()
    data = M.ExtDev5(cfg)
    gc = M.generator_config(cfg)
    MP = B.pnl_engine()
    MP.feature_rows()
    folds_cal = B.calendar(cfg)["folds"]
    ev_by_fold = {}
    for f in folds_cal:
        k = int(f["fold"])
        fb = next(x for x in PB.folds() if x["id"] == k)
        ev_by_fold[k] = {kk: PB.segment(v) for kk, v in PB.eval_periods(fb).items()}
        for seg in ev_by_fold[k].values():
            E.make_market(seg["name"])
    print(f"Shared market/grid loaded in {time.perf_counter() - t_init:.1f}s; jobs={len(jobs)}", flush=True)

    def _replay_and_save(out_dir: Path, k: int, ev: dict, P: list[np.ndarray], rows0: int,
                         ckpt_stats: list[dict], st_stop: str, scaler_sha: str, st_hist: list[dict],
                         orig_f: dict):
        t2 = time.perf_counter()
        pairs = np.array([[i, th] for i in range(len(P)) for th in thetas], np.float64)
        es, es_eq, es_tr = MP.replay_many(ev["es"], P, rows0, thetas, threads=threads, want_series=True)
        va, val_eq, val_tr = MP.replay_many(ev["val"], P, rows0, thetas, threads=threads, want_series=True)
        t_rp = time.perf_counter() - t2

        es_closes = np.array([x["closes"] for x in es], np.int32)
        val_closes = np.array([x["closes"] for x in va], np.int32)
        es_pnl = np.array([x["pnl_usd"] for x in es], np.float64)
        val_pnl = np.array([x["pnl_usd"] for x in va], np.float64)
        es_fees = np.array([x["fees_usd"] for x in es], np.float64)
        val_fees = np.array([x["fees_usd"] for x in va], np.float64)

        arrays = {
            "pairs": pairs,
            "es_eq": es_eq.astype(np.float32),
            "val_eq": val_eq.astype(np.float32),
            "es_trades": es_tr,
            "val_trades": val_tr,
            "es_closes": es_closes,
            "val_closes": val_closes,
            "es_pnl": es_pnl,
            "val_pnl": val_pnl,
            "es_fees": es_fees,
            "val_fees": val_fees,
        }
        if not write_npz(out_dir / f"fold{k}.npz", arrays):
            raise RuntimeError(f"failed to write {out_dir / f'fold{k}.npz'}")

        ci, _ = B.choose_pair(es_closes, es_tr, pairs, rules["min_closes"])
        orig_ci = orig_f["chosen"]["pair"] if orig_f and orig_f.get("chosen") else None
        match_ci = True if not orig_f else (ci == orig_ci)
        vt = None
        ok_f = False
        if ci is not None and val_closes[ci] >= rules["min_closes"]:
            vt = val_tr[val_tr[:, 0] == ci, 4] if len(val_tr) else np.zeros(0)
            ok_f = True
        pnl_diff = None
        if ci is not None and orig_f and orig_f.get("val"):
            pnl_diff = float(val_pnl[ci] - orig_f["val"]["pnl_usd"])
        fmeta = {
            "fold": k,
            "stop": st_stop,
            "scaler_sha": scaler_sha,
            "scaler_match": True if not orig_f else (scaler_sha == orig_f.get("scaler_sha")),
            "repro_pair_match": bool(match_ci),
            "repro_pnl_diff": pnl_diff,
            "orig_pair": orig_ci,
            "new_pair": None if ci is None else int(ci),
            "ckpts": ckpt_stats,
            "history": st_hist,
        }
        return fmeta, vt, ok_f, t_rp

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for idx, (name, seed) in enumerate(jobs, 1):
            out_dir = OUT_ROOT / f"{name}_s{seed}"
            if (out_dir / "meta.json").exists():
                print(f"[{idx}/{len(jobs)}] {name} s{seed}: cached", flush=True)
                continue
            tr = by[name]
            tid = tr["teacher_id"]
            src_dir = B.seed_dir(cfg, tid, seed)
            sel_rec = C.jread(src_dir / "selection" / "rounds.json")
            orig_res = B.seed_result(cfg, tid, seed)
            if not sel_rec or not sel_rec.get("complete") or not orig_res:
                raise RuntimeError(f"{name} s{seed}: missing saved meta9 selection or result")
            lab = T.load_labels(cfg, tid, M.SLOT)
            q = lab["q"]

            t0 = time.perf_counter()
            ctx = B.SelectionContext(cfg, grid, data, tid, q, lab["manifest"]["key"], 1, gc, log=lambda *a: None)
            X, names = rp_norm.base_plus_v2(ctx, sel_rec["accepted"])
            t_feat = time.perf_counter() - t0

            out_dir.mkdir(parents=True, exist_ok=True)
            fold_meta = []
            vts_check = []
            ok_check = True
            t_tr_sum, t_rp_sum = 0.0, 0.0
            pending = None

            def _drain(fut):
                nonlocal ok_check, t_rp_sum
                fm, vt, ok_f, trp = fut.result()
                fold_meta.append(fm)
                t_rp_sum += trp
                if ok_f and vt is not None:
                    vts_check.append(vt)
                else:
                    ok_check = False

            for f in folds_cal:
                k = int(f["fold"])
                t1 = time.perf_counter()
                st = B.train_fold_all(cfg, grid, data, X, names, q, f, int(seed), torch.device(device))
                t_tr_sum += time.perf_counter() - t1

                es_rows_abs = M._score_rows(grid, data, st["e0"], st["v0"], len(q))
                val_rows_abs = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
                es_rel = es_rows_abs - st["rows0"]
                val_rel = val_rows_abs - st["rows0"]
                es_q = q[es_rows_abs]
                val_q = q[val_rows_abs]
                ckpt_stats = []
                for c_idx, ck in enumerate(st["checkpoints"]):
                    ce_es_vec = M._soft_ce(ck["scores"][es_rel], es_q)
                    ce_val_vec = M._soft_ce(ck["scores"][val_rel], val_q)
                    ckpt_stats.append({
                        "ci": c_idx,
                        "checkpoint": ck["checkpoint"],
                        "step": int(ck["step"]),
                        "es_ce": float(ce_es_vec.mean()),
                        "es_ce_block_se": _block_se(ce_es_vec, 60),
                        "val_ce": float(ce_val_vec.mean()),
                        "val_rows": int(len(ce_val_vec)),
                    })

                P = [MP.probs(c["scores"]) for c in st["checkpoints"]]
                if pending is not None:
                    _drain(pending)
                orig_f = orig_res["folds"][k - 1] if (k - 1) < len(orig_res["folds"]) else None
                pending = pool.submit(
                    _replay_and_save, out_dir, k, ev_by_fold[k], P, st["rows0"],
                    ckpt_stats, st["stop"], st["scaler_sha"], st["history"], orig_f,
                )
            if pending is not None:
                _drain(pending)

            repro_val = B.pooled_sqn(vts_check) if ok_check else None
            orig_val = orig_res.get("value") if orig_res.get("admissible") else None
            sqn_diff = None if (repro_val is None or orig_val is None) else float(repro_val - orig_val)
            meta = {
                "name": name,
                "teacher_id": tid,
                "seed": int(seed),
                "params": tr["params"],
                "n_cols": int(X.shape[1]),
                "orig_admissible": bool(orig_res.get("admissible")),
                "orig_value": orig_val,
                "repro_admissible": bool(ok_check and repro_val is not None),
                "repro_value": repro_val,
                "repro_sqn_diff": sqn_diff,
                "folds": fold_meta,
                "timing": {"feat_s": round(t_feat, 1), "train_s": round(t_tr_sum, 1), "replay_s": round(t_rp_sum, 1),
                           "total_s": round(time.perf_counter() - t0, 1)},
            }
            C.jwrite(meta, out_dir / "meta.json")
            m_str = "EXACT" if all(f["repro_pair_match"] for f in fold_meta) and (sqn_diff is None or abs(sqn_diff) < 1e-4) else f"DIFF(sqn={sqn_diff})"
            print(f"[{idx}/{len(jobs)}] {name} s{seed}: {meta['timing']['total_s']:.1f}s (feat={t_feat:.1f} tr={t_tr_sum:.1f} rp={t_rp_sum:.1f}) | repro={m_str} | orig={orig_val} new={repro_val}", flush=True)


# ------------------------------------------------------------------------------------------------ rule evaluation
def _hourly(eq: np.ndarray) -> np.ndarray:
    return np.diff(np.log(np.maximum(eq.astype(np.float64), 1e-6)))


def _score_pair(metric: str, i: int, z: dict) -> float:
    tr = PM.trades_of_pair(z["es_trades"], i)
    h = _hourly(z["es_eq"][i])
    if metric == "es_sqn":
        return PM.m_trade_t(tr)
    if metric == "closed_sqn":
        es_tr = z["es_trades"]
        ctr = es_tr[(es_tr[:, 0] == i) & (es_tr[:, 5] > 0.5), 4] if len(es_tr) else np.zeros(0)
        return PM.m_trade_t(ctr)
    if metric == "closed_z_exact":
        es_tr = z["es_trades"]
        ctr = es_tr[(es_tr[:, 0] == i) & (es_tr[:, 5] > 0.5), 4] if len(es_tr) else np.zeros(0)
        if len(ctr) < 2:
            return float("nan")
        r = np.log1p(np.maximum(ctr, -0.999999))
        s = r.std(ddof=1)
        if s <= 0:
            return float("nan")
        tstat = float(r.mean() / s * math.sqrt(len(r)))
        p_one = float(student_t.sf(tstat, df=len(r) - 1))
        return float(norm.isf(max(min(p_one, 1.0 - 1e-15), 1e-15)))
    if metric == "z_exact":
        if len(tr) < 2:
            return float("nan")
        r = np.log1p(np.maximum(tr, -0.999999))
        s = r.std(ddof=1)
        if s <= 0:
            return float("nan")
        tstat = float(r.mean() / s * math.sqrt(len(r)))
        p_one = float(student_t.sf(tstat, df=len(r) - 1))
        return float(norm.isf(max(min(p_one, 1.0 - 1e-15), 1e-15)))
    if metric == "log_growth":
        return PM.m_logret(h, tr)
    if metric == "sharpe_h":
        return PM.m_sharpe(h, tr)
    if metric == "sortino_h":
        return PM.m_sortino(h, tr)
    if metric == "calmar_h":
        eq = np.maximum(z["es_eq"][i].astype(np.float64), 1e-6)
        ret = float(math.log(eq[-1] / eq[0]))
        peak = np.maximum.accumulate(eq)
        dd = float(np.max(1.0 - eq / peak))
        return ret / max(dd, 0.005)
    if metric == "no_best_trade":
        return PM.m_no_best(tr)
    if metric == "trade_sharpe":
        return PM.m_trade_sharpe(tr)
    if metric == "daily_sharpe":
        eq = np.maximum(z["es_eq"][i].astype(np.float64), 1e-6)
        d = eq[::24]
        if len(d) < 3:
            return float("nan")
        r = np.diff(np.log(d))
        s = r.std(ddof=1)
        return float(r.mean() / s * math.sqrt(365.0)) if s > 0 else float("nan")
    if metric == "nw_sharpe_h":
        # Newey-West autocorrelation-consistent variance with lag L=6h (Bartlett weights)
        n = len(h)
        if n < 24:
            return float("nan")
        mu = float(h.mean())
        x = h - mu
        g0 = float(np.dot(x, x) / n)
        L = 6
        var = g0
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            gl = float(np.dot(x[lag:], x[:-lag]) / n)
            var += 2.0 * w * gl
        return float(mu / math.sqrt(var) * math.sqrt(24 * 365)) if var > 0 else float("nan")
    if metric == "lcb_sharpe_h":
        # Lower 1-SE confidence bound on hourly Sharpe (Lo 2002 approx SE = sqrt((1 + 0.5*sr^2)/T))
        s = h.std(ddof=1)
        if s <= 0 or len(h) < 24:
            return float("nan")
        sr = float(h.mean() / s)
        se = math.sqrt((1.0 + 0.5 * sr * sr) / len(h))
        return (sr - se) * math.sqrt(24 * 365)
    raise ValueError(metric)


def _allowed_ckpts(ckpt_rule: str, fmeta: dict) -> set[int]:
    ckpts = fmeta["ckpts"]
    ces = np.array([c["es_ce"] for c in ckpts], np.float64)
    ses = np.array([c["es_ce_block_se"] for c in ckpts], np.float64)
    best = int(np.argmin(ces))
    if ckpt_rule == "all":
        return set(range(len(ckpts)))
    if ckpt_rule == "min_ce":
        return {best}
    if ckpt_rule == "no_patience":
        return set(range(best + 1))
    if ckpt_rule == "ce_1se":
        # Breiman 1-SE rule: any checkpoint within 1 hourly-block SE of the minimum ES CE
        thresh = ces[best] + ses[best]
        return {i for i in range(len(ckpts)) if ces[i] <= thresh}
    if ckpt_rule == "ce_1se_pre":
        # 1-SE rule restricted to ci <= best (never post-minimum overfitting checkpoints)
        thresh = ces[best] + ses[best]
        return {i for i in range(best + 1) if ces[i] <= thresh}
    if ckpt_rule == "top2_ce":
        order = np.argsort(ces)[:2]
        return set(int(x) for x in order)
    raise ValueError(ckpt_rule)


def _select_pair(ckpt_rule: str, metric: str, min_es_cl: int, smooth_theta: bool, fmeta: dict, z: dict) -> int | None:
    allowed = _allowed_ckpts(ckpt_rule, fmeta)
    pairs = z["pairs"]
    es_cl = z["es_closes"]
    n_pairs = len(pairs)
    raw_scores = np.full(n_pairs, np.nan, np.float64)
    valid = np.zeros(n_pairs, bool)
    for i in range(n_pairs):
        ci = int(pairs[i, 0])
        if ci not in allowed or int(es_cl[i]) < min_es_cl:
            continue
        v = _score_pair(metric, i, z)
        if np.isfinite(v):
            raw_scores[i] = v
            valid[i] = True

    if not valid.any():
        return None

    scores = raw_scores.copy()
    if smooth_theta:
        # 3-point plateau average over adjacent thetas (same checkpoint) — only among finite neighbors
        n_th = len(np.unique(pairs[:, 1]))
        for i in range(n_pairs):
            if not valid[i]:
                continue
            ci, ti = divmod(i, n_th)
            nbrs = [ci * n_th + k for k in (ti - 1, ti, ti + 1) if 0 <= k < n_th]
            vals = [raw_scores[j] for j in nbrs if np.isfinite(raw_scores[j])]
            # Require at least 2 neighbors (edge or interior) or average available
            scores[i] = float(np.mean(vals))

    best, bkey = None, None
    for i in range(n_pairs):
        if not valid[i] or not np.isfinite(scores[i]):
            continue
        key = (float(scores[i]), -float(pairs[i, 0]), -float(pairs[i, 1]))
        if bkey is None or key > bkey:
            best, bkey = i, key
    return best


def eval_all(panel_name: str, jobs: list[tuple[str, int]]) -> None:
    loaded = []
    for name, seed in jobs:
        d = OUT_ROOT / f"{name}_s{seed}"
        if not (d / "meta.json").exists():
            continue
        meta = C.jread(d / "meta.json")
        folds = []
        for k in (1, 2, 3):
            with np.load(d / f"fold{k}.npz", allow_pickle=False) as arr:
                folds.append({kk: arr[kk] for kk in arr.files})
        loaded.append((meta, folds))
    if not loaded:
        print(f"No cached runs for panel {panel_name}")
        return

    rules_to_test = [
        # Baseline
        ("current (all + es_sqn + cl>=1)",          "all",        "es_sqn",        1, False),
        # Pure checkpoint fix (same metric)
        ("no_patience + es_sqn + cl>=1",            "no_patience","es_sqn",        1, False),
        ("ce_1se + es_sqn + cl>=1",                 "ce_1se",     "es_sqn",        1, False),
        ("min_ce + es_sqn + cl>=1",                 "min_ce",     "es_sqn",        1, False),
        # Pure statistical fix for df=1 (z_exact, closed_only) or min_cl>=2
        ("all + closed_sqn + cl>=1",                "all",        "closed_sqn",    1, False),
        ("all + closed_z_exact + cl>=1",            "all",        "closed_z_exact",1, False),
        ("min_ce + closed_sqn + cl>=1",             "min_ce",     "closed_sqn",    1, False),
        ("min_ce + closed_z_exact + cl>=1",         "min_ce",     "closed_z_exact",1, False),
        ("all + z_exact + cl>=1",                   "all",        "z_exact",       1, False),
        ("min_ce + z_exact + cl>=1",                "min_ce",     "z_exact",       1, False),
        ("min_ce + es_sqn + cl>=2",                 "min_ce",     "es_sqn",        2, False),
        ("min_ce + z_exact + cl>=2",                "min_ce",     "z_exact",       2, False),
        # Fixed-time / non-sqrt(N) metrics at min_ce
        ("min_ce + log_growth + cl>=1",             "min_ce",     "log_growth",    1, False),
        ("min_ce + log_growth + cl>=2",             "min_ce",     "log_growth",    2, False),
        ("min_ce + sharpe_h + cl>=1",               "min_ce",     "sharpe_h",      1, False),
        ("min_ce + sharpe_h + cl>=2",               "min_ce",     "sharpe_h",      2, False),
        ("min_ce + sortino_h + cl>=2",              "min_ce",     "sortino_h",     2, False),
        ("min_ce + calmar_h + cl>=2",               "min_ce",     "calmar_h",      2, False),
        ("min_ce + nw_sharpe_h + cl>=2",            "min_ce",     "nw_sharpe_h",   2, False),
        ("min_ce + daily_sharpe + cl>=2",           "min_ce",     "daily_sharpe",  2, False),
        ("min_ce + lcb_sharpe_h + cl>=2",           "min_ce",     "lcb_sharpe_h",  2, False),
        ("min_ce + no_best_trade + cl>=1",          "min_ce",     "no_best_trade", 1, False),
        ("min_ce + no_best_trade + cl>=2",          "min_ce",     "no_best_trade", 2, False),
        ("min_ce + trade_sharpe + cl>=2",           "min_ce",     "trade_sharpe",  2, False),
        # Plateau-smoothed theta at min_ce
        ("min_ce + sharpe_h (smooth th) + cl>=2",   "min_ce",     "sharpe_h",      2, True),
        ("min_ce + log_growth (smooth th) + cl>=2", "min_ce",     "log_growth",    2, True),
        ("min_ce + no_best (smooth th) + cl>=2",    "min_ce",     "no_best_trade", 2, True),
        ("min_ce + z_exact (smooth th) + cl>=2",    "min_ce",     "z_exact",       2, True),
        # 1-SE checkpoint neighborhood + best fixed-time metrics
        ("ce_1se + sharpe_h + cl>=1",               "ce_1se",     "sharpe_h",      1, False),
        ("ce_1se + sharpe_h + cl>=2",               "ce_1se",     "sharpe_h",      2, False),
        ("ce_1se + sortino_h + cl>=2",              "ce_1se",     "sortino_h",     2, False),
        ("ce_1se + nw_sharpe_h + cl>=2",            "ce_1se",     "nw_sharpe_h",   2, False),
        ("ce_1se + lcb_sharpe_h + cl>=2",           "ce_1se",     "lcb_sharpe_h",  2, False),
        ("ce_1se + log_growth + cl>=1",             "ce_1se",     "log_growth",    1, False),
        ("ce_1se + log_growth + cl>=2",             "ce_1se",     "log_growth",    2, False),
        ("ce_1se + sharpe_h (smooth th) + cl>=2",   "ce_1se",     "sharpe_h",      2, True),
        ("ce_1se + log_growth (smooth th) + cl>=2", "ce_1se",     "log_growth",    2, True),
        ("ce_1se + no_best_trade + cl>=2",          "ce_1se",     "no_best_trade", 2, False),
        ("ce_1se_pre + sharpe_h + cl>=2",           "ce_1se_pre", "sharpe_h",      2, False),
        ("ce_1se_pre + log_growth + cl>=2",         "ce_1se_pre", "log_growth",    2, False),
        ("ce_1se_pre + no_best_trade + cl>=2",      "ce_1se_pre", "no_best_trade", 2, False),
        ("all + sharpe_h + cl>=1",                  "all",        "sharpe_h",      1, False),
        ("all + sharpe_h + cl>=2",                  "all",        "sharpe_h",      2, False),
        ("all + sortino_h + cl>=2",                 "all",        "sortino_h",     2, False),
        ("all + nw_sharpe_h + cl>=2",               "all",        "nw_sharpe_h",   2, False),
        ("all + lcb_sharpe_h + cl>=2",              "all",        "lcb_sharpe_h",  2, False),
        ("all + log_growth + cl>=1",                "all",        "log_growth",    1, False),
        ("all + log_growth + cl>=2",                "all",        "log_growth",    2, False),
        ("all + sharpe_h (smooth th) + cl>=2",      "all",        "sharpe_h",      2, True),
        ("all + log_growth (smooth th) + cl>=2",    "all",        "log_growth",    2, True),
        ("all + no_best_trade + cl>=2",             "all",        "no_best_trade", 2, False),
        ("no_patience + sharpe_h + cl>=2",          "no_patience","sharpe_h",      2, False),
        ("no_patience + sortino_h + cl>=2",         "no_patience","sortino_h",     2, False),
        ("no_patience + log_growth + cl>=2",        "no_patience","log_growth",    2, False),
        ("no_patience + sharpe_h (smooth th)+cl>=2","no_patience","sharpe_h",      2, True),
        ("no_patience + no_best_trade + cl>=2",     "no_patience","no_best_trade", 2, False),
    ]

    print(f"\n==================== PANEL: {panel_name} (n={len(loaded)} runs) ====================")
    print(f"{'Rule':<41} | {'Adm':>5} | {'MeanSQN':>7} {'MedSQN':>7} | {'PnL/m':>6} | {'ValCE':>5} | {'seedSD':>6} | {'Sp49-55':>7} | {'Top2Fr':>6}")
    print("-" * 116)
    for label, ck_rule, metric, min_cl, sm_th in rules_to_test:
        sqns, pnls, vces = [], [], []
        by_trial: dict[str, dict[int, float | None]] = {}
        n_adm = 0
        for meta, folds in loaded:
            vts = []
            ok = True
            r_pnls, r_ces = [], []
            for fmeta, z in zip(meta["folds"], folds):
                ci = _select_pair(ck_rule, metric, min_cl, sm_th, fmeta, z)
                if ci is None or int(z["val_closes"][ci]) < 1:
                    ok = False
                    break
                vt = PM.trades_of_pair(z["val_trades"], ci)
                vts.append(vt)
                r_pnls.append(float(z["val_pnl"][ci]))
                ck_i = int(z["pairs"][ci, 0])
                r_ces.append(float(fmeta["ckpts"][ck_i]["val_ce"]))
            val = B.pooled_sqn(vts) if ok else None
            if val is not None:
                n_adm += 1
                sqns.append(val)
                pnls.append(float(np.mean(r_pnls)))
                vces.append(float(np.mean(r_ces)))
            by_trial.setdefault(meta["name"], {})[meta["seed"]] = val

        # Within-trial seed SD
        num, dof = 0.0, 0
        for sdict in by_trial.values():
            vs = [v for v in sdict.values() if v is not None]
            if len(vs) >= 2:
                a = np.asarray(vs, float)
                num += float(((a - a.mean()) ** 2).sum())
                dof += len(a) - 1
        seed_sd = math.sqrt(num / dof) if dof else float("nan")

        # Cross-seed Spearman (49-52 vs 53-55) when available
        sp_str = "   —   "
        top2_str = "   —  "
        lad_means, fr_means, tnames = [], [], []
        for tname, sdict in sorted(by_trial.items()):
            lad = [sdict[s] for s in (49, 50, 51, 52) if s in sdict]
            fr = [sdict[s] for s in (53, 54, 55) if s in sdict]
            if lad and fr:
                lm = -1.0 if any(v is None for v in lad) else float(np.mean(lad))
                fm = -1.0 if any(v is None for v in fr) else float(np.mean(fr))
                lad_means.append(lm)
                fr_means.append(fm)
                tnames.append(tname)
        if len(lad_means) >= 5:
            sp = float(spearmanr(lad_means, fr_means)[0])
            sp_str = f"{sp:+7.3f}" if math.isfinite(sp) else "   nan "
            order = np.argsort(lad_means)[::-1]
            top2_fr = float(np.mean([fr_means[i] for i in order[:2]]))
            top2_str = f"{top2_fr:+6.3f}"

        msqn = float(np.mean(sqns)) if sqns else float("nan")
        medsqn = float(np.median(sqns)) if sqns else float("nan")
        mpnl = float(np.mean(pnls)) if pnls else float("nan")
        mvce = float(np.mean(vces)) if vces else float("nan")
        print(f"{label:<41} | {n_adm:2d}/{len(loaded):<2d} | {msqn:+7.3f} {medsqn:+7.3f} | {mpnl:+6.1f} | {mvce:5.3f} | {seed_sd:6.3f} | {sp_str} | {top2_str}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="Single job as NAME:SEED (e.g. t46:53) for verification")
    ap.add_argument("--panel", choices=["final7", "indep10", "all"], help="Collect all-pairs data for panel")
    ap.add_argument("--eval", action="store_true", help="Evaluate all candidate ES rules on cached panels")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    if args.only:
        name, s = args.only.split(":")
        collect([(name, int(s))], threads=args.threads)
    if args.panel:
        jobs = []
        if args.panel in ("final7", "all"):
            jobs += [(n, s) for n, ss in PANEL_FINAL7 for s in ss]
        if args.panel in ("indep10", "all"):
            jobs += [(n, s) for n, ss in PANEL_INDEP10 for s in ss]
        collect(jobs, threads=args.threads)
    if args.eval:
        eval_all("final7", [(n, s) for n, ss in PANEL_FINAL7 for s in ss])
        eval_all("indep10", [(n, s) for n, ss in PANEL_INDEP10 for s in ss])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
