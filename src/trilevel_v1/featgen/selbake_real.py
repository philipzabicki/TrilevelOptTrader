"""Tests 2 and 3 of the feature selector bake-off on real data (docs/feature_selector_bakeoff_plan.md §4).

Inputs are read from the meta-study trilevel_meta_v5 (its ledger, its exact Oracle references and labels; nothing
there is written or changed): repaired BASE25 base-2.3-mc, repaired candles, the trial's soft labels over the
range without the holdout.

Selection range: rows before selection_end (2026-10-01); inner folds validate on the three months before it
(July, August, September), the same layout as the meta-study inner calendar shifted one month back, so October is
never seen by any selector. Budget per generator = the meta-study split (1 pass x 1024).

  test 2  the generator outputs (every generator, accepted ones included) are permuted in whole days over the
          supervised range with one permutation per run: any accepted configuration is a false accept.
  test 3  real generator outputs; the selection is then judged by the referee: LightGBM with a soft-label
          multiclass CE objective (separate code from the selectors) trained on all admitted rows of
          [warm-up end, 2026-09-17), early stopping on [2026-09-17, 2026-10-01), scored on October 2026; main measure
          = relative CE drop against the same referee on BASE25 alone.

    python -m trilevel_v1.featgen.selbake_real --trial t70 --selector noise_gate --seed 37 --test3
    python -m trilevel_v1.featgen.selbake_real --trial t70 --selector baseline --perm-seed 1 --test2
    python -m trilevel_v1.featgen.selbake_real --trial t70 --measure MACD
    python -m trilevel_v1.featgen.selbake_real --trial t72 --seed 37 --threshold-scan
    python -m trilevel_v1.featgen.selbake_real --summary
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from . import gen3, metric5, select5, selbake

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "feature_selector_bakeoff_v1.json"
OUT = ROOT / "data" / "results" / "featgen" / "selector_bakeoff"
VERSION = "selbake-real-1.0"


def ns(utc: str) -> int:
    return int(datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()) * 10**9


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def selector(cfg: dict, name: str) -> dict:
    s = cfg["selectors_for_real_tests"].get(name)
    if s is None:
        raise ValueError(f"selector {name!r} has no agreed settings yet (configs/feature_selector_bakeoff_v1.json "
                         "selectors_for_real_tests): the user picks them after test 1")
    return s


# ------------------------------------------------------------------------------------------------ context
class Context:
    """One meta-study trial: grid, repaired data, labels, selection prefix and inner calendar."""

    def __init__(self, trial: str, workers: int, log=print):
        from ..extopt import common as C, market5, meta5 as M, teacher as T
        self.C, self.M, self.log = C, M, log
        rc = load_config()["real"]
        self.rc = rc
        cfg = M.config()
        led = C.jread(M.directory(cfg) / "trials.json")
        if led is None:
            raise RuntimeError(f"{M.directory(cfg) / 'trials.json'} not found: the meta-study {M.PROTOCOL} results "
                               "are not on this machine")
        tr = next((t for t in led["trials"] if t["name"] == trial), None)
        if tr is None or tr.get("state") != "COMPLETE":
            raise RuntimeError(f"{trial}: not a complete trial of {M.PROTOCOL}")
        self.cfg, self.trial, self.tid = cfg, tr, tr["teacher_id"]
        self.grid, self.data, self.gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
        p = M.S.from_record(tr["params"])
        rt = M.oracle_reference(cfg, self.grid, p, compute=False)
        if rt is None:
            raise RuntimeError(f"{trial}: the study's exact Oracle reference is missing (this tool never solves)")
        cal = M.calendar(cfg)
        period = {"fold": M.SLOT, "train": [self.grid.history_ns, self.grid.holdout_ns], "train_utc": cal["oracle_utc"],
                  "valid_utc": []}
        self.labels = T.fold_labels(cfg, self.grid, p, self.tid, period, rt, C.jread(M.TARGET_CONFIG))
        self.q_full = self.labels["q"]
        self.warm = int(self.grid.warm)
        g = self.grid
        self.sel_end = g.row(ns(rc["selection_end"]))
        self.edges = [self.warm, *(g.row(ns(x)) for x in rc["inner_validation_starts"]), self.sel_end]
        self.workers = int(workers)
        self.order = select5.load_config()["flow"]["order"]
        self.budget = dict(cfg["features"]["budget_per_study"])

    def selection_dev(self):
        return self.data.prefix(self.sel_end, ns(self.rc["selection_end"]))

    def teacher(self, dev, sample_seed: int):
        from ..extopt import features as F
        cfg = copy.deepcopy(self.cfg)
        cfg["features"]["inner_cv"] = dict(cfg["features"]["inner_cv"],
                                           sample=dict(cfg["features"]["inner_cv"]["sample"], seed=int(sample_seed)))
        return F.fold_teacher(cfg, dev, self.tid, 0, self.q_full[:self.sel_end], self.warm,
                              self.labels["manifest"]["key"], edges=self.edges)

    def v5(self, sel: dict, seed: int) -> dict:
        from ..extopt import features as F
        c5 = selbake.v5_cfg(F.v5_config(self.cfg), sel.get("reference"), sel.get("correction"))
        c5["score"] = dict(c5["score"], base_seed=int(seed))
        c5["flow"] = dict(c5["flow"], optimizer=dict(c5["flow"]["optimizer"], base_seed=int(seed)))
        return c5


class PermEvaluator(select5.Evaluator):
    """select5.Evaluator whose generator outputs are taken through a fixed row permutation (test 2)."""

    def __init__(self, *a, perm=None, **k):
        super().__init__(*a, **k)
        self.perm = perm

    def _gen(self, family, params):
        Z, s = super()._gen(family, params)
        return (Z if self.perm is None else np.ascontiguousarray(Z[self.perm])), s


def gen_z(cols: dict, fam: str, params: dict, perm=None) -> np.ndarray:
    Z = np.ascontiguousarray(gen3.make(fam, params).run(cols), dtype=np.float64)
    return Z if perm is None else np.ascontiguousarray(Z[perm])


# ------------------------------------------------------------------------------------------------ selectors
def run_greedy(ctx: Context, sel: dict, seed: int, out: Path, perm=None, families=None) -> dict:
    gate_cfg = load_config()["noise_gate"]
    dev = ctx.selection_dev()
    teacher = ctx.teacher(dev, seed)
    c5 = ctx.v5(sel, seed)
    seq_path = out / "sequence.json"
    seq = json.loads(seq_path.read_text()) if seq_path.exists() else {"steps": [], "accepted": []}
    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    for a in seq["accepted"]:
        bp.append(gen_z(dev.cols, a["family"], a["params"], perm), a["columns"])
    pool = ThreadPoolExecutor(max_workers=ctx.workers)
    t_all = time.perf_counter()
    try:
        for fam in families or ctx.order:
            if any(s["generator"] == fam for s in seq["steps"]):
                continue
            t0 = time.perf_counter()
            stage = metric5.Stage(teacher, bp, bp.names, c5, cache_dir=None, x_hashes=list(bp.hashes),
                                  log=ctx.log, pool=pool)
            stage.set_shifts({"base_seed": int(seed), "generation": 1, "generator": fam})
            ev = PermEvaluator(stage, dev.cols, pool, ctx.workers, log=ctx.log, perm=perm)
            identity = {"teacher": ctx.tid, "generation": 1, "generator": fam, "base_plus_hash": stage.bp_hash,
                        "metric_key": stage.key, "bakeoff": VERSION}
            rec = select5.run_study(stage, ev, fam, identity, int(ctx.budget[fam]), out / "studies" / f"{fam}.json",
                                    c5, ctx.gc, log=ctx.log)
            d = rec["decision"]
            step = {"generator": fam, "decision_v5": d["choice"], "best_score": d.get("best_score"),
                    "study_wall_s": rec["wall_s"], "stage_prepare_s": stage.timing.get("prepare_s"),
                    "n_valid": rec.get("n_valid")}
            accept = d["choice"] == "CONFIG"
            if accept and sel.get("gate"):
                tg = time.perf_counter()
                Z = gen_z(dev.cols, fam, d["params"], perm)
                nulls = selbake.null_scores(stage, Z, ctx.warm, int(gate_cfg["null_draws"]),
                                            {"trial": ctx.tid, "seed": int(seed), "generator": fam, "key": d["key"]},
                                            int(gate_cfg["chunk_minutes"]), pool=pool)
                g = selbake.gate_decision(float(d["score"]), nulls, float(gate_cfg["quantile"]))
                step.update(gate=g, nulls=nulls, gate_s=time.perf_counter() - tg)
                accept = g["pass"]
            step["accepted"] = accept
            if accept:
                cols = gen3.column_names(fam, d["params"])
                bp.append(gen_z(dev.cols, fam, d["params"], perm), cols)
                seq["accepted"].append({"family": fam, "key": d["key"], "params": d["params"], "columns": cols,
                                        "score": d["score"]})
            step["wall_s"] = time.perf_counter() - t0
            seq["steps"].append(step)
            select5.atomic_json(seq, seq_path)
            ctx.log(f"{fam}: v5 {d['choice']} best {d.get('best_score')} -> accepted {accept} ({step['wall_s']:.0f}s)")
    finally:
        pool.shutdown()
    seq["wall_s_session"] = time.perf_counter() - t_all
    seq["complete"] = all(any(s["generator"] == f for s in seq["steps"]) for f in ctx.order)
    select5.atomic_json(seq, seq_path)
    return seq


def run_pool_shadow(ctx: Context, sel: dict, seed: int, out: Path, perm=None, families=None) -> dict:
    dev = ctx.selection_dev()
    teacher = ctx.teacher(dev, seed)
    c5 = ctx.v5(sel, seed)
    path = out / "pool.json"
    rec = json.loads(path.read_text()) if path.exists() else {"phase1": {}}
    pool = ThreadPoolExecutor(max_workers=ctx.workers)
    try:
        stage = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None, log=ctx.log, pool=pool)
        for fam in families or ctx.order:
            if fam in rec["phase1"]:
                continue
            t0 = time.perf_counter()
            stage.set_shifts({"base_seed": int(seed), "generation": 1, "generator": fam})
            ev = PermEvaluator(stage, dev.cols, pool, ctx.workers, log=ctx.log, perm=perm)
            identity = {"teacher": ctx.tid, "generation": 1, "generator": fam, "base_plus_hash": stage.bp_hash,
                        "metric_key": stage.key, "bakeoff": VERSION, "mode": "pool"}
            st = select5.run_study(stage, ev, fam, identity, int(ctx.budget[fam]), out / "studies" / f"{fam}.json",
                                   c5, ctx.gc, log=ctx.log)
            ok = sorted([(k, e) for k, e in st["evals"].items() if e.get("score") is not None and e["score"] > 0],
                        key=lambda ke: (-ke[1]["score"], ke[1]["order"]))[:int(sel["top_k"])]
            rec["phase1"][fam] = {"top": [{"key": k, "params": e["params"], "score": e["score"]} for k, e in ok],
                                  "wall_s": time.perf_counter() - t0}
            select5.atomic_json(rec, path)
            ctx.log(f"{fam}: {len(ok)} configurations to the pool ({time.perf_counter() - t0:.0f}s)")
    finally:
        pool.shutdown()
    if families is not None and set(families) != set(ctx.order):
        return rec
    if "phase2" not in rec:
        cands = [{"name": f"{fam}:{t['key']}", "family": fam, "params": t["params"],
                  "Z": gen_z(dev.cols, fam, t["params"], perm)}
                 for fam in ctx.order for t in rec["phase1"][fam]["top"]]
        seeds = [int(seed) + i for i in range(int(sel["repeats"]))]
        folds = {}

        def folds_of(r):
            if r not in folds:
                folds[r] = ctx.teacher(dev, seeds[r]).folds
            return folds[r]
        t0 = time.perf_counter()
        res = selbake.shadow_selection(teacher.q, folds_of, dev.base_x, cands, sel["joint_model"],
                                       int(sel["repeats"]), int(sel["need"]), ctx.warm,
                                       {"trial": ctx.tid, "seed": int(seed)}, int(load_config()["noise_gate"]
                                                                                   ["chunk_minutes"]),
                                       shadows=int(sel["shadows_per_candidate"]), log=ctx.log)
        rec["phase2"] = dict(res, wall_s=time.perf_counter() - t0)
        rec["accepted"] = [{"family": cands[i]["family"], "key": cands[i]["name"].split(":", 1)[1],
                            "params": cands[i]["params"],
                            "columns": gen3.column_names(cands[i]["family"], cands[i]["params"])}
                           for i in res["final"]]
        rec["complete"] = True
        select5.atomic_json(rec, path)
    return rec


def run_rounds(ctx: Context, sel: dict, seed: int, out: Path, perm=None, families=None) -> dict:
    """Order-free selection (user design 2026-12-13). Phase 1: one TPE study per generator, all against BASE25 alone
    (meta-study budget split), the top_k distinct configurations of each go to a common pool. Phase 2: rounds; each
    round re-scores every pool configuration with the v5 metric against the current BASE+ (one Stage, one shift set
    per round) and adds the best one when its score > threshold; any number of configurations per generator; stop when
    the best score is not above the threshold or the pool is empty. The record keeps every round's scores, so any
    higher threshold is a prefix of the same run (prefix_for)."""
    top_k, thr = sel.get("top_k"), sel.get("threshold")
    if top_k is None or thr is None:
        raise ValueError("rounds selector: top_k and threshold must be agreed (config)")
    dev = ctx.selection_dev()
    teacher = ctx.teacher(dev, seed)
    c5 = ctx.v5(sel, seed)
    path = out / "rounds.json"
    rec = json.loads(path.read_text()) if path.exists() else {"phase1": {}, "rounds": [], "accepted": []}
    pool_ex = ThreadPoolExecutor(max_workers=ctx.workers)
    t_all = time.perf_counter()
    try:
        stage0 = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None, log=ctx.log,
                               pool=pool_ex)
        for fam in families or ctx.order:
            if fam in rec["phase1"]:
                continue
            t0 = time.perf_counter()
            stage0.set_shifts({"base_seed": int(seed), "generation": 1, "generator": fam})
            ev = PermEvaluator(stage0, dev.cols, pool_ex, ctx.workers, log=ctx.log, perm=perm)
            identity = {"teacher": ctx.tid, "generation": 1, "generator": fam, "base_plus_hash": stage0.bp_hash,
                        "metric_key": stage0.key, "bakeoff": VERSION, "mode": "rounds"}
            st = select5.run_study(stage0, ev, fam, identity, int(ctx.budget[fam]), out / "studies" / f"{fam}.json",
                                   c5, ctx.gc, log=ctx.log)
            ranked = sorted([(k, e) for k, e in st["evals"].items() if e.get("score") is not None],
                            key=lambda ke: (-ke[1]["score"], ke[1]["order"]))
            ok, seen = [], set()
            for k, e in ranked:                 # a bit-identical score = the same columns in practice: keep one
                if e["score"] in seen:
                    continue
                seen.add(e["score"])
                ok.append((k, e))
                if len(ok) == int(top_k):
                    break
            rec["phase1"][fam] = {"top": [{"family": fam, "key": k, "params": e["params"], "score": e["score"]}
                                          for k, e in ok], "wall_s": time.perf_counter() - t0}
            select5.atomic_json(rec, path)
            ctx.log(f"{fam}: {len(ok)} configurations to the pool ({time.perf_counter() - t0:.0f}s)")
        if families is not None and set(families) != set(ctx.order):
            return rec
        pool = [c for fam in ctx.order for c in rec["phase1"][fam]["top"]]
        taken = {a["key"] for a in rec["accepted"]}
        bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        for a in rec["accepted"]:
            bp.append(gen_z(dev.cols, a["family"], a["params"], perm), a["columns"])
        while not rec.get("complete"):
            cands = [c for c in pool if c["key"] not in taken]
            if not cands:
                rec["stop"] = "pool empty"
                rec["complete"] = True
                break
            r = len(rec["rounds"]) + 1
            t0 = time.perf_counter()
            stage = metric5.Stage(teacher, bp, bp.names, c5, cache_dir=None, x_hashes=list(bp.hashes), log=ctx.log,
                                  pool=pool_ex)
            stage.set_shifts({"base_seed": int(seed), "generation": 1, "generator": f"round{r}"})
            ev = PermEvaluator(stage, dev.cols, pool_ex, ctx.workers, log=ctx.log, perm=perm)
            res = ev.run([{"key": c["key"], "family": c["family"], "params": c["params"]} for c in cands])["records"]
            scores = {c["key"]: res[c["key"]].get("score") for c in cands}
            valid = [c for c in cands if scores[c["key"]] is not None]
            best = max(valid, key=lambda c: (scores[c["key"]], -cands.index(c))) if valid else None
            rnd = {"round": r, "context_columns": stage.kx, "scores": {c["key"]: scores[c["key"]] for c in cands},
                   "families": {c["key"]: c["family"] for c in cands},
                   "best": None if best is None else best["key"],
                   "best_family": None if best is None else best["family"],
                   "best_score": None if best is None else scores[best["key"]], "wall_s": time.perf_counter() - t0}
            rec["rounds"].append(rnd)
            if best is None or scores[best["key"]] <= float(thr):
                rec["stop"] = f"best score {rnd['best_score']} not above the threshold {thr}"
                rec["complete"] = True
            else:
                cols = gen3.column_names(best["family"], best["params"])
                bp.append(gen_z(dev.cols, best["family"], best["params"], perm), cols)
                rec["accepted"].append({"family": best["family"], "key": best["key"], "params": best["params"],
                                        "columns": cols, "score": scores[best["key"]], "round": r})
                taken.add(best["key"])
            select5.atomic_json(rec, path)
            ctx.log(f"round {r}: best {rnd['best_family']} {rnd['best_score']} of {len(cands)} candidates "
                    f"({rnd['wall_s']:.0f}s)")
    finally:
        pool_ex.shutdown()
    rec["wall_s_session"] = time.perf_counter() - t_all
    select5.atomic_json(rec, path)
    return rec


def prefix_for(rec: dict, threshold: float) -> list[dict]:
    """Accepted configurations of a rounds run under a higher threshold: the prefix before the first score <= it."""
    out = []
    for a in rec["accepted"]:
        if a["score"] <= float(threshold):
            break
        out.append(a)
    return out


# ------------------------------------------------------------------------------------------------ referee
def _soft_obj(q):
    m = q.sum(axis=1, keepdims=True)

    def obj(preds, ds):
        z = preds - preds.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = m * p - q
        h = np.maximum(m * p * (1.0 - p), 1e-12)
        return g, h
    return obj


def soft_ce_sum(F: np.ndarray, q: np.ndarray) -> float:
    z = F - F.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-(q * lp).sum())


def referee_fit(X: np.ndarray, q: np.ndarray, tr: np.ndarray, es: np.ndarray, ev: np.ndarray, params: dict) -> dict:
    """LightGBM, soft-label softmax CE (custom objective, init = log class frequencies of the train rows), early
    stopping on the es rows by the same CE; returns the summed CE on the ev rows at the best iteration."""
    import lightgbm as lgb
    qtr, qes, qev = q[tr], q[es], q[ev]
    prior = np.log((qtr.sum(axis=0) + 0.5) / (qtr.sum() + 1.5))
    p = dict(params)
    rounds, patience = int(p.pop("max_rounds")), int(p.pop("early_stopping_rounds"))
    p.update(objective=_soft_obj(qtr), num_class=3, verbose=-1)
    dtr = lgb.Dataset(X[tr], label=np.zeros(len(tr)), init_score=np.tile(prior, (len(tr), 1)), free_raw_data=False)
    des = lgb.Dataset(X[es], label=np.zeros(len(es)), init_score=np.tile(prior, (len(es), 1)), reference=dtr,
                      free_raw_data=False)

    def feval(preds, ds):
        return "soft_ce", soft_ce_sum(preds, qes) / len(es), False
    t0 = time.perf_counter()
    booster = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[des], valid_names=["es"], feval=feval,
                        callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False)])
    best_it = int(booster.best_iteration or booster.current_iteration())
    Fev = np.tile(prior, (len(ev), 1)) + booster.predict(X[ev], raw_score=True, num_iteration=best_it)
    Fes = np.tile(prior, (len(es), 1)) + booster.predict(X[es], raw_score=True, num_iteration=best_it)
    return {"L_ev": soft_ce_sum(Fev, qev), "n_ev": int(len(ev)), "best_iteration": best_it,
            "rounds_run": int(booster.current_iteration()), "L_es_best": soft_ce_sum(Fes, qes),
            "seconds": time.perf_counter() - t0}


def referee_rows(ctx: Context):
    """(q, train, early-stopping, evaluation rows) of the referee and the BASE25-only referee result (cached)."""
    rc = ctx.rc
    g, d = ctx.grid, ctx.data
    L = int(ctx.q_full.shape[0])
    r_es, r_ev, r_end = (g.row(ns(rc[k])) for k in ("referee_es_start", "selection_end", "referee_eval_end"))
    if r_end > L + 1:
        raise RuntimeError("the referee month is outside the labelled range")
    r_end = min(r_end, L)          # the terminal minute before the holdout has no label (Oracle path end point)
    idx = np.arange(L)
    q = ctx.q_full.astype(np.float64)
    ok = np.all(np.isfinite(q), axis=1) & d.ohlcv["valid"][:L] & d.available[:L] & (idx >= ctx.warm)
    tr = np.flatnonzero(ok & (idx < r_es))
    es = np.flatnonzero(ok & (idx >= r_es) & (idx < r_ev))
    ev = np.flatnonzero(ok & (idx >= r_ev) & (idx < r_end))
    base = OUT / "referee_base" / f"{ctx.trial['name']}.json"
    if base.exists():
        rb = json.loads(base.read_text())
    else:
        rb = referee_fit(np.ascontiguousarray(d.base_x[:L]), q, tr, es, ev, rc["referee_lightgbm"])
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_text(json.dumps(rb, indent=1))
    return q, tr, es, ev, rb


def referee(ctx: Context, accepted: list[dict], out: Path, tag: str) -> dict:
    rc = ctx.rc
    path = out / "referee.json"
    if path.exists():
        return json.loads(path.read_text())
    d = ctx.data
    q, tr, es, ev, rb = referee_rows(ctx)
    L = int(q.shape[0])
    blocks = [d.base_x[:L]] + [gen_z(d.cols, a["family"], a["params"])[:L] for a in accepted]
    X = np.ascontiguousarray(np.column_stack(blocks))
    r = referee_fit(X, q, tr, es, ev, rc["referee_lightgbm"])
    res = {"tag": tag, "trial": ctx.trial["name"], "columns": int(X.shape[1]), "configurations": len(accepted),
           "base": rb, "with_selection": r,
           "relative_ce_drop": (rb["L_ev"] - r["L_ev"]) / rb["L_ev"],
           "rows": {"train": int(len(tr)), "es": int(len(es)), "eval": int(len(ev))}}
    path.write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------- threshold choice (inner)
def inner_referee_rows(ctx: Context) -> tuple[np.ndarray, list[dict]]:
    """Rolling referee folds on the three inner validation months (July, August, September; user 2026-12-13: the
    stopping threshold is chosen there, October stays a single clean check). Fold k: train on admitted rows of
    [warm-up end, month start - es_days), early stopping on [month start - es_days, month start), scored on the
    month. Returns q and the folds with their BASE25-only referee (cached per trial)."""
    rc, g, d = ctx.rc, ctx.grid, ctx.data
    es_ns = int(rc["inner_referee"]["es_days"]) * 86_400 * 10**9
    L = int(ctx.q_full.shape[0])
    idx = np.arange(L)
    q = ctx.q_full.astype(np.float64)
    ok = np.all(np.isfinite(q), axis=1) & d.ohlcv["valid"][:L] & d.available[:L] & (idx >= ctx.warm)
    starts = [ns(x) for x in rc["inner_validation_starts"]] + [ns(rc["selection_end"])]
    base_path = OUT / "referee_base_inner" / f"{ctx.trial['name']}.json"
    cache = json.loads(base_path.read_text()) if base_path.exists() else {}
    folds = []
    for k in range(len(starts) - 1):
        r_es, r_ev, r_end = g.row(starts[k] - es_ns), g.row(starts[k]), g.row(starts[k + 1])
        f = {"month": rc["inner_validation_starts"][k][:7],
             "tr": np.flatnonzero(ok & (idx < r_es)), "es": np.flatnonzero(ok & (idx >= r_es) & (idx < r_ev)),
             "ev": np.flatnonzero(ok & (idx >= r_ev) & (idx < r_end))}
        if f["month"] not in cache:
            cache[f["month"]] = referee_fit(np.ascontiguousarray(d.base_x[:L]), q, f["tr"], f["es"], f["ev"],
                                            rc["referee_lightgbm"])
            base_path.parent.mkdir(parents=True, exist_ok=True)
            base_path.write_text(json.dumps(cache, indent=1))
        f["base"] = cache[f["month"]]
        folds.append(f)
    return q, folds


def threshold_scan(ctx: Context, rec: dict, thresholds: list[float], out: Path, log=print) -> dict:
    """For every threshold: the prefix of a finished rounds run, its referee gain on each inner month (mean = the
    threshold's score for choosing) and, recorded apart, on October. Identical prefixes are fitted once."""
    path = out / "threshold_scan.json"
    res = json.loads(path.read_text()) if path.exists() else {"thresholds": {}}
    q, folds = inner_referee_rows(ctx)
    L = int(q.shape[0])
    d = ctx.data
    by_n: dict[int, dict] = {}
    for t in sorted(float(x) for x in thresholds):
        key = repr(t)
        acc = prefix_for(rec, t)
        n = len(acc)
        if key in res["thresholds"]:
            by_n.setdefault(n, res["thresholds"][key])
            continue
        if n in by_n:
            res["thresholds"][key] = dict(by_n[n], threshold=t)
        else:
            blocks = [d.base_x[:L]] + [gen_z(d.cols, a["family"], a["params"])[:L] for a in acc]
            X = np.ascontiguousarray(np.column_stack(blocks))
            inner = {}
            for f in folds:
                r = referee_fit(X, q, f["tr"], f["es"], f["ev"], ctx.rc["referee_lightgbm"])
                inner[f["month"]] = {"relative_ce_drop": (f["base"]["L_ev"] - r["L_ev"]) / f["base"]["L_ev"],
                                     "fit": r}
            del X
            sub = out / f"threshold_{t}"
            sub.mkdir(parents=True, exist_ok=True)
            octo = referee(ctx, acc, sub, f"threshold {t}")
            res["thresholds"][key] = {
                "threshold": t, "configurations": n, "columns": int(octo["columns"]),
                "families": {fam: sum(a["family"] == fam for a in acc) for fam in sorted({a["family"] for a in acc})},
                "inner": inner, "inner_mean": float(np.mean([v["relative_ce_drop"] for v in inner.values()])),
                "october": octo["relative_ce_drop"]}
            by_n[n] = res["thresholds"][key]
        select5.atomic_json(res, path)
        e = res["thresholds"][key]
        log(f"threshold {t}: {e['configurations']} configurations, inner mean {e['inner_mean']:.5f} "
            f"({', '.join(f'{m} {v['relative_ce_drop']:.5f}' for m, v in e['inner'].items())}), "
            f"October {e['october']:.5f}")
    return res


def diagnose(ctx: Context, fam: str, n: int, log=print) -> dict:
    """Does the selector score predict what helps the referee? n configurations of one generator spread evenly over
    the score ranking of the test-3 baseline study (trial, seed 37); for each: the v5 score against BASE25 alone on the
    selection range (sample seed 37) and the referee gain of BASE25 + that configuration on October. Spearman rank
    correlation between the two. Resumable (one JSON line per configuration)."""
    src = OUT / "test3" / ctx.trial["name"] / "baseline" / "s37" / "studies" / f"{fam}.json"
    st = json.loads(src.read_text())
    ev_ok = sorted([e for e in st["evals"].values() if e.get("score") is not None], key=lambda e: e["score"])
    if len(ev_ok) < 2:
        raise RuntimeError(f"{src}: fewer than two valid evaluations")
    pick = sorted({int(round(x)) for x in np.linspace(0, len(ev_ok) - 1, min(int(n), len(ev_ok)))})
    chosen = [ev_ok[i] for i in pick]
    out = OUT / "diagnose" / ctx.trial["name"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{fam}.jsonl"
    done = {json.loads(x)["key"] for x in path.read_text().splitlines()} if path.exists() else set()
    sel = selector(load_config(), "baseline")
    dev = ctx.selection_dev()
    pool = ThreadPoolExecutor(max_workers=ctx.workers)
    try:
        stage = metric5.Stage(ctx.teacher(dev, 37), dev.base_x, list(dev.base_names), ctx.v5(sel, 37),
                              cache_dir=None, log=ctx.log, pool=pool)
        stage.set_shifts({"base_seed": 37, "generation": 1, "generator": fam})
        q, tr, es, ev, rb = referee_rows(ctx)
        L = int(q.shape[0])
        for e in chosen:
            key = gen3.key(fam, e["params"])
            if key in done:
                continue
            t0 = time.perf_counter()
            r5 = stage.evaluate(gen_z(dev.cols, fam, e["params"]))
            X = np.ascontiguousarray(np.column_stack([ctx.data.base_x[:L], gen_z(ctx.data.cols, fam, e["params"])[:L]]))
            r = referee_fit(X, q, tr, es, ev, ctx.rc["referee_lightgbm"])
            line = {"key": key, "params": e["params"], "study_score": e["score"], "score_base25": r5["score"],
                    "s0_base25": None if r5["s"] is None else r5["s"][0], "penalty": r5["penalty"],
                    "columns": int(X.shape[1] - ctx.data.base_x.shape[1]),
                    "referee_gain": (rb["L_ev"] - r["L_ev"]) / rb["L_ev"], "best_iteration": r["best_iteration"],
                    "seconds": time.perf_counter() - t0}
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
            log(f"diagnose {ctx.trial['name']} {fam}: score {line['score_base25']:.5f} referee {line['referee_gain']:.5f} "
                f"({line['seconds']:.0f}s)")
    finally:
        pool.shutdown()
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return {"generator": fam, "n": len(rows), **rank_corr(rows)}


def diagnose_incremental(ctx: Context, fam: str, n: int, log=print) -> dict:
    """Like diagnose, but the referee sees the context of the study: BASE+ of that step of the test-3 baseline pass
    (BASE25 + the configurations accepted before this generator, seed 37) against BASE+ + the configuration. The study
    score is already measured against that BASE+, so the two are compared in the same context."""
    root = OUT / "test3" / ctx.trial["name"] / "baseline" / "s37"
    st = json.loads((root / "studies" / f"{fam}.json").read_text())
    seq = json.loads((root / "sequence.json").read_text())
    before = []
    for a in seq["accepted"]:
        if ctx.order.index(a["family"]) < ctx.order.index(fam):
            before.append(a)
    ev_ok = sorted([e for e in st["evals"].values() if e.get("score") is not None], key=lambda e: e["score"])
    pick = sorted({int(round(x)) for x in np.linspace(0, len(ev_ok) - 1, min(int(n), len(ev_ok)))})
    out = OUT / "diagnose_inc" / ctx.trial["name"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{fam}.jsonl"
    done = {json.loads(x)["key"] for x in path.read_text().splitlines()} if path.exists() else set()
    q, tr, es, ev, _ = referee_rows(ctx)
    L = int(q.shape[0])
    d = ctx.data
    ctx_blocks = [d.base_x[:L]] + [gen_z(d.cols, a["family"], a["params"])[:L] for a in before]
    Xc = np.ascontiguousarray(np.column_stack(ctx_blocks))
    bpath = out / f"{fam}_context_referee.json"
    if bpath.exists():
        rc0 = json.loads(bpath.read_text())
    else:
        rc0 = referee_fit(Xc, q, tr, es, ev, ctx.rc["referee_lightgbm"])
        rc0["context"] = [a["family"] for a in before]
        rc0["context_columns"] = int(Xc.shape[1])
        bpath.write_text(json.dumps(rc0, indent=1))
    for i in pick:
        e = ev_ok[i]
        key = gen3.key(fam, e["params"])
        if key in done:
            continue
        t0 = time.perf_counter()
        X = np.ascontiguousarray(np.column_stack([Xc, gen_z(d.cols, fam, e["params"])[:L]]))
        r = referee_fit(X, q, tr, es, ev, ctx.rc["referee_lightgbm"])
        line = {"key": key, "params": e["params"], "study_score": e["score"],
                "s0_study": None if e.get("s") is None else e["s"][0], "penalty": e.get("penalty"),
                "referee_gain": (rc0["L_ev"] - r["L_ev"]) / rc0["L_ev"], "best_iteration": r["best_iteration"],
                "seconds": time.perf_counter() - t0}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        log(f"diagnose_inc {ctx.trial['name']} {fam}: study {line['study_score']:.5f} referee "
            f"{line['referee_gain']:.5f} ({line['seconds']:.0f}s)")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    a = [r["study_score"] for r in rows]
    b = [r["referee_gain"] for r in rows]
    a0 = [r["s0_study"] for r in rows if r.get("s0_study") is not None]
    b0 = [r["referee_gain"] for r in rows if r.get("s0_study") is not None]
    return {"generator": fam, "n": len(rows), "context": rc0["context"],
            "spearman_study_score": float(np.corrcoef(_ranks(a), _ranks(b))[0, 1]),
            "spearman_s0_study": float(np.corrcoef(_ranks(a0), _ranks(b0))[0, 1]) if len(a0) > 2 else None,
            "referee_gain_max": float(max(b)), "referee_gain_median": float(np.median(b)),
            "referee_gain_of_study_best": rows[int(np.argmax(a))]["referee_gain"]}


def _ranks(x):
    x = np.asarray(x, np.float64)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):                     # average ranks of ties
        m = x == v
        r[m] = r[m].mean()
    return r


def rank_corr(rows: list[dict]) -> dict:
    out = {}
    for k in ("score_base25", "s0_base25", "study_score"):
        a = [r[k] for r in rows if r.get(k) is not None]
        b = [r["referee_gain"] for r in rows if r.get(k) is not None]
        out[f"spearman_{k}"] = float(np.corrcoef(_ranks(a), _ranks(b))[0, 1]) if len(a) > 2 else None
    return out


def gain_curve(ctx: Context, seed: int, log=print) -> dict:
    """Referee gain on October of BASE25 + the first k configurations accepted by the test-3 baseline pass (in pass
    order), k = 1..all: after how many generators the October gain stops growing."""
    root = OUT / "test3" / ctx.trial["name"] / "baseline" / f"s{int(seed)}"
    seq = json.loads((root / "sequence.json").read_text())
    acc = seq["accepted"]
    out = OUT / "curve" / ctx.trial["name"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"s{int(seed)}.json"
    res = json.loads(path.read_text()) if path.exists() else {"points": []}
    q, tr, es, ev, rb = referee_rows(ctx)
    L = int(q.shape[0])
    d = ctx.data
    steps = {s["generator"]: s for s in seq["steps"]}
    for k in range(len(res["points"]) + 1, len(acc) + 1):
        t0 = time.perf_counter()
        X = np.ascontiguousarray(np.column_stack([d.base_x[:L]] + [gen_z(d.cols, a["family"], a["params"])[:L]
                                                                   for a in acc[:k]]))
        r = referee_fit(X, q, tr, es, ev, ctx.rc["referee_lightgbm"])
        a = acc[k - 1]
        res["points"].append({"k": k, "added": a["family"], "study_score": a.get("score"),
                              "best_score_step": steps.get(a["family"], {}).get("best_score"),
                              "columns": int(X.shape[1]), "referee_gain": (rb["L_ev"] - r["L_ev"]) / rb["L_ev"],
                              "best_iteration": r["best_iteration"], "seconds": time.perf_counter() - t0})
        path.write_text(json.dumps(res, indent=1))
        p = res["points"][-1]
        log(f"curve {ctx.trial['name']} s{seed} k={k} +{p['added']}: referee {p['referee_gain']:.5f} "
            f"(study score {p['study_score']}, {p['seconds']:.0f}s)")
    return {"trial": ctx.trial["name"], "seed": int(seed),
            "curve": [(p["added"], round(p["referee_gain"], 5), p["study_score"]) for p in res["points"]]}


def random_configs(ctx: Context, draw: int) -> list[dict]:
    """One uniformly drawn valid configuration of every generator (the TPE start distribution, opt4.shared_start),
    seed = 100000 + draw; the control of 'does the selection matter at all'."""
    from . import opt4
    out = []
    for fam in ctx.order:
        p = opt4.shared_start(fam, ctx.gc, 100000 + int(draw), 1)[0]
        out.append({"family": fam, "key": p["key"], "params": p["params"],
                    "columns": gen3.column_names(fam, p["params"])})
    return out


# ------------------------------------------------------------------------------------------------ CLI
RUNNERS = {"greedy": run_greedy, "pool_shadow": run_pool_shadow, "rounds": run_rounds}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial")
    ap.add_argument("--selector")
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--perm-seed", type=int)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TRILEVEL_SELBAKE_WORKERS", "12")))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--test2", action="store_true")
    g.add_argument("--test3", action="store_true")
    g.add_argument("--measure", metavar="GENERATOR")
    g.add_argument("--diagnose", nargs="+", metavar="GENERATOR",
                   help="selector score vs referee gain of single configurations (needs the test-3 baseline s37)")
    ap.add_argument("--n", type=int, default=30)
    g.add_argument("--curve", action="store_true",
                   help="referee gain vs number of generators accepted by the test-3 baseline pass (--seed)")
    g.add_argument("--diagnose-incremental", nargs="+", metavar="GENERATOR",
                   help="as --diagnose, but the referee in the study's own context (BASE+ of that step)")
    g.add_argument("--random-control", type=int, metavar="DRAWS",
                   help="referee for DRAWS random configurations of every generator (no selection), draws 1..DRAWS")
    g.add_argument("--threshold-scan", action="store_true",
                   help="referee on the inner months (+ October apart) for each real.inner_referee threshold, "
                        "prefixes of the finished test-3 rounds run (--trial, --seed)")
    g.add_argument("--summary", action="store_true")
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.summary:
        print(json.dumps(summary(), indent=1))
        return
    ctx = Context(a.trial, a.workers, log=log)
    cfg = load_config()
    if a.measure:
        for name, s in cfg["selectors_for_real_tests"].items():
            if not isinstance(s, dict) or "mode" not in s:
                log(f"{name}: settings not agreed yet, skipped")
                continue
            out = OUT / "measure" / a.trial / a.measure / name
            run = RUNNERS[s["mode"]]
            t0 = time.perf_counter()
            run(ctx, s, a.seed, out, families=[a.measure])
            log(f"measure {name} {a.measure}: {time.perf_counter() - t0:.0f}s wall")
        return
    if a.diagnose:
        res = [diagnose(ctx, f, a.n, log=log) for f in a.diagnose]
        (OUT / "diagnose" / a.trial / "summary.json").write_text(json.dumps(res, indent=1))
        log(json.dumps(res, indent=1))
        return
    if a.diagnose_incremental:
        res = [diagnose_incremental(ctx, f, a.n, log=log) for f in a.diagnose_incremental]
        (OUT / "diagnose_inc" / a.trial / "summary.json").write_text(json.dumps(res, indent=1))
        log(json.dumps(res, indent=1))
        return
    if a.curve:
        log(json.dumps(gain_curve(ctx, a.seed, log=log)))
        return
    if a.threshold_scan:
        out = OUT / "test3" / a.trial / "rounds" / f"s{a.seed}"
        rec = json.loads((out / "rounds.json").read_text())
        if not rec.get("complete"):
            raise SystemExit(f"{out / 'rounds.json'}: the rounds run is not finished")
        threshold_scan(ctx, rec, cfg["real"]["inner_referee"]["thresholds"], out, log=log)
        return
    if a.random_control:
        for d in range(1, int(a.random_control) + 1):
            acc = random_configs(ctx, d)
            out = OUT / "random" / a.trial / f"d{d}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "configs.json").write_text(json.dumps(acc, indent=1))
            ref = referee(ctx, acc, out, f"random/d{d}")
            log(f"random control {a.trial} d{d}: {ref['configurations']} configurations, {ref['columns']} columns, "
                f"referee relative CE drop on October {ref['relative_ce_drop']:.5f}")
        return
    s = selector(cfg, a.selector)
    run = RUNNERS[s["mode"]]
    if a.test2:
        if a.perm_seed is None:
            raise SystemExit("--perm-seed is required for test 2")
        out = OUT / "test2" / a.trial / a.selector / f"perm{a.perm_seed}"
        perm = selbake.day_permutation(ctx.sel_end, ctx.warm, {"trial": ctx.tid, "perm_seed": a.perm_seed})
        r = run(ctx, s, a.seed, out, perm=perm)
        log(f"test 2 {a.trial} {a.selector} perm {a.perm_seed}: {len(r['accepted'])} false accepts")
    else:
        out = OUT / "test3" / a.trial / a.selector / f"s{a.seed}"
        r = run(ctx, s, a.seed, out)
        ref = referee(ctx, r["accepted"], out, f"{a.selector}/s{a.seed}")
        for t in s.get("also_thresholds", []) if s["mode"] == "rounds" else []:
            sub = out / f"threshold_{t}"
            sub.mkdir(parents=True, exist_ok=True)
            rt = referee(ctx, prefix_for(r, t), sub, f"{a.selector}/s{a.seed}/threshold {t}")
            log(f"test 3 {a.trial} {a.selector} s{a.seed} threshold {t}: {rt['configurations']} configurations, "
                f"referee {rt['relative_ce_drop']:.5f}")
        log(f"test 3 {a.trial} {a.selector} s{a.seed}: {ref['configurations']} configurations, {ref['columns']} "
            f"columns, referee relative CE drop on October {ref['relative_ce_drop']:.5f}")


def summary() -> dict:
    out = {"test2": {}, "test3": {}}
    for p in sorted((OUT / "test2").glob("*/*/*/sequence.json")) + sorted((OUT / "test2").glob("*/*/*/pool.json")):
        r = json.loads(p.read_text())
        t, s, perm = p.parts[-4:-1]
        out["test2"].setdefault(s, []).append({"trial": t, "perm": perm, "false_accepts": len(r.get("accepted", []))})
    for p in sorted((OUT / "test3").glob("*/*/*/referee.json")):
        r = json.loads(p.read_text())
        t, s, sd = p.parts[-4:-1]
        out["test3"].setdefault(s, []).append({"trial": t, "seed": sd, "gain": r["relative_ce_drop"],
                                               "columns": r["columns"], "configurations": r["configurations"]})
    for p in sorted((OUT / "random").glob("*/*/referee.json")):
        r = json.loads(p.read_text())
        t, d = p.parts[-3:-1]
        out.setdefault("random", {}).setdefault(t, []).append({"draw": d, "gain": r["relative_ce_drop"],
                                                               "columns": r["columns"]})
    return out


if __name__ == "__main__":
    main()
