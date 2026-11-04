"""Oracle V1 family experiment: frozen registry + folds -> one pipeline per (Oracle, fold) -> Pareto/knee ->
frozen selection -> one final test.

    python -m hlhist oracle-population --stage validate|test|report|all [--oracles ...] [--workers N]

Shared read-only inputs: the frozen market arrays and every causal transform are written once as .npy files
and memory-mapped by the worker processes (spawn); nothing else is shared between Oracles (each task fits its
own features and Student). Task results are atomic JSON checkpoints keyed by code/data/config/oracle/fold;
a re-run resumes without recomputing finished tasks. The final test runs only from a frozen selection file and
only once (an existing test result is reported, never recomputed with other settings)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json, atomic_write_text

from . import features_v1 as fv
from . import oracle_common as oc
from . import pareto
from .market import Market, load_frozen

log = logging.getLogger(__name__)
NAME = "oracle_population"
FIELDS = ("t_ns", "open", "high", "low", "close", "valid", "volume_btc", "taker_buy_volume_btc", "trade_count",
          "settle_ns", "rate", "ref_px", "ref_src", "ref_after_gap")


def load_market_cache(d: Path) -> Market:
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return Market(**{k: np.load(d / f"{k}.npy", mmap_mode="r") for k in FIELDS}, meta=meta)


def prepare(cfg: dict) -> tuple[Path, Path, str]:
    m = load_frozen()
    dh = oc.data_hash(m)
    root = oc.results_root() / "cache"
    mdir = root / f"market_{dh}"
    if not (mdir / "meta.json").exists():
        mdir.mkdir(parents=True, exist_ok=True)
        for k in FIELDS:
            np.save(mdir / f"{k}.npy", np.ascontiguousarray(getattr(m, k)))
        atomic_write_json({k: v for k, v in m.meta.items()}, mdir / "meta.json")
    fdir = root / f"features_{dh}_{fv.feature_code_hash()}"
    names = list(fv.BASE) + fv.candidate_names(cfg["student"]["feature_candidates"])
    t0 = time.perf_counter()
    fv.build_cache(m, names, fdir)
    log.info("caches ready: market %s, %d transforms (%.1f s)", mdir.name, len(names), time.perf_counter() - t0)
    return mdir, fdir, dh


def run_key(dh: str) -> str:
    return f"{oc.config_hash('oracle_population.json')}_{oc.config_hash('oracle_v1.json')[:8]}_{oc.code_hash()}_{dh}"


def task_key(rk: str, oracle: dict, fold: dict) -> str:
    return hashlib.sha256(json.dumps([rk, oracle, fold], sort_keys=True).encode()).hexdigest()[:16]


def _run_tasks(tasks: list[tuple], workers: int) -> list[dict]:
    from .student import run_task
    res = []
    # one threaded layer per task (LightGBM num_threads); numba solver serial; Polars light
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    if workers <= 1:
        for t in tasks:
            res.append(run_task(t))
            log.info("task %s/%s: %s", t[3]["oracle_id"], t[4]["fold_id"], res[-1]["status"])
        return res
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run_task, t): (t[3]["oracle_id"], t[4]["fold_id"]) for t in tasks}
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            res.append(r)
            log.info("[%d/%d %.0fs] %s/%s: %s%s", i + 1, len(tasks), time.perf_counter() - t0, *futs[f], r["status"],
                     " (resumed)" if r.get("resumed") else "")
    return res


def _peak_rss_mb() -> float | None:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 1e6
    except Exception:
        return None


# ---------------------------------------------------------------- aggregation, Pareto, selection
def aggregate(results: list[dict], cfg: dict) -> dict:
    ids = [o["oracle_id"] for o in cfg["oracles"]]
    folds = [f["fold_id"] for f in cfg["calendar"]["folds"] if f["role"] == "validation"]
    by = {(r["oracle_id"], r["fold_id"]): r for r in results}
    rows, per_fold = [], []
    for oid in ids:
        rs = [by.get((oid, f)) for f in folds]
        ok = [r for r in rs if r is not None and r.get("status") == "complete"]
        for f, r in zip(folds, rs):
            if r is None:
                per_fold.append({"oracle_id": oid, "fold_id": f, "status": "missing"})
                continue
            if r.get("status") != "complete":
                per_fold.append({"oracle_id": oid, "fold_id": f, "status": r.get("status"), "error": r.get("error")})
                continue
            per_fold.append(_fold_row(r))
        complete = len(ok) == len(folds)
        row = {"oracle_id": oid, "status": "complete" if complete else f"incomplete_{len(ok)}_of_{len(folds)}"}
        if complete:
            pf = [_fold_row(r) for r in ok]
            for k in ("X", "Y", "Y_base", "Y_minus_base", "X_trades", "Y_trades", "Y_mdd", "Y_exposure", "Y_fees",
                      "Y_funding", "Y_turnover", "probe_gain", "inner_ll_base", "inner_ll_ff", "Y_net_return",
                      "X_net_return", "task_seconds"):
                v = np.array([p[k] for p in pf], float)
                row[k] = float(v.mean())
                row[k + "_folds"] = v.tolist()
            row["Y_std"] = float(np.std(row["Y_folds"]))
            row["Y_positive_folds"] = int(sum(v > 0 for v in row["Y_folds"]))
            row["features"] = {p["fold_id"]: p["features"] for p in pf}
            row["tau"] = {p["fold_id"]: p["tau"] for p in pf}
        rows.append(row)
    comp = [r for r in rows if r["status"] == "complete"]
    out = {"rows": rows, "per_fold": per_fold, "complete": [r["oracle_id"] for r in comp]}
    if len(comp) >= 1:
        cid = [r["oracle_id"] for r in comp]
        X = np.array([r["X"] for r in comp])
        Y = np.array([r["Y"] for r in comp])
        out["selection"] = pareto.select(cid, X, Y)
        sens = {"zscore": pareto.knee(cid, X, Y, norm="zscore"),
                "simple_returns": pareto.knee(cid, np.array([r["X_net_return"] for r in comp]),
                                              np.array([r["Y_net_return"] for r in comp]))}
        for i, f in enumerate(folds):
            sens[f"fold_{f}"] = pareto.knee(cid, np.array([r["X_folds"][i] for r in comp]),
                                            np.array([r["Y_folds"][i] for r in comp]))
            keep = [j for j in range(len(folds)) if j != i]
            sens[f"leave_out_{f}"] = pareto.knee(cid, np.array([np.mean([r["X_folds"][j] for j in keep]) for r in comp]),
                                                 np.array([np.mean([r["Y_folds"][j] for j in keep]) for r in comp]))
        out["sensitivity"] = sens
        # cheap probe vs final quality (Spearman over oracle x fold)
        pf = [p for p in per_fold if p.get("status") == "complete"]
        if len(pf) >= 4:
            g = np.array([p["probe_gain"] for p in pf])
            out["probe_relation"] = {
                "n": len(pf),
                "spearman_probe_gain_vs_full_model_logloss_gain": _spearman(g, np.array(
                    [p["inner_ll_base"] - p["inner_ll_ff"] for p in pf])),
                "spearman_probe_gain_vs_Y_minus_base": _spearman(g, np.array([p["Y_minus_base"] for p in pf]))}
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _fold_row(r: dict) -> dict:
    Y, Yb, X = r["student"]["Y"], r["baseline"]["Y"], r["X_oracle"]
    return {"oracle_id": r["oracle_id"], "fold_id": r["fold_id"], "status": "complete",
            "X": X["log_return"], "X_net_return": X["net_return"], "X_trades": X["n_trades"],
            "Y": Y["log_return"], "Y_net_return": Y["net_return"], "Y_base": Yb["log_return"],
            "Y_minus_base": Y["log_return"] - Yb["log_return"], "Y_trades": Y["n_trades"],
            "Y_mdd": Y["max_drawdown_close"], "Y_exposure": Y["exposure_frac"], "Y_fees": Y["fees"],
            "Y_funding": Y["funding"], "Y_turnover": Y["turnover_x_equity0"],
            "Y_base_trades": Yb["n_trades"], "probe_gain": r["feature_fit"]["probe_gain"],
            "inner_ll_base": r["baseline"]["inner_logloss"], "inner_ll_ff": r["student"]["inner_logloss"],
            "features": r["feature_fit"]["chosen"], "tau": r["student"]["tau"], "tau_base": r["baseline"]["tau"],
            "task_seconds": r["timing_s"]["total"], "peak_rss_mb": r.get("peak_rss_mb"),
            "solver_status": r["X_oracle"]["solver_status"], "accounting_residual_Y": Y["accounting_residual"],
            "oracle_train_trades": r["oracle_train"]["trades"], "class_counts_SFL": r["class_counts_SFL"]}


# ---------------------------------------------------------------- stages
def run(stage: str = "all", oracles: list[str] | None = None, workers: int | None = None,
        folds: list[str] | None = None) -> int:
    cfg = oc.load_config("oracle_population.json")
    workers = workers or cfg["resources"]["max_parallel_tasks"]
    mdir, fdir, dh = prepare(cfg)
    rk = run_key(dh)
    out_root = oc.results_root() / "population" / rk
    out_root.mkdir(parents=True, exist_ok=True)
    reg = [o for o in cfg["oracles"] if not oracles or o["oracle_id"] in oracles]
    vfolds = [f for f in cfg["calendar"]["folds"] if f["role"] == "validation" and (not folds or f["fold_id"] in folds)]
    rc = 0
    if stage in ("validate", "all"):
        tasks = [(str(mdir), str(fdir), cfg, o, f, str(out_root), task_key(rk, o, f)) for o in reg for f in vfolds]
        t0 = time.perf_counter()
        res = _run_tasks(tasks, workers)
        log.info("validation tasks: %d in %.0f s", len(res), time.perf_counter() - t0)
    if stage in ("validate", "all", "test", "report"):
        allres = _load_results(out_root, cfg, role="validation")
        agg = aggregate(allres, cfg)
        atomic_write_json({"run_key": rk, **agg}, out_root / "aggregate.json")
        complete_registry = len(agg["complete"]) == len(cfg["oracles"])
        sel_path = out_root / "selection.json"
        if complete_registry and "selection" in agg and not sel_path.exists():
            _freeze_selection(agg, cfg, rk, out_root, sel_path)
    if stage in ("test", "all"):
        sel_path = out_root / "selection.json"
        if not sel_path.exists():
            log.error("no frozen selection (validation incomplete): the final test is not run")
            rc = 1
        else:
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            oid = sel["selected"]
            o = next(x for x in cfg["oracles"] if x["oracle_id"] == oid)
            f = next(x for x in cfg["calendar"]["folds"] if x["role"] == "final_test")
            t = (str(mdir), str(fdir), cfg, o, f, str(out_root), task_key(rk, o, f))
            r = _run_tasks([t], 1)[0]
            log.info("final test %s: %s", oid, r["status"])
    if stage in ("report", "all", "test", "validate"):
        from .population_report import write_report
        write_report(out_root, cfg, rk)
    return rc


def _load_results(out_root: Path, cfg: dict, role: str) -> list[dict]:
    out = []
    for p in sorted(out_root.glob("*__*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("role") == role or (r.get("status") == "error" and role == "validation"
                                     and not p.parent.name.endswith("__T")):
            out.append(r)
    return out


def _freeze_selection(agg: dict, cfg: dict, rk: str, out_root: Path, path: Path) -> None:
    """Writes the frozen choice (phi + the procedure that fixes psi/theta/tau on the pre-test window) before the
    final test exists. The test may only run from this file."""
    sel = agg["selection"]
    doc = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_key": rk,
           "selected": sel["selected"], "rule": sel["rule"], "front": sel["front"], "knee_status": sel["status"],
           "distances": sel["distances"],
           "frozen_procedure": "phi = selected Oracle; psi (features), theta (LightGBM, num_iterations) and tau are "
                               "fitted by the identical task procedure on the pre-test window (train prefix "
                               "[data_start, 2026-08-01), inner-val = last 30 days) before the test window is read; "
                               "execution rule and contract unchanged",
           "test_fold": next(f for f in cfg["calendar"]["folds"] if f["role"] == "final_test"),
           "config_hash": oc.config_hash("oracle_population.json"), "code_hash": oc.code_hash(),
           "validation_aggregate_sha256": hashlib.sha256(json.dumps(agg, sort_keys=True, default=str).encode()
                                                         ).hexdigest()[:16]}
    atomic_write_json(doc, path)
    log.info("selection frozen: %s (%s)", doc["selected"], doc["rule"])
