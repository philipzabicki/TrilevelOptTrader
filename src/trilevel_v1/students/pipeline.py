"""Simple-Student pipeline: frozen plan, period Oracle reference (X), controls and the per-Oracle work
(training data, three models x two arms, save / load, standalone replay, artefacts). Contract:
docs/simple_students_contract.md."""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import common as C
from . import models as M
from . import policy as P

ACTION_NAMES = ("KEEP", "CLOSE", "TO_LONG", "TO_SHORT")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rss_gb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9


# ================================================================================================ plan
def build_plan(cfg: dict, m_full) -> dict:
    """Frozen plan: Oracles, feature specs, targets, time, settings, code / data hashes. m_full = frozen Market."""
    from .. import oracle_common as oc
    from ..featgen import data as fdata
    i0, i1, warm = C.eval_bounds(cfg)
    if len(m_full) != i1 or int(m_full.t_ns[0]) != C.iso_to_ns(cfg["time"]["grid_start"]):
        raise RuntimeError(f"frozen market {len(m_full)} rows / start != plan grid (eval end index {i1})")
    m_ev = m_full.slice(i0, i1)
    cd = C.campaign_dir(cfg)
    cman = json.loads((cd / "manifest.json").read_text())
    if not cman["complete"]:
        raise RuntimeError("feature campaign manifest not complete")
    tman = json.loads(fdata.TARGETS_MANIFEST.read_text(encoding="utf-8"))
    tchk = json.loads(fdata.TARGETS_CHECKS.read_text(encoding="utf-8"))
    D = (C.iso_to_ns(cfg["time"]["eval_end_exclusive"]) - C.iso_to_ns(cfg["time"]["eval_start"])) / 86_400e9
    if D != int(D):
        raise RuntimeError("evaluation period is not whole days")
    oracles = {}
    for o in sorted(cman["oracles"]):
        part = tman["periods"]["calibration"]["partitions"][o]
        ck = tchk["calibration"]["partitions"][o]
        if not (ck["ok"] and ck["complete"]):
            raise RuntimeError(f"targets {o} not ok / complete")
        pj = json.loads(Path(part["partition_file"]).read_text(encoding="utf-8"))
        sp = cd / "oracles" / o / "selected_features.json"
        spec = json.loads(sp.read_text())
        ent = cman["oracles"][o]
        if not ent.get("verified"):
            raise RuntimeError(f"feature set {o} not verified")
        f = pj["f"]
        oracles[o] = {"f": f, "h_min": int(pj["h_min"]), "K_calibration": pj["K"], "K_eval": C.K_eval(f, int(D)),
                      "G_star_log_calibration": pj["G_star_log"], "targets_file": part["targets_file"],
                      "targets_sha256": part["targets_sha256"], "feature_status": spec["status"],
                      "features_spec": str(sp.relative_to(C.ROOT)).replace("\\", "/"),
                      "features_spec_sha256": C.sha(sp), "n_base": spec["n_base"], "n_added": spec["n_added"],
                      "generators": [g["family"] for g in spec["generators"]],
                      "role": "control" if o == C.CONTROL else "oracle",
                      "base_plus_equals_base": spec["n_added"] == 0}
    import lightgbm
    plan = {"name": cfg["name"], "config_sha256": C.sha(C.CONFIG), "code_hash": C.code_hash(),
            "lightgbm": lightgbm.__version__,
            "data": {"eval_data_hash": oc.data_hash(m_ev), "eval_rows": [i0, i1], "eval_minutes": i1 - i0,
                     "eval_days": int(D), "train_rows": [warm, i0], "warmup_rows": [0, warm],
                     "grid_start": cfg["time"]["grid_start"], "train_start": cfg["time"]["train_start"],
                     "train_end_exclusive": cfg["time"]["train_end_exclusive"],
                     "eval_start": cfg["time"]["eval_start"], "eval_end_exclusive": cfg["time"]["eval_end_exclusive"],
                     "last_eval_minute": C.ns_iso(int(m_ev.t_ns[-1])),
                     "targets_manifest_sha256": C.sha(fdata.TARGETS_MANIFEST),
                     "campaign_manifest_sha256": C.sha(cd / "manifest.json"),
                     "base_manifest_sha256": C.sha(fdata.BASE_ROOT / "manifest.json")},
            "oracles": oracles, "arms": list(C.ARMS), "models": list(C.MODELS),
            "variants_planned": sum(len(C.ARMS) * len(C.MODELS) for o in oracles if o != C.CONTROL),
            "holdout_use": cfg["holdout_use"], "policy": cfg["policy"], "pareto": cfg["pareto"],
            "settings": cfg["models"]}
    key = {k: plan[k] for k in ("config_sha256", "code_hash", "lightgbm", "data", "oracles")}
    plan["run_id"] = __import__("hashlib").sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return plan, m_ev


# ================================================================================================ shared inputs
class Shared:
    """Full-grid OHLCV and BASE (read-only, once per process)."""
    _inst = None

    def __init__(self, cfg: dict):
        from ..featgen import data as fdata
        self.cfg = cfg
        self.i0, self.i1, self.warm = C.eval_bounds(cfg)
        self.ohlcv = fdata.load_ohlcv(dev_only=False)
        self.base_names, self.base_x, bmeta = fdata.load_base(dev_only=False)
        if not np.array_equal(bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE grid != OHLCV grid")
        if len(self.ohlcv["close"]) != self.i1:
            raise RuntimeError("full grid rows != eval end index")
        self.cols_full = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.cols_eval = {k: v[self.i0:] for k, v in self.cols_full.items()}

    @classmethod
    def get(cls, cfg):
        if cls._inst is None:
            cls._inst = cls(cfg)
        return cls._inst


def oracle_inputs(o: str, cfg: dict, plan: dict, sh: Shared, verify_full: bool = True) -> dict:
    """Training rows / targets / weights / teacher context and the market matrices (train rows, eval period) of
    both arms. Generator columns of the evaluation period continue the saved end-of-development states; the
    continuation is checked against an uninterrupted causal run over the whole grid (and its development part
    against the stored campaign table)."""
    from ..featgen import data as fdata, gen3
    t0 = time.perf_counter()
    po = plan["oracles"][o]
    i0, warm = sh.i0, sh.warm
    tg = fdata.load_targets("calibration", o)
    if tg["n"] != i0 or tg["targets_sha256"] != po["targets_sha256"]:
        raise RuntimeError(f"{o}: calibration table rows / sha do not match the plan")
    y = tg["y"]
    k = np.isfinite(y).sum(axis=1)
    idx = np.arange(tg["n"])
    mask = tg["decision"] & (idx >= warm) & (k > 0)
    rows = np.flatnonzero(mask)
    side = tg["state_side"][rows]
    rem_days = np.maximum((tg["n"] - rows) / 1440.0, 1.0 / 1440.0)
    budget = tg["K"] is not None
    ctx = [(side > 0).astype(float), (side < 0).astype(float), tg["state_hold_left"][rows].astype(float)]
    ctx_names = ["ctx_is_long", "ctx_is_short", "ctx_hold_left_min"]
    if budget:
        ctx.append(tg["state_left"][rows] / rem_days)
        ctx_names.append("ctx_budget_rate")
    out = {"oracle": o, "rows": rows, "Y": np.ascontiguousarray(y[rows]), "W": 1.0 / k[rows],
           "k": k[rows], "ctx": np.ascontiguousarray(np.column_stack(ctx)), "ctx_names": ctx_names,
           "budget_ctx": budget, "K_cal": tg["K"], "h_min": tg["h_min"], "f": tg["f"],
           "counts": {"calibration_rows": int(tg["n"]), "decision_rows": int(tg["decision"].sum()),
                      "warmup_rows_excluded": int(warm),
                      "decision_rows_after_warmup": int((tg["decision"] & (idx >= warm)).sum()),
                      "train_minutes": int(len(rows)),
                      "train_pairs": int(k[rows].sum()),
                      "pairs_per_head": {M.HEAD_NAMES[h]: int(np.isfinite(y[rows, h]).sum()) for h in range(3)},
                      "k_hist": {str(v): int((k[rows] == v).sum()) for v in (1, 2, 3)},
                      "first_train_row": int(rows[0]) if len(rows) else None,
                      "last_train_row": int(rows[-1]) if len(rows) else None,
                      "hold_left_nonzero_train": int((tg["state_hold_left"][rows] != 0).sum())}}
    if len(rows) and rows.max() >= i0:
        raise RuntimeError("training row at or after the evaluation start")
    del tg
    spec = json.loads((C.ROOT / po["features_spec"]).read_text())
    od = C.campaign_dir(cfg) / "oracles" / o
    base_cols = spec["base"]["columns"]
    if base_cols != sh.base_names or spec["columns"][:len(base_cols)] != base_cols:
        raise RuntimeError(f"{o}: BASE columns of the spec != shared BASE")
    checks = {}
    added = spec["columns"][len(base_cols):]
    if o == C.CONTROL:
        out.update(names={"BASE": base_cols, "BASEPLUS": base_cols}, checks=checks,
                   seconds_inputs=time.perf_counter() - t0)
        return out
    tab = pl.read_parquet(od / spec["files"]["table"], columns=["row", "minute_start"] + spec["columns"])
    if tab.height != i0 or not np.array_equal(tab["row"].to_numpy(), np.arange(i0)):
        raise RuntimeError(f"{o}: development table rows")
    if not np.array_equal(tab["minute_start"].dt.epoch("ns").to_numpy(), sh.ohlcv["minute_start_ns"][:i0]):
        raise RuntimeError(f"{o}: development table time grid")
    Xdev = tab.select(spec["columns"]).to_numpy()
    del tab
    checks["dev_base_equal_shared"] = bool(np.array_equal(Xdev[:, :len(base_cols)], sh.base_x[:i0], equal_nan=True))
    ev_parts = [sh.base_x[i0:]]
    gchk = []
    for g in spec["generators"]:
        sp = od / g["state_file"]
        if C.sha(sp) != g["state_sha256"]:
            raise RuntimeError(f"{o}: state file sha256 {sp.name}")
        gen, head = gen3.load_state(sp, g["family"], g["params"])
        if head.get("candles_processed") != i0:
            raise RuntimeError(f"{o}: state {sp.name} processed {head.get('candles_processed')} candles != {i0}")
        Zc = gen.run(sh.cols_eval)
        r = {"key": g["key"], "family": g["family"], "candles_processed_state": head.get("candles_processed"),
             "last_minute_state": head.get("last_minute_start")}
        if verify_full:
            Zf = gen3.make(g["family"], g["params"]).run(sh.cols_full)
            j0 = spec["columns"].index(g["columns"][0])
            r["continuation_equals_uninterrupted"] = bool(np.array_equal(Zf[i0:], Zc, equal_nan=True))
            r["development_equals_campaign_table"] = bool(np.array_equal(
                Zf[:i0], Xdev[:, j0:j0 + len(g["columns"])], equal_nan=True))
            del Zf
        gchk.append(r)
        ev_parts.append(Zc)
    checks["generators"] = gchk
    checks["continuation_ok"] = all(r.get("continuation_equals_uninterrupted", True) and
                                    r.get("development_equals_campaign_table", True) for r in gchk)
    if not (checks["continuation_ok"] and checks["dev_base_equal_shared"]):
        raise RuntimeError(f"{o}: feature continuation check failed: {checks}")
    Xev = np.column_stack(ev_parts)
    Xtr = Xdev[rows]
    del Xdev
    inf_tr, inf_ev = int(np.isinf(Xtr).sum()), int(np.isinf(Xev).sum())
    Xtr[np.isinf(Xtr)] = np.nan
    Xev[np.isinf(Xev)] = np.nan
    nb = len(base_cols)
    out.update(names={"BASE": base_cols, "BASEPLUS": spec["columns"]}, added=added,
               Xtr={"BASEPLUS": np.ascontiguousarray(Xtr), "BASE": np.ascontiguousarray(Xtr[:, :nb])},
               Xev={"BASEPLUS": np.ascontiguousarray(Xev), "BASE": np.ascontiguousarray(Xev[:, :nb])},
               checks=dict(checks, inf_train_cells=inf_tr, inf_eval_cells=inf_ev,
                           nan_train_frac=float(np.isnan(Xtr).mean()), nan_eval_frac=float(np.isnan(Xev).mean())),
               seconds_inputs=time.perf_counter() - t0)
    return out


# ================================================================================================ replay of a path
def months(hz, path: dict, equity_final: float, equity0: float) -> list[dict]:
    """Monthly results of one continuous account (no reset): equity at the end of each calendar month (mark at
    the close of its last minute; the last month ends with the booked final equity)."""
    t = hz.m.t_ns
    mon = t.astype("datetime64[ns]").astype("datetime64[M]")
    out, e_prev = [], equity0
    u = np.unique(mon)
    for i, mo in enumerate(u):
        ii = np.flatnonzero(mon == mo)
        last = min(int(ii[-1]), hz.L)
        e_end = equity_final if (i == len(u) - 1 or last >= hz.L) else float(path["equity"][last])
        out.append({"month": str(mo), "minutes": int(len(ii)), "equity_start": e_prev, "equity_end": e_end,
                    "return": e_end / e_prev - 1 if e_prev > 0 else None,
                    "log_return": math.log(e_end / e_prev) if e_prev > 0 and e_end > 0 else None})
        e_prev = e_end
    return out


def concentration(mons: list[dict], equity0: float) -> dict:
    lr = [m_["log_return"] for m_ in mons if m_["log_return"] is not None]
    tot = sum(lr)
    pnl = [m_["equity_end"] - m_["equity_start"] for m_ in mons]
    pos = [x for x in lr if x > 0]
    return {"total_log_return": tot, "months_positive": len(pos), "months": len(lr),
            "best_month_share_of_total_log": (max(lr) / tot) if lr and tot > 0 else None,
            "best_month": max(mons, key=lambda m_: m_["log_return"] if m_["log_return"] is not None else -1e300)[
                "month"] if mons else None,
            "pnl_by_month": pnl}


def summarize_replay(hz, rep, equity0: float) -> dict:
    S = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in rep.summary.items()}
    mons = months(hz, rep.path, S["equity_final"], equity0)
    S["months"] = mons
    S["concentration"] = concentration(mons, equity0)
    tr = rep.trades.filter(pl.col("status") == "filled")
    if len(tr):
        hold = (tr["exit_time_ns"] - tr["entry_time_ns"]).to_numpy() / 60e9
        S["hold_median_min"] = float(np.median(hold))
        S["hold_min_min"] = float(hold.min())
        S["trades_long"] = int((tr["side"] > 0).sum())
        S["trades_short"] = int((tr["side"] < 0).sum())
        S["win_rate"] = float((tr["net"] > 0).mean())
    return S


def equity_frame(hz, rep) -> pl.DataFrame:
    p = rep.path
    return pl.DataFrame({"t_ns": p["t_ns"], "equity": p["equity"], "qty": p["qty"], "cash": p["cash"],
                         "drawdown": p["drawdown"]})


def control_trades(hz, side: int) -> np.ndarray:
    from ..oracle_solver import TRADE_DTYPE
    tr = np.zeros(0 if side == 0 else 1, dtype=TRADE_DTYPE)
    if side:
        j = int(np.flatnonzero(hz.exe[1:hz.L + 1])[0]) + 1
        tr[0] = (j, hz.L + 1, side, True)
    return tr


# ================================================================================================ reference X
def reference(o: str, plan: dict, run_dir: Path, threads: int) -> dict:
    """Exact optimum of (K_eval, h_min) on the evaluation period from FLAT / 10 000 USDC (solve_family), booked
    by the replay: the Oracle's X. Written once (resume skips a complete file of the same run)."""
    from .. import oracle_budget as ob
    from ..oracle_family import _check_fh
    from ..oracle_reference import compare
    from ..replay import replay
    fn = run_dir / "reference" / f"{o}.json"
    if fn.exists():
        r = json.loads(fn.read_text())
        if r.get("run_id") == plan["run_id"] and r.get("complete"):
            return r
    m, hz, g = C.eval_grid(run_dir)
    po = plan["oracles"][o]
    K, h = po["K_eval"], po["h_min"]
    t0 = time.perf_counter()
    sol = ob.solve_family(g, K, h, threads=threads, seg_mb=2000.0, ckpt_ram_mb=4000.0,
                          spill_dir=run_dir / "reference" / f"_spill_{o}")
    solve_s = time.perf_counter() - t0
    rep = replay(hz, sol.trades, g.equity0, run_id=f"ref_{o}")
    cmp = compare(sol, rep) if sol.n_trades else {"trades_solver": 0, "trades_replay": 0,
                                                    "consistent": rep.summary["equity_final"] == sol.objective}
    S = summarize_replay(hz, rep, g.equity0)
    rel = abs(S["equity_final"] / sol.objective - 1) if sol.objective > 0 else None
    r = {"run_id": plan["run_id"], "oracle": o, "f": po["f"], "h_min": h, "K_eval": K, "status": sol.status,
         "objective_solver": float(sol.objective), "log_opt": math.log(sol.objective / g.equity0),
         "n_trades": int(sol.n_trades), "replay_vs_solver_rel": rel, "replay_consistent": bool(rel is not None and
                                                                                               rel <= 1e-9),
         "constraints_ok": _check_fh(sol.trades, K, ob.eff_hold(h)), "compare": cmp,
         "solver_stats": {k: v for k, v in sol.stats.items() if isinstance(v, (int, float, str, type(None)))},
         "solve_seconds": solve_s, "summary": S,
         "definition": "exact optimum of the same (K_eval, h_min) on [eval_start, eval_end) alone, FLAT / 10 000 USDC "
                       "at the start, same costs and terminal close as the Student; hindsight teacher (never an input "
                       "of the Student); not a slice of the full / calibration path",
         "complete": True, "t": _now()}
    d = run_dir / "reference"
    atomic_write_parquet(rep.trades, d / f"{o}_trades.parquet")
    atomic_write_parquet(equity_frame(hz, rep), d / f"{o}_equity.parquet")
    atomic_write_json(r, fn)
    return r


def controls(plan: dict, run_dir: Path) -> dict:
    from ..replay import replay
    fn = run_dir / "reference" / "controls.json"
    if fn.exists():
        r = json.loads(fn.read_text())
        if r.get("run_id") == plan["run_id"]:
            return r
    m, hz, g = C.eval_grid(run_dir)
    out = {"run_id": plan["run_id"], "controls": {}}
    for name, s in (("FLAT", 0), ("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        tr = control_trades(hz, s)
        rep = replay(hz, tr, g.equity0, run_id=name)
        out["controls"][name] = {"trades": [dict(entry=int(x["entry"]), exit=int(x["exit"]), side=int(x["side"]),
                                                 terminal=bool(x["terminal"])) for x in tr],
                                 "summary": summarize_replay(hz, rep, g.equity0)}
        atomic_write_parquet(equity_frame(hz, rep), run_dir / "reference" / f"control_{name}_equity.parquet")
    out["note"] = ("economic controls in the same contract (entry at the first executable open >= t = 1, terminal "
                   "close at the end of minute L); they need not satisfy any Oracle's K / h_min")
    atomic_write_json(out, fn)
    return out


# ================================================================================================ one variant
def _vdir(run_dir: Path, vid: str) -> Path:
    return run_dir / "variants" / vid


def variant_done(run_dir: Path, vid: str, run_id: str) -> bool:
    f = _vdir(run_dir, vid) / "result.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return r.get("run_id") == run_id and r.get("complete") is True


def fit_model(model: str, Xtr: np.ndarray, Y: np.ndarray, W: np.ndarray, names: list[str], cfg: dict,
              threads: int, vd: Path):
    """Fit, save, reload. Returns (Flat of the RELOADED model, info, in-memory predictor for the save check)."""
    t0 = time.perf_counter()
    if model == "ridge":
        fl, info = M.ridge_fit(Xtr, Y, W, cfg["models"]["ridge"]["lambda"])
        M.ridge_save(fl, vd / "model_ridge.npz", {"names": names, "info": info})
        fit_s = time.perf_counter() - t0
        fl2, _ = M.ridge_load(vd / "model_ridge.npz")
        info["files"] = {"model": "model_ridge.npz"}
        return fl2, dict(info, fit_seconds=fit_s), fl
    params = M.lgbm_params(cfg, model, threads)
    boosters, info = M.lgbm_fit(Xtr, Y, W, params, names)
    fit_s = time.perf_counter() - t0
    files = M.lgbm_save(boosters, vd / "model")
    loaded = M.lgbm_load(vd / "model", files)
    fl = M.compile_trees(loaded, Xtr.shape[1])
    info.update(params=params, files={h: f"model/{f}" for h, f in files.items()}, fit_seconds=fit_s)
    return fl, info, boosters


def run_variant(o: str, arm: str, model: str, inp: dict, plan: dict, cfg: dict, run_dir: Path,
                threads: int) -> dict:
    from .. import oracle_budget as ob
    from ..oracle_family import _check_fh
    from ..replay import replay
    vid = C.variant_id(o, arm, model)
    vd = _vdir(run_dir, vid)
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    m, hz, g = C.eval_grid(run_dir)
    po = plan["oracles"][o]
    K, h = po["K_eval"], po["h_min"]
    Xtr_m, Xev_m = inp["Xtr"][arm], inp["Xev"][arm]
    names = inp["names"][arm] + inp["ctx_names"]
    Xtr = np.ascontiguousarray(np.column_stack([Xtr_m, inp["ctx"]]))
    fl, info, mem = fit_model(model, Xtr, inp["Y"], inp["W"], names, cfg, threads, vd)
    del Xtr
    # teacher-forced diagnostic on the training minutes (reference states, in-sample)
    rows_tr = np.arange(Xtr_m.shape[0], dtype=np.int64)
    pred_tr = M.predict_rows(Xtr_m, inp["ctx"], rows_tr, *fl.args())
    Y, k = inp["Y"], inp["k"]
    se = np.where(np.isfinite(Y), (pred_tr - Y) ** 2, 0.0).sum(axis=1) / k
    se0 = np.where(np.isfinite(Y), Y ** 2, 0.0).sum(axis=1) / k
    sign_ok = np.where(np.isfinite(Y), np.sign(pred_tr) == np.sign(Y), False).sum() / np.isfinite(Y).sum()
    # standalone replay on the Student's own account
    t1 = time.perf_counter()
    sim = P.simulate(g, Xev_m, K, h, fl, inp["budget_ctx"])
    rep = replay(hz, sim["trades"], g.equity0, run_id=vid)
    replay_s = time.perf_counter() - t1
    lg = sim["log"]
    # predictions used in the decisions == library predictions (and == the in-memory model before saving)
    dec = np.flatnonzero(np.isfinite(lg["pred"]).any(axis=1))
    ctx_dec = np.column_stack([(lg["side_before"][dec] > 0).astype(float), (lg["side_before"][dec] < 0).astype(float),
                               lg["hold_left"][dec].astype(float)] +
                              ([lg["budget_rate"][dec]] if inp["budget_ctx"] else []))
    Xdec = np.column_stack([Xev_m[dec], ctx_dec]) if len(dec) else np.zeros((0, len(names)))
    pcheck = {"rows": int(len(dec))}
    if len(dec):
        used = lg["pred"][dec]
        if model == "ridge":
            Z = (np.where(np.isfinite(Xdec), Xdec, fl.med[None, :]) - fl.mu) / fl.sd
            lib = fl.b[None, :] + Z @ fl.beta.T
            mem_p = M.predict_rows(np.ascontiguousarray(Xdec), np.zeros((len(dec), 0)),
                                   np.arange(len(dec), dtype=np.int64), *mem.args())
        else:
            lib = np.column_stack([mem[hh].predict(Xdec, num_threads=threads) if hh in mem else
                                   np.full(len(dec), np.nan) for hh in range(3)])
            loaded = M.lgbm_load(vd / "model", {hn: Path(f).name for hn, f in info["files"].items()})
            mem_p = np.column_stack([loaded[hh].predict(Xdec, num_threads=threads) if hh in loaded else
                                     np.full(len(dec), np.nan) for hh in range(3)])
        msk = np.isfinite(used)
        pcheck["max_abs_kernel_vs_library"] = float(np.max(np.abs(used[msk] - lib[msk]))) if msk.any() else 0.0
        pcheck["max_abs_saved_vs_memory"] = float(np.nanmax(np.abs(mem_p - lib))) if np.isfinite(lib).any() else 0.0
        pcheck["tolerance"] = 1e-9 if model == "ridge" else 0.0
        pcheck["ok"] = bool(pcheck["max_abs_kernel_vs_library"] <= max(pcheck["tolerance"], 1e-12) and
                            pcheck["max_abs_saved_vs_memory"] <= 1e-12)
    else:
        pcheck["ok"] = True
    S = summarize_replay(hz, rep, g.equity0)
    tr = sim["trades"]
    rel = abs(S["equity_final"] / sim["cash_final_solver"] - 1) if sim["cash_final_solver"] > 0 else None
    choice = lg["choice"]
    act = lg["action"]
    legal_nohead = int(sum(((lg["reason"][:, a + 1] == 0) & ~fl.head_ok[a]).sum() for a in range(3)))
    res = {
        "run_id": plan["run_id"], "variant_id": vid, "oracle": o, "f": po["f"], "h_min": h, "K_eval": K,
        "K_calibration": po["K_calibration"], "arm": arm, "model": model,
        "n_market_features": len(inp["names"][arm]), "n_context": len(inp["ctx_names"]),
        "n_features": len(names), "feature_names": names,
        "train": dict(inp["counts"], start=plan["data"]["train_start"], end_exclusive=plan["data"]["train_end_exclusive"]),
        "eval": {"start": plan["data"]["eval_start"], "end_exclusive": plan["data"]["eval_end_exclusive"],
                 "minutes": int(g.n), "terminal_minute": int(g.L), "executable_minutes": int(g.exe.sum()),
                 "decision_rows_with_prediction": int(len(dec))},
        "model_info": info, "heads_available": fl.head_ok.tolist(),
        "teacher_forced": {"loss": float(se.mean()), "loss_zero_prediction": float(se0.mean()),
                           "sign_agreement": float(sign_ok), "note": "in-sample, on the teacher's reference states"},
        "prediction_check": pcheck,
        "decisions": {"actions": {ACTION_NAMES[a]: int((act == a).sum()) for a in range(4)},
                      "choices": {P.CHOICES[c]: int((choice == c).sum()) for c in range(5)},
                      "legal_action_without_head_minutes": legal_nohead,
                      "openings": sim["openings"]},
        "checks": {"booking_vs_kernel_rel": rel, "booking_consistent": bool(rel is not None and rel <= 1e-9),
                   "entries_refused": S["n_entries_refused"], "constraints_ok": _check_fh(tr, K, ob.eff_hold(h)),
                   "openings_le_K": K is None or len(tr) <= K},
        "summary": S, "fit_seconds": info.get("fit_seconds"), "replay_seconds": replay_s,
        "seconds": time.perf_counter() - t0, "peak_rss_gb": _rss_gb(), "complete": True, "t": _now()}
    ok = pcheck["ok"] and res["checks"]["booking_consistent"] and res["checks"]["constraints_ok"] and \
        res["checks"]["entries_refused"] == 0
    res["status"] = "COMPLETE" if ok else "CHECK_FAILED"
    # artefacts (result.json last = completion marker)
    dl = pl.DataFrame({"t": np.arange(g.n, dtype=np.int32), "minute_start_ns": hz.m.t_ns,
                       "side_before": lg["side_before"], "used_before": lg["used_before"],
                       "hold_left": lg["hold_left"], "budget_rate": lg["budget_rate"],
                       "cash_before_solver": lg["cash_before_solver"],
                       **{f"reason_{ACTION_NAMES[a].lower()}": lg["reason"][:, a] for a in range(4)},
                       **{f"pred_{M.HEAD_NAMES[a]}": lg["pred"][:, a] for a in range(3)},
                       "action": act, "choice": choice,
                       "fill_idx": np.where(act > 0, np.arange(g.n) + 1, -1).astype(np.int32)})
    atomic_write_parquet(dl, vd / "decisions.parquet")
    atomic_write_parquet(rep.trades, vd / "trades.parquet")
    atomic_write_parquet(rep.ledger, vd / "ledger.parquet")
    atomic_write_parquet(equity_frame(hz, rep), vd / "equity.parquet")
    atomic_write_json(res, vd / "result.json")
    return res


def run_control_f0(plan: dict, cfg: dict, run_dir: Path, inp: dict) -> dict:
    """f0: no legal action besides KEEP (K = 0); no model is fitted, the kernel runs with no heads."""
    from ..replay import replay
    o = C.CONTROL
    vid = C.variant_id(o, "BASE", "none")
    vd = _vdir(run_dir, vid)
    m, hz, g = C.eval_grid(run_dir)
    po = plan["oracles"][o]
    fl = M.Flat(M.KIND_NONE, np.zeros(3, bool), 0)
    sim = P.simulate(g, np.zeros((g.n, 0)), po["K_eval"], po["h_min"], fl, True)
    rep = replay(hz, sim["trades"], g.equity0, run_id=vid)
    lg = sim["log"]
    legal_alt = int((lg["reason"][:, 1:] == 0).sum())
    S = summarize_replay(hz, rep, g.equity0)
    res = {"run_id": plan["run_id"], "variant_id": vid, "oracle": o, "f": 0.0, "h_min": po["h_min"],
           "K_eval": po["K_eval"], "arm": "BASE=BASEPLUS", "model": "none (FLAT control)",
           "train": inp["counts"], "legal_non_keep_minutes_eval": legal_alt,
           "summary": S, "status": "COMPLETE" if (len(sim["trades"]) == 0 and legal_alt == 0 and
                                                 S["equity_final"] == g.equity0 and
                                                 inp["counts"]["train_minutes"] == 0) else "CHECK_FAILED",
           "complete": True, "t": _now()}
    atomic_write_parquet(equity_frame(hz, rep), vd / "equity.parquet")
    atomic_write_json(res, vd / "result.json")
    return res


def run_oracle(o: str, plan: dict, cfg: dict, run_dir: Path, threads: int, log=print) -> list[dict]:
    """All variants of one Oracle (resume: complete variants of the same run are skipped)."""
    todo = [(a, mo) for a in C.ARMS for mo in C.MODELS if not variant_done(run_dir, C.variant_id(o, a, mo),
                                                                           plan["run_id"])]
    if o == C.CONTROL:
        if variant_done(run_dir, C.variant_id(o, "BASE", "none"), plan["run_id"]):
            return []
        todo = []
    elif not todo:
        return []
    sh = Shared.get(cfg)
    inp = oracle_inputs(o, cfg, plan, sh)
    od = run_dir / "oracles" / o
    atomic_write_json({"oracle": o, "counts": inp["counts"], "checks": inp["checks"], "ctx_names": inp["ctx_names"],
                       "names": inp["names"], "seconds_inputs": inp["seconds_inputs"], "run_id": plan["run_id"]},
                      od / "inputs.json")
    if o == C.CONTROL:
        return [run_control_f0(plan, cfg, run_dir, inp)]
    out = []
    for a, mo in todo:
        t0 = time.perf_counter()
        r = run_variant(o, a, mo, inp, plan, cfg, run_dir, threads)
        S = r["summary"]
        log(f"[{_now()[:19]}] {r['variant_id']}: {r['status']} ret {S['net_return']:+.4f} trades {S['n_trades']} "
            f"fit {r['fit_seconds']:.0f}s replay {r['replay_seconds']:.1f}s total {time.perf_counter() - t0:.0f}s")
        out.append(r)
    return out
