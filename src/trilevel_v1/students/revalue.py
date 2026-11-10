"""Stage A of the v2 pilot: the 144 saved v1 models (and the f0 control) replayed again, without refit, with the
mtm_v2 legality and valuation (docs/simple_students_v2_contract.md §4). Label: legacy_model_revalued_mtm.

Same frozen features as v1 (generator states continued through 2026-08-01, no reset), same own-account context and
decision rule; only the end-of-period rule changes (openings no longer need a legal exit before the end; an open
position is valued at the end without a fill or fee). Checks: decisions and predictions equal v1 on every minute
before the first divergence (they can only diverge near the end, where an opening became legal); booking = kernel
cash; reloaded model = stored model files."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import common as C
from . import models as M
from . import pipeline as PL
from . import policy as P
from . import v2common as V

LABEL = "legacy_model_revalued_mtm"


def mtm_grid(v1d: Path):
    from .. import oracle_budget as ob
    m, hz, g_old = C.eval_grid(v1d)
    key = ("mtm", str(v1d))
    if key not in C._GRID:
        C._GRID[key] = ob.prepare(hz, terminal=V.TERMINAL)
    return m, hz, C._GRID[key]


def load_model(vd: Path, res: dict):
    if res["model"] == "ridge":
        fl, _ = M.ridge_load(vd / "model_ridge.npz")
        return fl
    files = {h: Path(f).name for h, f in res["model_info"]["files"].items()}
    loaded = M.lgbm_load(vd / "model", files)
    return M.compile_trees(loaded, res["n_features"])


def check_trades(trades, K, h_eff) -> bool:
    """K and h_min of the own account; a position open at the valuation end is not an exit (mtm_v2)."""
    ok_k = K is None or len(trades) <= K
    ok_h = all(int(t["exit"]) - int(t["entry"]) >= h_eff for t in trades if not t["terminal"])
    return bool(ok_k and ok_h)


def summarize(hz, rep, equity0):
    S = PL.summarize_replay(hz, rep, equity0)
    S["open_position"] = rep.open_position
    return S


def compare_v1(v1_vd: Path, lg: dict, n: int) -> dict:
    """First minute where the action differs from v1; predictions / actions equal before it."""
    a = pl.read_parquet(v1_vd / "decisions.parquet")
    act1 = a["action"].to_numpy()
    act2 = lg["action"]
    diff = np.flatnonzero(act1 != act2)
    t_div = int(diff[0]) if len(diff) else n
    pc = [f"pred_{h}" for h in M.HEAD_NAMES]
    p1 = np.column_stack([a[c].to_numpy() for c in pc])[:t_div]
    p2 = lg["pred"][:t_div]
    both = np.isfinite(p1) & np.isfinite(p2)
    # a prediction can only be new (an opening that became legal near the end), never lost or changed
    same_pred = bool(np.array_equal(p1[both], p2[both]) and not np.any(np.isfinite(p1) & ~np.isfinite(p2)))
    new_pred = int((np.isfinite(p2) & ~np.isfinite(p1)).sum())
    same_state = bool(np.array_equal(a["side_before"].to_numpy()[:t_div], lg["side_before"][:t_div]) and
                      np.array_equal(a["used_before"].to_numpy()[:t_div], lg["used_before"][:t_div]))
    return {"first_divergence_t": t_div, "minutes_before_end_at_divergence": int(n - t_div),
            "predictions_equal_before": same_pred, "predictions_new_legal_before": new_pred, "states_equal_before": same_state,
            "ok": same_pred and same_state}


def v1_terminal_fee(v1_vd: Path) -> dict:
    tr = pl.read_parquet(v1_vd / "trades.parquet")
    t = tr.filter(pl.col("terminal") & (pl.col("status") == "filled"))
    return {"v1_terminal_trade": t.height > 0, "v1_terminal_exit_fee": float(t["exit_fee"].sum()) if t.height else 0.0,
            "v1_n_trades": int(tr.filter(pl.col("status") == "filled").height)}


def revalue_variant(o: str, arm: str, model: str, inp: dict, plan1: dict, v1d: Path, out: Path, key: str) -> dict:
    from ..replay import replay
    vid = C.variant_id(o, arm, model)
    v1_vd = v1d / "variants" / vid
    res1 = json.loads((v1_vd / "result.json").read_text())
    vd = out / "variants" / vid
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    m, hz, g = mtm_grid(v1d)
    po = plan1["oracles"][o]
    K, h = po["K_eval"], po["h_min"]
    fl = load_model(v1_vd, res1)
    Xev = inp["Xev"][arm]
    if Xev.shape[1] + len(inp["ctx_names"]) != res1["n_features"]:
        raise RuntimeError(f"{vid}: feature count differs from v1")
    sim = P.simulate(g, Xev, K, h, fl, inp["budget_ctx"])
    rep = replay(hz, sim["trades"], g.equity0, run_id=f"A_{vid}", terminal=V.TERMINAL)
    S = summarize(hz, rep, g.equity0)
    lg = sim["log"]
    cmpv = compare_v1(v1_vd, lg, g.n)
    rel = abs(S["equity_final"] / sim["cash_final_solver"] - 1) if sim["cash_final_solver"] > 0 else None
    S1 = res1["summary"]
    fee = v1_terminal_fee(v1_vd)
    paired = {"equity_final_v1": S1["equity_final"], "equity_final_mtm": S["equity_final"],
              "pnl_diff_mtm_minus_v1": S["equity_final"] - S1["equity_final"],
              "net_return_v1": S1["net_return"], "net_return_mtm": S["net_return"],
              "saved_fictitious_exit_fee": fee["v1_terminal_exit_fee"] if (fee["v1_terminal_trade"] and
                                                                          rep.open_position is not None) else 0.0,
              **fee}
    ok = cmpv["ok"] and rel is not None and rel <= 1e-9 and check_trades(sim["trades"], K, max(1, h)) and \
        S["n_entries_refused"] == 0 and abs(S["accounting_residual"]) <= 1e-6 * max(1.0, abs(S["equity_final"]))
    res = {"stage": "A", "label": LABEL, "key": key, "variant_id": vid, "oracle": o, "arm": arm, "model": model,
           "f": po["f"], "h_min": h, "K_eval": K, "terminal_semantics": V.TERMINAL,
           "trained_on": "close_v1 targets (v1 run, not refitted)", "v1_variant_dir": str(v1_vd.relative_to(C.ROOT)),
           "summary": S, "paired_vs_v1": paired, "compare_v1_decisions": cmpv,
           "decisions": {"actions": {PL.ACTION_NAMES[a]: int((lg["action"] == a).sum()) for a in range(4)},
                         "openings": sim["openings"]},
           "checks": {"booking_vs_kernel_rel": rel, "constraints_ok": check_trades(sim["trades"], K, max(1, h))},
           "status": "COMPLETE" if ok else "CHECK_FAILED", "seconds": time.perf_counter() - t0,
           "complete": True, "t": V.now()}
    atomic_write_parquet(pl.DataFrame({"t": np.arange(g.n, dtype=np.int32), "side_before": lg["side_before"],
                                       "used_before": lg["used_before"], "hold_left": lg["hold_left"],
                                       "action": lg["action"], "choice": lg["choice"],
                                       **{f"pred_{M.HEAD_NAMES[a]}": lg["pred"][:, a] for a in range(3)}}),
                         vd / "decisions.parquet")
    atomic_write_parquet(rep.trades, vd / "trades.parquet")
    atomic_write_parquet(rep.ledger, vd / "ledger.parquet")
    atomic_write_parquet(PL.equity_frame(hz, rep), vd / "equity.parquet")
    atomic_write_json(res, vd / "result.json")
    return res


def done(out: Path, vid: str, key: str) -> bool:
    f = out / "variants" / vid / "result.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return r.get("complete") and r.get("key") == key


def revalue_oracle(o: str, cfg: dict, out: str, key: str, threads: int) -> list[dict]:
    import os
    for k in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[k] = str(threads)
    from ..featgen.campaign4 import high_qos
    high_qos()
    out = Path(out)
    v1d = V.v1_dir(cfg)
    plan1 = json.loads((v1d / "plan.json").read_text())
    cfg1 = C.load_config()
    if o == C.CONTROL:
        return [revalue_f0(plan1, v1d, out, key)]
    todo = [(a, mo) for a in C.ARMS for mo in C.MODELS if not done(out, C.variant_id(o, a, mo), key)]
    if not todo:
        return []
    sh = PL.Shared.get(cfg1)
    inp = PL.oracle_inputs(o, cfg1, plan1, sh, verify_full=False)
    return [revalue_variant(o, a, mo, inp, plan1, v1d, out, key) for a, mo in todo]


def revalue_f0(plan1, v1d, out, key) -> dict:
    from ..replay import replay
    o = C.CONTROL
    vid = C.variant_id(o, "BASE", "none")
    m, hz, g = mtm_grid(v1d)
    po = plan1["oracles"][o]
    fl = M.Flat(M.KIND_NONE, np.zeros(3, bool), 0)
    sim = P.simulate(g, np.zeros((g.n, 0)), po["K_eval"], po["h_min"], fl, True)
    rep = replay(hz, sim["trades"], g.equity0, run_id=f"A_{vid}", terminal=V.TERMINAL)
    S = summarize(hz, rep, g.equity0)
    res = {"stage": "A", "label": "control (no model)", "key": key, "variant_id": vid, "oracle": o, "K_eval": 0,
           "summary": S, "status": "COMPLETE" if (len(sim["trades"]) == 0 and S["equity_final"] == g.equity0)
           else "CHECK_FAILED", "complete": True, "t": V.now()}
    (out / "variants" / vid).mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, out / "variants" / vid / "result.json")
    return res


def controls(cfg: dict, out: Path) -> dict:
    from ..replay import replay
    v1d = V.v1_dir(cfg)
    m, hz, g = mtm_grid(v1d)
    res = {"terminal_semantics": V.TERMINAL, "controls": {}}
    for name, s in (("FLAT", 0), ("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        tr = PL.control_trades(hz, s)
        rep = replay(hz, tr, g.equity0, run_id=f"A_{name}", terminal=V.TERMINAL)
        res["controls"][name] = {"summary": summarize(hz, rep, g.equity0)}
        atomic_write_parquet(PL.equity_frame(hz, rep), out / "controls" / f"{name}_equity.parquet")
    res["note"] = ("entry at the first executable open >= 1, held and valued at the end (no exit fill / fee); "
                   "they need not satisfy any Oracle's K / h_min")
    atomic_write_json(res, out / "controls" / "controls.json")
    return res


def run_stage(cfg: dict, procs: int, threads: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    rd = V.run_dir(cfg)
    out = rd / "A"
    out.mkdir(parents=True, exist_ok=True)
    key = V.code_hash(V.MOD_A)
    v1d = V.v1_dir(cfg)
    plan1 = json.loads((v1d / "plan.json").read_text())
    atomic_write_json({"stage": "A", "key": key, "v1_run_id": plan1["run_id"], "label": LABEL,
                       "terminal_semantics": V.TERMINAL, "config_sha256": C.sha(V.CONFIG), "t": V.now(),
                       "scope": cfg["stage_a"]}, out / "plan_A.json")
    t0 = time.perf_counter()
    controls(cfg, out)
    ors = sorted(plan1["oracles"], key=lambda o: (o == C.CONTROL, -plan1["oracles"][o]["n_added"], o))
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(revalue_oracle, o, cfg, str(out), key, threads): o for o in ors}
        for f in as_completed(futs):
            o = futs[f]
            try:
                rs = f.result()
            except Exception as e:  # noqa: BLE001 - status, never a zero result
                atomic_write_json({"oracle": o, "error": repr(e), "t": V.now()}, out / "errors" / f"{o}.json")
                V.log(f"A ERROR {o}: {e!r}")
                continue
            for r in rs:
                V.log(f"A {r['variant_id']}: {r['status']} ret {r['summary']['net_return']:+.4f}")
    st = collect(out, key)
    st["seconds"] = time.perf_counter() - t0
    atomic_write_json(st, out / "status_A.json")
    return st


def collect(out: Path, key: str) -> dict:
    rs = [json.loads(f.read_text()) for f in sorted((out / "variants").glob("*/result.json"))]
    rs = [r for r in rs if r.get("key") == key]
    n_ok = sum(r["status"] == "COMPLETE" for r in rs)
    return {"stage": "A", "key": key, "variants": len(rs), "complete": n_ok,
            "status": "COMPLETE" if n_ok == 145 else ("PARTIAL" if rs else "NOT_STARTED"), "t": V.now()}
