"""Stage B models of the v2 pilot (docs/simple_students_v2_contract.md §5-§6): for each pilot Oracle with a complete
mtm_v2 teacher table, the L2 baseline (v1 LightGBM-15, three heads, KEEP = 0) and the action-choosing Student pi0
(students/soft.py), each fitted once on the whole allowed training range, frozen, and replayed standalone on the
evaluation period with mtm_v2. Then the frozen C rule (median of pi0 - L2 PnL strictly > 0)."""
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
from . import soft as SO
from . import v2common as V

ACTS = ("keep", "close", "to_long", "to_short")


# ------------------------------------------------------------------------------------------------ inputs
def market_matrices(o: str, cfg1: dict, plan1: dict, sh) -> dict:
    """Frozen BASE+ of the Oracle: development table (rows 0..i0-1) and the evaluation period continued from the
    saved end-of-development generator states (as v1 pipeline.oracle_inputs, without the v1 targets)."""
    from ..featgen import gen3
    po = plan1["oracles"][o]
    i0 = sh.i0
    spec = json.loads((C.ROOT / po["features_spec"]).read_text())
    if C.sha(C.ROOT / po["features_spec"]) != po["features_spec_sha256"]:
        raise RuntimeError(f"{o}: feature spec sha256")
    od = C.campaign_dir(cfg1) / "oracles" / o
    base_cols = spec["base"]["columns"]
    if base_cols != sh.base_names:
        raise RuntimeError(f"{o}: BASE columns")
    tab = pl.read_parquet(od / spec["files"]["table"], columns=["row", "minute_start"] + spec["columns"])
    if tab.height != i0 or not np.array_equal(tab["row"].to_numpy(), np.arange(i0)):
        raise RuntimeError(f"{o}: development table rows")
    if not np.array_equal(tab["minute_start"].dt.epoch("ns").to_numpy(), sh.ohlcv["minute_start_ns"][:i0]):
        raise RuntimeError(f"{o}: development table time grid")
    Xdev = tab.select(spec["columns"]).to_numpy()
    del tab
    if not np.array_equal(Xdev[:, :len(base_cols)], sh.base_x[:i0], equal_nan=True):
        raise RuntimeError(f"{o}: BASE of the table != shared BASE")
    parts = [sh.base_x[i0:]]
    for gsp in spec["generators"]:
        sp = od / gsp["state_file"]
        if C.sha(sp) != gsp["state_sha256"]:
            raise RuntimeError(f"{o}: state sha256 {sp.name}")
        gen, head = gen3.load_state(sp, gsp["family"], gsp["params"])
        if head.get("candles_processed") != i0:
            raise RuntimeError(f"{o}: state candles {head.get('candles_processed')} != {i0}")
        parts.append(gen.run(sh.cols_eval))
    Xev = np.column_stack(parts)
    Xdev[np.isinf(Xdev)] = np.nan
    Xev[np.isinf(Xev)] = np.nan
    return {"Xdev": Xdev, "Xev": np.ascontiguousarray(Xev), "names": spec["columns"]}


def load_teacher(o: str, tdir: Path) -> dict:
    df = pl.read_parquet(tdir / f"targets_{o}.parquet").sort("decision_idx")
    n = df.height
    if not np.array_equal(df["decision_idx"].to_numpy(), np.arange(n)):
        raise RuntimeError("decision_idx")

    def arr(c):
        return df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
    legal = np.column_stack([(df[f"{a}_reason"] == 0).to_numpy() for a in ACTS])
    exact = np.column_stack([df[f"{a}_qstat"].is_in([0, 1]).to_numpy() for a in ACTS])
    y = np.column_stack([arr(f"{a}_target") for a in ACTS])          # KEEP column 0 where KEEP exact
    decision = (df["row_status"] == 0).to_numpy() & legal[:, 0] & exact[:, 0]
    return {"n": n, "y": y, "legal": legal, "exact": exact, "decision": decision,
            "complete": df["row_complete"].to_numpy(), "side": arr("state_side"),
            "hold_left": arr("state_hold_left_min"), "left": arr("state_left")}


def train_rows(tg: dict, warm: int, i0: int, budget: bool) -> dict:
    y3 = tg["y"][:, 1:]
    k = np.isfinite(y3).sum(axis=1)
    idx = np.arange(tg["n"])
    mask = tg["decision"] & (idx >= warm) & (k > 0)
    rows = np.flatnonzero(mask)
    if len(rows) and rows.max() >= i0:
        raise RuntimeError("training row at or after 2026-08-01")
    side = tg["side"][rows]
    rem = np.maximum((tg["n"] - rows) / 1440.0, 1.0 / 1440.0)
    ctx = [(side > 0).astype(float), (side < 0).astype(float), tg["hold_left"][rows]]
    names = ["ctx_is_long", "ctx_is_short", "ctx_hold_left_min"]
    if budget:
        ctx.append(tg["left"][rows] / rem)
        names.append("ctx_budget_rate")
    comp = tg["complete"][rows] & np.all(~tg["legal"][rows] | tg["exact"][rows], axis=1)
    return {"rows": rows, "legal": tg["legal"][rows], "Y3": np.ascontiguousarray(y3[rows]), "k": k[rows], "W": 1.0 / k[rows],
            "ctx": np.ascontiguousarray(np.column_stack(ctx)), "ctx_names": names, "complete": comp,
            "incomplete_rows": int((~comp).sum()), "hold_left_nonzero": int((tg["hold_left"][rows] != 0).sum())}


# ------------------------------------------------------------------------------------------------ one variant
def _replay_result(vid, kind, o, po, g, hz, sim, Xev, ctx_budget, extra, vd: Path) -> dict:
    from ..replay import replay
    from .revalue import check_trades, summarize
    rep = replay(hz, sim["trades"], g.equity0, run_id=f"B_{vid}", terminal=V.TERMINAL)
    S = summarize(hz, rep, g.equity0)
    rel = abs(S["equity_final"] / sim["cash_final_solver"] - 1) if sim["cash_final_solver"] > 0 else None
    lg = sim["log"]
    K, h = po["K_eval"], po["h_min"]
    res = {"stage": "B", "variant_id": vid, "kind": kind, "oracle": o, "f": po["f"], "h_min": h, "K_eval": K,
           "terminal_semantics": V.TERMINAL, "summary": S,
           "decisions": {"actions": {PL.ACTION_NAMES[a]: int((lg["action"] == a).sum()) for a in range(4)},
                         "openings": sim["openings"]},
           "checks": {"booking_vs_kernel_rel": rel, "constraints_ok": check_trades(sim["trades"], K, max(1, h)),
                      "entries_refused": S["n_entries_refused"]}, **extra}
    ok = (rel is not None and rel <= 1e-9 and res["checks"]["constraints_ok"] and S["n_entries_refused"] == 0
          and extra.get("prediction_check", {}).get("ok", True))
    res["status"] = "COMPLETE" if ok else "CHECK_FAILED"
    npred = lg["pred"].shape[1]
    names = M.HEAD_NAMES if npred == 3 else SO.CLASS_NAMES
    atomic_write_parquet(pl.DataFrame({"t": np.arange(g.n, dtype=np.int32), "side_before": lg["side_before"],
                                       "used_before": lg["used_before"], "hold_left": lg["hold_left"],
                                       "budget_rate": lg["budget_rate"], "action": lg["action"],
                                       "choice": lg["choice"],
                                       **{f"reason_{ACTS[a]}": lg["reason"][:, a] for a in range(4)},
                                       **{f"pred_{names[a]}": lg["pred"][:, a] for a in range(npred)}}),
                         vd / "decisions.parquet")
    atomic_write_parquet(rep.trades, vd / "trades.parquet")
    atomic_write_parquet(rep.ledger, vd / "ledger.parquet")
    atomic_write_parquet(PL.equity_frame(hz, rep), vd / "equity.parquet")
    return res


def _ctx_dec(lg, dec, budget):
    return np.column_stack([(lg["side_before"][dec] > 0).astype(float), (lg["side_before"][dec] < 0).astype(float),
                            lg["hold_left"][dec].astype(float)] + ([lg["budget_rate"][dec]] if budget else []))


def run_l2(o, po, mm, tr, cfg1, g, hz, out, key, threads) -> dict:
    vid = f"{o}__BASEPLUS__l2_mtm"
    vd = out / "variants" / vid
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    names = mm["names"] + tr["ctx_names"]
    Xtr = np.ascontiguousarray(np.column_stack([mm["Xdev"][tr["rows"]], tr["ctx"]]))
    params = M.lgbm_params(cfg1, "lgbm15", threads)
    boosters, info = M.lgbm_fit(Xtr, tr["Y3"], tr["W"], params, names)
    files = M.lgbm_save(boosters, vd / "model")
    loaded = M.lgbm_load(vd / "model", files)
    fl = M.compile_trees(loaded, Xtr.shape[1])
    fit_s = time.perf_counter() - t0
    ptr = M.predict_rows(np.ascontiguousarray(Xtr), np.zeros((len(Xtr), 0)), np.arange(len(Xtr), dtype=np.int64),
                         *fl.args())
    Y, k = tr["Y3"], tr["k"]
    se = np.where(np.isfinite(Y), (ptr - Y) ** 2, 0.0).sum(axis=1) / k
    del Xtr
    sim = P.simulate(g, mm["Xev"], po["K_eval"], po["h_min"], fl, po["K_eval"] is not None)
    lg = sim["log"]
    dec = np.flatnonzero(np.isfinite(lg["pred"]).any(axis=1))
    pc = {"rows": int(len(dec)), "ok": True}
    if len(dec):
        Xd = np.column_stack([mm["Xev"][dec], _ctx_dec(lg, dec, po["K_eval"] is not None)])
        lib = np.column_stack([boosters[h].predict(Xd, num_threads=threads) if h in boosters else
                               np.full(len(dec), np.nan) for h in range(3)])
        used = lg["pred"][dec]
        msk = np.isfinite(used)
        pc["max_abs_kernel_vs_library"] = float(np.max(np.abs(used[msk] - lib[msk]))) if msk.any() else 0.0
        pc["ok"] = pc["max_abs_kernel_vs_library"] <= 1e-12
    extra = {"model": "LightGBM-15 regression L2 (v1 settings) on mtm_v2 targets", "model_info": dict(
        info, params=params, files=files, fit_seconds=fit_s), "teacher_forced_loss": float(se.mean()),
        "train_minutes": int(len(tr["rows"])), "prediction_check": pc, "key": key}
    res = _replay_result(vid, "l2_mtm", o, po, g, hz, sim, mm["Xev"], True, extra, vd)
    res["seconds"] = time.perf_counter() - t0
    atomic_write_json(res, vd / "result.json")
    return res


def run_pi0(o, po, mm, tr, cfg1, cfg, g, hz, out, key, threads) -> dict:
    vid = f"{o}__BASEPLUS__pi0"
    vd = out / "variants" / vid
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sel = tr["complete"]
    rows = tr["rows"][sel]
    A = np.column_stack([np.zeros(len(rows)), tr["Y3"][sel]])
    tgl = tr["legal"][sel]
    st = SO.soft_targets(A, tgl)
    G = st["G"]
    names = mm["names"] + tr["ctx_names"]
    base = {"oracle": o, "train_rows_complete": int(len(rows)), "rows_excluded_incomplete": int((~sel).sum()),
            "rows_G0": int((G == 0).sum()), "mean_G": float(G.mean()) if len(G) else 0.0, "key": key}
    if not len(rows) or not (G > 0).any():
        res = {"stage": "B", "variant_id": vid, "status": "NO_PREFERENCE", "note": "all G = 0: KEEP-tie predictor, "
               "no model fitted", **base, "complete": True}
        atomic_write_json(res, vd / "result.json")
        return res
    u = np.full(len(rows), 1.0 / G.mean())                # u = N / sum(G), training only
    X = np.ascontiguousarray(np.column_stack([mm["Xdev"][rows], tr["ctx"][sel]]))
    pc = cfg["stage_b"]["pi0"]
    params = M.lgbm_params(cfg1, "lgbm15", threads)
    for k_ in ("num_leaves", "max_depth", "learning_rate", "min_data_in_leaf", "lambda_l2", "max_bin"):
        params[k_] = pc[k_]
    bst, info = SO.fit(X, st["g"], G, tgl, u, params, names, pc["num_iterations"])
    fit_s = time.perf_counter() - t0
    fm = vd / "model" / "pi0.txt"
    fm.parent.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(fm))
    import lightgbm as lgb
    bl = lgb.Booster(model_file=str(fm))
    fl = SO.compile_multiclass(bl, X.shape[1])
    # in-sample diagnostics (teacher states): argmax agreement and mean regret of the chosen action
    lt = SO.logits_rows(X, np.zeros((len(X), 0)), np.arange(len(X), dtype=np.int64), fl.roots, fl.feat, fl.thr,
                        fl.left, fl.right, fl.dleft, fl.mtype, fl.val)
    ch = SO.choose(lt, tgl)
    reg = st["c"][np.arange(len(ch)), ch]
    tbest = np.nanargmax(np.where(tgl, A, -np.inf), axis=1)
    lib_tr = bst.predict(X[:2000], raw_score=True, num_threads=threads)
    del X
    sim = P.simulate_soft(g, mm["Xev"], po["K_eval"], po["h_min"], fl, po["K_eval"] is not None)
    lg = sim["log"]
    dec = np.flatnonzero(np.isfinite(lg["pred"][:, 0]))
    chk = {"rows": int(len(dec)), "max_abs_compiled_vs_library_train": float(np.max(np.abs(lt[:2000] - lib_tr)))}
    if len(dec):
        Xd = np.column_stack([mm["Xev"][dec], _ctx_dec(lg, dec, po["K_eval"] is not None)])
        lib = bl.predict(Xd, raw_score=True, num_threads=threads)
        mem = bst.predict(Xd, raw_score=True, num_threads=threads)
        used = lg["pred"][dec]
        msk = np.isfinite(used)
        chk["max_abs_kernel_vs_library"] = float(np.max(np.abs(used[msk] - lib[msk])))
        chk["max_abs_saved_vs_memory"] = float(np.max(np.abs(lib - mem)))
        legal_d = lg["reason"][dec] == 0
        chk["argmax_kernel_vs_library_equal"] = bool(np.array_equal(SO.choose(lib, legal_d), lg["action"][dec]))
    chk["ok"] = bool(chk.get("max_abs_kernel_vs_library", 0.0) <= 1e-12 and chk.get("max_abs_saved_vs_memory", 0.0)
                     <= 1e-12 and chk.get("argmax_kernel_vs_library_equal", True) and
                     chk["max_abs_compiled_vs_library_train"] <= 1e-12)
    extra = {"model": "LightGBM 4-class soft target (pi0, teacher-only)", "prediction_check": chk,
             "model_info": dict(info, params={k: v for k, v in params.items()}, u=float(u[0]), fit_seconds=fit_s),
             "train": dict(base, argmax_agreement_with_teacher=float((ch == tbest).mean()),
                           mean_regret_log_in_sample=float(np.mean(reg)),
                           chosen_hist={ACTS[a]: int((ch == a).sum()) for a in range(4)},
                           teacher_best_hist={ACTS[a]: int((tbest == a).sum()) for a in range(4)}),
             "key": key}
    res = _replay_result(vid, "pi0", o, po, g, hz, sim, mm["Xev"], True, extra, vd)
    res["seconds"] = time.perf_counter() - t0
    atomic_write_json(res, vd / "result.json")
    return res


def run_oracle(o: str, cfg: dict, threads: int) -> list[dict]:
    from .teacher import eval_grid, oracle_meta, tdir
    out = V.run_dir(cfg) / "B"
    key = V.code_hash(V.MOD_PILOT)
    todo = [v for v in ("l2_mtm", "pi0") if not _done(out / "variants" / f"{o}__BASEPLUS__{v}", key)]
    if not todo:
        return [json.loads((out / "variants" / f"{o}__BASEPLUS__{v}" / "result.json").read_text())
                for v in ("l2_mtm", "pi0")]
    v1d = V.v1_dir(cfg)
    plan1 = json.loads((v1d / "plan.json").read_text())
    cfg1 = C.load_config()
    meta = oracle_meta(cfg)[o]
    po = dict(plan1["oracles"][o], K_eval=meta["K_eval"], h_min=meta["h_min"])
    sh = PL.Shared.get(cfg1)
    mm = market_matrices(o, cfg1, plan1, sh)
    tg = load_teacher(o, tdir(cfg))
    if tg["n"] != sh.i0:
        raise RuntimeError("teacher table rows != development rows")
    tr = train_rows(tg, sh.warm, sh.i0, meta["K_calibration"] is not None)
    _, hz, g = eval_grid(cfg)
    res = []
    if "l2_mtm" in todo:
        res.append(run_l2(o, po, mm, tr, cfg1, g, hz, out, key, threads))
    if "pi0" in todo:
        res.append(run_pi0(o, po, mm, tr, cfg1, cfg, g, hz, out, key, threads))
    atomic_write_json({"oracle": o, "train_minutes": int(len(tr["rows"])), "incomplete_rows": tr["incomplete_rows"],
                       "hold_left_nonzero": tr["hold_left_nonzero"], "ctx_names": tr["ctx_names"],
                       "n_market_features": len(mm["names"]), "key": key}, out / "inputs" / f"{o}.json")
    return res


def _done(vd: Path, key: str) -> bool:
    f = vd / "result.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return r.get("complete", True) and r.get("key") == key and r.get("status") in ("COMPLETE", "NO_PREFERENCE")


def run_b(cfg: dict, threads: int) -> dict:
    from .teacher import status as tstatus
    import os
    for k in ("OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ.setdefault(k, str(threads))
    out = V.run_dir(cfg) / "B"
    ts = tstatus(cfg)
    bud = ts.get("budget") or {}
    st = {"stage": "B", "teacher_budget": bud, "oracles": {}, "key": V.code_hash(V.MOD_PILOT)}
    for o in cfg["stage_b"]["oracles"]:
        if not ts["oracles"][o]["targets"]:
            st["oracles"][o] = {"status": "TEACHER_INCOMPLETE"}
            continue
        try:
            rs = run_oracle(o, cfg, threads)
        except Exception as e:  # noqa: BLE001 - status, never zero
            import traceback
            st["oracles"][o] = {"status": "ERROR", "error": repr(e), "tb": traceback.format_exc()[-2000:]}
            V.log(f"B ERROR {o}: {e!r}")
            continue
        d = {r.get("kind", r["variant_id"].split("__")[-1]): {"status": r["status"], "pnl": r["summary"]["equity_final"]
                                                               - 1e4 if "summary" in r else None} for r in rs}
        st["oracles"][o] = d
        V.log(f"B {o}: {d}")
    st["teacher_status"] = bud.get("status")
    st["status"] = ("COMPLETE" if ts["complete"] else "PARTIAL_BUDGET_LIMIT" if bud.get("status") ==
                    "PARTIAL_BUDGET_LIMIT" else "INCOMPLETE")
    # frozen C rule
    diffs = []
    for o in cfg["stage_b"]["oracles"]:
        d = st["oracles"].get(o, {})
        l2, p0 = d.get("l2_mtm"), d.get("pi0")
        if l2 and p0 and l2["status"] == "COMPLETE" and p0["status"] == "COMPLETE":
            diffs.append(p0["pnl"] - l2["pnl"])
    st["pi0_minus_l2_pnl"] = diffs
    if st["status"] != "COMPLETE" or len(diffs) != 3:
        st["c_decision"] = "SKIPPED_B_PARTIAL" if st["status"] == "PARTIAL_BUDGET_LIMIT" else "SKIPPED_B_INCOMPLETE"
    else:
        med = float(np.median(diffs))
        st["median_pi0_minus_l2"] = med
        st["c_decision"] = "RUN_C" if med > 0 else "SKIPPED_NO_PNL_IMPROVEMENT"
    st["t"] = V.now()
    atomic_write_json(st, out / "status_B.json")
    if st["c_decision"] != "RUN_C":
        atomic_write_json({"stage": "C", "status": st["c_decision"], "reason": "frozen B rule (contract §6)",
                           "t": V.now()}, V.run_dir(cfg) / "C" / "status_C.json")
    return st


def run_c(cfg: dict, threads: int) -> dict:
    f = V.run_dir(cfg) / "B" / "status_B.json"
    if not f.exists():
        return {"stage": "C", "status": "B_NOT_RUN"}
    b = json.loads(f.read_text())
    if b.get("c_decision") != "RUN_C":
        st = {"stage": "C", "status": b.get("c_decision"), "reason": "frozen B rule (contract §6): not run",
              "t": V.now()}
        atomic_write_json(st, V.run_dir(cfg) / "C" / "status_C.json")
        return st
    # the own-state rounds (contract §6 / instruction §5) are implemented only when the frozen B rule allows C; this
    # run never reached it (B PARTIAL_BUDGET_LIMIT, both complete pairs negative)
    raise NotImplementedError("stage C allowed by the B rule but not implemented in this code version")
