"""PHASE B of student_family_refit_v1 (docs/student_family_refit_contract.md §8–§9): holdout evaluation of the
models frozen by phase A (family_refit.py).

Refused unless <run>/frozen_manifest.json exists; every model / preprocessing / control file is checked against its
sha256 before use and nothing of phase A is written. Per Oracle:
  1. the holdout reference: exact mtm_v2 optimum of (K = floor(f * D_holdout), h_eff) on [2026-08-01, 2026-11-03)
     from FLAT / 10 000 (reuse source checked by key / K / h / replay, else computed) — evaluation only;
  2. its own frozen BASE+ continued from the end-of-development generator states (inputs.Features); the development
     part must equal the matrix the model was trained on (sha256 of phase A);
  3. scores and target sides from the market only (predict_scores: eval, inference_mode), written to Parquet with
     timestamps and their sha256 BEFORE the executor; CONST_FLAT for the control;
  4. J of the raw position series (aligned to the open of t + 1) vs the reference, then execution of the same saved
     predictions (evaluate.execute: no K / h_min, mtm_v2 replay booking) and the sha256 re-checked after it.
J and PnL change nothing in phase A."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V
from . import family_refit as FR

NS_MIN = 60_000_000_000


def _j(p: Path):
    return FR._j(p)


def check_manifest(cfg: dict) -> dict:
    """The frozen manifest with every referenced file unchanged (sha256)."""
    mp = FR.manifest_path(cfg)
    man = _j(mp)
    if man is None:
        raise SystemExit("phase B refused: phase A is not frozen (no frozen_manifest.json)")
    for r in man["models"]:
        if r["role"] == FR.CONTROL_ROLE:
            if C.sha(C.ROOT / r["control"]) != r["control_sha256"]:
                raise RuntimeError(f"{r['oracle']}: control file changed after the freeze")
            continue
        for f, s in ((r["model"]["file"], r["model"]["sha256"]), (r["preprocessing"]["file"], r["preprocessing"]["sha256"]),
                     (r["final"], r["final_sha256"]), (r["calibration"]["file"], r["calibration"]["sha256"])):
            if C.sha(C.ROOT / f) != s:
                raise RuntimeError(f"{r['oracle']}: {f} changed after the freeze")
    return man


def holdout_reference(cfg: dict, reg: dict, grids, o: str, out: Path, threads: int) -> dict:
    from ..teacher import reference
    tm = FR.teacher_meta(reg, o)
    hs, he = (C.iso_to_ns(x) for x in cfg["periods"]["holdout"])
    K = FR._K(tm["f"], hs, he)
    if K != reg[o]["K_eval"]:
        raise RuntimeError(f"{o}: K of the holdout {K} != manifest K_eval {reg[o]['K_eval']}")
    g, hz = grids.g["holdout"], grids.hz["holdout"]
    r = FR._reused_reference(cfg, o, cfg["references"]["reuse_names"]["holdout"], g, hz, K, tm["h_eff"])
    if r is not None:
        return r
    key = V.code_hash(V.MOD_TEACHER)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    r = reference(cfg["references"]["reuse_names"]["holdout"], o, g, hz, K, tm["h_eff"], out, threads, key)
    if r["K"] != K or int(r["h_eff"]) != tm["h_eff"] or r["terminal_semantics"] != "mtm_v2" or \
            r["status"] not in ("EXACT", "TRIVIAL_FLAT") or r["key"] != key:
        raise RuntimeError(f"holdout reference {o}: K / h / terminal / status / key")
    return dict(r, g=g, hz=hz, reused=False, source=FR._rel(out / f"ref_eval_{o}.parquet"),
                seconds_this_run=time.perf_counter() - t0)


def reference_economics(grids, r: dict, side_ref: np.ndarray) -> dict:
    """The reference path booked by the same replay / summary as the Student (evaluate.economics)."""
    from . import evaluate as EV
    g, hz = grids.g["holdout"], grids.hz["holdout"]
    ex = {"trades": r["trades"], "cash_final_solver": float(r["objective"]), "side_before": side_ref,
          "refused_rows": 0, "refused_by_reason": {}}
    ec = EV.economics(hz, g, ex, 0, f"ref_holdout_{r['oracle']}")
    e = ec["economics"]
    e.pop("months", None)
    return {"economics": e, "booking_vs_objective_rel": ec["checks"]["booking_vs_kernel_rel"],
            "events": int((np.diff(side_ref[:g.L + 1].astype(np.int64)) != 0).sum())}


def write_prediction(path: Path, rows: np.ndarray, minutes: np.ndarray, scores: np.ndarray, sides: np.ndarray) -> dict:
    """Atomic Parquet: decision row of the holdout period, decision minute (UTC, the close of t), scores, target side;
    sha256 of (rows, scores, sides) as predict.pred_sha."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from .predict import pred_sha
    df = pl.DataFrame({"decision_row": np.asarray(rows, np.int64),
                       "minute_start": pl.Series((np.asarray(minutes, np.int64) * NS_MIN)).cast(pl.Datetime("ns", "UTC")),
                       "score_flat": scores[:, 0], "score_long": scores[:, 1], "score_short": scores[:, 2],
                       "target_side": np.asarray(sides, np.int8)})
    atomic_write_parquet(df, path)
    return {"file": FR._rel(path), "rows": int(len(rows)), "sha256": pred_sha(rows, scores, sides),
            "file_sha256": C.sha(path), "first_minute_utc": C.ns_iso(int(minutes[0]) * NS_MIN),
            "last_minute_utc": C.ns_iso(int(minutes[-1]) * NS_MIN)}


def read_prediction(path: Path):
    from .predict import read
    return read(path)


def load_model(r: dict, device: str):
    import torch
    from . import nets as N
    ck = torch.load(C.ROOT / r["model"]["file"], map_location=device, weights_only=False)
    rc = ck["recipe"]
    m = N.MarketStudent(rc["family"], rc["L"], rc["width"], ck["n_feat"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    if N.n_params(m) != r["params"]:
        raise RuntimeError(f"{r['oracle']}: parameter count")
    return m


def evaluate_one(cfg: dict, man_row: dict, grids, ref: dict, ed: Path) -> dict:
    import torch
    from . import evaluate as EV
    from . import inputs as IN
    from . import labels as LB
    from . import prep as PP
    from .predict import pred_sha, predict_scores, target_sides
    o = man_row["oracle"]
    g = grids.g["holdout"]
    r0, L = grids.period_rows("holdout")
    rows = np.arange(r0, L, dtype=np.int64)
    n_cal = grids.offset["holdout"]
    side_ref = LB.reference_side(g, ref["trades"])
    fpred = ed / "holdout_prediction.parquet"
    t0 = time.perf_counter()
    feat_info = None
    if man_row["role"] == FR.CONTROL_ROLE:
        sc = np.zeros((len(rows), 3), np.float32)
        sc[:, 0] = 1.0
        sides = np.zeros(len(rows), np.int8)
    else:
        feat = IN.Features(cfg, grids, o)
        if feat.names != man_row["columns"]:
            raise RuntimeError(f"{o}: holdout feature columns != frozen columns")
        Xd = np.ascontiguousarray(feat.X[:n_cal], np.float64)
        import hashlib
        if hashlib.sha256(Xd.tobytes()).hexdigest()[:16] != man_row["features_sha_development"]:
            raise RuntimeError(f"{o}: development part of the continued matrix != the training matrix")
        del Xd
        au = IN.audit(feat)
        z = np.load(C.ROOT / man_row["preprocessing"]["file"])
        pp = {"median": z["median"], "mean": z["mean"], "scale": z["scale"]}
        if PP.sha(pp) != man_row["preprocessing"]["sha"]:
            raise RuntimeError(f"{o}: preprocessing sha")
        Xn = PP.apply(feat.X, pp)
        feat_info = {"n_columns": len(feat.names), "audit_ok": au["ok"], "features_seconds": feat.seconds,
                     "matrix_rows": int(len(feat.X)), "holdout_rows": int(len(feat.X) - n_cal)}
        del feat
        model = load_model(man_row, "cuda")
        Xt = torch.as_tensor(Xn, device="cuda")
        sc = predict_scores(model, Xt, rows + n_cal)
        sides = target_sides(sc)
        del Xt, model, Xn
        torch.cuda.empty_cache()
    pinfo = write_prediction(fpred, rows, grids.minutes["holdout"][rows], sc, sides)
    t_pred = time.perf_counter() - t0
    res = EV.evaluate_prediction(grids, "holdout", rows, sides, side_ref, f"fr_{o}_holdout")
    rows_s, sc2, sides2 = read_prediction(fpred)
    if pred_sha(rows_s, sc2, sides2) != pinfo["sha256"] or C.sha(fpred) != pinfo["file_sha256"]:
        raise RuntimeError(f"{o}: prediction changed after execution")
    res["prediction"] = dict(pinfo, seconds=t_pred, sha_rechecked_after_execution=True,
                             predicted_class_rows={nm: int((sides == s).sum())
                                                   for nm, s in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))})
    ms = res["metrics"]
    from .expanding import metrics_summary
    res["metrics_summary"] = metrics_summary(ms, sides)
    extra = {"oracle": o, "role": man_row["role"], "model": man_row.get("model", "CONST_FLAT"),
             "epochs": man_row.get("epochs"), "params": man_row.get("params"), "features": feat_info,
             "holdout_range": cfg["periods"]["holdout"], "decision_rows": [int(rows[0]), int(rows[-1])],
             "reference": {k: ref.get(k) for k in ("source", "K", "h_eff", "status", "n_trades", "objective",
                                                   "log_opt", "key", "open_at_end", "replay_rel_check")},
             "reference_economics": reference_economics(grids, ref, side_ref)}
    return EV.write_eval(ed, "holdout", res, extra)


def table_row(rec: dict, man_row: dict) -> dict:
    ms = rec["metrics_summary"]
    me = rec["metrics_executed"]
    e = rec["economics"]
    re_ = rec["reference_economics"]["economics"]
    cal = man_row.get("calibration") or {}
    return {"oracle": rec["oracle"], "role": rec["role"], "features": man_row.get("n_features"),
            "params": rec.get("params"), "epochs": rec.get("epochs"),
            "calibration_source": cal.get("source"), "calibration_mean_J_selected": cal.get("mean_J_selected"),
            "calibration_mean_of_per_fold_best_J": cal.get("mean_of_per_fold_best_J"),
            "status": rec["status"],
            "J": ms["J"], "L_position": ms["L_position"], "F1_TOL5": ms["F1_TOL5"],
            "precision_TOL5": ms["precision_TOL5"], "recall_TOL5": ms["recall_TOL5"],
            "matched_TOL5": ms["matched_TOL5"], "missed_TOL5": ms["missed_TOL5"], "extra_TOL5": ms["extra_TOL5"],
            "events_ref": ms["events_ref"], "events_pred": ms["events_pred"], "error_rows": ms["error_rows"],
            "rows": ms["rows"], "J_executed": me["J"], "raw_vs_executed_rows_differ": rec["raw_vs_executed_rows_differ"],
            "pnl_usdc": e["pnl_usdc"], "equity_final": e["equity_final"], "max_drawdown_close": e["max_drawdown_close"],
            "fees": e["fees"], "funding": e["funding"], "turnover_usdc": e["turnover_usdc"],
            "openings": e["openings"], "closes_real": e["closes_real"], "reversals": e["reversals"],
            "open_side_at_end": e["open_side_at_end"], "refused_rows": e["refused_rows"],
            "ref_K": rec["reference"]["K"], "ref_status": rec["reference"]["status"],
            "ref_pnl_usdc": re_["pnl_usdc"], "ref_equity_final": re_["equity_final"],
            "ref_max_drawdown_close": re_["max_drawdown_close"], "ref_fees": re_["fees"], "ref_funding": re_["funding"],
            "ref_openings": re_["openings"], "ref_reversals": re_["reversals"],
            "prediction_sha256": rec["prediction"]["sha256"]}


def run_evaluate(cfg: dict, threads: int) -> dict:
    from .inputs import Grids
    man = check_manifest(cfg)
    rd = FR.run_dir(cfg)
    reg = FR.registry(cfg)
    stp = rd / "status_B.json"
    t0 = time.perf_counter()
    starts = _j(rd / "starts.json") or []
    starts.append({"t": V.now(), "phase": "B", "git": FR._git(), "config_sha256": C.sha(FR.CONFIG)})
    atomic_write_json(starts, rd / "starts.json")
    atomic_write_json({"t": V.now(), "phase": "B_data"}, stp)
    grids = Grids(cfg)
    V.log(f"phase B: holdout grid {grids.g['holdout'].n} rows (decision rows {grids.g['holdout'].L}); "
          f"{len(man['models'])} members")
    times = {"t_start": V.now(), "grids_s": grids.seconds, "references": {}, "evaluations": {}}
    refs = {}
    refdir = rd / "references_holdout"
    for r in man["models"]:                                   # CPU references first, then predictions
        o = r["oracle"]
        atomic_write_json({"t": V.now(), "phase": "B_references", "oracle": o}, stp)
        ts = time.perf_counter()
        refs[o] = holdout_reference(cfg, reg, grids, o, refdir, threads)
        times["references"][o] = {"seconds": time.perf_counter() - ts, "source": refs[o]["source"],
                                  "reused": bool(refs[o].get("reused"))}
        V.log(f"  holdout reference {o}: K {refs[o]['K']} {refs[o]['status']} "
              f"{'reused' if refs[o].get('reused') else 'computed'} ({time.perf_counter() - ts:.1f}s)")
    rows = []
    for k, r in enumerate(man["models"]):
        o = r["oracle"]
        ed = rd / "evaluation" / o
        old = _j(ed / "holdout.json")
        atomic_write_json({"t": V.now(), "phase": "B_evaluation", "oracle": o, "done": k,
                           "total": len(man["models"])}, stp)
        if old is None:
            ts = time.perf_counter()
            old = evaluate_one(cfg, r, grids, refs[o], ed)
            times["evaluations"][o] = time.perf_counter() - ts
            V.log(f"  {o}: J {old['metrics_summary']['J']:.5f} PnL {old['economics']['pnl_usdc']:.2f} USDC "
                  f"({old['status']}, {time.perf_counter() - ts:.1f}s)")
        rows.append(table_row(old, r))
    times["wall_s"] = time.perf_counter() - t0
    times["t_end"] = V.now()
    atomic_write_json(times, rd / "times_B.json")
    out = {"t": V.now(), "kind": "holdout_table", "protocol_version": cfg["protocol_version"],
           "holdout": cfg["periods"]["holdout"], "manifest": FR._rel(FR.manifest_path(cfg)),
           "manifest_sha256": C.sha(FR.manifest_path(cfg)), "rows": rows,
           "complete": all(x["status"] == "COMPLETE" for x in rows) and len(rows) == len(man["models"]),
           "note": "evaluation of models frozen in phase A; the holdout was viewed before (never independent / "
                   "blind); J and PnL change no model, epoch count or parameter"}
    atomic_write_json(out, rd / "evaluation" / "holdout_table.json")
    import polars as pl
    pl.DataFrame(rows).write_csv(rd / "evaluation" / "holdout_table.csv")
    atomic_write_json({"t": V.now(), "phase": "B_complete" if out["complete"] else "B_incomplete",
                       "done": len(rows), "total": len(man["models"])}, stp)
    V.log(f"phase B: {len(rows)} members evaluated; complete={out['complete']}")
    return out
