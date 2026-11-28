"""Launcher-path checks of rl_mlp_oracle_v6 (python -m trilevel_v1.rl.mlp_oracle6 check), before the study.

Real Context, real training (early stopping, adaptive clipping), real month replays and the real driver
(mlp_oracle6.drive -> run_config -> finish_trial) on a small configuration, in data/rl/runs/mlp_oracle_v6/checks
with their own Optuna databases (never the study database or ledger). The only substitution is a side hook applied
to the executed sides (the stored predictions stay the model's own):
  A prune:    seed 37 August executed FLAT -> zero closes -> PRUNED, constraint +1, no value, no reports; seed 37
              September / October and seeds 38 / 39 never run; a second run reuses the stored decision.
  B complete: every month executed as LONG 120 min / FLAT 120 min -> 9 replays, COMPLETE, constraint 0, value =
              objective of the 9 stored cells; month bounds, account reset, best checkpoint, clipping thresholds,
              seed-37 training identical to A.
Aggregation example: 6 x +300 and 3 x -300 -> mean +100, lowest tercile -300, objective -100.
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import polars as pl

from . import closed_score as CS
from . import mlp_oracle6 as M

ROOT = M.OUT / "checks"
TINY = {"n_layers": 1, "width_0": 16, "act_0": "relu", "dropout_0": "off", "history": 2, "lr": 1e-3,
        "weight_decay": 1e-4, "clip_mode": "adaptive", "clip_tail": 0.01}


def hook_prune(seed, month, sides):
    return np.zeros_like(sides) if (seed == 37 and month == "2026-08") else sides


hook_prune.rule = "seed 37 August executed FLAT"


def hook_periodic(seed, month, sides):
    return np.where((np.arange(len(sides)) // 120) % 2 == 0, 1, 0).astype(np.int8)


hook_periodic.rule = "LONG 120 min / FLAT 120 min"


def _study_trial(st):
    import optuna
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    tr = s.get_trials(deepcopy=False)
    if len(tr) != 1:
        raise RuntimeError("check study must hold one trial")
    return tr[0]


def check_clip(d) -> dict:
    g = pl.read_parquet(d / "grad_norms.parquet")
    n, thr, cl = g["grad_norm"].to_numpy(), g["threshold"].to_numpy(), g["clipped"].to_numpy()
    out = {"steps": int(len(n)), "no_threshold_first_256": bool(np.all(np.isnan(thr[:M.CLIP_WARM]))),
           "threshold_from_257": bool(np.all(np.isfinite(thr[M.CLIP_WARM:])))}
    ks = np.unique(np.r_[M.CLIP_WARM, M.CLIP_WARM + 1, 1023, 1024, 1025, 3000, len(n) - 1,
                         np.linspace(M.CLIP_WARM, len(n) - 1, 50).astype(int)])
    ok = True
    for k in ks:
        ref = np.quantile(n[max(0, k - M.CLIP_WINDOW):k], 1.0 - TINY["clip_tail"])
        ok &= bool(ref == thr[k]) and bool(cl[k] == (n[k] > thr[k]))
    out["threshold_equals_quantile_of_previous_le_1024"] = ok
    out["clipped_share"] = float(cl.mean())
    out["ok"] = all(v for k, v in out.items() if isinstance(v, bool))
    return out


def check_best(tj) -> dict:
    h = [x["ce_5050"] for x in tj["ce_history"]]
    best, be = np.inf, None
    for i, c in enumerate(h):
        if c < best:
            best, be = c, i + 1
    stop_ok = (tj["stop_reason"] == "patience" and len(h) - be == M.PATIENCE) or \
              (tj["stop_reason"] == "max_epochs" and len(h) == M.MAX_EPOCHS and len(h) - be < M.PATIENCE)
    return {"ce_history": h, "best_epoch": tj["best_epoch"], "expected_best_epoch": be,
            "best_epoch_ok": tj["best_epoch"] == be, "recomputed_ce_equal": tj["best_ce_recomputed"] == tj["best_ce"],
            "stop_reason": tj["stop_reason"], "stop_ok": bool(stop_ok),
            "ok": bool(tj["best_epoch"] == be and tj["best_ce_recomputed"] == tj["best_ce"] and stop_ok)}


def run(log=M.log) -> dict:
    import optuna
    import torch
    M.plan()
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ctx = M.Context(root=ROOT)
    out = {"t": M.now(), "config": TINY, "cfg_id": M.cfg_id(TINY)}
    ag = M.trial_objective([300.0] * 6 + [-300.0] * 3)
    out["aggregation"] = dict(ag, ok=bool(ag["mean_all"] == 100.0 and ag["mean_lowest"] == -300.0
                                          and ag["value"] == -100.0))
    log(f"aggregation example: {ag}")

    # ---------------------------------------------------------------- A: prune
    dA = ROOT / "prune"
    stA = M.storage(dA)
    t0 = time.perf_counter()
    M.drive(stA, lambda p: M.run_config(ctx, p, dA / "runs", hook_prune, log), dA / "ledger.json", [TINY], 0, 0,
            origins=("check",), log=log)
    wallA = time.perf_counter() - t0
    tA = _study_trial(stA)
    c = dA / "runs" / out["cfg_id"]
    dec = M._j(c / "decision.json")
    a = {"state": tA.state.name, "value": tA.value, "constraints": dict(tA.constraints or {}),
         "intermediate_values": dict(tA.intermediate_values), "user_status": tA.user_attrs.get("status"),
         "s37_trained": (c / "s37" / "train.json").exists(), "s37_aug": (c / "s37" / "2026-08" / "result.json").exists(),
         "s37_sep_absent": not (c / "s37" / "2026-09").exists(), "s37_oct_absent": not (c / "s37" / "2026-10").exists(),
         "s38_absent": not (c / "s38").exists(), "s39_absent": not (c / "s39").exists(),
         "decision": dec, "wall_s": wallA}
    aug = M._j(c / "s37" / "2026-08" / "result.json")
    a["aug_closes"] = aug["closed_score"]["closes"]
    a["aug_override"] = aug["side_override"]
    a["ok"] = bool(a["state"] == "PRUNED" and a["value"] is None and a["constraints"] == {M.CONSTRAINT_KEY: 1.0}
                   and not a["intermediate_values"] and a["user_status"] == M.REJECTED and a["s37_trained"]
                   and a["s37_aug"] and a["s37_sep_absent"] and a["s37_oct_absent"] and a["s38_absent"]
                   and a["s39_absent"] and a["aug_closes"] == 0 and dec["skipped_trainings"] == 2
                   and dec["skipped_replays"] == 8 and dec["first_stop"]["seed"] == 37
                   and dec["first_stop"]["month"] == "2026-08")
    # resume: run_config again reuses the stored training / replay and keeps the decision (no new work)
    mt = (c / "s37" / "train.json").stat().st_mtime_ns
    t1 = time.perf_counter()
    r2 = M.run_config(ctx, TINY, dA / "runs", hook_prune, log)
    a["resume"] = {"status": r2["status"], "first_stop": r2["first_stop"], "wall_s": time.perf_counter() - t1,
                   "train_json_unchanged": (c / "s37" / "train.json").stat().st_mtime_ns == mt,
                   "s38_absent": not (c / "s38").exists()}
    a["resume"]["ok"] = bool(r2["status"] == M.REJECTED and r2["first_stop"] == dec["first_stop"]
                             and a["resume"]["train_json_unchanged"] and a["resume"]["s38_absent"])
    a["ok"] = a["ok"] and a["resume"]["ok"]
    out["prune"] = a
    log(f"check A prune: ok={a['ok']}")

    # ---------------------------------------------------------------- B: complete
    dB = ROOT / "complete"
    stB = M.storage(dB)
    M.drive(stB, lambda p: M.run_config(ctx, p, dB / "runs", hook_periodic, log), dB / "ledger.json", [TINY], 0, 0,
            origins=("check",), log=log)
    tB = _study_trial(stB)
    led = M._j(dB / "ledger.json")["trials"][0]
    cB = dB / "runs" / out["cfg_id"]
    cells = []
    months = {}
    for sd in M.SEEDS:
        prev_final = None
        for name, ua, ub in M.MONTHS:
            r = M._j(cB / f"s{sd}" / name / "result.json")
            pf = pl.read_parquet(cB / f"s{sd}" / name / "prediction.parquet")
            mo = ctx.months[name]
            cells.append(r["closed_score"]["score_usdc"])
            months[f"s{sd} {name}"] = {
                "first_minute_ok": int(pf["minute_ns"][0]) == M.ns(ua),
                "last_minute_in_month": int(pf["minute_ns"][-1]) < M.ns(ub),
                "decision_rows": int(pf.height), "grid_L": int(mo["g"].L),
                "feature_rows_ok": bool(np.array_equal(pf["decision_row"].to_numpy(),
                                                       ctx.h0 + mo["i0"] + np.arange(mo["g"].L))),
                "equity_start": r["equity_daily"][0], "equity_final": r["replay"]["equity_final"],
                "previous_month_final": prev_final, "first_entry_row": r["replay"]["first_entry_row"],
                "closes": r["closed_score"]["closes"], "days": len(r["equity_daily"]) - 1}
            prev_final = r["replay"]["equity_final"]
    mok = all(v["first_minute_ok"] and v["last_minute_in_month"] and v["feature_rows_ok"]
              and v["decision_rows"] == v["grid_L"] and v["equity_start"] == 10000.0
              and (v["first_entry_row"] is None or v["first_entry_row"] >= 1) and v["closes"] >= 1
              for v in months.values())
    reset_seen = any(v["previous_month_final"] is not None and v["previous_month_final"] != 10000.0
                     for v in months.values())
    ob = M.trial_objective(cells)
    best = {s: check_best(M._j(cB / f"s{s}" / "train.json")) for s in M.SEEDS}
    clip = {s: check_clip(cB / f"s{s}") for s in M.SEEDS}
    sa = torch.load(dA / "runs" / out["cfg_id"] / "s37" / "ckpt.pt", map_location="cpu", weights_only=False)["model"]
    sb = torch.load(cB / "s37" / "ckpt.pt", map_location="cpu", weights_only=False)["model"]
    same37 = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    b = {"state": tB.state.name, "value": tB.value, "objective_from_cells": ob,
         "constraints": dict(tB.constraints or {}), "ledger_status": led["status"], "cells": len(cells),
         "months": months, "month_bounds_ok": bool(mok), "reset_seen": bool(reset_seen), "best_checkpoint": best,
         "clipping": clip, "seed37_weights_equal_A": bool(same37)}
    b["ok"] = bool(b["state"] == "COMPLETE" and b["value"] == ob["value"] and b["constraints"] == {M.CONSTRAINT_KEY: 0.0}
                   and led["status"] == M.COMPLETE and len(cells) == 9 and mok and reset_seen
                   and all(x["ok"] for x in best.values()) and all(x["ok"] for x in clip.values()) and same37
                   and led["value"] == ob["value"])
    out["complete"] = b
    log(f"check B complete: ok={b['ok']}")
    out["ok"] = bool(out["aggregation"]["ok"] and a["ok"] and b["ok"])
    out["note"] = ("separate Optuna databases under checks/; the side hook changes only the executed sides of "
                   "these checks; the study path passes no hook")
    M._jw(out, ROOT / "checks.json")
    log(f"checks ok={out['ok']} -> {ROOT / 'checks.json'}")
    if not out["ok"]:
        raise RuntimeError("launcher checks failed: study not started")
    return out
