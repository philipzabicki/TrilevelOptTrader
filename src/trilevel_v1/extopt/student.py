"""Student and validation replay of one outer fold of one trial (docs/oracle_external_opt_contract.md §6-§7;
PyTorch environment .venv-nn).

Market GRU W16 L of the soft-target path (students/market_only: nets / train / family_refit.FoldModel), identical for
every trial: recipe, window, optimiser recipe, seed, a fixed number of epochs with the LR horizon of the config. The
input width follows the columns selected for this fold; the scaler / imputer is fitted on the fold's training rows.
No epoch, architecture or threshold is chosen: the weights after the last configured epoch are used.

Replay on the later validation block, two separate accounts from FLAT / 10 000 USDC with the common booking
(replay.py, mtm_v2): the exact Oracle of (K of the block, h_min) and the Student, whose decisions come from the market
window only and are executed by the usual Student executor (unlimited openings, physical hold of one minute). No
parameter of the teacher reaches the trainer, the predictor or the executor."""
from __future__ import annotations

import math
import hashlib
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import features as F
from . import teacher as T

VERSION = "xo-student-1.0"


def recipe_of(cfg: dict) -> dict:
    """The frozen GRU W16 L recipe of the config, checked against the stored copy of the selected recipe."""
    r = cfg["student"]["recipe"]
    cp = C.jread(C.ROOT / cfg["student"]["recipe_copy"])
    s = cp["spec"]
    if (cp["family"], cp["W"], cp["size"], s["width"], s["depth"], s["id"]) != \
            (r["family"], r["L"], r["size"], r["width"], r["depth"], r["id"]):
        raise RuntimeError("student recipe differs from the selected recipe copy")
    ecfg = C.expanding_config(cfg)
    if json_norm(cp["training"]) != json_norm(ecfg["training"]):
        raise RuntimeError("training of the recipe copy != the expanding config")
    if int(ecfg["training"]["seed"]) != int(cfg["student"]["seed"]):
        raise RuntimeError("student seed")
    return {"id": r["id"], "family": r["family"], "L": int(r["L"]), "size": r["size"], "width": int(r["width"])}


def json_norm(x):
    import json
    return json.loads(json.dumps(x, default=float))


def stopping_block(cfg: dict) -> dict:
    """Signature / LR-horizon block of FoldModel: the horizon is the configured LR horizon; nothing stops early."""
    return {"monitor": "none (fixed epochs)", "mode": "min", "patience": 0, "min_delta": 0.0,
            "max_epochs": int(cfg["student"]["lr_horizon_epochs"])}


def carry_unavailable(sides: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Decision of a row whose features are not yet available = the previous decision (FLAT at the start)."""
    s = np.asarray(sides, np.int8).copy()
    a = np.asarray(avail, bool)
    if a.all():
        return s
    idx = np.where(a, np.arange(len(s)), -1)
    np.maximum.accumulate(idx, out=idx)
    out = np.where(idx >= 0, s[np.maximum(idx, 0)], 0).astype(np.int8)
    return out


class BlockGrids:
    """evaluate.evaluate_prediction adapter of ONE validation block (period 'valid', rows [0, L_v], start FLAT)."""

    def __init__(self, grid, ref_va: dict, te: int, ve: int):
        self.g = {"valid": ref_va["g"]}
        self.hz = {"valid": ref_va["hz"]}
        self.minutes = {"valid": grid.minutes[te:ve]}

    def period_rows(self, p: str):
        return 0, int(self.g[p].L)


ECON_KEYS = ("pnl_usdc", "equity_final", "fees", "funding", "turnover_usdc", "turnover_over_equity0", "openings",
             "closes_real", "reversals", "trades", "open_at_end", "exposure_share_minutes", "max_drawdown_close",
             "refused_rows")


def account(econ: dict, equity0: float) -> dict:
    if not math.isfinite(equity0) or equity0 <= 0:
        raise ValueError("initial equity must be finite and positive")
    end = float(econ["equity_final"])
    if not math.isfinite(end) or end < 0:
        raise ValueError("invalid terminal equity: inspect the booking contract")
    out = {k: econ[k] for k in ECON_KEYS if k in econ}
    out["equity_ratio"] = end / float(equity0)
    out["log_equity_ratio"] = math.log(out["equity_ratio"]) if end else -math.inf
    out["costs_usdc"] = float(econ["fees"]) - float(econ["funding"])      # fees paid + net funding paid
    return out


def oracle_account(ref_va: dict, side_va: np.ndarray, label: str) -> dict:
    """Economics of the exact validation path by the common booking; equity re-derived by replay == the objective."""
    from ..students.market_only import evaluate as EV
    g, hz = ref_va["g"], ref_va["hz"]
    ex = {"trades": ref_va["trades"], "cash_final_solver": float(ref_va["objective"]), "side_before": side_va,
          "refused_rows": 0, "refused_by_reason": {}}
    ec = EV.economics(hz, g, ex, 0, label)
    a = account(ec["economics"], g.equity0)
    a.update(K=ref_va["requested_K"], h_min=int(ref_va["h_eff"]), status=ref_va["status"],
             booking_vs_objective_rel=ec["checks"]["booking_vs_kernel_rel"], checks_ok=bool(ec["checks"]["ok"]),
             reference=T.ref_meta(ref_va))
    return a


def stud_dir(cfg: dict, tid: str, k: int) -> Path:
    return C.fold_dir(cfg, tid, k) / "student"


def load_result(cfg: dict, tid: str, k: int) -> dict | None:
    r = C.jread(stud_dir(cfg, tid, k) / "result.json")
    return r if r and r.get("complete") else None


def run_fold(cfg: dict, grid, base: tuple, p: dict, tid: str, fold: dict, device: str = "cuda", log=C.log,
             after_complete=None) -> dict:
    import torch
    from ..students.market_only import evaluate as EV
    from ..students.market_only import family_eval as FE
    from ..students.market_only import family_refit as FR
    from ..students.market_only import labels as LB
    from ..students.market_only.prep import apply as scale_matrix, fit as scale_fit, sha as scale_sha
    from ..students.market_only.predict import pred_sha, predict_scores, target_sides
    from ..students.market_only.train import SOFT, TrainData
    k = int(fold["fold"])
    old = load_result(cfg, tid, k)
    if old is not None:
        return old
    base_names, base_x, available = base
    out = stud_dir(cfg, tid, k)
    TM = {}
    peak = C.Peak()
    t0 = time.perf_counter()
    ref_tr, ref_va = T.fold_references(cfg, grid, p, fold, threads=1, compute=False)
    lab = T.load_labels(cfg, tid, k)
    sel = F.load_selected(cfg, tid, k)
    if ref_tr is None or ref_va is None or lab is None or sel is None:
        raise RuntimeError(f"{tid} fold {k}: references / labels / selected features missing")
    if sel["labels_key"] != lab["manifest"]["key"] or lab["manifest"]["source"]["source_sha256"] != ref_tr["source_sha256"]:
        raise RuntimeError(f"{tid} fold {k}: artefact chain broken (labels / selection / reference)")
    te, ve = T.fold_rows(grid, fold)
    g_tr, g_v = ref_tr["g"], ref_va["g"]
    L = int(g_tr.L)
    X, names, evaluation_sources = F.assemble(cfg, sel, base_names, base_x, ve, return_sources=True)
    X[np.isinf(X)] = np.nan
    TM["inputs_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    rows_all = LB.support_rows(g_tr.n, L, grid.warm)
    rows = rows_all[available[rows_all]]
    unknown = np.zeros(ve, np.int64)
    unknown[np.asarray(sel.get("unavailable_at_train_end_rows", []), np.int64)] = 1
    counts = np.r_[0, np.cumsum(unknown)]
    W_input = int(cfg["student"]["recipe"]["L"])
    if np.any(counts[rows + 1] - counts[rows - W_input + 1]):
        raise RuntimeError("a training window contains a repaired feature unavailable at the training cutoff")
    if not LB.check_label_end(grid.minutes, rows, fold["train"][1]) or int(rows.max()) >= te:
        raise RuntimeError("a training row / label reaches the validation block")
    q = np.ascontiguousarray(lab["q"][rows])
    pp = scale_fit(X, rows)
    Xn = scale_matrix(X, pp)     # vectorised NumPy scaler
    del X
    TM["preprocessing_s"] = time.perf_counter() - t1
    rcp, tcfg, es = recipe_of(cfg), C.expanding_config(cfg)["training"], stopping_block(cfg)
    E = int(cfg["student"]["epochs"])
    step_mode = tcfg["step_mode"]
    xsha = C.sha_obj([names, scale_sha(pp), int(ve)])
    sig = {"protocol_version": cfg["protocol_version"], "version": VERSION, "teacher_id": tid, "fold": k,
           "train": fold["train_utc"], "valid": fold["valid_utc"], "labels_key": lab["manifest"]["key"],
           "features_unit_key": sel["unit_key"], "base_plus_hash": sel["final_base_plus_hash"], "inputs_sha": xsha,
           "preprocessing_sha": scale_sha(pp), "rows": [int(rows[0]), int(rows[-1]), int(len(rows))],
           "epochs": E, "target": "soft_probabilities"}
    t2 = time.perf_counter()
    fm = FR.FoldModel(rcp, len(rows), Xn.shape[1], tcfg, es, out / "model", sig, step_mode, device, log=log,
                      epoch_weights=True)
    d = TrainData(Xn, rows, q, device, target_kind=SOFT)
    while fm.epochs_done < E:
        fm.epoch(d, None)
        ep = fm.rec["epochs"][-1]
        log(f"  {tid} fold {k} epoch {ep['epoch']}/{E}: soft CE {ep['train_loss_mean']:.5f} "
            f"({epoch_seconds(ep):.1f}s)")
    if fm.epochs_done != E:
        raise RuntimeError(f"{tid} fold {k}: {fm.epochs_done} epochs done, {E} configured")
    TM["train_s"] = float(sum(epoch_seconds(e) for e in fm.rec["epochs"]))
    TM["train_wall_this_session_s"] = time.perf_counter() - t2
    wp = fm.epoch_weights_path(E)
    # ---- prediction of the validation block (saved with its sha256 before execution)
    t3 = time.perf_counter()
    rows_va = np.arange(0, g_v.L, dtype=np.int64)
    sc = predict_scores(fm.model, d.X, rows_va + te)
    raw_sides = target_sides(sc)
    av = available[rows_va + te]
    sides = carry_unavailable(raw_sides, av)
    fp = out / "valid_prediction.parquet"
    out.mkdir(parents=True, exist_ok=True)
    pinfo = FE.write_prediction(fp, rows_va, grid.minutes[te:ve][rows_va], sc, sides)
    r1, s1, d1 = FE.read_prediction(fp)
    if pred_sha(r1, s1, d1) != pinfo["sha256"]:
        raise RuntimeError(f"{fp}: written prediction differs")
    TM["predict_s"] = time.perf_counter() - t3
    vram = max((e.get("peak_vram_gb") or 0.0) for e in fm.rec["epochs"])
    vram_total = max(vram, torch.cuda.max_memory_allocated() / 1e9) if str(device).startswith("cuda") else None
    vram_reserved = torch.cuda.max_memory_reserved() / 1e9 if str(device).startswith("cuda") else None
    params = fm.rec["params"]
    train_ce = [e["train_loss_mean"] for e in fm.rec["epochs"]]
    del d, fm
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    # ---- replay: Student account and Oracle account on the same block
    t4 = time.perf_counter()
    side_va = LB.reference_side(g_v, ref_va["trades"])
    bg = BlockGrids(grid, ref_va, te, ve)
    res = EV.evaluate_prediction(bg, "valid", r1, d1, side_va, f"xo_{tid}_fold{k}_student")
    r2, s2, d2 = FE.read_prediction(fp)
    if pred_sha(r2, s2, d2) != pinfo["sha256"]:
        raise RuntimeError(f"{fp}: prediction changed after execution")
    orc = oracle_account(ref_va, side_va, f"xo_{tid}_fold{k}_oracle")
    TM["replay_s"] = time.perf_counter() - t4
    stu = account(res["economics"], g_v.equity0)
    stu.update(checks_ok=bool(res["checks"]["ok"]), booking_vs_kernel_rel=res["checks"]["booking_vs_kernel_rel"],
               J=res["metrics"]["J"], accuracy=res["metrics"]["accuracy"],
               decisions_carried_unavailable=int((~av).sum()))
    ev = EV.write_eval(out, "valid", res, {"fold": k, "teacher_id": tid, "valid_utc": fold["valid_utc"],
                                           "prediction": dict(pinfo, sha_rechecked_after_execution=True)})
    if ev["status"] != "COMPLETE" or not orc["checks_ok"]:
        raise RuntimeError(f"{tid} fold {k}: replay checks failed (student {ev['status']}, oracle {orc['checks_ok']})")
    TM["total_s"] = time.perf_counter() - t0
    result = {"t": C.now(), "kind": "extopt_fold_result", "version": VERSION, "teacher_id": tid, "fold": k,
              "train_utc": fold["train_utc"], "valid_utc": fold["valid_utc"],
              "rows": {"train_end_row": te, "valid_end_row": ve, "training_rows": int(len(rows)),
                       "training_rows_unavailable_dropped": int(len(rows_all) - len(rows)),
                       "last_training_row": int(rows[-1]), "last_training_label_row": int(rows[-1]) + 1,
                       "first_validation_decision_row": te, "validation_decision_rows": int(len(rows_va)),
                       "validation_minutes": int(ve - te), "train_valid_disjoint": bool(int(rows[-1]) + 1 < te)},
              "features": {"n_columns": len(names), "n_accepted_configurations": len(sel["accepted"]),
                           "base_plus_hash": sel["final_base_plus_hash"], "unit_key": sel["unit_key"],
                           "evaluation_sources": evaluation_sources},
              "labels_key": lab["manifest"]["key"],
              "model": {"recipe": rcp, "params": params, "epochs": E, "lr_horizon_epochs": es["max_epochs"],
                        "weights": C.rel(wp), "weights_sha256": C.sha_file(wp), "signature": sig,
                        "train_soft_ce_mean": train_ce, "peak_vram_gb": vram,
                        "peak_vram_allocated_through_prediction_gb": vram_total,
                        "peak_vram_reserved_through_prediction_gb": vram_reserved,
                        "note": "a fold model of the evaluation, not a final model for deployment"},
              "prediction": pinfo, "oracle": orc, "student": stu, "flat": {"log_equity_ratio": 0.0, "pnl_usdc": 0.0},
              "equity0": float(g_v.equity0), "terminal": "mtm_v2", "timing": TM, "peak_rss_gib": peak.gib(),
              "complete": True}
    C.jwrite(result, out / "result.json")
    log(f"{tid} fold {k}: Oracle log ratio {orc['log_equity_ratio']:.4f}, Student log ratio "
        f"{stu['log_equity_ratio']:.4f} (PnL {stu['pnl_usdc']:.0f} USDC, fees {stu['fees']:.0f}, openings "
        f"{stu['openings']}), train {TM['train_s']:.0f}s")
    if after_complete is not None:
        after_complete()
    return result


def epoch_seconds(e: dict) -> float:
    # FoldModel saves last.pt before adding epoch_seconds_total to its in-memory record.
    # A resumed final epoch therefore has only the synchronised train/validation timers.
    return float(e.get("epoch_seconds_total", e["train_seconds"] + e["validation_seconds"]))


def recompute_accounts(cfg: dict, grid, p: dict, tid: str, fold: dict) -> dict:
    """Re-derive both accounts of a finished fold from the saved prediction and the saved exact path (no model, no
    GPU): equity ratios must equal the stored result."""
    from ..students.market_only import evaluate as EV
    from ..students.market_only import labels as LB
    k = int(fold["fold"])
    res = load_result(cfg, tid, k)
    _, ref_va = T.fold_references(cfg, grid, p, fold, threads=1, compute=False)
    te, ve = T.fold_rows(grid, fold)
    side_va = LB.reference_side(ref_va["g"], ref_va["trades"])
    r1, s1, d1 = read_prediction_checked(stud_dir(cfg, tid, k) / "valid_prediction.parquet", res["prediction"])
    if C.sha_file(C.ROOT / res["model"]["weights"]) != res["model"]["weights_sha256"]:
        raise RuntimeError("saved model differs from its manifest")
    ev = EV.evaluate_prediction(BlockGrids(grid, ref_va, te, ve), "valid", r1, d1, side_va, f"xo_check_{tid}_{k}")
    stu = account(ev["economics"], ref_va["g"].equity0)
    orc = oracle_account(ref_va, side_va, f"xo_check_{tid}_{k}_oracle")
    return {"fold": k, "student_log_ratio": stu["log_equity_ratio"], "oracle_log_ratio": orc["log_equity_ratio"],
            "student_equal": stu["log_equity_ratio"] == res["student"]["log_equity_ratio"],
            "oracle_equal": orc["log_equity_ratio"] == res["oracle"]["log_equity_ratio"],
            "student_pnl_usdc": stu["pnl_usdc"], "oracle_pnl_usdc": orc["pnl_usdc"]}


def read_prediction_checked(path: Path, manifest: dict):
    """The existing prediction format/hash, without importing the torch predictor in the CPU verifier."""
    import polars as pl
    if C.sha_file(path) != manifest["file_sha256"]:
        raise RuntimeError("prediction file differs from its manifest")
    df = pl.read_parquet(path)
    rows = df["decision_row"].to_numpy().astype(np.int64)
    scores = np.column_stack([df[c].to_numpy() for c in ("score_flat", "score_long", "score_short")]).astype(np.float32)
    sides = df["target_side"].to_numpy().astype(np.int8)
    h = hashlib.sha256()
    for a in (rows, scores, sides):
        h.update(np.ascontiguousarray(a).tobytes())
    if h.hexdigest() != manifest["sha256"]:
        raise RuntimeError("prediction content differs from its manifest")
    return rows, scores, sides
