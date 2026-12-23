"""Unified Stage-1 -> Stage-2 input loader (Oracle labels, Stage-1 v2/rp-2.2 features, fold constants, hlsim curve).

Cleanly decouples Stage 2 (`nets2`) from legacy `netsearch5_sqn_v1` (`meta5/t70`):
  * Loads any Stage-1 study trial (`meta9` with `rp-2.2` features, `meta8` with `rp-2.1`, or an explicit saved
    feature selection JSON) without touching any frozen Stage-1 files.
  * Precomputes per-fold constant-baseline cross-entropy `ce_const` (entropy of the fold's training target
    distribution evaluated on the fold's validation rows) so relative CE drop `(ce_const - ce_val) / ce_const`
    (Stage-2 objective "C") is exact and causal.
  * Configures `hlsim` with the official `exec_model = "curve"` execution model (`meta6.pnl_engine()`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..extopt import common as C, meta5 as M, meta6 as B, run as R

VERSION = "nets2_inputs-1.0"


@dataclass
class Stage2Inputs:
    source_meta: dict[str, Any]
    X: np.ndarray                  # (N_rows, n_feat) float32 raw features (preprocessed per fold!)
    feature_names: list[str]
    q: np.ndarray                  # (N_rows, 3) float32 soft Oracle targets
    grid: Any
    data: Any
    calendar_folds: list[dict]
    checkpoint_rule: dict
    training_base: dict
    ce_const: dict[int, float]     # fold_id -> constant-predictor CE on that fold's validation rows
    eval_segments: dict[int, dict] # fold_id -> {"es": seg, "val": seg}
    theta_grid: list[float]


def constant_baseline_ce(q_train: np.ndarray, q_val: np.ndarray) -> float:
    """Cross-entropy on `q_val` of the constant probability vector equal to `q_train.mean(axis=0)`."""
    p = np.clip(np.asarray(q_train, dtype=np.float64).mean(axis=0), 1e-12, 1.0)
    p = p / p.sum()
    return float(-(np.asarray(q_val, dtype=np.float64) * np.log(p)[None, :]).sum(axis=-1).mean())


def relative_ce_drop(ce_val: float, ce_const: float) -> float:
    """`(CE_const - CE_val) / CE_const`: positive = beats constant class-prior baseline."""
    return float((ce_const - ce_val) / max(ce_const, 1e-12))


def configure_source_driver(source_cfg: dict) -> dict:
    """Configure the read-only Stage-1 driver (`meta9` or `meta_ladder`) and return its `B.config()`."""
    driver = source_cfg.get("driver", "meta9")
    cfg_rel = source_cfg["study_config"]
    if driver == "meta9":
        os.environ["TRILEVEL_META9_CONFIG"] = cfg_rel
        from ..extopt import meta9 as M9
        M9.CONFIG = C.ROOT / cfg_rel
        M9.configure()
    elif driver == "meta_ladder":
        os.environ["TRILEVEL_META_LADDER_CONFIG"] = cfg_rel
        from ..extopt import meta_ladder as ML
        ML.CONFIG = C.ROOT / cfg_rel
        ML.configure()
    else:
        raise ValueError(f"unsupported source driver: {driver!r}")
    return B.config()


def load_stage2_inputs(source_cfg: dict, *, load_hlsim: bool = True) -> Stage2Inputs:
    """Load Oracle soft labels, selected features, fold calendar, constant baselines and (optionally) hlsim segments."""
    from ..extopt import market5, teacher as T
    from ..featgen import rp_norm

    cfg = configure_source_driver(source_cfg)
    led = R.load_ledger(cfg)
    if led is None:
        raise FileNotFoundError(f"missing Stage-1 ledger for {source_cfg}")
    trial_name = source_cfg["trial"]
    tr = next((t for t in led["trials"] if t["name"] == trial_name), None)
    if tr is None:
        raise KeyError(f"trial {trial_name!r} not found in {source_cfg['study_config']}")
    tid = tr["teacher_id"]

    # Resolve accepted generator configurations: either an explicit rounds.json path or a saved seed run
    if source_cfg.get("selection_rounds_path"):
        sel_path = C.ROOT / source_cfg["selection_rounds_path"]
    else:
        fseed = int(source_cfg["feature_seed"])
        sel_path = B.seed_dir(cfg, tid, fseed) / "selection" / "rounds.json"
    sel_rec = C.jread(sel_path)
    if not sel_rec or not sel_rec.get("complete"):
        raise FileNotFoundError(f"incomplete or missing feature selection: {sel_path}")

    grid = market5.Grid()
    data = M.ExtDev5(cfg)
    gc = M.generator_config(cfg)
    lab = T.load_labels(cfg, tid, M.SLOT)
    if lab is None:
        raise FileNotFoundError(f"missing soft labels for teacher_id={tid}")
    q = np.asarray(lab["q"], dtype=np.float32)

    ctx = B.SelectionContext(cfg, grid, data, tid, q, lab["manifest"]["key"], 1, gc, log=lambda *a: None)
    rp_mode = source_cfg.get("rp_semantics", "rp-2.2")
    if rp_mode == "rp-2.2":
        X, feat_names = rp_norm.base_plus_v2(ctx, sel_rec["accepted"])
    elif rp_mode == "rp-2.1":
        X, feat_names = B.base_plus(ctx, sel_rec["accepted"])
    else:
        raise ValueError(f"unknown rp_semantics: {rp_mode!r}")

    folds_cal = B.calendar(cfg)["folds"]
    L = int(q.shape[0])
    ce_const: dict[int, float] = {}
    for f in folds_cal:
        k = int(f["fold"])
        e0 = grid.row(M.ns(f["es_utc"][0]))
        v0 = grid.row(M.ns(f["valid_utc"][0]))
        v1 = grid.row(M.ns(f["valid_utc"][1]))
        tr_rows = M._score_rows(grid, data, grid.row(M.ns(cfg["calendar"]["supervised_start"])), e0, L)
        va_rows = M._score_rows(grid, data, v0, v1, L)
        ce_const[k] = constant_baseline_ce(q[tr_rows], q[va_rows])

    eval_segments: dict[int, dict] = {}
    if load_hlsim:
        from ..rl import ppo_n155 as PB
        B.pnl_engine()  # enforces exec_model = "curve" and shared Market grid rows
        for f in folds_cal:
            k = int(f["fold"])
            fb = next(x for x in PB.folds() if x["id"] == k)
            ev = {kk: PB.segment(v) for kk, v in PB.eval_periods(fb).items()}
            if ev["es"]["start"][:10] != f["es_utc"][0][:10] or ev["val"]["start"][:10] != f["valid_utc"][0][:10]:
                raise RuntimeError(f"fold {k}: PPO evaluation periods differ from meta-study calendar")
            eval_segments[k] = ev

    rules = B.pnl_rules()
    tr_base = C.expanding_config(cfg)["training"]
    meta = {
        "driver": source_cfg.get("driver", "meta9"),
        "study_config": source_cfg["study_config"],
        "trial": trial_name,
        "teacher_id": tid,
        "oracle_params": tr["params"],
        "selection_path": C.rel(sel_path),
        "rp_semantics": rp_mode,
        "n_features": int(X.shape[1]),
        "labels_key": lab["manifest"]["key"],
        "ce_const": ce_const,
    }
    return Stage2Inputs(
        source_meta=meta,
        X=np.asarray(X, dtype=np.float32),
        feature_names=list(feat_names),
        q=q,
        grid=grid,
        data=data,
        calendar_folds=folds_cal,
        checkpoint_rule=M.checkpoint_rule(cfg),
        training_base=tr_base,
        ce_const=ce_const,
        eval_segments=eval_segments,
        theta_grid=[float(v) for v in rules["theta_grid"]],
    )
