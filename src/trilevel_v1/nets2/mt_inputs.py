"""Multi-task Stage-1 -> Stage-2 input loader (union of Top-3 band Oracle features + multi-head soft labels).

Builds a self-contained Stage-2 input bundle without modifying any frozen `nets2` or `meta5-meta10` module:
  * Loads `H` Stage-1 Oracles (e.g. Band 1 `b1/t90`, Band 2 `b2/t77`, Band 3 `b3/t103`) and their soft label
    matrices `q_all` of shape `(N_rows, H, 3)` float32, asserting identical timeline and fold calendar.
  * Deduplicates accepted generator configurations across all `H` selected Stage-1 feature sets by `(family, key)`
    in head order and constructs a single `rp-2.2` `BASE25 + union_generators` feature matrix `X` (zero duplicate
    BASE columns, zero duplicate generator columns).
  * Precomputes strictly causal per-fold constant-predictor cross-entropies (`ce_const_train`, `ce_const_es`,
    `ce_const_val`) for every head `h` from that fold's training rows only, enabling dimensionless normalized CE
    training loss and dimensionless multi-head ES / Validation CE metrics.
  * Loads official `hlsim` (`exec_model = "curve"`) ES/Val segments once for batched multi-head Rung-2 replay.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..extopt import common as C, meta5 as M, meta6 as B, run as R
from . import inputs as INP

VERSION = "nets2_mt_inputs-1.0"


@dataclass
class MultiTaskStage2Inputs:
    source_meta: dict[str, Any]
    head_names: list[str]                    # e.g. ["b1_t90", "b2_t77", "b3_t103"]
    X: np.ndarray                            # (N_rows, n_feat) float32 raw features (preprocessed per fold)
    feature_names: list[str]
    q: np.ndarray                            # (N_rows, H, 3) float32 soft Oracle targets
    grid: Any
    data: Any
    calendar_folds: list[dict]
    checkpoint_rule: dict
    training_base: dict
    ce_const_train: dict[int, list[float]]   # fold_id -> [H] H(q_train_h) for normalized training loss
    ce_const_es: dict[int, list[float]]      # fold_id -> [H] CE(q_es_h, p_train_h) for normalized ES CE
    ce_const_val: dict[int, list[float]]     # fold_id -> [H] CE(q_val_h, p_train_h) for relative Val CE drop
    eval_segments: dict[int, dict]           # fold_id -> {"es": seg, "val": seg}
    theta_grid: list[float]


def configure_head_driver(head_cfg: dict) -> dict:
    """Configure a read-only Stage-1 driver (`meta10`, `meta10_q75`, `meta9`, `meta_ladder`) and return `B.config()`.

    Note: for read-only Stage-1 loading (`config`, ledger, labels, feature selection), `meta10_q75` uses the exact
    same `meta10.configure(cfg_rel)` paths without monkey-patching `meta10.ladder_step_v10` globally.
    """
    driver = str(head_cfg.get("driver", "meta10"))
    cfg_rel = str(head_cfg["study_config"])
    if driver in ("meta10", "meta10_q75"):
        os.environ["TRILEVEL_META10_CONFIG"] = cfg_rel
        from ..extopt import meta10 as M10
        M10.configure(cfg_rel)
        return B.config()
    return INP.configure_source_driver(head_cfg)


def deduplicate_accepted_generators(head_accepted: list[tuple[str, list[dict]]]) -> tuple[list[dict], list[dict]]:
    """Deduplicate Stage-1 accepted generator records across heads by `(family, key)` in deterministic head order.

    Returns `(union_accepted, per_head_dedup_stats)`.
    """
    union: list[dict] = []
    seen: dict[tuple[str, str], str] = {}
    stats: list[dict] = []
    for h_name, acc in head_accepted:
        n_total = len(acc)
        n_added = 0
        n_dup = 0
        for g in acc:
            k = (str(g["family"]), str(g["key"]))
            if k in seen:
                n_dup += 1
                continue
            seen[k] = h_name
            union.append(g)
            n_added += 1
        stats.append({
            "head": h_name,
            "accepted_gens": n_total,
            "unique_added": n_added,
            "duplicates_skipped": n_dup,
        })
    return union, stats


def load_multitask_stage2_inputs(source_cfg: dict, *, load_hlsim: bool = True) -> MultiTaskStage2Inputs:
    """Load multi-Oracle soft labels `(N, H, 3)`, deduplicated `rp-2.2` feature union, causal fold baselines, and hlsim."""
    from ..extopt import market5, teacher as T
    from ..featgen import rp_norm

    heads_cfg = source_cfg.get("heads")
    if not isinstance(heads_cfg, list) or len(heads_cfg) < 1:
        raise ValueError("source.heads must be a non-empty list of Stage-1 Oracle specs")

    rp_mode = str(source_cfg.get("rp_semantics", "rp-2.2"))
    if rp_mode not in ("rp-2.2", "rp-2.1"):
        raise ValueError(f"unknown rp_semantics: {rp_mode!r}")

    grid = market5.Grid()
    head_names: list[str] = []
    head_metas: list[dict[str, Any]] = []
    head_accepted: list[tuple[str, list[dict]]] = []
    q_list: list[np.ndarray] = []

    ref_cfg: dict | None = None
    ref_folds: list[dict] | None = None
    ref_sup_start: str | None = None
    ref_L: int | None = None

    for idx, hcfg in enumerate(heads_cfg):
        cfg = configure_head_driver(hcfg)
        led = R.load_ledger(cfg)
        if led is None:
            raise FileNotFoundError(f"missing Stage-1 ledger for head {idx}: {hcfg}")
        trial_name = str(hcfg["trial"])
        tr = next((t for t in led["trials"] if t["name"] == trial_name), None)
        if tr is None:
            raise KeyError(f"trial {trial_name!r} not found in {hcfg['study_config']}")
        tid = str(tr["teacher_id"])
        h_name = str(hcfg.get("name") or f"h{idx}_{trial_name}")
        if h_name in head_names:
            raise ValueError(f"duplicate head name: {h_name!r}")

        if hcfg.get("selection_rounds_path"):
            sel_path = C.ROOT / str(hcfg["selection_rounds_path"])
        else:
            fseed = int(hcfg["feature_seed"])
            sel_path = B.seed_dir(cfg, tid, fseed) / "selection" / "rounds.json"
        sel_rec = C.jread(sel_path)
        if not sel_rec or not sel_rec.get("complete"):
            raise FileNotFoundError(f"incomplete or missing feature selection for {h_name}: {sel_path}")

        lab = T.load_labels(cfg, tid, M.SLOT)
        if lab is None:
            raise FileNotFoundError(f"missing soft labels for head {h_name} teacher_id={tid}")
        qh = np.asarray(lab["q"], dtype=np.float32)
        if qh.ndim != 2 or qh.shape[1] != 3:
            raise ValueError(f"unexpected soft label shape for {h_name}: {qh.shape}")

        folds_h = B.calendar(cfg)["folds"]
        sup_start_h = str(cfg["calendar"]["supervised_start"])
        if ref_cfg is None:
            ref_cfg = cfg
            ref_folds = folds_h
            ref_sup_start = sup_start_h
            ref_L = int(qh.shape[0])
        else:
            if int(qh.shape[0]) != ref_L:
                raise RuntimeError(f"head {h_name} label length {qh.shape[0]} != {ref_L}")
            if folds_h != ref_folds or sup_start_h != ref_sup_start:
                raise RuntimeError(f"head {h_name} fold calendar differs from head 0")

        head_names.append(h_name)
        q_list.append(qh)
        head_accepted.append((h_name, list(sel_rec["accepted"])))
        head_metas.append({
            "name": h_name,
            "driver": str(hcfg.get("driver", "meta10")),
            "study_config": str(hcfg["study_config"]),
            "trial": trial_name,
            "teacher_id": tid,
            "oracle_params": tr["params"],
            "feature_seed": None if hcfg.get("feature_seed") is None else int(hcfg["feature_seed"]),
            "selection_path": C.rel(sel_path),
            "labels_key": str(lab["manifest"]["key"]),
            "accepted_gens": len(sel_rec["accepted"]),
        })

    assert ref_cfg is not None and ref_folds is not None and ref_L is not None
    # Re-configure head 0 so global meta6/meta5 pointers match `ref_cfg` cleanly
    configure_head_driver(heads_cfg[0])

    union_accepted, dedup_stats = deduplicate_accepted_generators(head_accepted)
    data = M.ExtDev5(ref_cfg)
    gc = M.generator_config(ref_cfg)
    q_all = np.ascontiguousarray(np.stack(q_list, axis=1), dtype=np.float32)  # (N_rows, H, 3)

    # `base_plus_v2` computes BASE25 once and appends each deduplicated generator once (depends only on `accepted`).
    ctx = B.SelectionContext(
        ref_cfg, grid, data, head_metas[0]["teacher_id"], q_list[0],
        head_metas[0]["labels_key"], 1, gc, log=lambda *a: None,
    )
    if rp_mode == "rp-2.2":
        X, feat_names = rp_norm.base_plus_v2(ctx, union_accepted)
    else:
        X, feat_names = B.base_plus(ctx, union_accepted)

    if len(set(feat_names)) != len(feat_names):
        raise RuntimeError(f"duplicate feature column names detected in multi-task union ({len(feat_names)} total)")

    H = len(head_names)
    ce_const_train: dict[int, list[float]] = {}
    ce_const_es: dict[int, list[float]] = {}
    ce_const_val: dict[int, list[float]] = {}
    for f in ref_folds:
        k = int(f["fold"])
        e0 = grid.row(M.ns(f["es_utc"][0]))
        v0 = grid.row(M.ns(f["valid_utc"][0]))
        v1 = grid.row(M.ns(f["valid_utc"][1]))
        tr_rows = M._score_rows(grid, data, grid.row(M.ns(ref_cfg["calendar"]["supervised_start"])), e0, ref_L)
        es_rows = M._score_rows(grid, data, e0, v0, ref_L)
        va_rows = M._score_rows(grid, data, v0, v1, ref_L)
        ce_const_train[k] = [INP.constant_baseline_ce(q_all[tr_rows, h], q_all[tr_rows, h]) for h in range(H)]
        ce_const_es[k] = [INP.constant_baseline_ce(q_all[tr_rows, h], q_all[es_rows, h]) for h in range(H)]
        ce_const_val[k] = [INP.constant_baseline_ce(q_all[tr_rows, h], q_all[va_rows, h]) for h in range(H)]

    eval_segments: dict[int, dict] = {}
    if load_hlsim:
        from ..rl import ppo_n155 as PB
        B.pnl_engine()  # enforces exec_model = "curve" and shared Market grid rows
        for f in ref_folds:
            k = int(f["fold"])
            fb = next(x for x in PB.folds() if x["id"] == k)
            ev = {kk: PB.segment(v) for kk, v in PB.eval_periods(fb).items()}
            if ev["es"]["start"][:10] != f["es_utc"][0][:10] or ev["val"]["start"][:10] != f["valid_utc"][0][:10]:
                raise RuntimeError(f"fold {k}: PPO evaluation periods differ from meta-study calendar")
            eval_segments[k] = ev

    rules = B.pnl_rules()
    tr_base = C.expanding_config(ref_cfg)["training"]
    meta = {
        "loader_version": VERSION,
        "rp_semantics": rp_mode,
        "n_heads": H,
        "head_names": list(head_names),
        "heads": head_metas,
        "union_unique_gens": len(union_accepted),
        "union_dedup_stats": dedup_stats,
        "n_features": int(X.shape[1]),
        "feature_names_sha": C.sha_obj(list(feat_names)),
        "ce_const_train": {str(k): [round(v, 6) for v in vs] for k, vs in ce_const_train.items()},
        "ce_const_es": {str(k): [round(v, 6) for v in vs] for k, vs in ce_const_es.items()},
        "ce_const_val": {str(k): [round(v, 6) for v in vs] for k, vs in ce_const_val.items()},
    }
    return MultiTaskStage2Inputs(
        source_meta=meta,
        head_names=head_names,
        X=np.asarray(X, dtype=np.float32),
        feature_names=list(feat_names),
        q=q_all,
        grid=grid,
        data=data,
        calendar_folds=ref_folds,
        checkpoint_rule=M.checkpoint_rule(ref_cfg),
        training_base=tr_base,
        ce_const_train=ce_const_train,
        ce_const_es=ce_const_es,
        ce_const_val=ce_const_val,
        eval_segments=eval_segments,
        theta_grid=[float(v) for v in rules["theta_grid"]],
    )
