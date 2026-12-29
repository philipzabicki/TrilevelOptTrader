"""Unified Stage-3 PPO Study driver: joint Optuna TPE search over frozen Stage-2 encoder outputs (`LRU+Conv`),
independent actor & critic architectures/windows (MLP, GRU, ConvNeXt-1D, LRU, RoPE Attention), and PPO
hyperparameters.

Supports two study modes:
  * `mode = "flat"` (v2, user decisions 2026-12-29, configs/ppo_stage3_study_v2.json):
      - No rungs / no ASHA; every trial trains fresh seeds `[100, 101]` to `6 144 000` decisions/seed (checkpoints every
        `1 024 000`) sequentially across Folds 1 -> 2 -> 3 (Aug / Sep / Oct 2026; holdout Nov 2026 closed).
      - ES checkpoint selection: highest annualised hourly equity Sharpe (`sharpe_h`) among checkpoints with
        `es_closes >= 2` (ties -> earlier).
      - Strict feasibility + immediate early stop: if ANY seed fails on a fold (no eligible ES checkpoint or
        `val_closes < 1`), remaining folds are skipped, the trial is marked `INFEASIBLE` with
        `violation = total_pairs - passed_pairs_so_far` (`1..6`), and passed to Optuna 5 TPE via native `constraints`
        (zero artificial `-1.0` score distortion).
      - Validation objective (`val_objective = "pooled_sqn"`): for each seed independently, pool that seed's own trade
        returns across the 3 disjoint validation months (Aug + Sep + Oct — NEVER pooled across different seeds!),
        compute per-seed `SQN = m_trade_t`, and average across seeds.
  * Legacy `mode = "ladder"` (v1, configs/ppo_stage3_study_v1.json): preserved for backward compatibility.

    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v2.json --plan
    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v2.json --status
    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v2.json --run [--total N] [--device cuda]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch

from ..extopt import common as C, meta5_pnl_measures as PM, meta6 as B
from ..rl import cont_action as CA, ppo_n155 as PN155
from . import ens as EN, ppo as PPO, ppo_space as PSP, ppo_stage3 as P3, search as S

VERSION = "nets2_ppo_study-2.0"

INADMISSIBLE_PENALTY = -1.0
FOLD1_PRUNE_SCORE_CAP = -0.50
CONSTRAINT_NAME = "inadmissible_pairs"
VALID_ES_METRICS = ("sharpe_h", "pnl_usd", "sqn", "log_growth")
VALID_VAL_OBJECTIVES = ("pooled_sqn", "mean_log_growth")

REQUIRED_DECISION_FIELDS = (
    "study.total_trials",
    "study.n_startup",
    "rung1.decisions_per_seed",
    "rung1.checkpoint_step",
    "rung2.decisions_per_seed",
    "rung2.checkpoint_step",
    "rules.fold1_min_admissible_seeds",
)

REQUIRED_DECISION_FIELDS_FLAT = (
    "study.total_trials",
    "study.n_startup",
    "eval.seeds",
    "eval.decisions_per_seed",
    "eval.checkpoint_step",
    "rules.es_metric",
    "rules.es_min_closes",
    "rules.val_min_closes",
    "rules.val_objective",
)


# ------------------------------------------------------------------------------------------------ config & guards
def is_flat_mode(cfg: dict) -> bool:
    """Return True when config specifies a flat (no-rungs, constrained-TPE) study."""
    if str(cfg.get("study", {}).get("mode", "")).lower() == "flat":
        return True
    return cfg.get("eval") is not None and cfg.get("rung2") is None


def _get_path(d: dict, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def missing_decisions(cfg: dict) -> list[str]:
    """Return dotted paths of all user-decided config fields that are still `null` / missing."""
    fields = REQUIRED_DECISION_FIELDS_FLAT if is_flat_mode(cfg) else REQUIRED_DECISION_FIELDS
    return [p for p in fields if _get_path(cfg, p) is None]


def make_thresholds(total_decisions: int, step: int) -> list[int]:
    total_decisions = int(total_decisions)
    step = int(step)
    if total_decisions <= 0 or step <= 0:
        raise ValueError(f"decisions_per_seed ({total_decisions}) and checkpoint_step ({step}) must be > 0")
    if total_decisions % step != 0:
        raise ValueError(f"decisions_per_seed ({total_decisions}) must be an exact multiple of checkpoint_step ({step})")
    max_b = max(PSP.NUM_ENVS_CHOICES)
    if step % max_b != 0:
        raise ValueError(f"checkpoint_step ({step}) must be divisible by max(num_envs)={max_b}")
    return list(range(step, total_decisions + 1, step))


def validate_run_config(cfg: dict) -> None:
    """Refuse to run while any user decision is null or inconsistent."""
    miss = missing_decisions(cfg)
    if miss:
        raise RuntimeError(
            "Study cannot start: undecided (null) config fields: " + ", ".join(miss)
        )
    if int(cfg["study"]["total_trials"]) < 1:
        raise ValueError("study.total_trials must be >= 1")
    if int(cfg["study"]["n_startup"]) < 0:
        raise ValueError("study.n_startup must be >= 0")

    if is_flat_mode(cfg):
        ev = cfg["eval"]
        make_thresholds(ev["decisions_per_seed"], ev["checkpoint_step"])
        seeds = [int(s) for s in ev["seeds"]]
        if len(seeds) < 1 or len(seeds) != len(set(seeds)):
            raise ValueError("eval.seeds must be a non-empty list of distinct integers")
        rules = cfg["rules"]
        if str(rules["es_metric"]) not in VALID_ES_METRICS:
            raise ValueError(f"rules.es_metric ({rules['es_metric']!r}) not in {VALID_ES_METRICS}")
        if str(rules["val_objective"]) not in VALID_VAL_OBJECTIVES:
            raise ValueError(f"rules.val_objective ({rules['val_objective']!r}) not in {VALID_VAL_OBJECTIVES}")
        if int(rules["es_min_closes"]) < 1 or int(rules["val_min_closes"]) < 1:
            raise ValueError("rules.es_min_closes and rules.val_min_closes must be >= 1")
        return

    r1, r2 = cfg["rung1"], cfg["rung2"]
    t1 = make_thresholds(r1["decisions_per_seed"], r1["checkpoint_step"])
    t2 = make_thresholds(r2["decisions_per_seed"], r2["checkpoint_step"])
    if t2[-1] < t1[-1]:
        raise ValueError(f"rung2.decisions_per_seed ({t2[-1]}) must be >= rung1.decisions_per_seed ({t1[-1]})")
    s1 = [int(s) for s in r1["seeds"]]
    s2 = [int(s) for s in r2["seeds"]]
    if len(s1) != len(set(s1)) or len(s2) != len(set(s2)):
        raise ValueError("rung1 / rung2 seeds must be distinct")
    if len(s1) < 1 or len(s2) < len(s1):
        raise ValueError("rung2 must have at least as many seeds as rung1")
    f1_min = int(cfg["rules"]["fold1_min_admissible_seeds"])
    if not (1 <= f1_min <= len(s1)):
        raise ValueError(f"rules.fold1_min_admissible_seeds ({f1_min}) must be in 1..{len(s1)}")


# ------------------------------------------------------------------------------------------------ scoring & promotion
def aggregate_rung_metrics(
    fold_results: dict[str, dict],
    folds: list[int],
    seeds: list[int],
    min_closes: int,
) -> dict:
    """Aggregate `(fold, seed)` Val metrics across all completed folds and seeds of a rung."""
    all_scores: list[float] = []
    adm_logs: list[float] = []
    adm_pnls: list[float] = []
    adm_sqns: list[float] = []
    adm_dds: list[float] = []
    adm_closes: list[int] = []
    adm_liqs: list[int] = []
    adm_fees: list[float] = []
    adm_mins: list[float] = []

    by_seed: dict[str, dict] = {}
    adm_seeds_all_folds = 0
    adm_pairs = 0
    total_pairs = len(folds) * len(seeds)

    for s in seeds:
        sk = str(s)
        s_scores, s_pnls, s_sqns, s_cls, s_liqs = [], [], [], [], []
        ok_all = True
        for fid in folds:
            fr = fold_results.get(str(fid))
            vi = None if fr is None else fr["val"].get(sk)
            if vi is not None and int(vi["closes"]) >= int(min_closes):
                sc = float(vi["log_growth"])
                adm_pairs += 1
                adm_logs.append(sc)
                adm_pnls.append(float(vi["pnl_usd"]))
                if vi.get("sqn") is not None and math.isfinite(float(vi["sqn"])):
                    adm_sqns.append(float(vi["sqn"]))
                    s_sqns.append(float(vi["sqn"]))
                adm_dds.append(float(vi.get("max_drawdown", 0.0)))
                adm_closes.append(int(vi["closes"]))
                adm_liqs.append(int(vi.get("liquidations", 0)))
                adm_fees.append(float(vi.get("fees_usd", 0.0)))
                adm_mins.append(float(vi.get("minutes_in_position", 0.0)))
                s_pnls.append(float(vi["pnl_usd"]))
                s_cls.append(int(vi["closes"]))
                s_liqs.append(int(vi.get("liquidations", 0)))
            else:
                ok_all = False
                sc = float(INADMISSIBLE_PENALTY)
                s_cls.append(0 if vi is None else int(vi["closes"]))
                s_liqs.append(0 if vi is None else int(vi.get("liquidations", 0)))
            s_scores.append(sc)
            all_scores.append(sc)
        if ok_all:
            adm_seeds_all_folds += 1
        by_seed[sk] = {
            "admissible_all_folds": ok_all,
            "score": round(float(np.mean(s_scores)), 5),
            "mean_pnl_usd": round(float(np.mean(s_pnls)), 2) if s_pnls else None,
            "mean_sqn": round(float(np.mean(s_sqns)), 4) if s_sqns else None,
            "closes_by_fold": s_cls,
            "liquidations_by_fold": s_liqs,
        }

    return {
        "score": round(float(np.mean(all_scores)), 6) if all_scores else float(INADMISSIBLE_PENALTY),
        "admissible_pairs": int(adm_pairs),
        "total_pairs": int(total_pairs),
        "admissible_seeds_all_folds": int(adm_seeds_all_folds),
        "total_seeds": int(len(seeds)),
        "mean_log_growth_adm": round(float(np.mean(adm_logs)), 5) if adm_logs else None,
        "mean_pnl_usd_adm": round(float(np.mean(adm_pnls)), 2) if adm_pnls else None,
        "mean_sqn_adm": round(float(np.mean(adm_sqns)), 4) if adm_sqns else None,
        "max_dd_adm": round(float(max(adm_dds)), 4) if adm_dds else None,
        "total_closes_adm": int(sum(adm_closes)),
        "total_liqs_adm": int(sum(adm_liqs)),
        "mean_fees_usd_adm": round(float(np.mean(adm_fees)), 2) if adm_fees else None,
        "mean_mins_in_pos_adm": round(float(np.mean(adm_mins)), 1) if adm_mins else None,
        "by_seed": by_seed,
    }


def aggregate_flat_metrics(
    fold_results: dict[str, dict],
    folds: list[int],
    seeds: list[int],
    val_min_closes: int,
    val_objective: str = "pooled_sqn",
) -> dict:
    """Aggregate flat-study validation metrics across disjoint months per seed.

    CRITICAL STATISTICAL RULE:
      Trade returns are pooled ONLY across disjoint validation months (Aug + Sep + Oct) for the SAME seed,
      NEVER across different seeds (pooling across seeds would double-count the same month and inflate sqrt(N)!).
      Trial `pooled_sqn` = mean over seeds of each seed's own 3-month pooled `SQN = m_trade_t(trades_s)`.
    """
    total_pairs = len(folds) * len(seeds)
    passed_pairs = 0
    folds_eval = sum(1 for fid in folds if str(fid) in fold_results)

    pass_logs: list[float] = []
    pass_pnls: list[float] = []
    pass_dds: list[float] = []
    pass_fees: list[float] = []
    pass_mins: list[float] = []
    pass_levs: list[float] = []
    total_closes = 0
    total_sl = 0
    total_tp = 0
    total_liqs = 0

    by_seed: dict[str, dict] = {}
    raw_sqns: list[float] = []
    raw_seed_logs: list[float] = []
    raw_seed_3m_pnls: list[float] = []

    for s in seeds:
        sk = str(s)
        trades_s: list[float] = []
        logs_s: list[float] = []
        pnls_s: list[float] = []
        dds_s: list[float] = []
        cls_s: list[int] = []
        sl_s: list[int] = []
        tp_s: list[int] = []
        liqs_s: list[int] = []
        ckpts_s: list[int | None] = []
        ok_s = True

        for fid in folds:
            fr = fold_results.get(str(fid))
            if fr is None:
                ok_s = False
                continue
            vi = fr["val"].get(sk)
            ch = fr.get("chosen", {}).get(sk)
            ckpts_s.append(ch)
            if vi is not None and int(vi["closes"]) >= int(val_min_closes):
                passed_pairs += 1
                lg = float(vi["log_growth"])
                pnl = float(vi["pnl_usd"])
                dd = float(vi.get("max_drawdown", 0.0))
                cl = int(vi["closes"])
                sl_n = int(vi.get("sl_exits", 0))
                tp_n = int(vi.get("tp_exits", 0))
                lq = int(vi.get("liquidations", 0))

                logs_s.append(lg)
                pnls_s.append(pnl)
                dds_s.append(dd)
                cls_s.append(cl)
                sl_s.append(sl_n)
                tp_s.append(tp_n)
                liqs_s.append(lq)
                tr_list = vi.get("trade_rets")
                if tr_list is not None:
                    trades_s.extend(float(x) for x in tr_list)

                pass_logs.append(lg)
                pass_pnls.append(pnl)
                pass_dds.append(dd)
                pass_fees.append(float(vi.get("fees_usd", 0.0)))
                pass_mins.append(float(vi.get("minutes_in_position", 0.0)))
                if vi.get("mean_lev_in_pos") is not None:
                    pass_levs.append(float(vi["mean_lev_in_pos"]))
                total_closes += cl
                total_sl += sl_n
                total_tp += tp_n
                total_liqs += lq
            else:
                ok_s = False
                cls_s.append(0 if vi is None else int(vi["closes"]))
                sl_s.append(0 if vi is None else int(vi.get("sl_exits", 0)))
                tp_s.append(0 if vi is None else int(vi.get("tp_exits", 0)))
                liqs_s.append(0 if vi is None else int(vi.get("liquidations", 0)))

        sqn_s_raw: float | None = None
        if ok_s:
            if len(trades_s) >= 2:
                val_sqn = PM.m_trade_t(np.asarray(trades_s, dtype=np.float64))
                if math.isfinite(val_sqn):
                    sqn_s_raw = float(val_sqn)
            if val_objective == "pooled_sqn" and sqn_s_raw is None:
                ok_s = False

        if ok_s:
            if sqn_s_raw is not None:
                raw_sqns.append(sqn_s_raw)
            raw_seed_logs.append(float(np.mean(logs_s)))
            raw_seed_3m_pnls.append(float(sum(pnls_s)))

        by_seed[sk] = {
            "admissible_all_folds": ok_s,
            "pooled_sqn": round(sqn_s_raw, 5) if sqn_s_raw is not None else None,
            "n_trades_pooled": int(len(trades_s)),
            "total_pnl_usd_3m": round(float(sum(pnls_s)), 2) if pnls_s else None,
            "mean_pnl_usd": round(float(np.mean(pnls_s)), 2) if pnls_s else None,
            "mean_log_growth": round(float(np.mean(logs_s)), 5) if logs_s else None,
            "max_dd": round(float(max(dds_s)), 4) if dds_s else None,
            "closes_by_fold": cls_s,
            "sl_by_fold": sl_s,
            "tp_by_fold": tp_s,
            "liqs_by_fold": liqs_s,
            "chosen_by_fold": ckpts_s,
        }

    all_ok = (passed_pairs == total_pairs) and all(by_seed[str(s)]["admissible_all_folds"] for s in seeds)
    pooled_sqn_mean = float(np.mean(raw_sqns)) if (all_ok and len(raw_sqns) == len(seeds)) else None
    if all_ok:
        violation = 0
        if val_objective == "pooled_sqn":
            objective = pooled_sqn_mean
        else:
            objective = float(np.mean(raw_seed_logs))
    else:
        violation = max(1, int(total_pairs - passed_pairs))
        objective = None

    return {
        "admissible": bool(all_ok),
        "violation": int(violation),
        "objective": round(float(objective), 6) if objective is not None else None,
        "val_objective": str(val_objective),
        "pooled_sqn": round(float(pooled_sqn_mean), 6) if pooled_sqn_mean is not None else None,
        "passed_pairs": int(passed_pairs),
        "total_pairs": int(total_pairs),
        "folds_evaluated": int(folds_eval),
        "mean_log_growth": round(float(np.mean(pass_logs)), 5) if pass_logs else None,
        "mean_pnl_usd_per_month": round(float(np.mean(pass_pnls)), 2) if pass_pnls else None,
        "total_pnl_usd_3m_mean": round(float(np.mean(raw_seed_3m_pnls)), 2) if (all_ok and raw_seed_3m_pnls) else None,
        "max_dd": round(float(max(pass_dds)), 4) if pass_dds else None,
        "total_closes": int(total_closes),
        "total_sl_exits": int(total_sl),
        "total_tp_exits": int(total_tp),
        "total_liqs": int(total_liqs),
        "mean_fees_usd": round(float(np.mean(pass_fees)), 2) if pass_fees else None,
        "mean_mins_in_pos": round(float(np.mean(pass_mins)), 1) if pass_mins else None,
        "mean_lev_in_pos": round(float(np.mean(pass_levs)), 3) if pass_levs else None,
        "by_seed": by_seed,
    }


def select_rung2_promotions(
    trials: list[dict],
    rung2_cfg: dict,
    *,
    final_drain: bool = False,
) -> list[dict]:
    """Self-calibrating ASHA promotion from Rung 1 (3 seeds) -> Rung 2 (6 seeds, larger budget).

    Only promotes trials with `state == "COMPLETE_RUNG1"` and at least 1 admissible validation pair.
    """
    eta = float(rung2_cfg.get("eta", 4.0))
    min_completed = int(rung2_cfg.get("min_completed", 8))
    max_promotions = int(rung2_cfg.get("max_promotions", 8))

    r1_done = [
        t for t in trials
        if t.get("state") in ("COMPLETE_RUNG1", "RUNG2_RUNNING", "COMPLETE_RUNG2", "FAILED_RUNG2")
        and t.get("rung1") is not None
    ]
    if not final_drain and len(r1_done) < min_completed:
        return []
    if len(r1_done) == 0:
        return []

    already_r2 = sum(
        1 for t in trials
        if t.get("state") in ("RUNG2_RUNNING", "COMPLETE_RUNG2", "FAILED_RUNG2")
    )
    slots = min(max_promotions, max(1, int(math.ceil(len(r1_done) / max(1.0, eta)))))
    if already_r2 >= slots:
        return []

    elig = [
        t for t in r1_done
        if t.get("state") == "COMPLETE_RUNG1" and int(t["rung1"].get("admissible_pairs", 0)) >= 1
    ]
    elig.sort(key=lambda t: (
        -float(t["rung1"]["score"]),
        -int(t["rung1"]["admissible_pairs"]),
        int(t["number"]),
    ))
    return elig[: max(0, slots - already_r2)]


# ------------------------------------------------------------------------------------------------ TPE proposer
def propose_next_trial(trials: list[dict], cfg: dict) -> tuple[dict, dict[str, Any], str, dict]:
    """Deterministically propose the next `(config, optuna_params, origin, meta)` using startup anchors + Optuna TPE."""
    space_cfg = cfg.get("space", {})
    study_cfg = cfg["study"]
    trial_number = len(trials)
    used_ids = {t["config_id"] for t in trials}

    # 1. Diverse startup anchors (all 5 architecture families + 12/140 inputs)
    if bool(study_cfg.get("use_startup_anchors", True)):
        for tag, params, cand in PSP.default_startup_baselines(space_cfg):
            cid = PSP.config_id(cand)
            if cid not in used_ids:
                return cand, dict(params), "anchor", {"tag": tag}

    # 2. Rebuild in-memory Optuna TPE study from atomic ledger
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study_seed = int(study_cfg.get("seed", 20261228))
    n_startup = int(study_cfg["n_startup"])
    flat = is_flat_mode(cfg)
    total_pairs = len(cfg.get("folds", [1, 2, 3])) * len(cfg["eval"]["seeds"]) if flat else 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler = optuna.samplers.TPESampler(
            seed=study_seed + 1009 * trial_number,
            n_startup_trials=n_startup,
            multivariate=True,
            group=True,
            constant_liar=True,
        )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    n_told = 0
    for t in trials:
        op = t.get("optuna_params")
        if op is None:
            continue
        if flat:
            st_name = t.get("state")
            is_adm = bool(t.get("admissible"))
            sc = t.get("tpe_score")
            if st_name == "COMPLETE" and is_adm and sc is not None and math.isfinite(float(sc)):
                try:
                    _, dists = PSP.materialize(op, space_cfg)
                    study.add_trial(optuna.trial.create_trial(
                        params=dict(op),
                        distributions=dists,
                        value=float(sc),
                        constraints={CONSTRAINT_NAME: 0.0},
                    ))
                    n_told += 1
                except Exception:
                    continue
            elif st_name in ("INFEASIBLE", "FAILED") or t.get("admissible") is False:
                viol = t.get("violation")
                v_num = max(1.0, float(viol if viol is not None else total_pairs))
                try:
                    _, dists = PSP.materialize(op, space_cfg)
                    # Optuna 5 c-TPE ignores objective value on infeasible trials and ranks them solely by violation.
                    study.add_trial(optuna.trial.create_trial(
                        params=dict(op),
                        distributions=dists,
                        value=0.0,
                        constraints={CONSTRAINT_NAME: v_num},
                    ))
                    n_told += 1
                except Exception:
                    continue
        else:
            sc = t.get("tpe_score")
            if sc is None or not math.isfinite(float(sc)):
                continue
            try:
                _, dists = PSP.materialize(op, space_cfg)
                study.add_trial(optuna.trial.create_trial(
                    params=dict(op),
                    distributions=dists,
                    value=float(sc),
                ))
                n_told += 1
            except Exception:
                continue

    origin = "random_startup" if n_told < n_startup else "tpe"
    for _ in range(32):
        ot = study.ask()
        cand = PSP.suggest(ot, space_cfg)
        cid = PSP.config_id(cand)
        if cid not in used_ids:
            return cand, dict(ot.params), origin, {"told_before": n_told}

    # Fallback: accept last proposal if space somehow collided
    ot = study.ask()
    cand = PSP.suggest(ot, space_cfg)
    return cand, dict(ot.params), origin + "_dup", {"told_before": n_told}


# ------------------------------------------------------------------------------------------------ fold resource cache
class FoldResourceCache:
    """Caches frozen encoder arrays (`Z_np`, `rows`) and merged continuous `hlsim.HlMarket` groups per fold in RAM."""

    def __init__(self, cfg: dict, edir: Path):
        self.cfg = cfg
        self.edir = edir
        self.env_cfg = P3.ppo_env_cfg(cfg)
        self.folds_cal = {int(f["id"]): f for f in PN155.folds()}
        self.load_workers = int(cfg.get("execution", {}).get("load_workers", 8))
        self.cache_all = bool(cfg.get("execution", {}).get("cache_all_folds_in_ram", True))
        self.ep_days = float(cfg["env"]["episode_days"])
        self._data: dict[int, dict] = {}
        self._gpu_fid: int | None = None
        self._gpu_X: torch.Tensor | None = None

    def get_fold(self, fid: int) -> dict:
        fid = int(fid)
        if fid not in self._data:
            if not self.cache_all and self._data:
                self._data.clear()
                gc.collect()
            fold = self.folds_cal[fid]
            with np.load(self.edir / f"fold{fid}_sig.npz") as sig_npz:
                Z_np = np.ascontiguousarray(sig_npz["Z"], dtype=np.float32)
                avail_at = np.asarray(sig_npz["available_at"], dtype=np.int64)
            rows = PN155.Rows(avail_at)
            base_mkts = P3.load_fold_base_markets(fold, workers=self.load_workers)
            per = {kk: PN155.segment(vv) for kk, vv in PN155.eval_periods(fold).items()}
            self._data[fid] = {
                "fold": fold,
                "Z_np": Z_np,
                "rows": rows,
                "base_markets": base_mkts,
                "per": per,
                "frags": PN155.fold_fragments(fold),
            }
        return self._data[fid]

    def get_X_gpu(self, fid: int, signal_slice: str, device: torch.device) -> torch.Tensor:
        fid = int(fid)
        fd = self.get_fold(fid)
        if self._gpu_fid != fid or self._gpu_X is None or self._gpu_X.device != device:
            self._gpu_X = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self._gpu_X = torch.from_numpy(fd["Z_np"]).to(device)
            self._gpu_fid = fid
        if signal_slice == "all":
            return self._gpu_X
        if signal_slice == "summary12":
            return self._gpu_X[:, -12:].contiguous()
        raise ValueError(f"unknown signal_slice {signal_slice!r}")

    def markets_for(self, fid: int, num_envs: int) -> tuple[list[tuple[object, dict, int]], list[dict]]:
        fd = self.get_fold(fid)
        return P3.allocate_continuous_markets(fd["base_markets"], self.env_cfg, int(num_envs), self.ep_days)


# ------------------------------------------------------------------------------------------------ fold evaluation
def _run_seed_batch_on_fold(
    cfg: dict,
    cand: dict,
    fid: int,
    seeds: list[int],
    thresholds: list[int],
    cache: FoldResourceCache,
    rdir: Path,
    trial_name: str,
    rung_tag: str,
    batch_idx: int,
    device: torch.device,
    compile_: bool,
) -> dict:
    """Train `E = len(seeds)` independent seeds on Fold `fid`, run batched ES & Val replay, save chosen weights."""
    env_c = cache.env_cfg
    e0 = float(env_c["equity0_usd"])
    sp = CA.spec(env_c)
    rules = cfg["rules"]
    flat = is_flat_mode(cfg)
    es_metric = str(rules.get("es_metric", "pnl_usd"))
    es_min_closes = int(rules.get("es_min_closes", rules.get("min_closes", 1)))
    val_min_closes = int(rules.get("val_min_closes", rules.get("min_closes", 1)))
    exec_cfg = cfg.get("execution", {})
    env_threads = int(exec_cfg.get("env_threads", 6))
    step_threads = int(exec_cfg.get("stepper_threads", 12))
    replay_threads = int(exec_cfg.get("replay_threads", 6))

    fd = cache.get_fold(fid)
    sig_slice = str(cand["signal_slice"])
    X_v = cache.get_X_gpu(fid, sig_slice, device)
    pp = dict(cand["ppo"])
    markets, _ = cache.markets_for(fid, int(pp["num_envs"]))
    P = {"actor": dict(cand["actor"]), "critic": dict(cand["critic"]), "ppo": pp}
    E = len(seeds)

    t_all = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tr = PPO.EnsTrainer(
        P, seeds, X_v, fd["rows"], env_c, fd["frags"],
        threads=env_threads, device=device, log=lambda *_: None,
        n_dev=fd["rows"].n_dev, compile_=compile_,
        stepper_threads=step_threads, markets=markets,
    )

    ck_states: dict[int, list[dict]] = {}
    ck_stats: dict[str, dict] = {}
    t_last = time.perf_counter()

    def _on_ck(trainer: PPO.EnsTrainer):
        nonlocal t_last
        dec = int(trainer.decisions // trainer.E)
        dt = time.perf_counter() - t_last
        t_last = time.perf_counter()
        ck_states[dec] = [
            {kk: vv.detach().cpu().clone() for kk, vv in EN.member_state(trainer.actor, e).items()}
            for e in range(E)
        ]
        m = trainer.metrics[-1] if trainer.metrics else {}
        env_s = m.get("env", [])
        ent_now = round(float(m.get("entropy_coef", pp["entropy_coef"])), 5)
        lr_m = round(float(m.get("lr_mult", 1.0)), 3)
        ev_r = [round(float(x), 3) for x in m.get("explained_variance_pre", [])]
        pos_pct = [round(100.0 * s.get("pos_active_steps", 0) / max(1, s.get("steps_total", 1)), 1) for s in env_s]
        mean_lev = [round(s.get("lev_sum", 0.0) / max(1, s.get("steps_total", 1)), 2) for s in env_s]
        fees_r = [round(s.get("fees", 0.0), 0) for s in env_s]
        liqs_r = [int(s.get("liquidated", 0)) for s in env_s]
        ck_stats[str(dec)] = {
            "dt_s": round(dt, 1),
            "entropy_coef": ent_now,
            "lr_mult": lr_m,
            "explained_variance": ev_r,
            "mean_reward": [round(x, 7) for x in m.get("mean_reward", [])],
            "pos_pct": pos_pct,
            "mean_lev": mean_lev,
            "fees_last": fees_r,
            "liqs_last": liqs_r,
        }
        C.log(f"    [{trial_name} F{fid}] ckpt {dec:>8,d} ({dt:5.1f}s) ent={ent_now:.4f} lr={lr_m:.2f}x "
              f"ev={ev_r} pos%={pos_pct} lev={mean_lev} liq={liqs_r}")

    try:
        tr.train_to(thresholds[-1], on_checkpoint=_on_ck, checkpoints=thresholds)
        train_s = round(time.perf_counter() - t_all, 1)
        peak_vram = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if device.type == "cuda" else 0.0
        timing = {kk: round(vv, 1) for kk, vv in tr.timing.items()}
    finally:
        tr.close()
        del tr
        gc.collect()
        if device.type == "cuda":
            torch._dynamo.reset()
            torch.cuda.empty_cache()

    # Batched ES replay across all (E * len(thresholds)) checkpoints
    t_ev = time.perf_counter()
    flat_states = [ck_states[th][e] for e in range(E) for th in thresholds]
    astyle = str(P["ppo"].get("action_style", "impulse"))
    es_net = PPO.stack_members(flat_states, P["actor"], int(X_v.shape[1]), sp, device, action_style=astyle)
    es_raw = PPO.replay(es_net, X_v, [fd["per"]["es"]], env_c, fd["rows"], device, threads=replay_threads, records=True)
    del es_net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    es_by_seed: dict[str, dict[str, dict]] = {}
    chosen_by_seed: dict[str, int | None] = {}
    val_states: list[dict] = []
    val_seed_order: list[int] = []
    chosen_weights: dict[str, dict] = {}

    for e, s in enumerate(seeds):
        es_map = {
            th: P3._slim_summary(es_raw[e * len(thresholds) + ti][0], e0, include_trade_rets=False)
            for ti, th in enumerate(thresholds)
        }
        es_by_seed[str(s)] = {str(th): es_map[th] for th in thresholds}
        ch = P3._choose_es_checkpoint(es_map, thresholds, es_min_closes, metric=es_metric)
        chosen_by_seed[str(s)] = ch
        if ch is not None:
            val_states.append(ck_states[ch][e])
            val_seed_order.append(e)
            chosen_weights[str(s)] = ck_states[ch][e]

    val_by_seed: dict[str, dict | None] = {str(s): None for s in seeds}
    if val_states:
        val_net = PPO.stack_members(val_states, P["actor"], int(X_v.shape[1]), sp, device, action_style=astyle)
        val_raw = PPO.replay(val_net, X_v, [fd["per"]["val"]], env_c, fd["rows"], device, threads=replay_threads, records=True)
        del val_net
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for idx_v, e in enumerate(val_seed_order):
            s = seeds[e]
            v_item = P3._slim_summary(val_raw[idx_v][0], e0, include_trade_rets=flat)
            v_item["checkpoint"] = chosen_by_seed[str(s)]
            val_by_seed[str(s)] = v_item

    # Persist ONLY ES-chosen checkpoints (compact, permanent for inspection & deployment)
    ckpt_rel = None
    if bool(cfg.get("save_chosen_checkpoints", True)) and chosen_weights:
        ck_dir = rdir / "ckpts" / trial_name
        ck_dir.mkdir(parents=True, exist_ok=True)
        ck_path = ck_dir / f"{rung_tag}_fold{fid}_b{batch_idx}.pt"
        torch.save({
            "trial": trial_name, "rung": rung_tag, "fold": fid, "seeds": seeds,
            "chosen_thresholds": chosen_by_seed, "signal_slice": sig_slice,
            "sig_dim": int(X_v.shape[1]), "actor_spec": P["actor"],
            "states": chosen_weights,
        }, ck_path)
        ckpt_rel = C.rel(ck_path)

    eval_s = round(time.perf_counter() - t_ev, 1)
    seed_scores = {}
    adm_cnt = 0
    for s in seeds:
        vi = val_by_seed[str(s)]
        if vi is not None and int(vi["closes"]) >= val_min_closes:
            seed_scores[str(s)] = float(vi["log_growth"])
            adm_cnt += 1
        else:
            seed_scores[str(s)] = None if flat else float(INADMISSIBLE_PENALTY)

    return {
        "fold": fid,
        "seeds": seeds,
        "thresholds": thresholds,
        "train_s": train_s,
        "eval_s": eval_s,
        "timing": timing,
        "peak_vram_gb": peak_vram,
        "ckpt_train_stats": ck_stats,
        "es": es_by_seed,
        "chosen": chosen_by_seed,
        "val": val_by_seed,
        "seed_scores": seed_scores,
        "admissible_seeds": int(adm_cnt),
        "ckpt_path": ckpt_rel,
        "done_at": C.now(),
    }


def _merge_fold_batches(batches: list[dict], fid: int, seeds: list[int], thresholds: list[int]) -> dict:
    """Combine multiple `E = 3` batches on the same fold (e.g. Rung 2: 2 x 3 = 6 seeds) into one fold dict."""
    if len(batches) == 1:
        return batches[0]
    es, chosen, val, scores = {}, {}, {}, {}
    ckpts = []
    for b in batches:
        es.update(b["es"])
        chosen.update(b["chosen"])
        val.update(b["val"])
        scores.update(b["seed_scores"])
        if b.get("ckpt_path"):
            ckpts.append(b["ckpt_path"])
    return {
        "fold": fid,
        "seeds": list(seeds),
        "thresholds": list(thresholds),
        "train_s": round(sum(float(b["train_s"]) for b in batches), 1),
        "eval_s": round(sum(float(b["eval_s"]) for b in batches), 1),
        "peak_vram_gb": round(max(float(b["peak_vram_gb"]) for b in batches), 3),
        "es": es,
        "chosen": chosen,
        "val": val,
        "seed_scores": scores,
        "admissible_seeds": sum(int(b["admissible_seeds"]) for b in batches),
        "ckpt_paths": ckpts,
        "done_at": batches[-1]["done_at"],
    }


# ------------------------------------------------------------------------------------------------ study ledger & driver
def ledger_path(cfg: dict) -> Path:
    return P3.run_dir(cfg) / "trials.json"


def load_or_init_ledger(cfg_path: Path, cfg: dict) -> dict:
    p = ledger_path(cfg)
    led = C.jread(p)
    if led is not None:
        return led
    return {
        "protocol_version": cfg["protocol_version"],
        "version": VERSION,
        "space_version": PSP.VERSION,
        "config_path": C.rel(cfg_path),
        "created_at": C.now(),
        "updated_at": C.now(),
        "trials": [],
    }


def save_ledger(cfg: dict, led: dict) -> None:
    led["updated_at"] = C.now()
    C.jwrite(led, ledger_path(cfg))


def _eval_trial_rung1(
    trial: dict, cfg: dict, led: dict, cache: FoldResourceCache, rdir: Path,
    device: torch.device, compile_: bool,
) -> None:
    r1 = cfg["rung1"]
    seeds = [int(s) for s in r1["seeds"]]
    thresholds = make_thresholds(r1["decisions_per_seed"], r1["checkpoint_step"])
    folds = [int(x) for x in cfg.get("folds", [1, 2, 3])]
    min_closes = int(cfg["rules"]["min_closes"])
    f1_min = int(cfg["rules"]["fold1_min_admissible_seeds"])
    batch_size = int(cfg.get("execution", {}).get("seed_batch_size", 3))

    trial.setdefault("rung1_folds", {})
    trial["state"] = "RUNG1_RUNNING"
    save_ledger(cfg, led)

    for fid in folds:
        fk = str(fid)
        if fk not in trial["rung1_folds"]:
            batches = []
            for bi in range(0, len(seeds), batch_size):
                sub = seeds[bi:bi + batch_size]
                batches.append(_run_seed_batch_on_fold(
                    cfg, trial["config"], fid, sub, thresholds, cache, rdir,
                    trial["name"], "rung1", bi // batch_size, device, compile_,
                ))
            f_res = _merge_fold_batches(batches, fid, seeds, thresholds)
            trial["rung1_folds"][fk] = f_res
            save_ledger(cfg, led)

            v_pnls = [None if f_res["val"][str(s)] is None else round(f_res["val"][str(s)]["pnl_usd"], 1) for s in seeds]
            v_cls = [0 if f_res["val"][str(s)] is None else f_res["val"][str(s)]["closes"] for s in seeds]
            C.log(f"  [{trial['name']} R1 F{fid}] adm={f_res['admissible_seeds']}/{len(seeds)} | "
                  f"val_pnl={v_pnls} cl={v_cls} | {f_res['train_s']}s+{f_res['eval_s']}s VRAM={f_res['peak_vram_gb']}G")

        # Fold-1 early pruning check
        if fid == folds[0]:
            f1 = trial["rung1_folds"][fk]
            if int(f1["admissible_seeds"]) < f1_min:
                f1_mean = float(np.mean(list(f1["seed_scores"].values())))
                trial["rung1"] = aggregate_rung_metrics(trial["rung1_folds"], [fid], seeds, min_closes)
                trial["state"] = "PRUNED_FOLD1"
                trial["tpe_score"] = round(min(f1_mean, FOLD1_PRUNE_SCORE_CAP), 6)
                trial["done_at"] = C.now()
                save_ledger(cfg, led)
                C.log(f"[{trial['name']}] PRUNED_FOLD1 (adm {f1['admissible_seeds']}/{len(seeds)} < {f1_min}, "
                      f"tpe_score={trial['tpe_score']})")
                return

    agg = aggregate_rung_metrics(trial["rung1_folds"], folds, seeds, min_closes)
    trial["rung1"] = agg
    trial["state"] = "COMPLETE_RUNG1"
    trial["tpe_score"] = float(agg["score"])
    trial["done_at"] = C.now()
    save_ledger(cfg, led)
    C.log(f"[{trial['name']}] COMPLETE_RUNG1 | score={agg['score']:+.4f} | adm={agg['admissible_pairs']}/{agg['total_pairs']} "
          f"(all3={agg['admissible_seeds_all_folds']}/{agg['total_seeds']}) | "
          f"pnl={agg['mean_pnl_usd_adm']} sqn={agg['mean_sqn_adm']} dd={agg['max_dd_adm']}")


def _eval_trial_rung2(
    trial: dict, cfg: dict, led: dict, cache: FoldResourceCache, rdir: Path,
    device: torch.device, compile_: bool,
) -> None:
    r2 = cfg["rung2"]
    seeds = [int(s) for s in r2["seeds"]]
    thresholds = make_thresholds(r2["decisions_per_seed"], r2["checkpoint_step"])
    folds = [int(x) for x in cfg.get("folds", [1, 2, 3])]
    min_closes = int(cfg["rules"]["min_closes"])
    batch_size = int(cfg.get("execution", {}).get("seed_batch_size", 3))

    trial.setdefault("rung2_batches", {})
    trial.setdefault("rung2_folds", {})
    trial["state"] = "RUNG2_RUNNING"
    save_ledger(cfg, led)
    C.log(f"[{trial['name']}] PROMOTED -> RUNG2 ({len(seeds)} seeds -> {thresholds[-1]:,} dec/seed) | "
          f"{PSP.describe(trial['config'])}")

    for fid in folds:
        fk = str(fid)
        if fk in trial["rung2_folds"]:
            continue
        f_batches = trial["rung2_batches"].setdefault(fk, {})
        batch_list = []
        for bi in range(0, len(seeds), batch_size):
            bidx = bi // batch_size
            bk = str(bidx)
            sub = seeds[bi:bi + batch_size]
            if bk not in f_batches:
                res_b = _run_seed_batch_on_fold(
                    cfg, trial["config"], fid, sub, thresholds, cache, rdir,
                    trial["name"], "rung2", bidx, device, compile_,
                )
                f_batches[bk] = res_b
                save_ledger(cfg, led)
                v_pnls = [None if res_b["val"][str(s)] is None else round(res_b["val"][str(s)]["pnl_usd"], 1) for s in sub]
                C.log(f"  [{trial['name']} R2 F{fid} b{bidx}] adm={res_b['admissible_seeds']}/{len(sub)} | "
                      f"val_pnl={v_pnls} | {res_b['train_s']}s+{res_b['eval_s']}s VRAM={res_b['peak_vram_gb']}G")
            batch_list.append(f_batches[bk])
        trial["rung2_folds"][fk] = _merge_fold_batches(batch_list, fid, seeds, thresholds)
        save_ledger(cfg, led)

    agg = aggregate_rung_metrics(trial["rung2_folds"], folds, seeds, min_closes)
    trial["rung2"] = agg
    trial["state"] = "COMPLETE_RUNG2"
    trial["tpe_score"] = float(agg["score"])
    trial["rung2_done_at"] = C.now()
    save_ledger(cfg, led)
    C.log(f"[{trial['name']}] COMPLETE_RUNG2 | score={agg['score']:+.4f} | adm={agg['admissible_pairs']}/{agg['total_pairs']} "
          f"(all3={agg['admissible_seeds_all_folds']}/{agg['total_seeds']}) | "
          f"pnl={agg['mean_pnl_usd_adm']} sqn={agg['mean_sqn_adm']} dd={agg['max_dd_adm']}")


def _eval_trial_flat(
    trial: dict, cfg: dict, led: dict, cache: FoldResourceCache, rdir: Path,
    device: torch.device, compile_: bool,
) -> None:
    """Evaluate one flat-study trial across Folds 1 -> 2 -> 3 with immediate stop on first failing fold."""
    ev = cfg["eval"]
    seeds = [int(s) for s in ev["seeds"]]
    thresholds = make_thresholds(ev["decisions_per_seed"], ev["checkpoint_step"])
    folds = [int(x) for x in cfg.get("folds", [1, 2, 3])]
    rules = cfg["rules"]
    val_min_closes = int(rules["val_min_closes"])
    val_objective = str(rules["val_objective"])
    req_all = bool(rules.get("require_all_seeds_every_fold", True))
    es_metric = str(rules["es_metric"])
    batch_size = int(cfg.get("execution", {}).get("seed_batch_size", len(seeds)))

    trial.setdefault("eval_folds", {})
    trial["state"] = "RUNNING"
    save_ledger(cfg, led)

    for fid in folds:
        fk = str(fid)
        if fk not in trial["eval_folds"]:
            batches = []
            for bi in range(0, len(seeds), batch_size):
                sub = seeds[bi:bi + batch_size]
                batches.append(_run_seed_batch_on_fold(
                    cfg, trial["config"], fid, sub, thresholds, cache, rdir,
                    trial["name"], "flat", bi // batch_size, device, compile_,
                ))
            f_res = _merge_fold_batches(batches, fid, seeds, thresholds)
            trial["eval_folds"][fk] = f_res
            save_ledger(cfg, led)

            v_pnls = [None if f_res["val"][str(s)] is None else round(f_res["val"][str(s)]["pnl_usd"], 2) for s in seeds]
            v_cls = [0 if f_res["val"][str(s)] is None else f_res["val"][str(s)]["closes"] for s in seeds]
            v_sqn = [
                None if f_res["val"][str(s)] is None or f_res["val"][str(s)].get("sqn") is None
                else round(float(f_res["val"][str(s)]["sqn"]), 3)
                for s in seeds
            ]
            ch_list = [f_res["chosen"][str(s)] for s in seeds]
            es_m = [
                None if ch is None else round(float(f_res["es"][str(s)][str(ch)][es_metric]), 3)
                for s, ch in zip(seeds, ch_list)
            ]
            C.log(f"  [{trial['name']} F{fid}] pass={f_res['admissible_seeds']}/{len(seeds)} | "
                  f"ckpt={ch_list} es_{es_metric}={es_m} | val_pnl={v_pnls} cl={v_cls} sqn={v_sqn} | "
                  f"{f_res['train_s']}s+{f_res['eval_s']}s VRAM={f_res['peak_vram_gb']}G")

        f_cur = trial["eval_folds"][fk]
        if req_all and int(f_cur["admissible_seeds"]) < len(seeds):
            agg = aggregate_flat_metrics(trial["eval_folds"], folds, seeds, val_min_closes, val_objective)
            trial["eval"] = agg
            trial["admissible"] = False
            trial["violation"] = int(agg["violation"])
            trial["failed_fold"] = int(fid)
            trial["state"] = "INFEASIBLE"
            trial["tpe_score"] = None
            trial["done_at"] = C.now()
            save_ledger(cfg, led)
            C.log(f"[{trial['name']}] INFEASIBLE na Fold {fid} (pass {agg['passed_pairs']}/{agg['total_pairs']}, "
                  f"violation={agg['violation']}) — pomijam kolejne foldy")
            return

    agg = aggregate_flat_metrics(trial["eval_folds"], folds, seeds, val_min_closes, val_objective)
    trial["eval"] = agg
    trial["admissible"] = bool(agg["admissible"])
    trial["violation"] = int(agg["violation"])
    if agg["admissible"] and agg["objective"] is not None:
        trial["state"] = "COMPLETE"
        trial["tpe_score"] = float(agg["objective"])
        trial["done_at"] = C.now()
        save_ledger(cfg, led)
        per_s = {s: agg["by_seed"][str(s)]["pooled_sqn"] for s in seeds}
        C.log(f"[{trial['name']}] COMPLETE (FEASIBLE 6/6) | pooled_sqn={agg['pooled_sqn']:+.4f} (per_seed={per_s}) | "
              f"pnl_3m_mean={agg['total_pnl_usd_3m_mean']} dd={agg['max_dd']} "
              f"cl={agg['total_closes']} sl/tp={agg['total_sl_exits']}/{agg['total_tp_exits']} liq={agg['total_liqs']}")
    else:
        trial["state"] = "INFEASIBLE"
        trial["tpe_score"] = None
        trial["done_at"] = C.now()
        save_ledger(cfg, led)
        C.log(f"[{trial['name']}] INFEASIBLE po 3 foldach (pass {agg['passed_pairs']}/{agg['total_pairs']}, "
              f"violation={agg['violation']})")


def run_study(
    cfg_path: Path,
    total_override: int | None = None,
    device: str = "cuda",
    compile_: bool = True,
    *,
    eval_r1_fn=None,
    eval_r2_fn=None,
    eval_flat_fn=None,
) -> dict:
    """Run or resume the Stage-3 PPO study cleanly up to `total_trials` (or `total_override`)."""
    S.setup_off_c_caches()
    C.high_qos()
    B.keep_awake()
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise FileNotFoundError(cfg_path)
    validate_run_config(cfg)

    target_total = int(cfg["study"]["total_trials"] if total_override is None else total_override)
    rdir = P3.run_dir(cfg)
    rdir.mkdir(parents=True, exist_ok=True)
    led = load_or_init_ledger(cfg_path, cfg)

    dev = torch.device(device)
    flat = is_flat_mode(cfg)

    if flat:
        total_pairs = len(cfg.get("folds", [1, 2, 3])) * len(cfg["eval"]["seeds"])
        cache = None
        if eval_flat_fn is None:
            P3.build_encoder_signals(cfg, device=device, compile_=compile_)
            cache = FoldResourceCache(cfg, P3.encoder_dir(cfg))
        flat_runner = eval_flat_fn or (lambda t: _eval_trial_flat(t, cfg, led, cache, rdir, dev, compile_))

        def _safe_flat(t: dict) -> None:
            try:
                flat_runner(t)
                save_ledger(cfg, led)
            except Exception as exc:
                t["state"] = "FAILED"
                t["admissible"] = False
                t["violation"] = int(total_pairs + 1)
                t["tpe_score"] = None
                t["error"] = f"{type(exc).__name__}: {exc}"
                t["traceback"] = traceback.format_exc()[-2000:]
                t["done_at"] = C.now()
                save_ledger(cfg, led)
                C.log(f"[{t['name']}] FAILED: {t['error']}")
            finally:
                if dev.type == "cuda":
                    torch._dynamo.reset()
                    torch.cuda.empty_cache()

        # 1. Resume any interrupted flat trial first
        for t in led["trials"]:
            if t.get("state") in ("PENDING", "RUNNING"):
                _safe_flat(t)

        # 2. Main flat loop: propose & evaluate until target_total
        while len(led["trials"]) < target_total:
            cfg_cand, opt_params, origin, meta = propose_next_trial(led["trials"], cfg)
            num = len(led["trials"])
            t_rec = {
                "number": num,
                "name": f"p{num:03d}",
                "config_id": PSP.config_id(cfg_cand),
                "origin": origin,
                "meta": meta,
                "state": "PENDING",
                "admissible": None,
                "violation": None,
                "config": cfg_cand,
                "optuna_params": opt_params,
                "description": PSP.describe(cfg_cand),
                "tpe_score": None,
                "created_at": C.now(),
            }
            led["trials"].append(t_rec)
            save_ledger(cfg, led)
            C.log(f"[{t_rec['name']}] ({origin}) START | {t_rec['description']}")
            _safe_flat(t_rec)

        return led

    cache = None
    if eval_r1_fn is None or eval_r2_fn is None:
        P3.build_encoder_signals(cfg, device=device, compile_=compile_)
        cache = FoldResourceCache(cfg, P3.encoder_dir(cfg))

    r1_runner = eval_r1_fn or (lambda t: _eval_trial_rung1(t, cfg, led, cache, rdir, dev, compile_))
    r2_runner = eval_r2_fn or (lambda t: _eval_trial_rung2(t, cfg, led, cache, rdir, dev, compile_))

    def _safe_r1(t: dict) -> None:
        try:
            r1_runner(t)
            save_ledger(cfg, led)
        except Exception as exc:
            t["state"] = "FAILED_RUNG1"
            t["error"] = f"{type(exc).__name__}: {exc}"
            t["traceback"] = traceback.format_exc()[-2000:]
            t["tpe_score"] = float(INADMISSIBLE_PENALTY)
            save_ledger(cfg, led)
            C.log(f"[{t['name']}] FAILED_RUNG1: {t['error']}")
        finally:
            if dev.type == "cuda":
                torch._dynamo.reset()
                torch.cuda.empty_cache()

    def _safe_r2(t: dict) -> None:
        try:
            r2_runner(t)
            save_ledger(cfg, led)
        except Exception as exc:
            t["state"] = "FAILED_RUNG2"
            t["error"] = f"{type(exc).__name__}: {exc}"
            t["traceback"] = traceback.format_exc()[-2000:]
            save_ledger(cfg, led)
            C.log(f"[{t['name']}] FAILED_RUNG2: {t['error']}")
        finally:
            if dev.type == "cuda":
                torch._dynamo.reset()
                torch.cuda.empty_cache()

    # 1. Resume any interrupted Rung-2 or Rung-1 trial first
    for t in led["trials"]:
        if t.get("state") == "RUNG2_RUNNING":
            _safe_r2(t)
        elif t.get("state") in ("PENDING", "RUNG1_RUNNING"):
            _safe_r1(t)

    # 2. Main loop: promote eligible Rung-1 winners when due, otherwise propose & run next Rung-1 trial
    while len(led["trials"]) < target_total:
        for cand_t in select_rung2_promotions(led["trials"], cfg["rung2"], final_drain=False):
            _safe_r2(cand_t)

        cfg_cand, opt_params, origin, meta = propose_next_trial(led["trials"], cfg)
        num = len(led["trials"])
        t_rec = {
            "number": num,
            "name": f"p{num:03d}",
            "config_id": PSP.config_id(cfg_cand),
            "origin": origin,
            "meta": meta,
            "state": "PENDING",
            "config": cfg_cand,
            "optuna_params": opt_params,
            "description": PSP.describe(cfg_cand),
            "tpe_score": None,
            "created_at": C.now(),
        }
        led["trials"].append(t_rec)
        save_ledger(cfg, led)
        C.log(f"[{t_rec['name']}] ({origin}) START | {t_rec['description']}")
        _safe_r1(t_rec)

    # 3. Final drain: promote remaining top Rung-1 winners to Rung 2
    for cand_t in select_rung2_promotions(led["trials"], cfg["rung2"], final_drain=True):
        _safe_r2(cand_t)

    return led


# ------------------------------------------------------------------------------------------------ plan & status
def summarize_plan(cfg_path: Path, cfg: dict) -> dict:
    edir = P3.encoder_dir(cfg)
    enc_ready = all((edir / f"fold{k}_sig.npz").exists() for k in (1, 2, 3))
    anchors = [
        {"tag": tag, "description": PSP.describe(c)}
        for tag, _, c in PSP.default_startup_baselines(cfg.get("space"))
    ]
    out = {
        "protocol_version": cfg["protocol_version"],
        "version": VERSION,
        "space_version": PSP.VERSION,
        "mode": "flat" if is_flat_mode(cfg) else "ladder",
        "config_path": C.rel(cfg_path),
        "encoder_cache_dir": C.rel(edir),
        "encoder_cache_ready": enc_ready,
        "missing_user_decisions": missing_decisions(cfg),
        "study": cfg["study"],
        "rules": cfg["rules"],
        "space": cfg.get("space", {}),
        "startup_anchors": anchors,
    }
    if is_flat_mode(cfg):
        out["eval"] = cfg["eval"]
    else:
        out["rung1"] = cfg["rung1"]
        out["rung2"] = cfg["rung2"]
    return out


def summarize_status(cfg: dict) -> dict:
    led = C.jread(ledger_path(cfg))
    if led is None:
        return {
            "protocol_version": cfg["protocol_version"],
            "mode": "flat" if is_flat_mode(cfg) else "ladder",
            "state": "NOT_STARTED",
            "missing_user_decisions": missing_decisions(cfg),
        }
    trials = led["trials"]
    counts: dict[str, int] = {}
    for t in trials:
        st = t.get("state", "UNKNOWN")
        counts[st] = counts.get(st, 0) + 1

    if is_flat_mode(cfg):
        fam_counts: dict[str, dict[str, Any]] = {}
        infeas_by_fold: dict[str, int] = {}
        feasible: list[dict] = []
        infeasible: list[dict] = []
        for t in trials:
            af = t["config"]["actor"]["family"]
            fc = fam_counts.setdefault(af, {"total": 0, "feasible": 0, "best_pooled_sqn": None})
            fc["total"] += 1
            if t.get("state") == "COMPLETE" and t.get("admissible") is True and t.get("eval"):
                fc["feasible"] += 1
                sqn = t["eval"].get("pooled_sqn")
                if sqn is not None and (fc["best_pooled_sqn"] is None or float(sqn) > float(fc["best_pooled_sqn"])):
                    fc["best_pooled_sqn"] = float(sqn)
                feasible.append(t)
            elif t.get("state") == "INFEASIBLE":
                ff = str(t.get("failed_fold", "other"))
                infeas_by_fold[ff] = infeas_by_fold.get(ff, 0) + 1
                infeasible.append(t)

        feasible.sort(key=lambda t: (-float(t["tpe_score"]), int(t["number"])))
        infeasible.sort(key=lambda t: (int(t.get("violation") or 99), int(t["number"])))

        def _fmt_flat(t: dict) -> dict:
            ev = t.get("eval") or {}
            per_s = {sk: sv.get("pooled_sqn") for sk, sv in (ev.get("by_seed") or {}).items()}
            return {
                "name": t["name"],
                "origin": t["origin"],
                "state": t["state"],
                "pooled_sqn": ev.get("pooled_sqn"),
                "per_seed_sqn": per_s,
                "total_pnl_usd_3m_mean": ev.get("total_pnl_usd_3m_mean"),
                "mean_pnl_usd_per_month": ev.get("mean_pnl_usd_per_month"),
                "mean_log_growth_per_month": ev.get("mean_log_growth"),
                "max_dd": ev.get("max_dd"),
                "passed_pairs": f"{ev.get('passed_pairs', 0)}/{ev.get('total_pairs', 0)}",
                "violation": t.get("violation"),
                "total_closes": ev.get("total_closes"),
                "sl_tp_exits": f"{ev.get('total_sl_exits', 0)}/{ev.get('total_tp_exits', 0)}",
                "total_liqs": ev.get("total_liqs"),
                "mean_lev_in_pos": ev.get("mean_lev_in_pos"),
                "description": t.get("description") or PSP.describe(t["config"]),
            }

        return {
            "protocol_version": cfg["protocol_version"],
            "mode": "flat",
            "total_trials_logged": len(trials),
            "target_trials": cfg["study"].get("total_trials"),
            "feasible_trials": len(feasible),
            "infeasible_trials": len(infeasible),
            "failed_trials": counts.get("FAILED", 0),
            "state_counts": counts,
            "infeasible_by_failed_fold": infeas_by_fold,
            "by_actor_family": fam_counts,
            "top_feasible": [_fmt_flat(t) for t in feasible[:5]],
            "near_misses": [_fmt_flat(t) for t in infeasible[:3]],
            "updated_at": led.get("updated_at"),
        }

    fam_counts_l: dict[str, dict[str, int]] = {}
    for t in trials:
        st = t.get("state", "UNKNOWN")
        af = t["config"]["actor"]["family"]
        fc = fam_counts_l.setdefault(af, {"total": 0, "passed_f1": 0, "rung2": 0})
        fc["total"] += 1
        if st in ("COMPLETE_RUNG1", "RUNG2_RUNNING", "COMPLETE_RUNG2"):
            fc["passed_f1"] += 1
        if st == "COMPLETE_RUNG2":
            fc["rung2"] += 1

    def _fmt(t: dict, rung_key: str) -> dict:
        r = t[rung_key]
        return {
            "name": t["name"],
            "origin": t["origin"],
            "state": t["state"],
            "score_log_growth": r["score"],
            "admissible_pairs": f"{r['admissible_pairs']}/{r['total_pairs']}",
            "admissible_seeds_all3": f"{r['admissible_seeds_all_folds']}/{r['total_seeds']}",
            "mean_pnl_usd_adm": r["mean_pnl_usd_adm"],
            "mean_sqn_adm": r["mean_sqn_adm"],
            "max_dd_adm": r["max_dd_adm"],
            "total_closes_adm": r["total_closes_adm"],
            "total_liqs_adm": r["total_liqs_adm"],
            "description": t.get("description") or PSP.describe(t["config"]),
        }

    r2_done = [t for t in trials if t.get("state") == "COMPLETE_RUNG2" and t.get("rung2")]
    r2_done.sort(key=lambda t: (-float(t["rung2"]["score"]), int(t["number"])))

    r1_done = [t for t in trials if t.get("rung1") and t.get("state") in ("COMPLETE_RUNG1", "RUNG2_RUNNING", "COMPLETE_RUNG2")]
    r1_done.sort(key=lambda t: (-float(t["rung1"]["score"]), int(t["number"])))

    return {
        "protocol_version": cfg["protocol_version"],
        "mode": "ladder",
        "total_trials_logged": len(trials),
        "target_trials": cfg["study"].get("total_trials"),
        "state_counts": counts,
        "by_actor_family": fam_counts_l,
        "top_rung2": [_fmt(t, "rung2") for t in r2_done[:5]],
        "top_rung1": [_fmt(t, "rung1") for t in r1_done[:5]],
        "updated_at": led.get("updated_at"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--total", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)

    cfg_path = C.ROOT / a.config if not Path(a.config).is_absolute() else Path(a.config)
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise SystemExit(f"missing config: {cfg_path}")

    if a.plan:
        print(json.dumps(summarize_plan(cfg_path, cfg), indent=2, ensure_ascii=False))
        return 0
    if a.status:
        print(json.dumps(summarize_status(cfg), indent=2, ensure_ascii=False))
        return 0
    if a.run:
        run_study(cfg_path, total_override=a.total, device=a.device, compile_=not a.no_compile)
        print(json.dumps(summarize_status(cfg), indent=2, ensure_ascii=False))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
