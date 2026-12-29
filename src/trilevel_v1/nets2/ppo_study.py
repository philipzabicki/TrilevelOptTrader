"""Unified Stage-3 PPO Study driver: joint Optuna TPE search over frozen Stage-2 encoder slice (12 vs 140),
independent actor & critic architectures/windows (MLP, GRU, ConvNeXt-1D, LRU, RoPE Attention), and full PPO
hyperparameters, with 2-rung seed & decision ladder (3 -> 6 fresh seeds), intermediate checkpoints, and
Fold-1 early pruning.

Design rules (user decisions 2026-12-27/28, docs/STAN_PROJEKTU.md Section 5 & docs/ppo_stage3_plan.md):
  * Frozen Stage-2 leader (`LRU+Conv W32/1m d128`, `v2:n000` / `v1:n005`) reused from verified cache.
  * 3 common expanding folds (Aug / Sep / Oct 2026); holdout Nov 2026 strictly closed.
  * Objective: mean validation `log_growth = log(equity_end / equity0)` across `(fold, seed)` pairs;
    ES checkpoint selected by max ES net PnL among checkpoints with `closes >= min_closes` (ties -> earlier);
    inadmissible `(seed, fold)` pair (`ES None` or `Val closes < min_closes`) scores `-1.0`.
  * Strict null-guard: refuses `--run` while any undecided user-budget config field is `null`.
  * Single atomic JSON ledger (`trials.json`) + saved ES-chosen checkpoint weights under `ckpts/`.
  * Seamless continuous 14-day fold markets cached once in RAM across trials (zero disk reloads).

    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v1.json --plan
    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v1.json --status
    python -m trilevel_v1.nets2.ppo_study --config configs/ppo_stage3_study_v1.json --run [--total N] [--device cuda]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch

from ..extopt import common as C, meta6 as B
from ..rl import cont_action as CA, ppo_n155 as PN155
from . import ens as EN, ppo as PPO, ppo_space as PSP, ppo_stage3 as P3, search as S

VERSION = "nets2_ppo_study-1.0"

INADMISSIBLE_PENALTY = -1.0
FOLD1_PRUNE_SCORE_CAP = -0.50

REQUIRED_DECISION_FIELDS = (
    "study.total_trials",
    "study.n_startup",
    "rung1.decisions_per_seed",
    "rung1.checkpoint_step",
    "rung2.decisions_per_seed",
    "rung2.checkpoint_step",
    "rules.fold1_min_admissible_seeds",
)


# ------------------------------------------------------------------------------------------------ config & guards
def _get_path(d: dict, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def missing_decisions(cfg: dict) -> list[str]:
    """Return dotted paths of all user-decided config fields that are still `null` / missing."""
    return [p for p in REQUIRED_DECISION_FIELDS if _get_path(cfg, p) is None]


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
    if int(cfg["study"]["total_trials"]) < 1:
        raise ValueError("study.total_trials must be >= 1")
    if int(cfg["study"]["n_startup"]) < 0:
        raise ValueError("study.n_startup must be >= 0")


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
        sc = t.get("tpe_score")
        if op is None or sc is None or not math.isfinite(float(sc)):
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
    min_closes = int(cfg["rules"]["min_closes"])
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

    def _on_ck(trainer: PPO.EnsTrainer):
        dec = int(trainer.decisions // trainer.E)
        ck_states[dec] = [
            {kk: vv.detach().cpu().clone() for kk, vv in EN.member_state(trainer.actor, e).items()}
            for e in range(E)
        ]
        m = trainer.metrics[-1] if trainer.metrics else {}
        env_s = m.get("env", [])
        ck_stats[str(dec)] = {
            "entropy_coef": round(float(m.get("entropy_coef", pp["entropy_coef"])), 5),
            "mean_reward": [round(x, 7) for x in m.get("mean_reward", [])],
            "pos_pct": [round(100.0 * s.get("pos_active_steps", 0) / max(1, s.get("steps_total", 1)), 1) for s in env_s],
            "mean_lev": [round(s.get("lev_sum", 0.0) / max(1, s.get("steps_total", 1)), 2) for s in env_s],
            "fees_last": [round(s.get("fees", 0.0), 0) for s in env_s],
            "liqs_last": [int(s.get("liquidated", 0)) for s in env_s],
        }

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
        es_map = {th: P3._slim_summary(es_raw[e * len(thresholds) + ti][0], e0) for ti, th in enumerate(thresholds)}
        es_by_seed[str(s)] = {str(th): es_map[th] for th in thresholds}
        ch = P3._choose_es_checkpoint(es_map, thresholds, min_closes)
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
            v_item = P3._slim_summary(val_raw[idx_v][0], e0)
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
        if vi is not None and int(vi["closes"]) >= min_closes:
            seed_scores[str(s)] = float(vi["log_growth"])
            adm_cnt += 1
        else:
            seed_scores[str(s)] = float(INADMISSIBLE_PENALTY)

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


def run_study(
    cfg_path: Path,
    total_override: int | None = None,
    device: str = "cuda",
    compile_: bool = True,
    *,
    eval_r1_fn=None,
    eval_r2_fn=None,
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
    return {
        "protocol_version": cfg["protocol_version"],
        "version": VERSION,
        "config_path": C.rel(cfg_path),
        "encoder_cache_dir": C.rel(edir),
        "encoder_cache_ready": enc_ready,
        "missing_user_decisions": missing_decisions(cfg),
        "study": cfg["study"],
        "rung1": cfg["rung1"],
        "rung2": cfg["rung2"],
        "rules": cfg["rules"],
        "space": cfg.get("space", {}),
        "startup_anchors": anchors,
    }


def summarize_status(cfg: dict) -> dict:
    led = C.jread(ledger_path(cfg))
    if led is None:
        return {
            "protocol_version": cfg["protocol_version"],
            "state": "NOT_STARTED",
            "missing_user_decisions": missing_decisions(cfg),
        }
    trials = led["trials"]
    counts: dict[str, int] = {}
    fam_counts: dict[str, dict[str, int]] = {}
    for t in trials:
        st = t.get("state", "UNKNOWN")
        counts[st] = counts.get(st, 0) + 1
        af = t["config"]["actor"]["family"]
        fc = fam_counts.setdefault(af, {"total": 0, "passed_f1": 0, "rung2": 0})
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
        "total_trials_logged": len(trials),
        "target_trials": cfg["study"].get("total_trials"),
        "state_counts": counts,
        "by_actor_family": fam_counts,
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
