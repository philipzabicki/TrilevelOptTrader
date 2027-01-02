"""Multi-task Stage-2 (`nets2_mt`) architecture search driver with self-calibrating ASHA (`2 -> 3` seeds)
and parameter-free `log_growth_dd` replay per head.

Design (user decisions 2026-12-30 & 2027-01-02):
  * ONE shared encoder from full `nets2_space-2.0` (`space.py`) trained on the deduplicated `rp-2.2` feature union
    of the Top-3 Stage-1 band leaders (`b1/t90`, `b2/t77`, `b3/t103`), with `H = 3` parallel classification heads
    optimized by mean normalized soft CE (`(1/H) sum_h CE_h / CE_const_train_h`).
  * Rung 1 (`E1 = 2` seeds, fast CE-only with optional self-calibrating Fold-1 ASHA pruning):
    screens and evolves architectures by mean 3-fold 3-head relative validation CE drop (`asha-1.1`, `elite_k = 8`,
    strictly excluding `PRUNED_FOLD1` from the parent pool).
  * Rung 2 (`E2 = 3` seeds, promoted finalists):
    replays EVERY head (`b1`, `b2`, `b3`) independently through `hlsim` (`exec_model = "curve"`) in EXACTLY 2
    batched `hlsim` calls per fold (1 ES + 1 Val across all `H * (E + 1)` streams) using the parameter-free ES rule
    `ce_1se + log_growth_dd + es_closes >= 2` (`meta10.choose_pair_v10`) and chronological per-(seed, head)
    3-month `log_growth_dd` (`meta10.log_growth_dd_components`). Reports per-head scores, mean across all 3 heads,
    and 3-member probability-averaged ensemble scores.
  * ZERO modifications to any frozen `nets2` or `meta5-meta10` module; resumable atomic ledger (`trials.json`),
    SHA-256 plan integrity (`plan.json`), off-C: caches, and strict refusal to run with `null` planning fields.

Usage:
    python -m trilevel_v1.nets2.mt_search --config configs/nets2_stage2_mt3_v1.json --plan | --status
    python -m trilevel_v1.nets2.mt_search --config configs/nets2_stage2_mt3_v1.json --run --start --total 64
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..extopt import common as C, meta5 as M, meta5_pnl_measures as PM, meta6 as B, meta10 as M10
from . import (
    asha as ASHA,
    es_select as ES,
    inputs as INP,
    mt_inputs as MTI,
    mt_model as MM,
    mt_train as MTR,
    search as S1,
    space as SP,
)

VERSION = "nets2_mt_search-1.0"
INADMISSIBLE_VALUE = -10.0

REQUIRED_DECISIONS = (
    ("source.heads",),
    ("seeds.rung1",),
    ("seeds.rung2_extra",),
    ("es_rule",),
    ("asha.eta",),
    ("asha.min_completed",),
    ("startup.n_random",),
)


def _get_path(d: dict, path: str):
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def undecided_keys(cfg: dict) -> list[str]:
    missing = []
    for (k,) in REQUIRED_DECISIONS:
        v = _get_path(cfg, k)
        if v is None:
            missing.append(k)
    heads = _get_path(cfg, "source.heads")
    if isinstance(heads, list):
        if len(heads) == 0:
            missing.append("source.heads (empty)")
        for i, h in enumerate(heads):
            if not isinstance(h, dict) or h.get("study_config") is None or h.get("trial") is None:
                missing.append(f"source.heads[{i}]")
            elif h.get("feature_seed") is None and h.get("selection_rounds_path") is None:
                missing.append(f"source.heads[{i}].feature_seed")
    return missing


def code_files() -> list[Path]:
    d = Path(__file__).resolve().parent
    return [
        d / name for name in (
            "__init__.py", "ens.py", "blocks.py", "model.py", "train.py",
            "space.py", "es_select.py", "asha.py", "inputs.py",
            "mt_inputs.py", "mt_model.py", "mt_train.py", "mt_search.py",
        )
    ] + [d.parent / "extopt" / "meta10.py"]


def run_dir(cfg: dict) -> Path:
    r = cfg["run"]
    return C.ROOT / r["root"] / r["run_label"]


def load_startup_baselines(cfg: dict) -> list[dict] | None:
    """Resolve startup baselines from `startup.seed_from` (dict or list of dicts) and/or canonical `space.py` refs."""
    st = cfg.get("startup") or {}
    out: list[dict] = []
    seen_ids: set[str] = set()

    sf_raw = st.get("seed_from")
    sf_list = sf_raw if isinstance(sf_raw, list) else ([sf_raw] if isinstance(sf_raw, dict) else [])
    for sf in sf_list:
        tp = Path(sf["trials_path"])
        if not tp.is_absolute():
            tp = C.ROOT / tp
        led = C.jread(tp)
        if led is None:
            raise FileNotFoundError(f"startup.seed_from trials_path not found: {tp}")
        by_name = {t["name"]: t for t in led.get("trials", [])}
        src_tag = str(sf.get("tag_prefix") or led.get("protocol_version") or "warm")
        for name in sf["names"]:
            if name not in by_name:
                raise KeyError(f"startup.seed_from trial {name!r} not found in {tp}")
            cand = by_name[name]["candidate"]
            item = {
                "tag": f"{src_tag}:{name}",
                "genome": SP.repair_genome(cand["genome"]),
                "training": dict(cand["training"]),
            }
            cid = SP.candidate_id(item)
            if cid not in seen_ids:
                seen_ids.add(cid)
                out.append(item)

    if st.get("include_baselines", True):
        for b in SP.reference_baselines():
            cid = SP.candidate_id(b)
            if cid not in seen_ids:
                seen_ids.add(cid)
                out.append(b)

    return out or None


def build_plan(cfg: dict, cfg_path: Path, source_meta: dict) -> dict:
    plan = {
        "driver_version": VERSION,
        "protocol_version": cfg["protocol_version"],
        "config_path": C.rel(cfg_path),
        "config_sha": C.sha_file(cfg_path),
        "code": {C.rel(p): C.sha_file(p) for p in code_files()},
        "source": source_meta,
        "seeds": cfg["seeds"],
        "es_rule": cfg["es_rule"],
        "objective": cfg.get("objective", {"measure": "log_growth_dd", "inadmissible_value": INADMISSIBLE_VALUE}),
        "asha": cfg["asha"],
        "startup": cfg["startup"],
        "evolution": cfg["evolution"],
        "limits": cfg["limits"],
    }
    bases = load_startup_baselines(cfg) or []
    if bases:
        plan["startup_baselines"] = [
            {"tag": b.get("tag"), "candidate_id": SP.candidate_id(b)} for b in bases
        ]
    return plan


def _replay_selected_pairs_with_eq(
    seg: dict,
    P_list: list[np.ndarray],
    thetas_per_p: list[float],
    row0: int,
    threads: int = 12,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Replay `n` specific `(P_list[a], thetas_per_p[a])` pairs in ONE `hlsim.HlEnv` pass, returning
    `(summaries, eq_h [n, H_hours+1], trades_arr [m, 6])` bit-for-bit identical to `meta5_pnl.replay_many`."""
    import hlsim
    from ..extopt import meta5_pnl as MP
    from ..rl import cont_action as CA, env as E, hpo_data as HD, ppo_eval as EV

    n = len(P_list)
    if n == 0:
        return [], np.zeros((0, 0), np.float64), np.zeros((0, 6), np.float64)
    env = MP.exec_env(seg)
    sp = CA.spec(env)
    core = hlsim.HlEnv(E.make_market(seg["name"])[0], env, n, threads)
    t0 = int(HD.utc(seg["start"]).timestamp()) * HD.NS
    out = core.reset_at([t0] * n)
    rows = MP.feature_rows()
    delay = int(round(env["obs_delay_ms"] * 1e6))
    steps = int(round(env["episode_len_ms"] / env["decision_interval_ms"]))
    Pa = np.stack(P_list)                                          # [n, R, 3]
    acc_idx = np.arange(n, dtype=np.int64)
    th = np.asarray(thetas_per_p, dtype=np.float64)
    rec = {f: np.zeros((steps, n), np.float64) for f in EV.FIELDS}
    done = np.zeros(n, bool)
    last = np.full(n, steps)
    side = np.zeros(n, np.int64)
    act = np.zeros((n, 7), np.float32)
    act[:, 4:] = 0.5
    act[:, 4] = 1.0
    for k in range(steps):
        r = rows.rows(np.asarray(out["t"], np.int64) - delay) - row0
        if (r < 0).any() or (r >= Pa.shape[1]).any():
            raise ValueError("decision time outside the scored rows")
        p = Pa[acc_idx, r]
        j = p.argmax(1)
        go = (j != side) & (p[acc_idx, j] - p[acc_idx, side] >= th) & ~done
        kind = np.zeros(n, np.int64)
        kind[go & (j == 0)] = 1
        kind[go & (j == 1)] = 2
        kind[go & (j == 2)] = 3
        kind[(kind == 1) & (np.asarray(out["mask"])[:, 1] == 0)] = 0
        act[:, 0] = kind
        out = CA.step(core, act, sp)
        for f in EV.FIELDS:
            rec[f][k] = np.asarray(out[f], np.float64)
        pa = np.asarray(out["pos_after"])
        side = np.where(pa > 0, 1, np.where(pa < 0, 2, 0))
        term = np.asarray(out["terminated"], bool) | np.asarray(out["truncated"], bool)
        newly = term & ~done
        last[newly] = k + 1
        done |= term
        if done.all():
            break

    res = []
    e0 = float(env["equity0_usd"])
    n_hours = steps // 60
    eq_h = np.full((n, n_hours + 1), np.nan, dtype=np.float64)
    tr_rows = []
    for a in range(n):
        r_ = {f: v[:last[a], a] for f, v in rec.items()}
        x = EV.summarise(r_, env, seg)
        x.pop("daily_returns", None)
        res.append(x)
        eq = np.concatenate([[e0], r_["equity_after"]])
        idx = np.minimum(np.arange(n_hours + 1) * 60, len(eq) - 1)
        eq_h[a] = eq[idx]
        for t in MP.trades_of(r_, e0):
            tr_rows.append((float(a), *t))
    tr_arr = np.asarray(tr_rows, np.float64).reshape(-1, 6) if tr_rows else np.zeros((0, 6), np.float64)
    return res, eq_h, tr_arr


def _score_fold_mt_batched(
    scores_all: np.ndarray,        # (E, C, R_keep, H, 3)
    es_ce_mat: np.ndarray,         # (C, E, H)
    es_se_mat: np.ndarray,         # (C, E, H)
    best_cis: list[int],           # [E] member best checkpoint index (by shared ES norm CE)
    labels: list[str],             # [C]
    rows0: int,
    ev: dict,
    thetas: list[float],
    es_rule: dict,
    replay_threads: int,
) -> tuple[list[list[dict]], list[dict]]:
    """Score ALL `H` heads x (`E` members + 1 ensemble) in EXACTLY 2 `hlsim` calls (1 ES + 1 Val) per fold.

    Bit-for-bit identical to running `meta5_pnl.replay_many` + `meta10.choose_pair_v10` independently per
    `(head, member)` and `(head, ensemble)`.
    """
    from ..extopt import meta5_pnl as MP

    E, _, _, H, _ = scores_all.shape
    n_th = len(thetas)
    P_es: list[np.ndarray] = []
    # Track slice in P_es for every (h, e) and every (h, ensemble)
    member_slices: list[list[tuple[int, int, list[int]]]] = [[None] * E for _ in range(H)]  # type: ignore[list-item]
    ens_p_idx: list[int] = [0] * H

    for h in range(H):
        for e in range(E):
            allowed = sorted(ES.allowed_checkpoints(str(es_rule["checkpoint_rule"]), es_ce_mat[:, e, h], es_se_mat[:, e, h]))
            p0 = len(P_es)
            for ci in allowed:
                P_es.append(MP.probs(scores_all[e, ci, :, h]))
            member_slices[h][e] = (p0, len(P_es), allowed)
        ens_p_idx[h] = len(P_es)
        P_ens_h = np.mean([MP.probs(scores_all[e, int(best_cis[e]), :, h]) for e in range(E)], axis=0)
        P_es.append(P_ens_h)

    es, es_eq, _ = MP.replay_many(ev["es"], P_es, int(rows0), thetas, threads=replay_threads, want_series=True)
    es_closes_all = np.array([x["closes"] for x in es], np.int32)
    sub_rule = dict(es_rule, checkpoint_rule="all")

    val_P_list: list[np.ndarray] = []
    val_thetas: list[float] = []
    member_chosen: list[list[dict | None]] = [[None] * E for _ in range(H)]
    member_val_slot: list[list[int | None]] = [[None] * E for _ in range(H)]
    ens_chosen: list[dict | None] = [None] * H
    ens_val_slot: list[int | None] = [None] * H

    for h in range(H):
        for e in range(E):
            p0, p1, allowed = member_slices[h][e]
            lo, hi = p0 * n_th, p1 * n_th
            local_pairs = np.array([[li, th] for li in range(len(allowed)) for th in thetas], np.float64)
            sub_ce = es_ce_mat[allowed, e, h]
            sub_se = es_se_mat[allowed, e, h]
            local_idx, es_score = M10.choose_pair_v10(
                local_pairs, es_closes_all[lo:hi], es_eq[lo:hi], sub_ce, sub_se, sub_rule
            )
            if local_idx is not None:
                li, tj = divmod(int(local_idx), n_th)
                orig_ci = int(allowed[li])
                theta = float(thetas[tj])
                g_idx = lo + int(local_idx)
                member_val_slot[h][e] = len(val_P_list)
                val_P_list.append(P_es[p0 + li])
                val_thetas.append(theta)
                member_chosen[h][e] = {
                    "ci": orig_ci,
                    "checkpoint": labels[orig_ci],
                    "theta": theta,
                    "es_score": float(es_score),
                    "es_pnl_usd": float(es[g_idx]["pnl_usd"]),
                    "es_closes": int(es[g_idx]["closes"]),
                    "es_ce": float(es_ce_mat[orig_ci, e, h]),
                }

        elo, ehi = ens_p_idx[h] * n_th, (ens_p_idx[h] + 1) * n_th
        ens_pairs = np.array([[0, th] for th in thetas], np.float64)
        e_idx, e_score = M10.choose_pair_v10(
            ens_pairs, es_closes_all[elo:ehi], es_eq[elo:ehi], np.array([0.0]), np.array([0.0]), sub_rule
        )
        if e_idx is not None:
            theta = float(thetas[int(e_idx)])
            g_idx = elo + int(e_idx)
            ens_val_slot[h] = len(val_P_list)
            val_P_list.append(P_es[ens_p_idx[h]])
            val_thetas.append(theta)
            ens_chosen[h] = {
                "theta": theta,
                "es_score": float(e_score),
                "es_pnl_usd": float(es[g_idx]["pnl_usd"]),
                "es_closes": int(es[g_idx]["closes"]),
            }

    va_list, va_eq_h, va_tr = _replay_selected_pairs_with_eq(
        ev["val"], val_P_list, val_thetas, int(rows0), threads=replay_threads
    )

    def _build_rec(slot: int | None, chosen: dict | None, fail_msg: str) -> dict:
        if slot is None:
            return {"admissible": False, "reason": fail_msg, "chosen": None}
        va = va_list[slot]
        h_ret = M10.hourly_logret(va_eq_h[slot])
        vt = va_tr[va_tr[:, 0] == slot, 4] if len(va_tr) else np.zeros(0, np.float64)
        ok = int(va["closes"]) >= 1
        sc_m, lg_m, dd_m = M10.log_growth_dd_components(h_ret)
        return {
            "admissible": bool(ok),
            "reason": None if ok else "no close in the validation month",
            "chosen": chosen,
            "val": {
                **{
                    kk: float(va[kk]) if kk != "closes" else int(va[kk])
                    for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if kk in va
                },
                "log_growth_dd": float(sc_m) if math.isfinite(sc_m) else None,
                "log_growth": float(lg_m) if math.isfinite(lg_m) else None,
                "max_dd": float(dd_m) if math.isfinite(dd_m) else None,
            },
            "val_trades": int(len(vt)),
            "val_hourly_logret": h_ret,
            "val_trade_returns": vt,
        }

    m_recs_by_head: list[list[dict]] = []
    ens_recs_by_head: list[dict] = []
    for h in range(H):
        m_recs_by_head.append([
            _build_rec(member_val_slot[h][e], member_chosen[h][e], "no admissible (checkpoint, theta) pair on ES")
            for e in range(E)
        ])
        ens_recs_by_head.append(
            _build_rec(ens_val_slot[h], ens_chosen[h], "no admissible theta for ensemble on ES")
        )
    return m_recs_by_head, ens_recs_by_head


def _slim_rec(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("val_hourly_logret", "val_trade_returns")}


def _cleanup_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch._dynamo.reset()
        torch.cuda.empty_cache()


def evaluate_rung1_mt(
    cand: dict,
    inp: MTI.MultiTaskStage2Inputs,
    seeds: list[int],
    cfg: dict,
    completed_f1_drops: list[float],
    device: str = "cuda",
    compile_: bool = True,
    log=C.log,
) -> dict:
    """Rung 1 (`E1` seeds, CE-only across all `H` heads, no hlsim replay) with optional Fold-1 ASHA pruning."""
    from ..extopt.next_student import training_rows
    from ..students.market_only.prep import apply as prep_apply, fit as prep_fit

    gm, tr = cand["genome"], cand["training"]
    tc = S1.make_tcfg(tr, inp.training_base, float(cfg.get("training", {}).get("lr_min_ratio", 0.01)))
    L, Lw = int(inp.q.shape[0]), int(gm["window"])
    H = len(inp.head_names)
    asha_cfg = cfg["asha"]
    prune_f1 = bool(asha_cfg.get("prune_fold1", True))
    eta_f1 = float(asha_cfg.get("eta_fold1", asha_cfg["eta"]))
    min_f1 = int(asha_cfg.get("min_completed_fold1", asha_cfg["min_completed"]))

    folds_out = []
    t_all = time.perf_counter()
    try:
        for f in inp.calendar_folds:
            k = int(f["fold"])
            e0 = inp.grid.row(M.ns(f["es_utc"][0]))
            v0 = inp.grid.row(M.ns(f["valid_utc"][0]))
            v1 = inp.grid.row(M.ns(f["valid_utc"][1]))
            rows = training_rows(inp.grid, inp.data, e0, Lw)
            pp = prep_fit(inp.X[:e0], rows)
            Xn = prep_apply(inp.X[:v1], pp)
            es_rows = M._score_rows(inp.grid, inp.data, e0, v0, L)
            val_rows = M._score_rows(inp.grid, inp.data, v0, v1, L)
            spe = math.ceil(len(rows) / tc["batch"])
            res = MTR.train_fold_mt(
                gm, seeds, Xn, rows, inp.q,
                inp.ce_const_train[k], inp.ce_const_es[k],
                es_rows, np.empty(0, np.int64), inp.checkpoint_rule,
                M.checkpoint_steps(inp.checkpoint_rule, spe), tc, device=device,
                compile_=S1._should_compile(gm, compile_),
                log=lambda *_: None, val_rows=val_rows, keep_scores=False,
            )
            ce_val_base = inp.ce_const_val[k]
            bvce = res["best_val_ce_by_head"]                         # [E][H]
            drops_eh = [
                [INP.relative_ce_drop(bvce[e][h], ce_val_base[h]) for h in range(H)]
                for e in range(len(seeds))
            ]
            drops_by_seed = [float(np.mean(drops_eh[e])) for e in range(len(seeds))]
            drops_by_head = {
                inp.head_names[h]: float(np.mean([drops_eh[e][h] for e in range(len(seeds))]))
                for h in range(H)
            }
            mean_drop = float(np.mean(drops_by_seed))
            folds_out.append({
                "fold": k,
                "train_s": round(res["train_seconds"], 1),
                "best_checkpoint": res["best_checkpoint"],
                "best_norm_es_ce": [round(float(x), 5) for x in res["best_norm_ce"]],
                "ce_drop_by_seed": [round(x, 6) for x in drops_by_seed],
                "ce_drop_by_head": {hn: round(v, 6) for hn, v in drops_by_head.items()},
                "ce_drop_mean": mean_drop,
                "n_params": res["n_params"],
                "microbatch_used": res["microbatch_used"],
                "peak_vram_gb": None if res["peak_vram_gb"] is None else round(res["peak_vram_gb"], 3),
            })
            if k == 1 and prune_f1:
                pruned, thresh = ASHA.should_prune_rung(mean_drop, completed_f1_drops, eta_f1, min_f1)
                if pruned:
                    return {
                        "state": "PRUNED_FOLD1",
                        "fold1_ce_drop": mean_drop,
                        "fold1_ce_drop_by_head": drops_by_head,
                        "fold1_prune_threshold": thresh,
                        "rung1_ce_drop": None,
                        "folds": folds_out,
                        "n_params": res["n_params"],
                        "peak_vram_gb": folds_out[0]["peak_vram_gb"],
                        "wall_s": round(time.perf_counter() - t_all, 1),
                    }
            del Xn, res
            if str(device).startswith("cuda"):
                import torch
                torch.cuda.empty_cache()

        f1_drop = folds_out[0]["ce_drop_mean"]
        r1_drop = float(np.mean([x["ce_drop_mean"] for x in folds_out]))
        r1_by_head = {
            hn: float(np.mean([x["ce_drop_by_head"][hn] for x in folds_out]))
            for hn in inp.head_names
        }
        vrams = [x["peak_vram_gb"] for x in folds_out if x["peak_vram_gb"] is not None]
        return {
            "state": "COMPLETE_RUNG1",
            "fold1_ce_drop": f1_drop,
            "rung1_ce_drop": r1_drop,
            "rung1_ce_drop_by_head": r1_by_head,
            "folds": folds_out,
            "n_params": folds_out[0]["n_params"],
            "peak_vram_gb": max(vrams) if vrams else None,
            "wall_s": round(time.perf_counter() - t_all, 1),
        }
    except FloatingPointError as e:
        return {"state": "FAILED_NONFINITE", "error": str(e), "wall_s": round(time.perf_counter() - t_all, 1)}
    except Exception as e:
        if "OutOfMemoryError" in type(e).__name__:
            return {"state": "FAILED_OOM", "error": str(e), "wall_s": round(time.perf_counter() - t_all, 1)}
        raise
    finally:
        _cleanup_gpu()


def evaluate_rung2_mt(
    cand: dict,
    inp: MTI.MultiTaskStage2Inputs,
    all_seeds: list[int],
    cfg: dict,
    device: str = "cuda",
    compile_: bool = True,
    log=C.log,
) -> dict:
    """Rung 2 (`E2` seeds): full 3-fold multi-head CE drop + independent per-head `log_growth_dd` replay."""
    from ..extopt.next_student import training_rows
    from ..students.market_only.prep import apply as prep_apply, fit as prep_fit

    gm, tr = cand["genome"], cand["training"]
    tc = S1.make_tcfg(tr, inp.training_base, float(cfg.get("training", {}).get("lr_min_ratio", 0.01)))
    L, Lw, E = int(inp.q.shape[0]), int(gm["window"]), len(all_seeds)
    H = len(inp.head_names)
    es_rule = cfg["es_rule"]
    inadm_val = float(cfg.get("objective", {}).get("inadmissible_value", INADMISSIBLE_VALUE))
    replay_threads = int(cfg.get("execution", {}).get("replay_threads", 12))

    folds_out = []
    # Per-head, per-member chronological accumulators across folds Aug -> Sep -> Oct
    m_hlog: list[list[list[np.ndarray]]] = [[[] for _ in range(E)] for _ in range(H)]
    m_vts: list[list[list[np.ndarray]]] = [[[] for _ in range(E)] for _ in range(H)]
    m_pnls: list[list[list[float]]] = [[[] for _ in range(E)] for _ in range(H)]
    m_closes: list[list[list[int]]] = [[[] for _ in range(E)] for _ in range(H)]
    m_ok: list[list[bool]] = [[True] * E for _ in range(H)]

    e_hlog: list[list[np.ndarray]] = [[] for _ in range(H)]
    e_vts: list[list[np.ndarray]] = [[] for _ in range(H)]
    e_pnls: list[list[float]] = [[] for _ in range(H)]
    e_closes: list[list[int]] = [[] for _ in range(H)]
    e_ok: list[bool] = [True] * H

    t_all = time.perf_counter()
    try:
        for f in inp.calendar_folds:
            k = int(f["fold"])
            e0 = inp.grid.row(M.ns(f["es_utc"][0]))
            v0 = inp.grid.row(M.ns(f["valid_utc"][0]))
            v1 = inp.grid.row(M.ns(f["valid_utc"][1]))
            rows = training_rows(inp.grid, inp.data, e0, Lw)
            pp = prep_fit(inp.X[:e0], rows)
            Xn = prep_apply(inp.X[:v1], pp)
            es_rows = M._score_rows(inp.grid, inp.data, e0, v0, L)
            val_rows = M._score_rows(inp.grid, inp.data, v0, v1, L)
            keep_rows = np.arange(e0 - 2, min(v1, L), dtype=np.int64)
            spe = math.ceil(len(rows) / tc["batch"])

            res = MTR.train_fold_mt(
                gm, all_seeds, Xn, rows, inp.q,
                inp.ce_const_train[k], inp.ce_const_es[k],
                es_rows, keep_rows, inp.checkpoint_rule,
                M.checkpoint_steps(inp.checkpoint_rule, spe), tc, device=device,
                compile_=S1._should_compile(gm, compile_),
                log=lambda *_: None, val_rows=val_rows, keep_scores=True,
            )
            t_rp0 = time.perf_counter()
            ce_val_base = inp.ce_const_val[k]
            bvce = res["best_val_ce_by_head"]
            drops_eh = [
                [INP.relative_ce_drop(bvce[e][h], ce_val_base[h]) for h in range(H)]
                for e in range(E)
            ]
            drops_by_seed = [float(np.mean(drops_eh[e])) for e in range(E)]
            drops_by_head = {
                inp.head_names[h]: float(np.mean([drops_eh[e][h] for e in range(E)]))
                for h in range(H)
            }

            hist = res["history"]
            es_ce_mat = np.array([h["early_stopping_ce_by_head"] for h in hist], dtype=np.float64)   # (C, E, H)
            es_se_mat = np.array([h["es_ce_block_se_by_head"] for h in hist], dtype=np.float64)      # (C, E, H)

            m_recs_h, ens_recs_h = _score_fold_mt_batched(
                res["scores"], es_ce_mat, es_se_mat, res["best_ci"], res["labels"],
                e0 - 2, inp.eval_segments[k], inp.theta_grid, es_rule, replay_threads,
            )

            fold_heads: dict[str, Any] = {}
            for h, hn in enumerate(inp.head_names):
                slim_ms = []
                for e, rec in enumerate(m_recs_h[h]):
                    if rec["admissible"]:
                        m_hlog[h][e].append(rec["val_hourly_logret"])
                        m_vts[h][e].append(rec["val_trade_returns"])
                        m_pnls[h][e].append(float(rec["val"]["pnl_usd"]))
                        m_closes[h][e].append(int(rec["val"]["closes"]))
                    else:
                        m_ok[h][e] = False
                    slim_ms.append(_slim_rec(rec))

                erec = ens_recs_h[h]
                if erec["admissible"]:
                    e_hlog[h].append(erec["val_hourly_logret"])
                    e_vts[h].append(erec["val_trade_returns"])
                    e_pnls[h].append(float(erec["val"]["pnl_usd"]))
                    e_closes[h].append(int(erec["val"]["closes"]))
                else:
                    e_ok[h] = False

                fold_heads[hn] = {"members": slim_ms, "ensemble": _slim_rec(erec)}

            folds_out.append({
                "fold": k,
                "train_s": round(res["train_seconds"], 1),
                "replay_s": round(time.perf_counter() - t_rp0, 1),
                "best_checkpoint": res["best_checkpoint"],
                "ce_drop_by_seed": [round(x, 6) for x in drops_by_seed],
                "ce_drop_by_head": {hn: round(v, 6) for hn, v in drops_by_head.items()},
                "ce_drop_mean": float(np.mean(drops_by_seed)),
                "heads": fold_heads,
                "n_params": res["n_params"],
                "microbatch_used": res["microbatch_used"],
                "peak_vram_gb": None if res["peak_vram_gb"] is None else round(res["peak_vram_gb"], 3),
            })
            del Xn, res
            if str(device).startswith("cuda"):
                import torch
                torch.cuda.empty_cache()

        heads_summary: dict[str, Any] = {}
        all_pair_scores: list[float] = []
        ens_head_scores: list[float] = []
        seed_head_mat: list[list[float | None]] = [[None] * H for _ in range(E)]

        for h, hn in enumerate(inp.head_names):
            by_seed: dict[str, dict | None] = {}
            valid_scores, valid_lg, valid_dd, valid_pnl, valid_sqn, valid_cl = [], [], [], [], [], []
            for e, s in enumerate(all_seeds):
                if m_ok[h][e] and len(m_hlog[h][e]) == len(inp.calendar_folds):
                    h_3m = np.concatenate(m_hlog[h][e])
                    sc, lg3, dd3 = M10.log_growth_dd_components(h_3m)
                    vt3 = np.concatenate(m_vts[h][e]) if m_vts[h][e] else np.zeros(0, np.float64)
                    sqn3 = PM.m_trade_t(vt3) if len(vt3) >= 2 else float("nan")
                    pnl3 = float(sum(m_pnls[h][e]))
                    cl3 = int(sum(m_closes[h][e]))
                    if math.isfinite(sc):
                        by_seed[str(s)] = {
                            "log_growth_dd": float(sc),
                            "log_growth_3m": float(lg3),
                            "max_dd_3m": float(dd3),
                            "pnl_usd_3m": pnl3,
                            "val_closes_3m": cl3,
                            "sqn_3m_ref": float(sqn3) if math.isfinite(sqn3) else None,
                        }
                        seed_head_mat[e][h] = float(sc)
                        all_pair_scores.append(float(sc))
                        valid_scores.append(float(sc))
                        valid_lg.append(float(lg3))
                        valid_dd.append(float(dd3))
                        valid_pnl.append(pnl3)
                        valid_cl.append(cl3)
                        if math.isfinite(sqn3):
                            valid_sqn.append(float(sqn3))
                    else:
                        by_seed[str(s)] = None
                else:
                    by_seed[str(s)] = None

            h_all_adm = len(valid_scores) == E
            ens_rec: dict[str, Any] = {"admissible": False, "log_growth_dd": None}
            if e_ok[h] and len(e_hlog[h]) == len(inp.calendar_folds):
                eh_3m = np.concatenate(e_hlog[h])
                esc, elg3, edd3 = M10.log_growth_dd_components(eh_3m)
                evt3 = np.concatenate(e_vts[h]) if e_vts[h] else np.zeros(0, np.float64)
                esqn3 = PM.m_trade_t(evt3) if len(evt3) >= 2 else float("nan")
                if math.isfinite(esc):
                    ens_head_scores.append(float(esc))
                    ens_rec = {
                        "admissible": True,
                        "log_growth_dd": float(esc),
                        "log_growth_3m": float(elg3),
                        "max_dd_3m": float(edd3),
                        "pnl_usd_3m": float(sum(e_pnls[h])),
                        "val_closes_3m": int(sum(e_closes[h])),
                        "sqn_3m_ref": float(esqn3) if math.isfinite(esqn3) else None,
                    }

            heads_summary[hn] = {
                "by_seed": by_seed,
                "admissible_count": len(valid_scores),
                "admissible_all": bool(h_all_adm),
                "log_growth_dd_strict": float(np.mean(valid_scores)) if h_all_adm else inadm_val,
                "log_growth_dd_admissible": float(np.mean(valid_scores)) if valid_scores else None,
                "log_growth_3m_admissible": float(np.mean(valid_lg)) if valid_lg else None,
                "max_dd_3m_admissible": float(np.mean(valid_dd)) if valid_dd else None,
                "pnl_3m_admissible": float(np.mean(valid_pnl)) if valid_pnl else None,
                "closes_3m_admissible": float(np.mean(valid_cl)) if valid_cl else None,
                "sqn_3m_ref_admissible": float(np.mean(valid_sqn)) if valid_sqn else None,
                "ensemble": ens_rec,
            }

        total_pairs = E * H
        all_adm = len(all_pair_scores) == total_pairs
        seed_mean_3h = {
            str(s): (
                float(np.mean(seed_head_mat[e]))  # type: ignore[arg-type]
                if all(v is not None for v in seed_head_mat[e]) else None
            )
            for e, s in enumerate(all_seeds)
        }
        ens_all_adm = len(ens_head_scores) == H
        r2_drop = float(np.mean([x["ce_drop_mean"] for x in folds_out]))
        r2_by_head = {
            hn: float(np.mean([x["ce_drop_by_head"][hn] for x in folds_out]))
            for hn in inp.head_names
        }
        vrams = [x["peak_vram_gb"] for x in folds_out if x["peak_vram_gb"] is not None]

        return {
            "state": "COMPLETE_RUNG2",
            "rung2_ce_drop": r2_drop,
            "rung2_ce_drop_by_head": r2_by_head,
            "admissible_pairs_count": len(all_pair_scores),
            "admissible_pairs_total": total_pairs,
            "admissible_all": bool(all_adm),
            "mean_3h_log_growth_dd_strict": float(np.mean(all_pair_scores)) if all_adm else inadm_val,
            "mean_3h_log_growth_dd_admissible": float(np.mean(all_pair_scores)) if all_pair_scores else None,
            "seed_mean_3h": seed_mean_3h,
            "ensemble_admissible_heads": len(ens_head_scores),
            "ensemble_admissible_all": bool(ens_all_adm),
            "ensemble_mean_3h_log_growth_dd_strict": float(np.mean(ens_head_scores)) if ens_all_adm else inadm_val,
            "ensemble_mean_3h_log_growth_dd_admissible": float(np.mean(ens_head_scores)) if ens_head_scores else None,
            "heads": heads_summary,
            "folds": folds_out,
            "n_params": folds_out[0]["n_params"],
            "peak_vram_gb": max(vrams) if vrams else None,
            "wall_s": round(time.perf_counter() - t_all, 1),
        }
    except FloatingPointError as e:
        return {"state": "FAILED_RUNG2", "error": str(e), "wall_s": round(time.perf_counter() - t_all, 1)}
    except Exception as e:
        if "OutOfMemoryError" in type(e).__name__:
            return {"state": "FAILED_RUNG2", "error": str(e), "wall_s": round(time.perf_counter() - t_all, 1)}
        raise
    finally:
        _cleanup_gpu()


def load_ledger(rdir: Path) -> dict | None:
    return C.jread(rdir / "trials.json")


def save_ledger(rdir: Path, led: dict) -> None:
    led["updated_at"] = C.now()
    C.jwrite(led, rdir / "trials.json")


def authorised(led: dict) -> int:
    return sum(int(g["n"]) for g in led["budget"]["grants"])


def status_summary(cfg: dict) -> dict:
    rdir = run_dir(cfg)
    led = load_ledger(rdir)
    if led is None:
        return {"protocol": cfg["protocol_version"], "state": "NOT_STARTED", "undecided": undecided_keys(cfg)}
    ts = led["trials"]
    r2 = [t for t in ts if t.get("state") == "COMPLETE_RUNG2"]
    r1 = [t for t in ts if t.get("rung1_ce_drop") is not None]
    pruned = sum(1 for t in ts if t.get("state") == "PRUNED_FOLD1")
    failed = sum(1 for t in ts if str(t.get("state", "")).startswith("FAILED"))
    best_ce = max(r1, key=lambda t: ASHA.best_ce_score(t)) if r1 else None
    best_r2 = max(
        r2,
        key=lambda t: (t.get("mean_3h_log_growth_dd_strict", -999.0), t.get("rung2_ce_drop", -999.0)),
    ) if r2 else None
    best_ens = max(
        [t for t in r2 if t.get("ensemble_admissible_all")],
        key=lambda t: t["ensemble_mean_3h_log_growth_dd_strict"],
        default=None,
    )

    def _head_scores(t: dict) -> dict[str, float | None]:
        return {
            hn: None if hd.get("log_growth_dd_admissible") is None else round(float(hd["log_growth_dd_admissible"]), 4)
            for hn, hd in (t.get("heads") or {}).items()
        }

    return {
        "protocol": cfg["protocol_version"],
        "authorised": authorised(led),
        "total_trials": len(ts),
        "complete_rung1": len(r1),
        "complete_rung2": len(r2),
        "pruned_fold1": pruned,
        "failed": failed,
        "leader_ce": None if not best_ce else {
            "name": best_ce["name"],
            "ce_drop": round(float(ASHA.best_ce_score(best_ce)), 5),
            "arch": SP.describe(best_ce["candidate"]["genome"]),
            "training": best_ce["candidate"]["training"],
        },
        "leader_log_growth_dd": None if not best_r2 else {
            "name": best_r2["name"],
            "mean_3h_log_growth_dd": round(float(best_r2["mean_3h_log_growth_dd_strict"]), 4),
            "by_head": _head_scores(best_r2),
            "ensemble_mean_3h": None if not best_r2.get("ensemble_admissible_all") else round(
                float(best_r2["ensemble_mean_3h_log_growth_dd_strict"]), 4
            ),
            "ce_drop": round(float(best_r2["rung2_ce_drop"]), 5),
            "arch": SP.describe(best_r2["candidate"]["genome"]),
            "training": best_r2["candidate"]["training"],
        },
        "leader_ensemble": None if not best_ens else {
            "name": best_ens["name"],
            "ensemble_mean_3h": round(float(best_ens["ensemble_mean_3h_log_growth_dd_strict"]), 4),
            "arch": SP.describe(best_ens["candidate"]["genome"]),
            "training": best_ens["candidate"]["training"],
        },
    }


def run_study(cfg_path: Path, *, start: bool = False, total: int | None = None,
              device: str = "cuda", compile_: bool = True) -> None:
    S1.setup_off_c_caches()
    C.high_qos()
    B.keep_awake()
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise FileNotFoundError(cfg_path)
    miss = undecided_keys(cfg)
    if miss:
        raise RuntimeError(f"cannot start study — undecided (null) planning decisions in {cfg_path}: {miss}")

    inp = MTI.load_multitask_stage2_inputs(cfg["source"], load_hlsim=True)
    rdir = run_dir(cfg)
    rdir.mkdir(parents=True, exist_ok=True)
    spec = build_plan(cfg, cfg_path, inp.source_meta)
    spec_key = C.sha_obj(spec)
    plan_file = rdir / "plan.json"
    if plan_file.exists():
        old = C.jread(plan_file)
        if C.sha_obj(old) != spec_key:
            raise RuntimeError(f"saved plan differs from current code/config: {plan_file}")
    else:
        if not start:
            raise RuntimeError("no saved plan.json yet — start a new study explicitly with --start --total N")
        C.jwrite(spec, plan_file)

    led = load_ledger(rdir)
    if led is None:
        led = {
            "protocol_version": cfg["protocol_version"],
            "plan_key": spec_key,
            "objective": "Multi-task 3-head normalized CE screening (ASHA 2 -> 3); independent per-head log_growth_dd on Rung 2",
            "head_names": list(inp.head_names),
            "budget": {"grants": []},
            "trials": [],
            "created_at": C.now(),
        }
        save_ledger(rdir, led)
    if led["plan_key"] != spec_key:
        raise RuntimeError("ledger belongs to another plan")

    recovered = False
    for t in led["trials"]:
        if t.get("state") == "RUNG2_RUNNING":
            C.log(f"Recovering interrupted {t['name']} (RUNG2_RUNNING -> COMPLETE_RUNG1)")
            t["state"] = "COMPLETE_RUNG1"
            recovered = True
    while led["trials"] and led["trials"][-1].get("state") == "RUNG1_RUNNING":
        ab = led["trials"].pop()
        C.log(f"Recovering interrupted {ab['name']} (removing stranded RUNG1_RUNNING)")
        recovered = True
    if recovered:
        save_ledger(rdir, led)

    if total is not None:
        cur_auth = authorised(led)
        if total < cur_auth:
            raise ValueError(f"total ({total}) cannot shrink below authorised ({cur_auth})")
        if total > cur_auth:
            led["budget"]["grants"].append({"n": total - cur_auth, "reason": "user grant", "t": C.now()})
            save_ledger(rdir, led)
    n_auth = authorised(led)
    if n_auth == 0:
        raise RuntimeError("no approved budget: start with --total N (the user approves N)")

    seeds_r1 = [int(s) for s in cfg["seeds"]["rung1"]]
    seeds_all = seeds_r1 + [int(s) for s in cfg["seeds"]["rung2_extra"]]
    eta = float(cfg["asha"]["eta"])
    min_comp = int(cfg["asha"]["min_completed"])
    max_prom = cfg["asha"].get("max_promotions")
    baselines = load_startup_baselines(cfg)
    n_feat = inp.source_meta["n_features"]
    max_params = int(cfg["limits"]["max_params_per_member"])

    while True:
        promos = ASHA.promotion_candidates(led["trials"], eta=eta, min_completed=min_comp, max_promotions=max_prom)
        if promos:
            t = promos[0]
            t["state"] = "RUNG2_RUNNING"
            save_ledger(rdir, led)
            C.log(
                f"{t['name']}: promoted to Rung 2 ({len(seeds_all)} seeds x {len(inp.head_names)} heads + log_growth_dd)"
                f" | {SP.describe(t['candidate']['genome'])}"
            )
            res2 = evaluate_rung2_mt(t["candidate"], inp, seeds_all, cfg, device=device, compile_=compile_)
            t.update(res2)
            t["rung2_done_at"] = C.now()
            C.jwrite(res2, rdir / "trials" / f"{t['name']}_rung2.json")
            save_ledger(rdir, led)
            h_str = " ".join(
                f"{hn}={hd.get('log_growth_dd_admissible'):+.4f}" if hd.get("log_growth_dd_admissible") is not None else f"{hn}=NA"
                for hn, hd in (t.get("heads") or {}).items()
            )
            C.log(
                f"{t['name']} RUNG2 ({t['state']}): CE_drop={t.get('rung2_ce_drop')} | "
                f"mean3h={t.get('mean_3h_log_growth_dd_strict')} ({h_str}) | "
                f"Ens3h={t.get('ensemble_mean_3h_log_growth_dd_strict')} | {SP.describe(t['candidate']['genome'])}"
            )
            continue

        n_done = sum(1 for t in led["trials"] if t["state"] not in ("PENDING", "RUNG1_RUNNING", "RUNG2_RUNNING"))
        if n_done >= n_auth:
            break

        num = len(led["trials"])
        ev = cfg["evolution"]
        cand, origin, meta = ASHA.propose_next(
            led["trials"], num, n_feat,
            study_seed=int(cfg["startup"]["seed"]),
            n_random_startup=int(cfg["startup"]["n_random"]),
            baselines=baselines,
            population_size=int(ev["population_size"]),
            elite_k=int(ev.get("elite_k", 8)),
            tournament_k=int(ev["tournament_k"]),
            explore_p=float(ev["explore_p"]),
            crossover_p=float(ev["crossover_p"]),
            max_params=max_params,
        )
        t = {
            "number": num,
            "name": f"n{num:03d}",
            "origin": origin,
            "origin_meta": meta,
            "candidate_id": SP.candidate_id(cand),
            "candidate": cand,
            "state": "RUNG1_RUNNING",
            "proposed_at": C.now(),
        }
        led["trials"].append(t)
        save_ledger(rdir, led)
        completed_f1 = [x["fold1_ce_drop"] for x in led["trials"][:-1] if x.get("fold1_ce_drop") is not None]
        C.log(
            f"{t['name']} ({origin}): Rung 1 ({len(seeds_r1)} seeds x {len(inp.head_names)} heads) | "
            f"{SP.describe(cand['genome'])} | tr={cand['training']}"
        )
        res1 = evaluate_rung1_mt(cand, inp, seeds_r1, cfg, completed_f1, device=device, compile_=compile_)
        t.update(res1)
        t["rung1_done_at"] = C.now()
        C.jwrite(res1, rdir / "trials" / f"{t['name']}_rung1.json")
        save_ledger(rdir, led)
        C.log(
            f"{t['name']} RUNG1 ({t['state']}): F1={t.get('fold1_ce_drop')} | R1={t.get('rung1_ce_drop')} | "
            f"{t.get('wall_s')}s | params={t.get('n_params')} | VRAM={t.get('peak_vram_gb')}G"
        )

    C.log(f"Multi-task Stage-2 study complete: {status_summary(cfg)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to multi-task Stage-2 config JSON")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--total", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)

    cfg_path = C.ROOT / a.config if not Path(a.config).is_absolute() else Path(a.config)
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise SystemExit(f"missing config: {cfg_path}")
    if a.plan:
        miss = undecided_keys(cfg)
        bases = load_startup_baselines(cfg) or []
        print(json.dumps({
            "protocol": cfg["protocol_version"],
            "config": C.rel(cfg_path),
            "undecided_null_keys": miss,
            "n_heads": len((cfg.get("source") or {}).get("heads") or []),
            "n_startup_baselines": len(bases),
            "baseline_tags": [b.get("tag") for b in bases],
            "seeds": cfg.get("seeds"),
            "total_trials": cfg.get("total_trials"),
        }, indent=2, ensure_ascii=False))
        return 0
    if a.status:
        print(json.dumps(status_summary(cfg), indent=2, ensure_ascii=False))
        return 0
    if a.run:
        run_study(cfg_path, start=a.start, total=a.total, device=a.device, compile_=not a.no_compile)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
