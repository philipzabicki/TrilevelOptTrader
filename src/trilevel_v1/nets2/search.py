"""Stage-2 (`nets2`) composable architecture search driver with self-calibrating ASHA (3 -> 6 seeds) & Objective "C".

Design (user decisions 2026-12-12, docs/STAN_PROJEKTU.md Section 4):
  * Modern composable architectures (`nets2.space`: RoPE Attn, Mamba-2, LRU, mLSTM, sLSTM, GRU, ConvNeXt-1D,
    TSMixer, PatchTST, dual-parallel hybrids, SwiGLU/MLP FFNs) trained with multiple seeds at once (`nets2.train`).
  * Objective "C": fast multi-seed relative validation CE drop screening on Rung 1 (`E1` seeds, e.g. 3) with optional
    Fold-1 self-calibrating ASHA pruning (ZERO v1 thresholds); top `1 / eta` fraction promotes to Rung 2 (`E2` seeds,
    e.g. 6) with full `hlsim` (`exec_model = "curve"`) SQN evaluation using the principled ES rule (`nets2.es_select`),
    reporting both per-member SQN mean and probability-averaged ensemble SQN.
  * Resumable atomic ledger (`trials.json`), SHA-256 plan integrity (`plan.json`), off-C: caches, OOM/NaN resilience,
    and strict refusal to run with undecided (`null`) planning fields.

    python -m trilevel_v1.nets2.search --config configs/<stage2>.json --plan | --status
    python -m trilevel_v1.nets2.search --config configs/<stage2>.json --run [--start] --total N
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..extopt import common as C, meta5 as M, meta5_pnl_measures as PM, meta6 as B
from . import asha as ASHA, es_select as ES, inputs as INP, model as MOD, space as SP, train as TR

VERSION = "nets2_search-2.0"

REQUIRED_DECISIONS = (
    ("source.study_config",),
    ("source.trial",),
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
    """Return every required planning key that is still `null` / missing in `cfg`."""
    missing = []
    for (k,) in REQUIRED_DECISIONS:
        v = _get_path(cfg, k)
        if v is None:
            missing.append(k)
    src = cfg.get("source") or {}
    if src.get("selection_rounds_path") is None and src.get("feature_seed") is None:
        missing.append("source.feature_seed (or source.selection_rounds_path)")
    return missing


def setup_off_c_caches() -> None:
    """Keep all PyTorch Inductor / Triton / CUDA / temporary caches off C:."""
    root = C.ROOT / ".cache"
    mapping = {
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
        "CUDA_CACHE_PATH": root / "cuda",
        "TORCHINDUCTOR_CACHE_DIR": root / "torchinductor",
        "TRITON_CACHE_DIR": root / "triton",
    }
    for env_k, p in mapping.items():
        p.mkdir(parents=True, exist_ok=True)
        os.environ[env_k] = str(p)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def code_files() -> list[Path]:
    d = Path(__file__).resolve().parent
    return [d / name for name in ("__init__.py", "ens.py", "blocks.py", "model.py", "train.py",
                                  "space.py", "es_select.py", "asha.py", "inputs.py", "search.py")]


def run_dir(cfg: dict) -> Path:
    r = cfg["run"]
    return C.ROOT / r["root"] / r["run_label"]


def load_startup_baselines(cfg: dict) -> list[dict] | None:
    """Resolve startup baselines from optional `startup.seed_from` (prior study winners) and/or canonical refs."""
    st = cfg.get("startup") or {}
    out: list[dict] = []
    seen_ids: set[str] = set()

    sf = st.get("seed_from")
    if sf:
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
        "asha": cfg["asha"],
        "startup": cfg["startup"],
        "evolution": cfg["evolution"],
        "limits": cfg["limits"],
    }
    if (cfg.get("startup") or {}).get("seed_from"):
        bases = load_startup_baselines(cfg) or []
        plan["startup_seed_baselines"] = [
            {"tag": b.get("tag"), "candidate_id": SP.candidate_id(b)} for b in bases
        ]
    return plan


def make_tcfg(training: dict, base: dict, lr_min_ratio: float = 0.01) -> dict:
    oc = base["optimizer"]
    lr = float(training["lr"])
    b1 = float(oc["betas"][0])
    b2 = float(training.get("beta2", oc["betas"][1]))
    return {
        "lr": lr,
        "lr_min": float(lr_min_ratio) * lr,
        "weight_decay": float(training["weight_decay"]),
        "betas": (b1, b2),
        "eps": float(oc["eps"]),
        "clip": float(training.get("clip", base["clip_grad_norm"])),
        "batch": int(training["batch"]),
        "warmup_share": float(training.get("warmup_share", base.get("warmup_share", 0.05))),
        "label_smoothing": float(training.get("label_smoothing", 0.0)),
        "ema_decay": float(training.get("ema_decay", 0.0)),
        "amp": base.get("amp"),
    }


def _score_member_fold(
    scores_all: np.ndarray,
    es_ce_vec: np.ndarray,
    es_ce_se_vec: np.ndarray,
    labels: list[str],
    rows0: int,
    ev: dict,
    thetas: list[float],
    es_rule: dict,
    replay_threads: int,
) -> dict:
    """Replay ONLY the allowed ES checkpoints for one member, select `(ci, theta)` via `es_select`, then replay Val."""
    from ..extopt import meta5_pnl as MP

    allowed_sorted = sorted(ES.allowed_checkpoints(str(es_rule["checkpoint_rule"]), es_ce_vec, es_ce_se_vec))
    P_sub = [MP.probs(scores_all[ci]) for ci in allowed_sorted]
    local_pairs = np.array([[li, th] for li in range(len(allowed_sorted)) for th in thetas], np.float64)
    es, es_eq, es_tr = MP.replay_many(ev["es"], P_sub, int(rows0), thetas, threads=replay_threads, want_series=True)
    es_closes = np.array([x["closes"] for x in es], np.int32)
    sub_ce = es_ce_vec[allowed_sorted]
    sub_se = es_ce_se_vec[allowed_sorted]
    # Because we already filtered to `allowed_sorted`, run choice with checkpoint_rule='all' on the filtered set
    sub_rule = dict(es_rule, checkpoint_rule="all")
    local_idx, es_score = ES.choose_pair(local_pairs, es_closes, es_tr, es_eq, sub_ce, sub_rule, sub_se)
    if local_idx is None:
        return {"admissible": False, "reason": "no admissible (checkpoint, theta) pair on ES", "chosen": None}
    li, tj = divmod(int(local_idx), len(thetas))
    orig_ci = int(allowed_sorted[li])
    theta = float(thetas[tj])
    va, _, va_tr = MP.replay_many(ev["val"], [P_sub[li]], int(rows0), [theta], threads=replay_threads, want_series=True)
    va = va[0]
    vt = va_tr[va_tr[:, 0] == 0, 4] if len(va_tr) else np.zeros(0)
    ok = int(va["closes"]) >= 1
    return {
        "admissible": bool(ok),
        "reason": None if ok else "no close in the validation month",
        "chosen": {
            "ci": orig_ci,
            "checkpoint": labels[orig_ci],
            "theta": theta,
            "es_score": es_score,
            "es_pnl_usd": float(es[local_idx]["pnl_usd"]),
            "es_closes": int(es[local_idx]["closes"]),
            "es_ce": float(es_ce_vec[orig_ci]),
        },
        "val": {kk: float(va[kk]) if kk != "closes" else int(va[kk])
                for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if kk in va},
        "val_trades": int(len(vt)),
        "val_trade_returns": vt.tolist(),
    }


def _score_ensemble_fold(
    scores_all: np.ndarray,
    best_cis: list[int],
    rows0: int,
    ev: dict,
    thetas: list[float],
    es_rule: dict,
    replay_threads: int,
) -> dict:
    """Evaluate the probability-averaged consensus of all `E` members (at each member's min-ES-CE checkpoint)."""
    from ..extopt import meta5_pnl as MP

    E = scores_all.shape[0]
    P_ens = np.mean([MP.probs(scores_all[e, int(best_cis[e])]) for e in range(E)], axis=0)
    pairs = np.array([[0, th] for th in thetas], np.float64)
    es, es_eq, es_tr = MP.replay_many(ev["es"], [P_ens], int(rows0), thetas, threads=replay_threads, want_series=True)
    es_closes = np.array([x["closes"] for x in es], np.int32)
    sub_rule = dict(es_rule, checkpoint_rule="all")
    idx, es_score = ES.choose_pair(pairs, es_closes, es_tr, es_eq, np.array([0.0]), sub_rule, np.array([0.0]))
    if idx is None:
        return {"admissible": False, "reason": "no admissible theta for ensemble on ES", "chosen": None}
    theta = float(thetas[int(idx)])
    va, _, va_tr = MP.replay_many(ev["val"], [P_ens], int(rows0), [theta], threads=replay_threads, want_series=True)
    va = va[0]
    vt = va_tr[va_tr[:, 0] == 0, 4] if len(va_tr) else np.zeros(0)
    ok = int(va["closes"]) >= 1
    return {
        "admissible": bool(ok),
        "reason": None if ok else "no close in the validation month",
        "chosen": {"theta": theta, "es_score": es_score, "es_pnl_usd": float(es[idx]["pnl_usd"]),
                   "es_closes": int(es[idx]["closes"])},
        "val": {kk: float(va[kk]) if kk != "closes" else int(va[kk])
                for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if kk in va},
        "val_trades": int(len(vt)),
        "val_trade_returns": vt.tolist(),
    }


def _replay_selected_pairs(
    seg: dict,
    P_list: list[np.ndarray],
    thetas_per_p: list[float],
    row0: int,
    threads: int = 12,
) -> tuple[list[dict], np.ndarray]:
    """Replay `n` specific `(P_list[a], thetas_per_p[a])` pairs in ONE single `hlsim.HlEnv` pass (bit-for-bit identical
    to calling `MP.replay_many` separately per pair, ~7x faster by amortizing the 44k-step Python loop)."""
    import hlsim
    from ..extopt import meta5_pnl as MP
    from ..rl import cont_action as CA, env as E, hpo_data as HD, ppo_eval as EV

    n = len(P_list)
    if n == 0:
        return [], np.zeros((0, 6), np.float64)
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
    tr_rows = []
    for a in range(n):
        r_ = {f: v[:last[a], a] for f, v in rec.items()}
        x = EV.summarise(r_, env, seg)
        x.pop("daily_returns", None)
        res.append(x)
        for t in MP.trades_of(r_, e0):
            tr_rows.append((float(a), *t))
    tr_arr = np.asarray(tr_rows, np.float64).reshape(-1, 6) if tr_rows else np.zeros((0, 6), np.float64)
    return res, tr_arr


def _score_fold_batched(
    scores_all: np.ndarray,
    es_ce_mat: np.ndarray,
    es_se_mat: np.ndarray,
    best_cis: list[int],
    labels: list[str],
    rows0: int,
    ev: dict,
    thetas: list[float],
    es_rule: dict,
    replay_threads: int,
) -> tuple[list[dict], dict]:
    """Score ALL `E` members + probability-averaged ensemble in EXACTLY 2 `hlsim` calls (1 ES + 1 Val) per fold.
    Bit-for-bit identical to calling `_score_member_fold` `E` times + `_score_ensemble_fold` once."""
    from ..extopt import meta5_pnl as MP

    E = scores_all.shape[0]
    n_th = len(thetas)
    P_es: list[np.ndarray] = []
    member_slices: list[tuple[int, int, list[int]]] = []
    for e in range(E):
        allowed = sorted(ES.allowed_checkpoints(str(es_rule["checkpoint_rule"]), es_ce_mat[:, e], es_se_mat[:, e]))
        p0 = len(P_es)
        for ci in allowed:
            P_es.append(MP.probs(scores_all[e, ci]))
        member_slices.append((p0, len(P_es), allowed))
    ens_p_idx = len(P_es)
    P_ens = np.mean([MP.probs(scores_all[e, int(best_cis[e])]) for e in range(E)], axis=0)
    P_es.append(P_ens)

    es, es_eq, es_tr = MP.replay_many(ev["es"], P_es, int(rows0), thetas, threads=replay_threads, want_series=True)
    es_closes_all = np.array([x["closes"] for x in es], np.int32)
    sub_rule = dict(es_rule, checkpoint_rule="all")

    def _slice_es_trades(lo: int, hi: int) -> np.ndarray:
        if len(es_tr) == 0:
            return np.zeros((0, 6), np.float64)
        m = (es_tr[:, 0] >= lo) & (es_tr[:, 0] < hi)
        if not m.any():
            return np.zeros((0, 6), np.float64)
        sub = es_tr[m].copy()
        sub[:, 0] -= float(lo)
        return sub

    val_P_list: list[np.ndarray] = []
    val_thetas: list[float] = []
    # Track chosen ES info per member + ensemble (val_slot = index into val_P_list, or None)
    member_chosen: list[dict | None] = []
    member_val_slot: list[int | None] = []
    for e in range(E):
        p0, p1, allowed = member_slices[e]
        lo, hi = p0 * n_th, p1 * n_th
        local_pairs = np.array([[li, th] for li in range(len(allowed)) for th in thetas], np.float64)
        sub_ce = es_ce_mat[allowed, e]
        sub_se = es_se_mat[allowed, e]
        local_idx, es_score = ES.choose_pair(
            local_pairs, es_closes_all[lo:hi], _slice_es_trades(lo, hi), es_eq[lo:hi], sub_ce, sub_rule, sub_se
        )
        if local_idx is None:
            member_chosen.append(None)
            member_val_slot.append(None)
        else:
            li, tj = divmod(int(local_idx), n_th)
            orig_ci = int(allowed[li])
            theta = float(thetas[tj])
            g_idx = lo + int(local_idx)
            member_val_slot.append(len(val_P_list))
            val_P_list.append(P_es[p0 + li])
            val_thetas.append(theta)
            member_chosen.append({
                "ci": orig_ci,
                "checkpoint": labels[orig_ci],
                "theta": theta,
                "es_score": es_score,
                "es_pnl_usd": float(es[g_idx]["pnl_usd"]),
                "es_closes": int(es[g_idx]["closes"]),
                "es_ce": float(es_ce_mat[orig_ci, e]),
            })

    elo, ehi = ens_p_idx * n_th, (ens_p_idx + 1) * n_th
    ens_pairs = np.array([[0, th] for th in thetas], np.float64)
    ens_idx, ens_score = ES.choose_pair(
        ens_pairs, es_closes_all[elo:ehi], _slice_es_trades(elo, ehi), es_eq[elo:ehi],
        np.array([0.0]), sub_rule, np.array([0.0]),
    )
    if ens_idx is None:
        ens_chosen = None
        ens_val_slot = None
    else:
        theta = float(thetas[int(ens_idx)])
        g_idx = elo + int(ens_idx)
        ens_val_slot = len(val_P_list)
        val_P_list.append(P_ens)
        val_thetas.append(theta)
        ens_chosen = {
            "theta": theta, "es_score": ens_score,
            "es_pnl_usd": float(es[g_idx]["pnl_usd"]), "es_closes": int(es[g_idx]["closes"]),
        }

    va_list, va_tr = _replay_selected_pairs(ev["val"], val_P_list, val_thetas, int(rows0), threads=replay_threads)

    m_recs: list[dict] = []
    for e in range(E):
        slot = member_val_slot[e]
        if slot is None:
            m_recs.append({"admissible": False, "reason": "no admissible (checkpoint, theta) pair on ES", "chosen": None})
            continue
        va = va_list[slot]
        vt = va_tr[va_tr[:, 0] == slot, 4] if len(va_tr) else np.zeros(0)
        ok = int(va["closes"]) >= 1
        m_recs.append({
            "admissible": bool(ok),
            "reason": None if ok else "no close in the validation month",
            "chosen": member_chosen[e],
            "val": {kk: float(va[kk]) if kk != "closes" else int(va[kk])
                    for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if kk in va},
            "val_trades": int(len(vt)),
            "val_trade_returns": vt.tolist(),
        })

    if ens_val_slot is None:
        ens_rec = {"admissible": False, "reason": "no admissible theta for ensemble on ES", "chosen": None}
    else:
        va = va_list[ens_val_slot]
        vt = va_tr[va_tr[:, 0] == ens_val_slot, 4] if len(va_tr) else np.zeros(0)
        ok = int(va["closes"]) >= 1
        ens_rec = {
            "admissible": bool(ok),
            "reason": None if ok else "no close in the validation month",
            "chosen": ens_chosen,
            "val": {kk: float(va[kk]) if kk != "closes" else int(va[kk])
                    for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if kk in va},
            "val_trades": int(len(vt)),
            "val_trade_returns": vt.tolist(),
        }
    return m_recs, ens_rec


def _cleanup_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch._dynamo.reset()
        torch.cuda.empty_cache()


def _should_compile(genome: dict, compile_: bool) -> bool:
    """cuDNN GRU breaks torch.compile graph (docs/PERFORMANCE.md); compile all pure-PyTorch mixers."""
    if not compile_:
        return False
    return not any(m.get("type") == "gru" for blk in genome.get("blocks", []) for m in blk.get("mixers", []))


def evaluate_rung1(
    cand: dict,
    inp: INP.Stage2Inputs,
    seeds: list[int],
    cfg: dict,
    completed_f1_drops: list[float],
    device: str = "cuda",
    compile_: bool = True,
    log=C.log,
) -> dict:
    """Rung 1 (`E1` seeds, CE-only, no hlsim replay) with optional self-calibrating Fold-1 ASHA pruning."""
    from ..extopt.next_student import training_rows
    from ..students.market_only.prep import apply as prep_apply, fit as prep_fit

    gm, tr = cand["genome"], cand["training"]
    tc = make_tcfg(tr, inp.training_base, float(cfg.get("training", {}).get("lr_min_ratio", 0.01)))
    L, Lw = int(inp.q.shape[0]), int(gm["window"])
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
            res = TR.train_fold(
                gm, seeds, Xn, rows, inp.q, es_rows, np.empty(0, np.int64), inp.checkpoint_rule,
                M.checkpoint_steps(inp.checkpoint_rule, spe), tc, device=device,
                compile_=_should_compile(gm, compile_),
                log=lambda *_: None, val_rows=val_rows, keep_scores=False,
            )
            ce_c = inp.ce_const[k]
            drops = [INP.relative_ce_drop(v, ce_c) for v in res["best_val_ce"]]
            mean_drop = float(np.mean(drops))
            folds_out.append({
                "fold": k,
                "train_s": round(res["train_seconds"], 1),
                "best_checkpoint": res["best_checkpoint"],
                "best_es_ce": [round(float(x), 5) for x in res["best_ce"]],
                "best_val_ce": [round(float(x), 5) for x in res["best_val_ce"]],
                "ce_drop_by_seed": [round(x, 6) for x in drops],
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
        vrams = [x["peak_vram_gb"] for x in folds_out if x["peak_vram_gb"] is not None]
        return {
            "state": "COMPLETE_RUNG1",
            "fold1_ce_drop": f1_drop,
            "rung1_ce_drop": r1_drop,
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


def evaluate_rung2(
    cand: dict,
    inp: INP.Stage2Inputs,
    all_seeds: list[int],
    cfg: dict,
    device: str = "cuda",
    compile_: bool = True,
    log=C.log,
) -> dict:
    """Rung 2 (all `E2` seeds, e.g. 6): full 3-fold CE drop + principled ES-selected per-member SQN & ensemble SQN."""
    from ..extopt.next_student import training_rows
    from ..students.market_only.prep import apply as prep_apply, fit as prep_fit

    gm, tr = cand["genome"], cand["training"]
    tc = make_tcfg(tr, inp.training_base, float(cfg.get("training", {}).get("lr_min_ratio", 0.01)))
    L, Lw, E = int(inp.q.shape[0]), int(gm["window"]), len(all_seeds)
    es_rule = cfg["es_rule"]
    replay_threads = int(cfg.get("execution", {}).get("replay_threads", 12))

    folds_out = []
    member_vts: list[list[np.ndarray]] = [[] for _ in range(E)]
    member_ok = [True] * E
    member_pnls: list[list[float]] = [[] for _ in range(E)]
    ens_vts: list[np.ndarray] = []
    ens_ok = True
    ens_pnls: list[float] = []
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
            res = TR.train_fold(
                gm, all_seeds, Xn, rows, inp.q, es_rows, keep_rows, inp.checkpoint_rule,
                M.checkpoint_steps(inp.checkpoint_rule, spe), tc, device=device,
                compile_=_should_compile(gm, compile_),
                log=lambda *_: None, val_rows=val_rows, keep_scores=True,
            )
            t_rp0 = time.perf_counter()
            ce_c = inp.ce_const[k]
            drops = [INP.relative_ce_drop(v, ce_c) for v in res["best_val_ce"]]
            hist = res["history"]
            es_ce_mat = np.array([h["early_stopping_ce"] for h in hist], dtype=np.float64)    # (C, E)
            es_se_mat = np.array([h["es_ce_block_se"] for h in hist], dtype=np.float64)       # (C, E)

            m_recs_raw, ens_rec = _score_fold_batched(
                res["scores"], es_ce_mat, es_se_mat, res["best_ci"], res["labels"],
                e0 - 2, inp.eval_segments[k], inp.theta_grid, es_rule, replay_threads,
            )
            m_recs = []
            for e, m_rec in enumerate(m_recs_raw):
                if m_rec["admissible"]:
                    member_vts[e].append(np.asarray(m_rec["val_trade_returns"], dtype=np.float64))
                    member_pnls[e].append(float(m_rec["val"]["pnl_usd"]))
                else:
                    member_ok[e] = False
                # Keep ledger compact (do not dump raw trade lists per fold)
                m_recs.append({kk: vv for kk, vv in m_rec.items() if kk != "val_trade_returns"})

            if ens_rec["admissible"]:
                ens_vts.append(np.asarray(ens_rec["val_trade_returns"], dtype=np.float64))
                ens_pnls.append(float(ens_rec["val"]["pnl_usd"]))
            else:
                ens_ok = False
            ens_slim = {kk: vv for kk, vv in ens_rec.items() if kk != "val_trade_returns"}

            folds_out.append({
                "fold": k,
                "train_s": round(res["train_seconds"], 1),
                "replay_s": round(time.perf_counter() - t_rp0, 1),
                "best_checkpoint": res["best_checkpoint"],
                "best_val_ce": [round(float(x), 5) for x in res["best_val_ce"]],
                "ce_drop_by_seed": [round(x, 6) for x in drops],
                "ce_drop_mean": float(np.mean(drops)),
                "members": m_recs,
                "ensemble": ens_slim,
                "n_params": res["n_params"],
                "microbatch_used": res["microbatch_used"],
                "peak_vram_gb": None if res["peak_vram_gb"] is None else round(res["peak_vram_gb"], 3),
            })
            del Xn, res
            if str(device).startswith("cuda"):
                import torch
                torch.cuda.empty_cache()

        sqn_by_seed = {}
        for e, s in enumerate(all_seeds):
            if member_ok[e]:
                v = PM.m_trade_t(np.concatenate(member_vts[e]))
                sqn_by_seed[str(s)] = float(v) if math.isfinite(v) else None
            else:
                sqn_by_seed[str(s)] = None
        valid_sqns = [v for v in sqn_by_seed.values() if v is not None]
        all_adm = len(valid_sqns) == E
        sqn_mean = float(np.mean(valid_sqns)) if all_adm else -1.0
        sqn_adm_mean = float(np.mean(valid_sqns)) if valid_sqns else None

        ens_sqn = None
        if ens_ok and ens_vts:
            ev_v = PM.m_trade_t(np.concatenate(ens_vts))
            if math.isfinite(ev_v):
                ens_sqn = float(ev_v)

        r2_drop = float(np.mean([x["ce_drop_mean"] for x in folds_out]))
        vrams = [x["peak_vram_gb"] for x in folds_out if x["peak_vram_gb"] is not None]
        return {
            "state": "COMPLETE_RUNG2",
            "rung2_ce_drop": r2_drop,
            "sqn_by_seed": sqn_by_seed,
            "sqn_admissible_all": bool(all_adm),
            "sqn_admissible_count": len(valid_sqns),
            "sqn_mean_strict": sqn_mean,
            "sqn_mean_admissible": sqn_adm_mean,
            "pnl_mean_admissible": float(np.mean([np.mean(member_pnls[e]) for e in range(E) if member_ok[e]])) if valid_sqns else None,
            "ensemble_admissible": bool(ens_sqn is not None),
            "ensemble_sqn": ens_sqn,
            "ensemble_pnl_mean": float(np.mean(ens_pnls)) if ens_ok and ens_pnls else None,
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
    best_sqn = max(r2, key=lambda t: (t.get("sqn_mean_strict", -999.0), t.get("rung2_ce_drop", -999.0))) if r2 else None
    best_ens = max([t for t in r2 if t.get("ensemble_sqn") is not None], key=lambda t: t["ensemble_sqn"], default=None)
    return {
        "protocol": cfg["protocol_version"],
        "authorised": authorised(led),
        "total_trials": len(ts),
        "complete_rung1": len(r1),
        "complete_rung2": len(r2),
        "pruned_fold1": pruned,
        "failed": failed,
        "leader_ce": None if not best_ce else {
            "name": best_ce["name"], "ce_drop": round(ASHA.best_ce_score(best_ce), 5),
            "arch": SP.describe(best_ce["candidate"]["genome"]), "training": best_ce["candidate"]["training"],
        },
        "leader_sqn": None if not best_sqn else {
            "name": best_sqn["name"], "sqn": round(best_sqn["sqn_mean_strict"], 4),
            "ensemble_sqn": None if best_sqn.get("ensemble_sqn") is None else round(best_sqn["ensemble_sqn"], 4),
            "ce_drop": round(best_sqn["rung2_ce_drop"], 5),
            "arch": SP.describe(best_sqn["candidate"]["genome"]), "training": best_sqn["candidate"]["training"],
        },
        "leader_ensemble_sqn": None if not best_ens else {
            "name": best_ens["name"], "ensemble_sqn": round(best_ens["ensemble_sqn"], 4),
            "arch": SP.describe(best_ens["candidate"]["genome"]),
        },
    }


def run_study(cfg_path: Path, *, start: bool = False, total: int | None = None,
              device: str = "cuda", compile_: bool = True) -> None:
    setup_off_c_caches()
    C.high_qos()
    B.keep_awake()
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise FileNotFoundError(cfg_path)
    miss = undecided_keys(cfg)
    if miss:
        raise RuntimeError(f"cannot start study — undecided (null) planning decisions in {cfg_path}: {miss}")

    inp = INP.load_stage2_inputs(cfg["source"], load_hlsim=True)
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
            "objective": "C: multi-seed relative validation CE drop (ASHA 3 -> 6); SQN on rung-2 finalists",
            "budget": {"grants": []},
            "trials": [],
            "created_at": C.now(),
        }
        save_ledger(rdir, led)
    if led["plan_key"] != spec_key:
        raise RuntimeError("ledger belongs to another plan")

    # Recover cleanly from any interrupted trial if a prior run stopped mid-trial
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
        # 1. Promote any eligible Rung-1 winner to Rung 2 first (keeps ASHA ladder tight)
        promos = ASHA.promotion_candidates(led["trials"], eta=eta, min_completed=min_comp, max_promotions=max_prom)
        if promos:
            t = promos[0]
            t["state"] = "RUNG2_RUNNING"
            save_ledger(rdir, led)
            C.log(f"{t['name']}: promoted to Rung 2 ({len(seeds_all)} seeds + SQN) | {SP.describe(t['candidate']['genome'])}")
            res2 = evaluate_rung2(t["candidate"], inp, seeds_all, cfg, device=device, compile_=compile_)
            t.update(res2)
            t["rung2_done_at"] = C.now()
            C.jwrite(res2, rdir / "trials" / f"{t['name']}_rung2.json")
            save_ledger(rdir, led)
            C.log(f"{t['name']} RUNG2 ({t['state']}): CE_drop={t.get('rung2_ce_drop')} | SQN={t.get('sqn_mean_strict')} | EnsSQN={t.get('ensemble_sqn')} | {SP.describe(t['candidate']['genome'])}")
            continue

        # 2. Check if budget reached
        n_done = sum(1 for t in led["trials"] if t["state"] not in ("PENDING", "RUNG1_RUNNING", "RUNG2_RUNNING"))
        if n_done >= n_auth:
            break

        # 3. Propose & run next Rung-1 trial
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
        C.log(f"{t['name']} ({origin}): Rung 1 ({len(seeds_r1)} seeds) | {SP.describe(cand['genome'])} | tr={cand['training']}")
        res1 = evaluate_rung1(cand, inp, seeds_r1, cfg, completed_f1, device=device, compile_=compile_)
        t.update(res1)
        t["rung1_done_at"] = C.now()
        C.jwrite(res1, rdir / "trials" / f"{t['name']}_rung1.json")
        save_ledger(rdir, led)
        C.log(f"{t['name']} RUNG1 ({t['state']}): F1={t.get('fold1_ce_drop')} | R1={t.get('rung1_ce_drop')} | {t.get('wall_s')}s | params={t.get('n_params')}")

    C.log(f"Stage-2 study complete: {status_summary(cfg)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to Stage-2 config JSON")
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
        print({"protocol": cfg["protocol_version"], "config": C.rel(cfg_path), "undecided_null_keys": miss})
        return 0
    if a.status:
        import json
        print(json.dumps(status_summary(cfg), indent=2, ensure_ascii=False))
        return 0
    if a.run:
        run_study(cfg_path, start=a.start, total=a.total, device=a.device, compile_=not a.no_compile)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
