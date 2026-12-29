"""Stage-3 PPO driver with precomputed frozen Stage-2 signal encoder (`nets2`).

Architecture & workflow:
  1. `build_encoder_signals(cfg)`:
     For each common expanding fold k in {1, 2, 3} (Aug / Sep / Oct 2026; holdout Nov 2026 strictly untouched):
       * fits the fold's causal feature scaler on training rows only (`43_200 .. es_start`),
       * trains `E_enc` copies (default 6) of the chosen Stage-2 signal network (e.g. `LRU+Conv` `v2:n000` / `v1:n005`)
         strictly on Fold k's training rows (early stopping on Fold k's ES rows),
       * selects `e_best = argmin(es_ce)` strictly on ES (zero Val look-ahead),
       * sweeps every usable row up to `val_end` in eval mode (`dropout = 0`, float32, TF32 off) to precompute the
         full frozen encoder output `Z_sig` (shape `(val_end, D_sig)`):
           - `z_best` (`d_z`, e.g. 128): full latent representation `embed(X[r-W+1..r])` of `e_best`,
           - `ens_probs` (3): 6-copy ensemble mean probabilities `[p_flat, p_long, p_short]`,
           - `ens_prob_std` (3): 6-copy ensemble std across members (uncertainty / agreement),
           - `ens_logits_c` (3): 6-copy ensemble mean centered logits,
           - `best_probs` (3): probabilities of `e_best` matching `z_best`.
       * verifies bit-level parity of `Z_sig` vs live `EnsembleNet` on 16 random rows, then saves compressed `.npz`
         via `hlhist.array_cache.write_npz` + `fold<k>_weights.pt` + `fold<k>_meta.json`.
  2. `run_pilot(cfg)`:
     Trains `E_ppo` independent PPO seeds simultaneously on GPU via `nets2.ppo.EnsTrainer` with `FrozenHeadPolicyNet`
     (`L = 1` over `Z_sig`, `exec_model = "curve"`, `1000 USDC`, continuous `1-40x` SL/TP actions, `taker_backstop_v1`,
     `log_growth_open_free_no_funding`), evaluates all `E_ppo * n_ckpts` checkpoints on ES in ONE batched `ppo.replay`
     call, selects each seed's best admissible ES checkpoint (`closes >= min_closes`, max PnL, ties -> earlier),
     and evaluates chosen checkpoints on the validation month (reporting `log_growth`, `pnl_usd`, `sqn`, `closes`,
     `max_drawdown`, `liquidations`, `fees_usd`, `funding_usd`, `sl_exits`, `tp_exits`, `minutes_in_position`).

Future work (user 2026-12-27, docs/ppo_stage3_plan.md):
  Replace in-sample training-range frozen encoder outputs with expanding/purged out-of-fold (OOF) encoder predictions
  so PPO trains on realistic OOS signal sharpness matching ES / Val / live.

    python -m trilevel_v1.nets2.ppo_stage3 --config configs/ppo_stage3_t105_lruconv_pilot_v1.json --encode | --run | --status
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hlhist.array_cache import write_npz

from ..extopt import common as C, meta5 as M, meta5_pnl as MP, meta5_pnl_measures as PM, meta6 as B
from ..rl import cont_action as CA, data as rldata, ppo_n155 as PN155
from . import ens as EN, inputs as INP, model as MOD, ppo as PPO, search as S, space as SP, train as TR

VERSION = "nets2_ppo_stage3-1.0"
NS = 10 ** 9
CURVE_NPZ_KEYS = (
    "snap_t", "tr_t", "tr_px", "tr_sz", "tr_side", "tr_tid",
    "mk_t", "mark_px", "oracle_px", "ctx_funding",
    "fund_t", "fund_rate", "fund_ref_px",
)


def load_encoder_candidate(enc_cfg: dict) -> tuple[dict, str]:
    """Load the chosen Stage-2 architecture `(candidate, label)` from a saved Stage-2 ledger."""
    tp = Path(enc_cfg["trials_path"])
    if not tp.is_absolute():
        tp = C.ROOT / tp
    led = C.jread(tp)
    if led is None:
        raise FileNotFoundError(f"missing Stage-2 trials ledger: {tp}")
    name = str(enc_cfg["trial_name"])
    tr = next((t for t in led["trials"] if t["name"] == name), None)
    if tr is None:
        raise KeyError(f"trial {name!r} not found in {tp}")
    cand = {
        "genome": SP.repair_genome(tr["candidate"]["genome"]),
        "training": SP.repair_training(tr["candidate"]["training"]),
    }
    return cand, f"{led.get('protocol_version', 'stage2')}:{name}"


def ppo_env_cfg(cfg: dict) -> dict:
    """Build and verify the official Stage-3 PPO hlsim environment config."""
    env = dict(PN155.env_cfg())
    u = cfg["env"]
    env["equity0_usd"] = float(u["account_usd"])
    env["min_equity_terminate_usd"] = float(u.get("min_equity_terminate_usd", 10.0))
    env["liquidation_model"] = str(u["liquidation_model"])
    if u.get("size_frac_min") is not None:
        fmin = float(u["size_frac_min"])
        if not (0.0 < fmin <= 1.0):
            raise ValueError(f"size_frac_min must be in (0, 1], got {fmin}")
        env["size_frac_min"] = fmin
    if env.get("exec_model") != "curve":
        raise RuntimeError(f"expected exec_model='curve', got {env.get('exec_model')!r}")
    if env.get("action_mode") != "continuous" or int(env.get("lev_max", 0)) != 40:
        raise RuntimeError(f"unexpected action space in env_cfg: mode={env.get('action_mode')} lev_max={env.get('lev_max')}")
    return env


def run_dir(cfg: dict) -> Path:
    r = cfg["run"]
    return C.ROOT / r["root"] / r["run_label"]


def encoder_dir(cfg: dict) -> Path:
    """Encoder cache directory: either explicit `encoder.cache_dir` (reused across pilots) or `<run_dir>/encoder`."""
    cd = cfg.get("encoder", {}).get("cache_dir")
    if cd:
        p = Path(cd)
        return p if p.is_absolute() else (C.ROOT / p)
    return run_dir(cfg) / "encoder"


def _load_frag_curve_arrays(name: str) -> tuple[dict, dict]:
    """Load only the exact arrays needed by `hlsim.HlMarket` under `exec_model='curve'` (no book / oid arrays)."""
    d = rldata.RL_ROOT / "fragments" / name
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    with np.load(d / "market.npz") as z:
        arr = {k: z[k] for k in CURVE_NPZ_KEYS}
    arr["snap_t"] = np.ascontiguousarray(arr["snap_t"][[0, -1]], dtype=np.int64)
    return arr, meta


def merge_curve_fragments(parts: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    """Concatenate chronological curve-mode fragments sharing the same fee schedule into one seamless market."""
    if not parts:
        raise ValueError("cannot merge empty fragment list")
    m0 = dict(parts[0][1])
    for _, m in parts[1:]:
        for k in ("taker_rate", "maker_rate", "levels", "max_leverage",
                  "maintenance_margin_rate", "min_order_notional_usd"):
            if m[k] != m0[k]:
                raise ValueError(f"cannot merge fragments with differing {k}: {m0[k]} vs {m[k]}")

    lv = int(m0["levels"])
    out: dict[str, np.ndarray] = {
        "snap_t": np.ascontiguousarray([int(parts[0][0]["snap_t"][0]), int(parts[-1][0]["snap_t"][-1])], dtype=np.int64),
        "bid_px": np.zeros((2, lv), dtype=np.int64),
        "bid_sz": np.zeros((2, lv), dtype=np.int64),
        "ask_px": np.zeros((2, lv), dtype=np.int64),
        "ask_sz": np.zeros((2, lv), dtype=np.int64),
    }
    for k in ("tr_t", "tr_px", "tr_sz", "tr_side", "tr_tid"):
        out[k] = np.ascontiguousarray(np.concatenate([p[0][k] for p in parts]))
    if len(out["tr_t"]) > 1 and (np.diff(out["tr_t"]) < 0).any():
        raise ValueError("merged trades are not monotonically sorted in time")

    # Mark/oracle snapshots: adjacent fragments seed one snapshot <= boundary; deduplicate exact timestamps.
    mk_t = np.concatenate([p[0]["mk_t"] for p in parts])
    mark_px = np.concatenate([p[0]["mark_px"] for p in parts])
    oracle_px = np.concatenate([p[0]["oracle_px"] for p in parts])
    ctx_f = np.concatenate([p[0]["ctx_funding"] for p in parts])
    if len(mk_t) > 1 and (np.diff(mk_t) < 0).any():
        ord_ = np.argsort(mk_t, kind="stable")
        mk_t, mark_px, oracle_px, ctx_f = mk_t[ord_], mark_px[ord_], oracle_px[ord_], ctx_f[ord_]
    keep_mk = np.ones(len(mk_t), dtype=bool)
    if len(mk_t) > 1:
        keep_mk[1:] = mk_t[1:] > mk_t[:-1]
    out["mk_t"] = np.ascontiguousarray(mk_t[keep_mk])
    out["mark_px"] = np.ascontiguousarray(mark_px[keep_mk])
    out["oracle_px"] = np.ascontiguousarray(oracle_px[keep_mk])
    out["ctx_funding"] = np.ascontiguousarray(ctx_f[keep_mk])

    fund_t = np.concatenate([p[0]["fund_t"] for p in parts])
    fund_r = np.concatenate([p[0]["fund_rate"] for p in parts])
    fund_p = np.concatenate([p[0]["fund_ref_px"] for p in parts])
    if len(fund_t) > 1 and (np.diff(fund_t) < 0).any():
        ord_ = np.argsort(fund_t, kind="stable")
        fund_t, fund_r, fund_p = fund_t[ord_], fund_r[ord_], fund_p[ord_]
    keep_f = np.ones(len(fund_t), dtype=bool)
    if len(fund_t) > 1:
        keep_f[1:] = fund_t[1:] > fund_t[:-1]
    out["fund_t"] = np.ascontiguousarray(fund_t[keep_f])
    out["fund_rate"] = np.ascontiguousarray(fund_r[keep_f])
    out["fund_ref_px"] = np.ascontiguousarray(fund_p[keep_f])

    m0["end"] = parts[-1][1]["end"]
    if "t_end_ns" in parts[-1][1]:
        m0["t_end_ns"] = int(parts[-1][1]["t_end_ns"])
    return out, m0


def load_fold_base_markets(
    fold: dict,
    workers: int = 8,
) -> list[tuple[object, dict, int, float]]:
    """Load and merge a fold's curve-mode fragments into contiguous fee-schedule `hlsim.HlMarket` groups.

    Independent of `num_envs` / `episode_days` so a study can cache these once in RAM and re-allocate accounts
    for any `num_envs` in <0.1 ms with zero disk reloads.
    """
    import hlsim

    t0 = time.perf_counter()
    frags = PN155.fold_fragments(fold)
    with cf.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        loaded = list(ex.map(_load_frag_curve_arrays, frags))

    groups_raw: list[list[tuple[dict, dict]]] = []
    for item in loaded:
        key = (item[1]["taker_rate"], item[1]["maker_rate"])
        if not groups_raw or (groups_raw[-1][-1][1]["taker_rate"], groups_raw[-1][-1][1]["maker_rate"]) != key:
            groups_raw.append([item])
        else:
            groups_raw[-1].append(item)

    base: list[tuple[object, dict, int, float]] = []
    for grp in groups_raw:
        arr, meta = merge_curve_fragments(grp)
        mkt = hlsim.HlMarket(arr, meta)
        span_ms = (int(mkt.t_end) - int(mkt.t_start)) / 1e6
        base.append((mkt, meta, len(grp), span_ms))
        del arr
    C.log(f"[Fold {fold['id']} markets] Merged {len(frags)} fragments -> {len(base)} continuous group(s) in "
          f"{time.perf_counter() - t0:.1f}s")
    return base


def allocate_continuous_markets(
    base_groups: list[tuple[object, dict, int, float]],
    env_cfg: dict,
    num_envs: int,
    episode_days: float,
) -> tuple[list[tuple[object, dict, int]], list[dict]]:
    """Allocate `num_envs` accounts proportionally across cached continuous `HlMarket` groups."""
    spans_ms = [s for _, _, _, s in base_groups]
    tot_span = sum(spans_ms)
    raw_n = [max(1, int(round(num_envs * (s / tot_span)))) for s in spans_ms]
    diff = int(num_envs) - sum(raw_n)
    if diff != 0:
        largest = int(np.argmax(spans_ms))
        raw_n[largest] += diff
    if sum(raw_n) != int(num_envs) or any(n < 1 for n in raw_n):
        raise RuntimeError(f"invalid account allocation {raw_n} for num_envs={num_envs}")

    target_ms = float(episode_days) * 86_400_000.0
    warmup_ms = float(env_cfg["warmup_ms"])
    markets: list[tuple[object, dict, int]] = []
    infos: list[dict] = []
    for (mkt, meta, n_frags, span_ms), n_acc in zip(base_groups, raw_n):
        max_ms = math.floor((span_ms - warmup_ms - 60_000.0) / 60_000.0) * 60_000.0
        if max_ms < 60_000.0:
            raise ValueError(f"continuous market span {span_ms} ms too short for warmup {warmup_ms}")
        ep_ms = min(target_ms, max_ms)
        ec = dict(env_cfg)
        ec["episode_len_ms"] = float(ep_ms)
        ec["taker_rate"] = float(meta["taker_rate"])
        markets.append((mkt, ec, int(n_acc)))
        infos.append({
            "n_frags": n_frags,
            "start": meta["start"],
            "end": meta["end"],
            "span_days": round(span_ms / 86_400_000.0, 2),
            "episode_days": round(ep_ms / 86_400_000.0, 2),
            "accounts": int(n_acc),
            "taker_rate": float(meta["taker_rate"]),
        })
    return markets, infos


def load_fold_continuous_markets(
    fold: dict,
    env_cfg: dict,
    num_envs: int,
    episode_days: float,
    workers: int = 8,
) -> tuple[list[tuple[object, dict, int]], list[dict]]:
    """Build seamless continuous `hlsim.HlMarket` groups for a fold (split only at fee-schedule boundaries) so
    accounts run full multi-day episodes (e.g. 14 days) with zero dropped days and zero artificial 1-hour resets."""
    base = load_fold_base_markets(fold, workers=workers)
    markets, infos = allocate_continuous_markets(base, env_cfg, num_envs, episode_days)
    C.log(f"[Fold {fold['id']} markets] Allocated B={num_envs}: "
          + ", ".join(f"{x['span_days']}d(ep={x['episode_days']}d, B={x['accounts']})" for x in infos))
    return markets, infos


@torch.inference_mode()
def extract_frozen_signals(
    net: MOD.EnsembleNet,
    Xn: np.ndarray,
    n_rows: int,
    e_best: int,
    device: str = "cuda",
    batch: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Sweep rows `[L-1, n_rows)` in eval mode (float32, TF32 off) -> `(Z_sig (n_rows, D_sig), col_names)`.

    Rows `0..L-2` are zero-filled and never read (PPO starts at warmup row 43_200 >> L).
    """
    was = net.training
    net.eval()
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        E, L, d_z = net.E, net.L, net.d_z
        n_rows = min(int(n_rows), int(Xn.shape[0]))
        d_sig = d_z + 12
        Z = np.zeros((n_rows, d_sig), dtype=np.float32)
        X_t = torch.as_tensor(np.ascontiguousarray(Xn[:n_rows], dtype=np.float32), device=device)
        ar = torch.arange(-L + 1, 1, device=device)
        rows = np.arange(L - 1, n_rows, dtype=np.int64)
        g_all = torch.as_tensor(rows, device=device)
        bs = max(32, min(4096 // max(1, E), 131072 // max(1, E * L))) if batch is None else int(batch)

        k = 0
        while k < len(rows):
            try:
                g = g_all[k:k + bs]
                xw = X_t[g[:, None] + ar]                        # (nb, L, F)
                z_all = net.embed(xw).float()                    # (E, nb, d_z)
                logits = net.fc2(net.head_drop(net.head_act(net.fc1(z_all)))).float()  # (E, nb, 3)
                probs = F.softmax(logits, dim=-1)                # (E, nb, 3)

                z_best = z_all[e_best]                           # (nb, d_z)
                ens_p = probs.mean(dim=0)                        # (nb, 3)
                ens_std = probs.std(dim=0, unbiased=False)       # (nb, 3)
                logits_c = (logits - logits.mean(dim=-1, keepdim=True)).mean(dim=0)    # (nb, 3)
                best_p = probs[e_best]                           # (nb, 3)
                pack = torch.cat([z_best, ens_p, ens_std, logits_c, best_p], dim=-1)   # (nb, d_z + 12)
                Z[rows[k]:rows[k] + len(g)] = pack.cpu().numpy()
                k += len(g)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= 32:
                    raise
                bs = max(32, bs // 2)

        names = (
            [f"z_{i}" for i in range(d_z)]
            + ["ens_p_flat", "ens_p_long", "ens_p_short"]
            + ["ens_std_flat", "ens_std_long", "ens_std_short"]
            + ["ens_logit_flat", "ens_logit_long", "ens_logit_short"]
            + ["best_p_flat", "best_p_long", "best_p_short"]
        )
        return Z, names
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        net.train(was)


def build_encoder_signals(cfg: dict, device: str = "cuda", compile_: bool = True) -> dict[int, dict]:
    """Train & freeze the Stage-2 leader per fold and cache full precomputed signals atomically."""
    S.setup_off_c_caches()
    C.high_qos()
    B.keep_awake()

    rdir = run_dir(cfg)
    edir = encoder_dir(cfg)
    edir.mkdir(parents=True, exist_ok=True)
    enc_cfg = cfg["encoder"]
    cand, label = load_encoder_candidate(enc_cfg)
    gm = cand["genome"]
    enc_seeds = [int(s) for s in enc_cfg["seeds"]]
    cand_id = SP.candidate_id(cand)

    # Quick check if all 3 folds already exist & match candidate_id + seeds
    metas: dict[int, dict] = {}
    need_folds = []
    for k in (1, 2, 3):
        mp = edir / f"fold{k}_meta.json"
        sp = edir / f"fold{k}_sig.npz"
        if mp.exists() and sp.exists():
            m = C.jread(mp)
            if m and m.get("candidate_id") == cand_id and m.get("seeds") == enc_seeds and m.get("version") == VERSION:
                metas[k] = m
                continue
        need_folds.append(k)
    if not need_folds:
        C.log(f"All 3 frozen encoder signal caches up-to-date in {C.rel(edir)}")
        return metas

    from ..extopt.next_student import training_rows
    from ..students.market_only.prep import apply as prep_apply, fit as prep_fit

    inp = INP.load_stage2_inputs(cfg["source"], load_hlsim=False)
    tc = S.make_tcfg(cand["training"], inp.training_base, lr_min_ratio=float(cfg.get("encoder_lr_min_ratio", 0.01)))
    avail_all = np.asarray(inp.grid.t_ns, np.int64) + 60 * NS
    L_q, Lw = int(inp.q.shape[0]), int(gm["window"])

    for f in inp.calendar_folds:
        k = int(f["fold"])
        if k not in need_folds:
            continue
        t0 = time.perf_counter()
        e0 = inp.grid.row(M.ns(f["es_utc"][0]))
        v0 = inp.grid.row(M.ns(f["valid_utc"][0]))
        v1 = min(inp.grid.row(M.ns(f["valid_utc"][1])), int(inp.X.shape[0]))
        tr_rows = training_rows(inp.grid, inp.data, e0, Lw)
        pp = prep_fit(inp.X[:e0], tr_rows)
        Xn = prep_apply(inp.X[:v1], pp)
        es_rows = M._score_rows(inp.grid, inp.data, e0, v0, L_q)
        va_rows = M._score_rows(inp.grid, inp.data, v0, v1, L_q)
        spe = math.ceil(len(tr_rows) / int(tc["batch"]))

        C.log(f"[Encoder Fold {k}] Training {len(enc_seeds)} seeds of {label} | {SP.describe(gm)}")
        res = TR.train_fold(
            gm, enc_seeds, Xn, tr_rows, inp.q, es_rows, np.empty(0, np.int64),
            inp.checkpoint_rule, M.checkpoint_steps(inp.checkpoint_rule, spe), tc,
            device=device, compile_=S._should_compile(gm, compile_),
            log=lambda *_: None, val_rows=va_rows, keep_scores=False,
        )
        best_ce = [float(x) for x in res["best_ce"]]
        best_val_ce = [float(x) for x in res["best_val_ce"]]
        ce_c = inp.ce_const[k]
        drops = [INP.relative_ce_drop(v, ce_c) for v in best_val_ce]
        e_best = int(np.argmin(best_ce))

        # Load every member's best ES-CE checkpoint into a fresh eval EnsembleNet
        net = MOD.build(gm, Xn.shape[1], enc_seeds, device)
        for e, st in enumerate(res["best_state"]):
            EN.load_member(net, e, st)
        net.eval()

        Z_sig, col_names = extract_frozen_signals(net, Xn, v1, e_best, device=device)

        # Bit-level parity check on 16 random usable rows vs live EnsembleNet forward
        rng = np.random.default_rng(1000 + k)
        chk_rows = rng.integers(max(43_200, net.L), v1, size=16)
        X_t = torch.as_tensor(Xn[:v1], device=device)
        ar = torch.arange(-net.L + 1, 1, device=device)
        with torch.inference_mode():
            prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            try:
                xw = X_t[torch.as_tensor(chk_rows, device=device)[:, None] + ar]
                z_live = net.embed(xw).float()[e_best].cpu().numpy()
                p_live = F.softmax(net(xw).float(), dim=-1).mean(dim=0).cpu().numpy()
            finally:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        max_z_err = float(np.max(np.abs(Z_sig[chk_rows, :net.d_z] - z_live)))
        max_p_err = float(np.max(np.abs(Z_sig[chk_rows, net.d_z:net.d_z + 3] - p_live)))
        if max_z_err > 1e-5 or max_p_err > 1e-6 or not np.isfinite(Z_sig).all():
            raise RuntimeError(f"Fold {k} frozen signal parity failed: max_z_err={max_z_err}, max_p_err={max_p_err}")

        sig_path = edir / f"fold{k}_sig.npz"
        write_npz(sig_path, {"Z": Z_sig, "available_at": avail_all[:v1]}, log=C.log)
        w_path = edir / f"fold{k}_weights.pt"
        torch.save({
            "genome": gm, "seeds": enc_seeds, "e_best": e_best,
            "best_state": [{kk: vv.cpu() for kk, vv in st.items()} for st in res["best_state"]],
        }, w_path)
        sha = hashlib.sha256(np.ascontiguousarray(Z_sig).tobytes()).hexdigest()[:16]
        meta = {
            "version": VERSION, "fold": k, "label": label, "candidate_id": cand_id,
            "genome": gm, "training": cand["training"], "seeds": enc_seeds, "e_best": e_best,
            "best_seed": enc_seeds[e_best], "best_checkpoint": res["best_checkpoint"],
            "best_es_ce": [round(x, 6) for x in best_ce],
            "best_val_ce": [round(x, 6) for x in best_val_ce],
            "ce_drop_by_seed": [round(x, 6) for x in drops],
            "ce_drop_mean": float(np.mean(drops)),
            "n_rows": int(v1), "sig_dim": int(Z_sig.shape[1]), "col_names": col_names,
            "sig_sha256": sha, "parity_max_z_err": max_z_err, "parity_max_p_err": max_p_err,
            "train_s": round(res["train_seconds"], 1), "total_s": round(time.perf_counter() - t0, 1),
            "peak_vram_gb": None if res["peak_vram_gb"] is None else round(res["peak_vram_gb"], 3),
            "created_at": C.now(),
        }
        C.jwrite(meta, edir / f"fold{k}_meta.json")
        metas[k] = meta
        C.log(f"[Encoder Fold {k}] DONE in {meta['total_s']}s | CE drop={meta['ce_drop_mean']*100:.2f}% | "
              f"best_seed={meta['best_seed']} | Z={Z_sig.shape} | parity err={max_z_err:.1e}/{max_p_err:.1e}")
        del Xn, X_t, net, res, Z_sig
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    return metas


def _trades_from_replay(item: dict, e0: float) -> tuple[list[float], float | None]:
    """Return `(trade_rets, sqn)` from replay records (`meta5_pnl.trades_of` + `meta5_pnl_measures.m_trade_t`)."""
    rec = item["records"]
    trs = MP.trades_of(rec, float(e0))
    if not trs:
        return [], None
    rets = [float(t[3]) for t in trs]
    sqn = PM.m_trade_t(np.asarray(rets, dtype=np.float64))
    return rets, (float(sqn) if math.isfinite(sqn) else None)


def _sqn_from_replay(item: dict, e0: float) -> tuple[float | None, int]:
    """Compute exact trade SQN (t-stat of log trade returns, `meta5_pnl.trades_of`) from replay records."""
    rets, sqn = _trades_from_replay(item, e0)
    return sqn, len(rets)


def _sharpe_h_from_replay(item: dict, e0: float) -> float | None:
    """Exact annualised hourly equity Sharpe (`meta5_pnl.py` + `meta5_pnl_measures.m_sharpe(hourly(eq_h))`)."""
    rec = item["records"]
    eq_after = np.asarray(rec["equity_after"], dtype=np.float64)
    n = int(len(eq_after))
    if n < 60:
        return None
    days = item.get("days")
    H = int(round(float(days) * 24.0)) if (days is not None and float(days) > 0.0) else (n // 60)
    if H < 2:
        return None
    eq = np.concatenate([[float(e0)], eq_after])
    idx = np.minimum(np.arange(H + 1, dtype=np.int64) * 60, len(eq) - 1)
    eq_h = eq[idx]
    sh = PM.m_sharpe(PM.hourly(eq_h), None)
    return float(sh) if math.isfinite(sh) else None


def _slim_summary(item: dict, e0: float, *, include_trade_rets: bool = False) -> dict:
    rets, sqn = _trades_from_replay(item, e0)
    sharpe_h = _sharpe_h_from_replay(item, e0)
    e_end = float(item["equity_end"])
    rec = item.get("records") or {}
    mean_lev_pos = None
    if "lev_after" in rec and "pos_after" in rec:
        pa = np.asarray(rec["pos_after"])
        act_mask = pa != 0
        if act_mask.any():
            mean_lev_pos = round(float(np.asarray(rec["lev_after"], dtype=np.float64)[act_mask].mean()), 3)
    out = {k: v for k, v in item.items() if k not in ("records", "daily_returns")}
    out["log_growth"] = float(math.log(max(e_end, 1e-6) / float(e0)))
    out["sharpe_h"] = sharpe_h
    out["sqn"] = sqn
    out["n_trades"] = int(len(rets))
    out["mean_lev_in_pos"] = mean_lev_pos
    if include_trade_rets:
        out["trade_rets"] = rets
    return out


def _choose_es_checkpoint(
    es_by_thr: dict[int, dict],
    thresholds: list[int],
    min_closes: int,
    metric: str = "pnl_usd",
) -> int | None:
    """Select best ES checkpoint with `closes >= min_closes` by `metric` (`pnl_usd`, `sharpe_h`, `sqn`, `log_growth`);
    ties -> earlier checkpoint."""
    elig = []
    for t in thresholds:
        item = es_by_thr[t]
        if int(item["closes"]) < int(min_closes):
            continue
        val = item.get(metric)
        if val is None or not math.isfinite(float(val)):
            continue
        elig.append((float(val), -int(t), int(t)))
    if not elig:
        return None
    return max(elig)[2]


def run_pilot(cfg_path: Path, device: str = "cuda", compile_: bool = True) -> dict:
    """Run all `(variant, fold)` pairs of the Stage-3 PPO diagnostic pilot cleanly with atomic resume."""
    S.setup_off_c_caches()
    C.high_qos()
    B.keep_awake()
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise FileNotFoundError(cfg_path)

    rdir = run_dir(cfg)
    rdir.mkdir(parents=True, exist_ok=True)
    enc_metas = build_encoder_signals(cfg, device=device, compile_=compile_)

    env_c = ppo_env_cfg(cfg)
    e0 = float(env_c["equity0_usd"])
    ppo_seeds = [int(s) for s in cfg["ppo_seeds"]]
    E = len(ppo_seeds)
    thresholds = [int(t) for t in cfg["thresholds"]]
    min_closes = int(cfg["rules"]["min_closes"])
    folds_cal = PN155.folds()
    fold_ids = [int(x) for x in cfg.get("folds", [1, 2, 3])]
    variants = cfg["variants"]
    head_cfg = cfg["head"]

    res_path = rdir / "pilot_results.json"
    ledger = C.jread(res_path) or {
        "protocol_version": cfg["protocol_version"],
        "version": VERSION,
        "config_path": C.rel(cfg_path),
        "ppo_seeds": ppo_seeds,
        "thresholds": thresholds,
        "encoder": {str(k): {kk: v for kk, v in m.items() if kk not in ("genome", "col_names")}
                    for k, m in enc_metas.items()},
        "runs": {},
        "created_at": C.now(),
    }

    dev = torch.device(device)
    sp = CA.spec(env_c)
    step_threads = int(cfg.get("execution", {}).get("stepper_threads", 12))
    replay_threads = int(cfg.get("execution", {}).get("replay_threads", 6))

    # Run fold by fold so the 450 MB signal tensor (and continuous markets) load only once per fold!
    edir = encoder_dir(cfg)
    ep_days = cfg.get("env", {}).get("episode_days")
    for fid in fold_ids:
        fold = next(f for f in folds_cal if int(f["id"]) == fid)
        todo_vars = [v for v in variants if f"{v}/fold{fid}" not in ledger["runs"]]
        if not todo_vars:
            continue
        sig_npz = np.load(edir / f"fold{fid}_sig.npz")
        Z_np = np.ascontiguousarray(sig_npz["Z"], dtype=np.float32)
        avail_at = np.asarray(sig_npz["available_at"], dtype=np.int64)
        rows = PN155.Rows(avail_at)
        X_gpu = torch.from_numpy(Z_np).to(dev)
        frags = PN155.fold_fragments(fold)
        per = {kk: PN155.segment(vv) for kk, vv in PN155.eval_periods(fold).items()}

        cont_markets, cont_info = None, None
        if ep_days is not None:
            base_B = int(cfg["ppo_base"]["num_envs"])
            cont_markets, cont_info = load_fold_continuous_markets(
                fold, env_c, base_B, float(ep_days),
                workers=int(cfg.get("execution", {}).get("load_workers", 8)),
            )

        for vname in todo_vars:
            key = f"{vname}/fold{fid}"
            v_override = dict(variants[vname])
            sig_slice = v_override.pop("signal_slice", cfg.get("encoder", {}).get("signal_slice", "all"))
            actor_override = v_override.pop("actor", None)
            critic_override = v_override.pop("critic", None)
            actor_init_override = v_override.pop("actor_init", None)
            if sig_slice == "all":
                X_v = X_gpu
            elif sig_slice == "summary12":
                X_v = X_gpu[:, -12:].contiguous()
            else:
                raise ValueError(f"unknown signal_slice {sig_slice!r}")
            pp = dict(cfg["ppo_base"])
            pp.update(v_override)
            default_spec = {
                "kind": "frozen_head",
                "head_hidden": int(head_cfg["hidden"]),
                "head_layers": int(head_cfg.get("layers", 2)),
                "head_act": str(head_cfg["act"]),
            }
            actor_spec = dict(actor_override) if actor_override is not None else dict(default_spec)
            critic_spec = dict(critic_override) if critic_override is not None else dict(default_spec)
            ai = actor_init_override if actor_init_override is not None else cfg.get("actor_init")
            if ai:
                actor_spec["init_prior"] = dict(ai)
            P = {"actor": actor_spec, "critic": critic_spec, "ppo": pp}

            # If a variant overrides num_envs in continuous mode, rebuild proportional account counts
            v_markets = cont_markets
            if cont_markets is not None and int(pp["num_envs"]) != int(cfg["ppo_base"]["num_envs"]):
                v_markets, _ = load_fold_continuous_markets(
                    fold, env_c, int(pp["num_envs"]), float(ep_days),
                    workers=int(cfg.get("execution", {}).get("load_workers", 8)),
                )

            t_all = time.perf_counter()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ent_desc = f"{pp['entropy_coef']}->{pp['entropy_coef_end']}" if pp.get("entropy_coef_end") is not None else str(pp["entropy_coef"])
            C.log(f"[PPO {key}] Starting E={E} seeds {ppo_seeds} -> {thresholds[-1]:,} dec/seed | "
                  f"sig={sig_slice}({X_v.shape[1]}) B={pp['num_envs']} H={pp['rollout_len']} mb={pp['minibatch']} "
                  f"ep={ep_days or '1h'} fmin={env_c['size_frac_min']:.2f} rew={pp['reward']} "
                  f"g={pp['gamma']} lam={pp['gae_lambda']} ent={ent_desc} ({pp.get('entropy_mode', 'legacy')}) lr={pp['lr_actor']}")

            tr = PPO.EnsTrainer(
                P, ppo_seeds, X_v, rows, env_c, frags,
                threads=int(cfg.get("execution", {}).get("env_threads", 6)),
                device=dev, log=lambda m: None, n_dev=rows.n_dev,
                compile_=compile_, stepper_threads=step_threads,
                markets=v_markets,
            )

            ck_states: dict[int, list[dict]] = {}
            ck_times: dict[int, float] = {}
            ck_train_stats: dict[str, dict] = {}
            save_ckpts = bool(cfg.get("save_checkpoints", False))
            ck_dir = rdir / "ckpts" / f"{vname}_fold{fid}"
            if save_ckpts:
                ck_dir.mkdir(parents=True, exist_ok=True)
            t_last = time.perf_counter()

            def _on_ck(trainer: PPO.EnsTrainer):
                nonlocal t_last
                dec = int(trainer.decisions // trainer.E)
                dt = time.perf_counter() - t_last
                t_last = time.perf_counter()
                states_dec = [
                    {kk: vv.detach().cpu().clone() for kk, vv in EN.member_state(trainer.actor, e).items()}
                    for e in range(E)
                ]
                ck_states[dec] = states_dec
                if save_ckpts:
                    torch.save({
                        "decisions": dec, "seeds": ppo_seeds, "actor_spec": actor_spec,
                        "sig_slice": sig_slice, "sig_dim": int(X_v.shape[1]), "states": states_dec,
                    }, ck_dir / f"ckpt_{dec}.pt")
                ck_times[dec] = round(dt, 1)
                m = trainer.metrics[-1] if trainer.metrics else {}
                mr = m.get("mean_reward", [])
                env_s = m.get("env", [])
                pos_pct = [round(100.0 * s.get("pos_active_steps", 0) / max(1, s.get("steps_total", 1)), 1) for s in env_s]
                mean_lev = [round(s.get("lev_sum", 0.0) / max(1, s.get("steps_total", 1)), 2) for s in env_s]
                fees_r = [round(s.get("fees", 0.0), 0) for s in env_s]
                liqs_r = [int(s.get("liquidated", 0)) for s in env_s]
                ent_now = round(float(m.get("entropy_coef", pp["entropy_coef"])), 5)
                lr_m = round(float(m.get("lr_mult", 1.0)), 3)
                ev_r = [round(float(x), 3) for x in m.get("explained_variance_pre", [])]
                ck_train_stats[str(dec)] = {
                    "entropy_coef": ent_now,
                    "lr_mult": lr_m,
                    "explained_variance": ev_r,
                    "mean_reward": [round(x, 7) for x in mr],
                    "pos_pct": pos_pct,
                    "mean_lev": mean_lev,
                    "fees_last_rollout": fees_r,
                    "liqs_last_rollout": liqs_r,
                }
                C.log(f"  [{key}] ckpt {dec:>8,d} ({dt:5.1f}s) ent={ent_now:.4f} lr={lr_m:.2f}x ev={ev_r} | rew={[round(x, 6) for x in mr]} | "
                      f"pos%={pos_pct} lev={mean_lev} fees={fees_r} liq={liqs_r}")

            try:
                tr.train_to(thresholds[-1], on_checkpoint=_on_ck, checkpoints=thresholds)
                train_s = round(time.perf_counter() - t_all, 1)
                peak_vram = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev.type == "cuda" else 0.0
                timing = {kk: round(vv, 1) for kk, vv in tr.timing.items()}
                final_metrics = tr.metrics[-1] if tr.metrics else {}
            finally:
                tr.close()
                del tr
                gc.collect()
                if dev.type == "cuda":
                    torch._dynamo.reset()
                    torch.cuda.empty_cache()

            # Batched ES replay: stack ALL (E * len(thresholds)) checkpoints into ONE PolicyNet pass!
            t_ev = time.perf_counter()
            flat_states = [ck_states[th][e] for e in range(E) for th in thresholds]
            astyle = str(pp.get("action_style", "impulse"))
            es_net = PPO.stack_members(flat_states, actor_spec, int(X_v.shape[1]), sp, dev, action_style=astyle)
            es_raw = PPO.replay(es_net, X_v, [per["es"]], env_c, rows, dev, threads=replay_threads, records=True)
            del es_net
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            es_by_seed: dict[str, dict[str, dict]] = {}
            chosen_by_seed: dict[str, int | None] = {}
            val_states: list[dict] = []
            val_seed_order: list[int] = []
            for e, s in enumerate(ppo_seeds):
                es_map = {}
                for ti, th in enumerate(thresholds):
                    es_map[th] = _slim_summary(es_raw[e * len(thresholds) + ti][0], e0)
                es_by_seed[str(s)] = {str(th): es_map[th] for th in thresholds}
                ch = _choose_es_checkpoint(es_map, thresholds, min_closes)
                chosen_by_seed[str(s)] = ch
                if ch is not None:
                    val_states.append(ck_states[ch][e])
                    val_seed_order.append(e)

            # Batched Val replay for all admissible seeds
            val_by_seed: dict[str, dict | None] = {str(s): None for s in ppo_seeds}
            if val_states:
                val_net = PPO.stack_members(val_states, actor_spec, int(X_v.shape[1]), sp, dev, action_style=astyle)
                val_raw = PPO.replay(val_net, X_v, [per["val"]], env_c, rows, dev, threads=replay_threads, records=True)
                del val_net
                for idx_v, e in enumerate(val_seed_order):
                    s = ppo_seeds[e]
                    val_item = _slim_summary(val_raw[idx_v][0], e0)
                    val_item["checkpoint"] = chosen_by_seed[str(s)]
                    val_by_seed[str(s)] = val_item

            eval_s = round(time.perf_counter() - t_ev, 1)
            run_rec = {
                "variant": vname, "fold": fid, "signal_slice": sig_slice, "sig_dim": int(X_v.shape[1]),
                "size_frac_min": float(env_c["size_frac_min"]),
                "ppo": pp, "head": head_cfg,
                "actor_init": cfg.get("actor_init"),
                "markets": cont_info,
                "train_s": train_s, "eval_s": eval_s, "timing": timing, "ck_times": ck_times,
                "ckpt_train_stats": ck_train_stats,
                "peak_vram_gb": peak_vram,
                "final_mean_reward": final_metrics.get("mean_reward"),
                "es": es_by_seed, "chosen": chosen_by_seed, "val": val_by_seed,
                "done_at": C.now(),
            }
            ledger["runs"][key] = run_rec
            ledger["updated_at"] = C.now()
            C.jwrite(ledger, res_path)

            # Concise summary log
            val_pnls = [None if val_by_seed[str(s)] is None else round(val_by_seed[str(s)]["pnl_usd"], 1) for s in ppo_seeds]
            val_cls = [0 if val_by_seed[str(s)] is None else val_by_seed[str(s)]["closes"] for s in ppo_seeds]
            val_sqns = [None if val_by_seed[str(s)] is None or val_by_seed[str(s)]["sqn"] is None else round(val_by_seed[str(s)]["sqn"], 3) for s in ppo_seeds]
            C.log(f"[PPO {key}] DONE train={train_s}s eval={eval_s}s VRAM={peak_vram}G | "
                  f"chosen={[chosen_by_seed[str(s)] for s in ppo_seeds]} | val_pnl={val_pnls} closes={val_cls} sqn={val_sqns}")

        del cont_markets, X_gpu, Z_np, sig_npz
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return ledger


def summarize_pilot(cfg: dict) -> dict:
    """Aggregate per-variant 3-fold × E-seed diagnostic summary."""
    rdir = run_dir(cfg)
    led = C.jread(rdir / "pilot_results.json")
    if led is None:
        return {"protocol": cfg["protocol_version"], "state": "NOT_STARTED"}
    seeds = [int(s) for s in led["ppo_seeds"]]
    out = {"protocol": cfg["protocol_version"], "completed_jobs": len(led["runs"]), "variants": {}}
    for vname in cfg["variants"]:
        v_rec: dict[str, Any] = {"by_seed": {}, "folds_done": 0}
        f_done = [fid for fid in cfg.get("folds", [1, 2, 3]) if f"{vname}/fold{fid}" in led["runs"]]
        v_rec["folds_done"] = len(f_done)
        logs_all, pnls_all, sqns_all, closes_all, adm_cnt = [], [], [], [], 0
        for s in seeds:
            s_logs, s_pnls, s_cls, s_sqns, s_liqs = [], [], [], [], []
            ok = len(f_done) == len(cfg.get("folds", [1, 2, 3]))
            for fid in f_done:
                vi = led["runs"][f"{vname}/fold{fid}"]["val"].get(str(s))
                if vi is None or int(vi["closes"]) < int(cfg["rules"]["min_closes"]):
                    ok = False
                if vi is not None:
                    s_logs.append(float(vi["log_growth"]))
                    s_pnls.append(float(vi["pnl_usd"]))
                    s_cls.append(int(vi["closes"]))
                    s_liqs.append(int(vi["liquidations"]))
                    if vi.get("sqn") is not None:
                        s_sqns.append(float(vi["sqn"]))
            v_rec["by_seed"][str(s)] = {
                "admissible_all_folds": ok,
                "mean_log_growth": round(float(np.mean(s_logs)), 5) if s_logs else None,
                "mean_pnl_usd": round(float(np.mean(s_pnls)), 2) if s_pnls else None,
                "mean_sqn": round(float(np.mean(s_sqns)), 4) if s_sqns else None,
                "closes_by_fold": s_cls,
                "liquidations_by_fold": s_liqs,
            }
            if ok and s_logs:
                adm_cnt += 1
                logs_all.append(float(np.mean(s_logs)))
                pnls_all.append(float(np.mean(s_pnls)))
                if s_sqns:
                    sqns_all.append(float(np.mean(s_sqns)))
                closes_all.extend(s_cls)
        v_rec["admissible_seeds"] = f"{adm_cnt}/{len(seeds)}"
        v_rec["mean_log_growth_adm"] = round(float(np.mean(logs_all)), 5) if logs_all else None
        v_rec["mean_pnl_usd_adm"] = round(float(np.mean(pnls_all)), 2) if pnls_all else None
        v_rec["mean_sqn_adm"] = round(float(np.mean(sqns_all)), 4) if sqns_all else None
        out["variants"][vname] = v_rec
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)

    cfg_path = C.ROOT / a.config if not Path(a.config).is_absolute() else Path(a.config)
    cfg = C.jread(cfg_path)
    if cfg is None:
        raise SystemExit(f"missing config: {cfg_path}")
    if a.status:
        print(json.dumps(summarize_pilot(cfg), indent=2, ensure_ascii=False))
        return 0
    if a.encode:
        build_encoder_signals(cfg, device=a.device, compile_=not a.no_compile)
        return 0
    if a.run:
        run_pilot(cfg_path, device=a.device, compile_=not a.no_compile)
        print(json.dumps(summarize_pilot(cfg), indent=2, ensure_ascii=False))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
