"""Real RTX 4060 GPU benchmark of all 5 Stage-3 PPO policy families (`mlp`, `gru`, `conv`, `lru`, `attn`)
on real Fold 1 frozen encoder outputs (`fold1_sig.npz`) and continuous 14-day `hlsim` markets.

Measures separately:
  * cold start / JIT compile time (update 1),
  * warm steady-state throughput (updates 2..N -> extrapolated seconds per 1M decisions/seed at E=3),
  * peak CUDA VRAM (GB) and effective micro-batch size,
  * batched ES replay latency (12 stacked checkpoints = 3 seeds x 4 checkpoints),
  * numerical sanity (0 NaN, finite losses & gradients, 0 OOM) including worst-case W=128 F=140 configs.

Usage:
    python scripts/bench_ppo_stage3_families.py [--device cuda] [--out reports/bench_ppo_stage3_families.json]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from trilevel_v1.extopt import common as C
from trilevel_v1.nets2 import ens as EN, ppo as PPO, ppo_space as PSP, ppo_stage3 as P3, search as S
from trilevel_v1.rl import cont_action as CA, ppo_n155 as PN155


def _worst_case_configs() -> list[tuple[str, dict]]:
    base_ppo = {
        "num_envs": 256, "rollout_len": 240, "ppo_epochs": 4, "minibatch": 4096,
        "gamma": 0.9993, "gae_lambda": 0.985, "clip_epsilon": 0.2,
        "entropy_coef": 0.004, "entropy_coef_end": 0.0, "entropy_mode": "normalized_active_lev",
        "critic_loss": "smooth_l1", "critic_coef": 1.0, "value_clip": None,
        "adv_norm": "both", "grad_clip": 1.0, "optimizer": "adam",
        "lr_actor": 3e-4, "lr_critic": 3e-4, "weight_decay": 0.0,
        "beta1": 0.9, "beta2": 0.999, "adam_eps": 1e-8, "reward": "log_growth_open_free_no_funding",
    }
    prior = {"weight_scale": 0.1, "noop_bias": 2.2, "lev_decay": 0.7, "tpsl_keep_bias": 2.5}

    def _mk(fam: str, W: int, d: int, blocks: list[dict], patch: int = 1, b_envs: int = 256) -> dict:
        stem = {"kind": "minute", "pos": "none"} if patch == 1 else {"kind": "patch", "patch": patch, "pos": "none"}
        gm = {
            "window": W, "d": d, "d_z": min(128, d), "stem": stem, "norm": "rms",
            "blocks": blocks, "readout": "attn",
            "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "SiLU",
        }
        a = {"kind": "seq_genome", "family": fam, "window": W, "genome": gm, "head_hidden": 192, "head_act": "SiLU",
             "init_prior": dict(prior)}
        c = {"kind": "seq_genome", "family": fam, "window": W, "genome": gm, "head_hidden": 192, "head_act": "SiLU"}
        pp = dict(base_ppo, num_envs=b_envs)
        return {"signal_slice": "all", "actor": a, "critic": c, "actor_init": dict(prior), "ppo": pp}

    return [
        ("worst_attn_w128_sig140", _mk("attn", 128, 192, [
            {"mixers": [{"type": "attn", "heads": 4, "causal": True}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            {"mixers": [{"type": "attn", "heads": 4, "causal": True}], "ffn": {"kind": "swiglu", "mult": 2.0}},
        ], patch=8, b_envs=512)),
        ("worst_lru_w128_sig140", _mk("lru", 128, 192, [
            {"mixers": [{"type": "lru", "state": 128, "r_min": 0.9, "max_phase": round(2 * math.pi, 4)}],
             "ffn": {"kind": "swiglu", "mult": 2.0}},
            {"mixers": [{"type": "lru", "state": 128, "r_min": 0.9, "max_phase": round(2 * math.pi, 4)}],
             "ffn": {"kind": "swiglu", "mult": 2.0}},
        ], patch=8)),
        ("worst_conv_w128_sig140", _mk("conv", 128, 192, [
            {"mixers": [{"type": "conv", "kernel": 7, "dilation": 1}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            {"mixers": [{"type": "conv", "kernel": 7, "dilation": 2}], "ffn": {"kind": "swiglu", "mult": 2.0}},
        ], patch=8)),
        ("worst_gru_w128_sig140", _mk("gru", 128, 192, [
            {"mixers": [{"type": "gru"}], "ffn": {"kind": "swiglu", "mult": 2.0}},
            {"mixers": [{"type": "gru"}], "ffn": {"kind": "swiglu", "mult": 2.0}},
        ], patch=8)),
        ("worst_mlp_w16_sig140", {
            "signal_slice": "all",
            "actor": {"kind": "flat_mlp", "family": "mlp", "window": 16, "head_hidden": 192, "head_layers": 2,
                      "head_act": "SiLU", "init_prior": dict(prior)},
            "critic": {"kind": "flat_mlp", "family": "mlp", "window": 16, "head_hidden": 192, "head_layers": 2,
                       "head_act": "SiLU"},
            "actor_init": dict(prior),
            "ppo": dict(base_ppo, num_envs=512),
        }),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ppo_stage3_study_v1.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-updates", type=int, default=4, help="Updates per case (1 cold + n-1 warm)")
    ap.add_argument("--no-compile", action="store_true", help="Run eager mode (no torch.compile)")
    ap.add_argument("--only", default="", help="Comma-separated substring filter for case names")
    ap.add_argument("--out", default="reports/bench_ppo_stage3_families.json")
    a = ap.parse_args()

    S.setup_off_c_caches()
    cfg = C.jread(C.ROOT / a.config)
    env_c = P3.ppo_env_cfg(cfg)
    sp = CA.spec(env_c)
    dev = torch.device(a.device)
    edir = P3.encoder_dir(cfg)
    fold = next(f for f in PN155.folds() if int(f["id"]) == 1)

    t0 = time.perf_counter()
    with np.load(edir / "fold1_sig.npz") as z:
        Z_np = np.ascontiguousarray(z["Z"], dtype=np.float32)
        avail_at = np.asarray(z["available_at"], dtype=np.int64)
    rows = PN155.Rows(avail_at)
    X_full = torch.from_numpy(Z_np).to(dev)
    X_12 = X_full[:, -12:].contiguous()
    base_mkts = P3.load_fold_base_markets(fold, workers=8)
    es_seg = PN155.segment(PN155.eval_periods(fold)["es"])
    frags = PN155.fold_fragments(fold)
    load_s = round(time.perf_counter() - t0, 2)
    rss_gb = round(psutil.Process().memory_info().rss / 2 ** 30, 2)
    C.log(f"[Bench] Loaded Fold 1 Z={Z_np.shape} + continuous markets in {load_s}s | RSS={rss_gb} GB")

    cases: list[tuple[str, dict]] = [(tag, c) for tag, _, c in PSP.default_startup_baselines()]
    cases.extend(_worst_case_configs())
    if a.only:
        toks = [x.strip() for x in a.only.split(",") if x.strip()]
        cases = [(n, c) for n, c in cases if any(tok in n for tok in toks)]

    seeds = [90, 91, 92]
    results = []
    for name, c in cases:
        pp = dict(c["ppo"])
        X_v = X_12 if c["signal_slice"] == "summary12" else X_full
        mkts, _ = P3.allocate_continuous_markets(base_mkts, env_c, int(pp["num_envs"]), float(cfg["env"]["episode_days"]))
        P = {"actor": dict(c["actor"]), "critic": dict(c["critic"]), "ppo": pp}
        B, H = int(pp["num_envs"]), int(pp["rollout_len"])
        T_total = int(a.n_updates) * B * H

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        tr = PPO.EnsTrainer(
            P, seeds, X_v, rows, env_c, frags,
            threads=6, device=dev, log=lambda *_: None, n_dev=rows.n_dev,
            compile_=not a.no_compile, stepper_threads=12, markets=mkts,
        )
        n_par_a = int(sum(p.numel() for p in tr.actor.parameters()) // len(seeds))
        n_par_c = int(sum(p.numel() for p in tr.critic.parameters()) // len(seeds))
        try:
            tr.train_to(T_total)
            ms = tr.metrics
            cold_s = float(ms[0]["collect_s"] + ms[0]["update_s"])
            warm_collect = float(np.median([m["collect_s"] for m in ms[1:]]))
            warm_update = float(np.median([m["update_s"] for m in ms[1:]]))
            warm_tot = warm_collect + warm_update
            dec_per_upd = B * H
            sec_per_1m = warm_tot * (1_000_000.0 / dec_per_upd)
            peak_vram = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev.type == "cuda" else 0.0
            eff_micro = int(tr.micro)
            skipped = sum(sum(m["skipped"]) for m in ms)
            finite = all(all(math.isfinite(x) for x in m["loss"]) for m in ms)

            # Quick batched replay of 12 stacked checkpoints (3 seeds x 4 ckpts) on Fold 1 ES
            st_one = [EN.member_state(tr.actor, e) for e in range(len(seeds))]
            st_12 = st_one * 4
        finally:
            tr.close()
            del tr
            gc.collect()
            if dev.type == "cuda":
                torch._dynamo.reset()
                torch.cuda.empty_cache()

        t_rep = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        net_12 = PPO.stack_members(st_12, P["actor"], int(X_v.shape[1]), sp, dev)
        _ = PPO.replay(net_12, X_v, [es_seg], env_c, rows, dev, threads=6, records=False)
        replay_es12_s = round(time.perf_counter() - t_rep, 2)
        replay_vram = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev.type == "cuda" else 0.0
        del net_12, st_one, st_12
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        rec = {
            "name": name,
            "actor_family": c["actor"]["family"],
            "actor_window": c["actor"]["window"],
            "critic_window": c["critic"]["window"],
            "sig_dim": int(X_v.shape[1]),
            "num_envs": B,
            "rollout_len": H,
            "minibatch": int(pp["minibatch"]),
            "eff_micro": eff_micro,
            "params_actor_1seed": n_par_a,
            "params_critic_1seed": n_par_c,
            "cold_upd1_s": round(cold_s, 2),
            "warm_collect_s": round(warm_collect, 2),
            "warm_update_s": round(warm_update, 2),
            "warm_sec_per_1m_dec": round(sec_per_1m, 2),
            "est_4m_train_s": round(cold_s + sec_per_1m * 4.0, 1),
            "est_12m_train_s": round(cold_s + sec_per_1m * 12.0, 1),
            "replay_es12_s": replay_es12_s,
            "peak_train_vram_gb": peak_vram,
            "peak_replay_vram_gb": replay_vram,
            "skipped_steps": int(skipped),
            "finite": bool(finite),
        }
        results.append(rec)
        C.log(
            f"[Bench {name:<24s}] F={rec['sig_dim']:3d} Wa={rec['actor_window']:3d} Wc={rec['critic_window']:3d} | "
            f"cold={rec['cold_upd1_s']:5.1f}s warm={rec['warm_sec_per_1m_dec']:5.1f}s/1M "
            f"(collect={rec['warm_collect_s']:4.2f}s upd={rec['warm_update_s']:4.2f}s) | "
            f"4M~{rec['est_4m_train_s']:5.0f}s 12M~{rec['est_12m_train_s']:5.0f}s repES12={rec['replay_es12_s']:4.1f}s | "
            f"VRAM={rec['peak_train_vram_gb']:.2f}G/{rec['peak_replay_vram_gb']:.2f}G micro={eff_micro} finite={finite}"
        )

    out_obj = {
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "fold1_load_s": load_s,
        "rss_after_load_gb": rss_gb,
        "seeds": seeds,
        "n_updates": int(a.n_updates),
        "results": results,
        "created_at": C.now(),
    }
    out_path = C.ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    C.jwrite(out_obj, out_path)
    C.log(f"[Bench] Saved {C.rel(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
