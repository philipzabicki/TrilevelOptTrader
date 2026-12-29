"""Stage-3 PPO joint search space (v2.1): independent actor & critic architectures/windows over frozen Stage-2
encoder outputs (`LRU+Conv`) plus focused PPO hyperparameters for 1-minute `target_side` continuous trading.

v2.1 changes (user-approved 2026-12-29):
  * Integer-range windows instead of coarse powers of two:
    - MLP: `suggest_int(1, 16)` on 140-dim `all` (`1..32` on `summary12`),
    - Sequence families (`gru`, `conv`, `lru`, `attn`): `suggest_int(8, 128, step=8)` with deterministic lossless
      patching keeping `T <= 16` (`<=16 -> minute`, `<=32 -> patch 2`, `<=64 -> patch 4`, `<=128 -> patch 8`).
  * Clean 5-family `140`-feature (`all`) startup anchors anchored on Pilot v7's 3/3-admissible `Conv W=32 d=128`.

v2.0 changes (user-approved 2026-12-29, archived parameter list in docs/ppo_stage3_plan.md §9):
  * Extended GAE credit-assignment horizon (`gamma in [0.9980, 0.9999]`, `gae_lambda in [0.950, 0.999]`,
    `rollout_len in {120, 240, 480, 720}`, `num_envs in {64, 128, 256}`, `num_envs * rollout_len <= 65_536`).
  * Focused space (~20 high-impact dims instead of ~44) for 64-trial TPE sample efficiency while preserving all
    5 architecture families (`mlp`, `gru`, `conv`, `lru`, `attn`), independent actor/critic windows.
  * Linear entropy annealing (`entropy_coef in [5e-4, 5e-2] -> 0.0`), optional linear LR annealing (`lr_end_frac = 0.1`),
    `lr_actor in [5e-5, 1e-3]`, and `reward_scale = 100.0` (percent log-growth scale for `smooth_l1` critic stability).
  * Unified single-head `target_side` (`FLAT / LONG / SHORT`, zero `stay_bonus`, full `market + account`).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import optuna

VERSION = "nets2_ppo_space-2.1"
FAMILIES = ("mlp", "gru", "conv", "lru", "attn")
SIGNAL_SLICES = ("summary12", "all")
WIDTHS = (64, 96, 128, 192)
HEAD_HIDDENS = (64, 128, 192)
WINDOW_SEQ_MIN = 8
WINDOW_SEQ_MAX = 128
WINDOW_SEQ_STEP = 8
WINDOW_MLP_MAX_12 = 32
WINDOW_MLP_MAX_140 = 16
NUM_ENVS_CHOICES = (64, 128, 256)
ROLLOUT_CHOICES = (120, 240, 480, 720)
MAX_ROLLOUT_BATCH = 65_536
MINIBATCH_CHOICES = (1024, 2048, 4096)


def seq_stem_for_window(W: int) -> dict:
    """Deterministic lossless patching keeping `8 <= T <= 16` for any multiple-of-8 window `W in [8, 128]`."""
    W = int(W)
    if W < WINDOW_SEQ_MIN or W > WINDOW_SEQ_MAX or W % WINDOW_SEQ_STEP != 0:
        raise ValueError(
            f"sequence window W={W} must be a multiple of {WINDOW_SEQ_STEP} in [{WINDOW_SEQ_MIN}, {WINDOW_SEQ_MAX}]"
        )
    if W <= 16:
        return {"kind": "minute", "pos": "none"}
    if W <= 32:
        patch = 2
    elif W <= 64:
        patch = 4
    else:
        patch = 8
    return {"kind": "patch", "patch": patch, "pos": "none"}


def _suggest_net(trial: optuna.Trial, role: str, signal_slice: str,
                 families: tuple[str, ...] = FAMILIES) -> dict:
    """Suggest an independent actor or critic network specification over the frozen signal table."""
    fam = str(trial.suggest_categorical(f"{role}_family", list(families)))
    head_act = "SiLU"
    head_hidden = int(trial.suggest_categorical(f"{role}_head_hidden", list(HEAD_HIDDENS)))

    if fam == "mlp":
        w_hi = WINDOW_MLP_MAX_12 if signal_slice == "summary12" else WINDOW_MLP_MAX_140
        W = int(trial.suggest_int(f"{role}_mlp_w_{signal_slice}", 1, w_hi))
        layers = int(trial.suggest_categorical(f"{role}_mlp_layers", [1, 2]))
        return {
            "kind": "flat_mlp",
            "family": "mlp",
            "window": W,
            "head_hidden": head_hidden,
            "head_layers": layers,
            "head_act": head_act,
        }

    W = int(trial.suggest_int(f"{role}_seq_w", WINDOW_SEQ_MIN, WINDOW_SEQ_MAX, step=WINDOW_SEQ_STEP))
    d = int(trial.suggest_categorical(f"{role}_d", list(WIDTHS)))
    n_blocks = int(trial.suggest_categorical(f"{role}_blocks", [1, 2]))
    readout = str(trial.suggest_categorical(f"{role}_readout", ["last", "attn"]))
    norm = "ln"
    d_z = int(min(128, d))
    stem = seq_stem_for_window(W)

    blocks = []
    if fam == "gru":
        ffn = {"kind": "none"}
        for _ in range(n_blocks):
            blocks.append({"mixers": [{"type": "gru"}], "ffn": dict(ffn)})
    elif fam == "conv":
        k = int(trial.suggest_categorical(f"{role}_conv_k", [3, 5, 7]))
        for i in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "conv", "kernel": k, "dilation": 2 ** i}],
                "ffn": {"kind": "swiglu", "mult": 2.0},
            })
    elif fam == "lru":
        r_min = float(trial.suggest_categorical(f"{role}_lru_rmin", [0.85, 0.95]))
        max_phase = round(math.pi / 10, 4)
        for _ in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "lru", "state": 64, "r_min": r_min, "max_phase": max_phase}],
                "ffn": {"kind": "swiglu", "mult": 2.0},
            })
    elif fam == "attn":
        heads = int(trial.suggest_categorical(f"{role}_attn_heads", [2, 4]))
        for _ in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "attn", "heads": heads, "causal": True}],
                "ffn": {"kind": "swiglu", "mult": 2.0},
            })
    else:
        raise ValueError(f"unknown family {fam!r}")

    genome = {
        "window": W,
        "d": d,
        "d_z": d_z,
        "stem": stem,
        "norm": norm,
        "blocks": blocks,
        "readout": readout,
        "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0},  # user 2026-12-10: no dropout in PPO
        "head_act": head_act,
    }
    return {
        "kind": "seq_genome",
        "family": fam,
        "window": W,
        "genome": genome,
        "head_hidden": head_hidden,
        "head_act": head_act,
    }


def suggest(trial: optuna.Trial, space_cfg: dict | None = None) -> dict:
    """Suggest one complete Stage-3 PPO configuration `(signal_slice, actor, critic, actor_init, ppo)`."""
    sc = space_cfg or {}
    slices = tuple(sc.get("signal_slices", SIGNAL_SLICES))
    families = tuple(sc.get("families", FAMILIES))
    action_style = str(sc.get("action_style", "target_side"))
    reward_name = str(sc.get("reward", "log_growth_mtc_no_funding"))
    reward_scale = float(sc.get("reward_scale", 100.0))

    signal_slice = str(trial.suggest_categorical("signal_slice", list(slices)))
    actor = _suggest_net(trial, "actor", signal_slice, families)
    critic = _suggest_net(trial, "critic", signal_slice, families)

    # Step-0 calm leverage & SL/TP prior (direction stays symmetric 33/33/33% in target_side, zero stay_bonus)
    lev_decay = round(float(trial.suggest_float("prior_lev_decay", 0.2, 1.0)), 3)
    actor_init = {
        "weight_scale": 0.1,
        "lev_decay": lev_decay,
        "tpsl_keep_bias": 2.5,
    }
    if action_style == "impulse":
        actor_init["noop_bias"] = round(float(trial.suggest_float("prior_noop_bias", 0.5, 3.0)), 3)
    actor["init_prior"] = actor_init

    # PPO hyperparameters — long-horizon GAE & guaranteed update count inside Rung-1/Rung-2 budgets
    rollout_len = int(trial.suggest_categorical("rollout_len", list(ROLLOUT_CHOICES)))
    num_envs = int(trial.suggest_categorical("num_envs", list(NUM_ENVS_CHOICES)))
    # Cap rollout batch B * H <= 65_536 by stepping num_envs down (preserves exact rollout_len=720 with B=64!)
    while num_envs * rollout_len > MAX_ROLLOUT_BATCH and num_envs > 64:
        num_envs //= 2
    minibatch = int(trial.suggest_categorical("minibatch", list(MINIBATCH_CHOICES)))
    minibatch = min(minibatch, num_envs * rollout_len)
    ppo_epochs = int(trial.suggest_categorical("ppo_epochs", [2, 3, 4, 6]))

    # Extended GAE credit-assignment horizon on log(1 - x) scale:
    # gamma in [0.9980, 0.9999] (8.3h .. 7d) and gae_lambda in [0.950, 0.999] (20m .. 16.7h).
    one_minus_gamma = float(trial.suggest_float("one_minus_gamma", 1e-4, 2e-3, log=True))
    gamma = round(1.0 - one_minus_gamma, 6)
    one_minus_lam = float(trial.suggest_float("one_minus_gae_lambda", 1e-3, 5e-2, log=True))
    gae_lambda = round(1.0 - one_minus_lam, 5)

    clip_epsilon = round(float(trial.suggest_float("clip_epsilon", 0.1, 0.3)), 3)
    entropy_coef = float(trial.suggest_float("entropy_coef", 5e-4, 5e-2, log=True))
    entropy_coef_end = 0.0

    critic_coef = round(float(trial.suggest_float("critic_coef", 0.25, 2.0, log=True)), 3)
    lr_actor = float(trial.suggest_float("lr_actor", 5e-5, 1e-3, log=True))
    lr_ratio = float(trial.suggest_float("lr_critic_ratio", 0.5, 3.0, log=True))
    lr_critic = float(min(3e-3, max(5e-5, lr_actor * lr_ratio)))
    lr_anneal = bool(trial.suggest_categorical("lr_anneal", [True, False]))
    lr_end_frac = 0.1 if lr_anneal else None

    weight_decay = float(trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-3]))
    optimizer = "adamw" if weight_decay > 0.0 else "adam"

    ppo = {
        "action_style": action_style,
        "num_envs": num_envs,
        "rollout_len": rollout_len,
        "ppo_epochs": ppo_epochs,
        "minibatch": minibatch,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_epsilon": clip_epsilon,
        "entropy_coef": entropy_coef,
        "entropy_coef_end": entropy_coef_end,
        "entropy_mode": "normalized_active_lev",
        "critic_loss": "smooth_l1",
        "critic_coef": critic_coef,
        "value_clip": None,
        "adv_norm": "both",
        "grad_clip": 1.0,
        "optimizer": optimizer,
        "lr_actor": lr_actor,
        "lr_critic": lr_critic,
        "lr_end_frac": lr_end_frac,
        "weight_decay": weight_decay,
        "beta1": 0.9,
        "beta2": 0.999,
        "adam_eps": 1e-8,
        "reward": reward_name,
        "reward_scale": reward_scale,
    }
    return {
        "signal_slice": signal_slice,
        "actor": actor,
        "critic": critic,
        "actor_init": actor_init,
        "ppo": ppo,
    }


def materialize(optuna_params: dict[str, Any], space_cfg: dict | None = None) -> tuple[dict, dict]:
    """Deterministically rebuild `(cfg, optuna_distributions)` from stored `optuna_params` via `FixedTrial`."""
    ft = optuna.trial.FixedTrial(dict(optuna_params))
    cfg = suggest(ft, space_cfg)
    return cfg, dict(ft.distributions)


def config_id(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "p3_" + hashlib.sha256(raw).hexdigest()[:14]


def _desc_net(spec: dict) -> str:
    fam = spec["family"]
    W = spec["window"]
    if fam == "mlp":
        return f"MLP(okno={W}, warstwy={spec['head_layers']}x{spec['head_hidden']})"
    gm = spec["genome"]
    p = gm["stem"].get("patch", 1) if gm["stem"]["kind"] == "patch" else 1
    p_s = f"/krok={p}" if p > 1 else ""
    nb = len(gm["blocks"])
    readout_pl = "ostatni" if gm["readout"] == "last" else "uwaga"
    return f"{fam.upper()}(okno={W}{p_s}, szer={gm['d']}, bloki={nb}, odczyt={readout_pl})"


def describe(cfg: dict) -> str:
    """Plain-Polish one-line summary of a Stage-3 PPO configuration (no cryptic internal codes)."""
    pp = cfg["ppo"]
    sig = "12 wyjść enkodera" if cfg["signal_slice"] == "summary12" else "140 cech enkodera"
    if pp["entropy_coef"] == 0.0:
        ent = "wyłączona"
    elif pp.get("entropy_coef_end") == 0.0:
        ent = f"{pp['entropy_coef']:.4f}→0"
    else:
        ent = f"{pp['entropy_coef']:.4f} (stała)"
    ai = cfg.get("actor_init") or {}
    if ai:
        pr = f"start(dźw={ai['lev_decay']:.2f})" if "noop_bias" not in ai else f"start(noop={ai['noop_bias']:.1f}, dźw={ai['lev_decay']:.1f})"
    else:
        pr = "start surowy"
    lr_tag = "→0,1×" if pp.get("lr_end_frac") is not None else ""
    gae_h = int(round(1.0 / max(1e-6, 1.0 - pp["gamma"] * pp["gae_lambda"])))
    return (
        f"wejście={sig} | aktor={_desc_net(cfg['actor'])} | krytyk={_desc_net(cfg['critic'])} | "
        f"konta={pp['num_envs']} rollout={pp['rollout_len']}m paczka={pp['minibatch']} epoki={pp['ppo_epochs']} | "
        f"horyzont_oceny~{gae_h}m (γ={pp['gamma']:.4f}, λ={pp['gae_lambda']:.3f}) | "
        f"krok_uczenia={pp['lr_actor']:.1e}/{pp['lr_critic']:.1e}{lr_tag} entropia={ent} | {pr}"
    )


def default_startup_baselines(space_cfg: dict | None = None) -> list[tuple[str, dict[str, Any], dict]]:
    """Clean, diverse startup anchor configurations (one per architecture family on 140-dim `all`, led by Pilot v7's
    3/3-admissible `Conv W=32 d=128`; plus an extra `summary12` anchor only when `summary12` is enabled in `space_cfg`).
    Defined as exact Optuna parameter dicts so TPE learns from every anchor seamlessly."""
    sc = space_cfg or {}
    astyle = str(sc.get("action_style", "target_side"))
    common_ppo: dict[str, Any] = {
        "prior_lev_decay": 0.7,
        "rollout_len": 240,
        "num_envs": 128,
        "minibatch": 2048,
        "ppo_epochs": 4,
        "one_minus_gamma": 0.0003,      # gamma = 0.9997 (~55h)
        "one_minus_gae_lambda": 0.01,   # lam   = 0.990 (~97m memory)
        "clip_epsilon": 0.2,
        "entropy_coef": 0.025,
        "critic_coef": 1.0,
        "lr_actor": 3e-4,
        "lr_critic_ratio": 1.5,
        "lr_anneal": True,
        "weight_decay": 0.0,
    }
    if astyle == "impulse":
        common_ppo["prior_noop_bias"] = 2.2

    raw_anchors: list[tuple[str, dict[str, Any]]] = [
        # Anchor 0: exact Pilot v7 3/3-admissible Conv W=32 d=128 (all 140 features, ent=0.04->0)
        ("anchor_conv_w32_sig140", {
            **common_ppo,
            "entropy_coef": 0.04,
            "lr_critic_ratio": 1.6667,
            "signal_slice": "all",
            "actor_family": "conv", "actor_head_hidden": 128,
            "actor_seq_w": 32, "actor_d": 128, "actor_blocks": 1, "actor_readout": "last", "actor_conv_k": 5,
            "critic_family": "conv", "critic_head_hidden": 128,
            "critic_seq_w": 32, "critic_d": 128, "critic_blocks": 1, "critic_readout": "last", "critic_conv_k": 5,
        }),
        # Anchor 1: LRU long-horizon (W=64/96, H=480, gamma=0.9998, lam=0.995)
        ("anchor_lru_w64_sig140", {
            **common_ppo,
            "one_minus_gamma": 0.0002, "one_minus_gae_lambda": 0.005, "rollout_len": 480, "num_envs": 128,
            "signal_slice": "all",
            "actor_family": "lru", "actor_head_hidden": 128,
            "actor_seq_w": 64, "actor_d": 128, "actor_blocks": 1, "actor_readout": "last", "actor_lru_rmin": 0.95,
            "critic_family": "lru", "critic_head_hidden": 128,
            "critic_seq_w": 96, "critic_d": 128, "critic_blocks": 1, "critic_readout": "last", "critic_lru_rmin": 0.95,
        }),
        # Anchor 2: RoPE Attention (W=48 non-power-of-2 window, attention readout)
        ("anchor_attn_w48_sig140", {
            **common_ppo,
            "signal_slice": "all",
            "actor_family": "attn", "actor_head_hidden": 128,
            "actor_seq_w": 48, "actor_d": 128, "actor_blocks": 1, "actor_readout": "attn", "actor_attn_heads": 4,
            "critic_family": "attn", "critic_head_hidden": 128,
            "critic_seq_w": 48, "critic_d": 128, "critic_blocks": 1, "critic_readout": "attn", "critic_attn_heads": 4,
        }),
        # Anchor 3: Fast flat MLP (actor W=8, critic W=12)
        ("anchor_mlp_w8_sig140", {
            **common_ppo,
            "signal_slice": "all",
            "actor_family": "mlp", "actor_head_hidden": 128,
            "actor_mlp_w_all": 8, "actor_mlp_layers": 2,
            "critic_family": "mlp", "critic_head_hidden": 128,
            "critic_mlp_w_all": 12, "critic_mlp_layers": 2,
        }),
        # Anchor 4: GRU (W=32/64, calmer ent=0.02->0)
        ("anchor_gru_w32_sig140", {
            **common_ppo,
            "entropy_coef": 0.02,
            "signal_slice": "all",
            "actor_family": "gru", "actor_head_hidden": 128,
            "actor_seq_w": 32, "actor_d": 128, "actor_blocks": 1, "actor_readout": "last",
            "critic_family": "gru", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 128, "critic_blocks": 1, "critic_readout": "last",
        }),
        # Optional legacy summary12 anchor (included only when summary12 is in allowed signal_slices)
        ("anchor_gru_w32_sig12", {
            **common_ppo,
            "entropy_coef": 0.005,
            "signal_slice": "summary12",
            "actor_family": "gru", "actor_head_hidden": 128,
            "actor_seq_w": 32, "actor_d": 96, "actor_blocks": 1, "actor_readout": "last",
            "critic_family": "gru", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 96, "critic_blocks": 1, "critic_readout": "last",
        }),
    ]

    allowed_slices = set(sc.get("signal_slices", SIGNAL_SLICES))
    allowed_fams = set(sc.get("families", FAMILIES))
    out = []
    for tag, params in raw_anchors:
        if params["signal_slice"] not in allowed_slices:
            continue
        if params["actor_family"] not in allowed_fams or params["critic_family"] not in allowed_fams:
            continue
        cfg, _ = materialize(params, space_cfg)
        out.append((tag, params, cfg))
    return out
