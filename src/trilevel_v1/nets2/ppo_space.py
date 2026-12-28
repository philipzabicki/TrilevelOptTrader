"""Stage-3 PPO joint search space: independent actor & critic architectures/windows over frozen Stage-2
encoder outputs (`LRU+Conv`) plus full PPO hyperparameters (gamma, gae_lambda, rollout_len, batch, LR,
entropy + annealing, step-0 actor bias prior).

Every architecture family uses exact `nets2.blocks.mixer` specs and fits cleanly on a local 8 GB RTX 4060
with E=3 parallel seeds:
  * mlp  : FlatWindowPolicyNet over flattened window W x F + 24 account fields (W in 1..32; capped at 16 for F=140);
  * gru  : PolicyNet with 1-2 cuDNN GRU blocks over W in 4..128 (runs eager, fastest sequence model);
  * conv : PolicyNet with 1-2 ConvNeXt-1D blocks (causal dilated depthwise conv + SwiGLU FFN) over W in 4..128;
  * lru  : PolicyNet with 1-2 parallel-scan LRU blocks over W in 4..128;
  * attn : PolicyNet with 1-2 causal RoPE Transformer blocks over W in 4..128 (auto-patched for W >= 32 so T <= 32).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import optuna

VERSION = "nets2_ppo_space-1.1"
FAMILIES = ("mlp", "gru", "conv", "lru", "attn")
SIGNAL_SLICES = ("summary12", "all")
ACTS = ("SiLU", "GELU", "ReLU")
WIDTHS = (64, 96, 128, 192)
HEAD_HIDDENS = (64, 128, 192)
WINDOWS_SEQ = (4, 8, 16, 32, 64, 128)
WINDOWS_MLP_12 = (1, 4, 8, 16, 32)
WINDOWS_MLP_140 = (1, 4, 8, 16)
NUM_ENVS_CHOICES = (128, 256, 512)
ROLLOUT_CHOICES = (60, 120, 240, 480)
MINIBATCH_CHOICES = (1024, 2048, 4096)


def _suggest_net(trial: optuna.Trial, role: str, signal_slice: str,
                 families: tuple[str, ...] = FAMILIES) -> dict:
    """Suggest an independent actor or critic network specification over the frozen signal table."""
    fam = str(trial.suggest_categorical(f"{role}_family", list(families)))
    head_act = str(trial.suggest_categorical(f"{role}_act", list(ACTS)))
    head_hidden = int(trial.suggest_categorical(f"{role}_head_hidden", list(HEAD_HIDDENS)))

    if fam == "mlp":
        w_choices = list(WINDOWS_MLP_12 if signal_slice == "summary12" else WINDOWS_MLP_140)
        W = int(trial.suggest_categorical(f"{role}_mlp_w_{signal_slice}", w_choices))
        layers = int(trial.suggest_categorical(f"{role}_mlp_layers", [1, 2]))
        return {
            "kind": "flat_mlp",
            "family": "mlp",
            "window": W,
            "head_hidden": head_hidden,
            "head_layers": layers,
            "head_act": head_act,
        }

    W = int(trial.suggest_categorical(f"{role}_seq_w", list(WINDOWS_SEQ)))
    d = int(trial.suggest_categorical(f"{role}_d", list(WIDTHS)))
    n_blocks = int(trial.suggest_categorical(f"{role}_blocks", [1, 2]))
    readout = str(trial.suggest_categorical(f"{role}_readout", ["last", "attn"]))
    norm = str(trial.suggest_categorical(f"{role}_norm", ["ln", "rms"]))
    d_z = int(min(128, d))

    # Lossless patching rule (p < 16 concatenates every minute lossless via Linear(p*F, d)) keeps sequence
    # length T <= 16 across ALL 4 sequence families (GRU/Conv/LRU/Attn) -> 4-8x faster updates & <=3 GB VRAM!
    if W == 32:
        patch = int(trial.suggest_categorical(f"{role}_patch_32", [2, 4]))
        stem = {"kind": "patch", "patch": patch, "pos": "none"}
    elif W == 64:
        patch = int(trial.suggest_categorical(f"{role}_patch_64", [4, 8]))
        stem = {"kind": "patch", "patch": patch, "pos": "none"}
    elif W == 128:
        stem = {"kind": "patch", "patch": 8, "pos": "none"}
    else:
        stem = {"kind": "minute", "pos": "none"}

    blocks = []
    if fam == "gru":
        ffn_mult = float(trial.suggest_categorical(f"{role}_gru_ffn", [0.0, 2.0]))
        ffn = {"kind": "none"} if ffn_mult == 0.0 else {"kind": "swiglu", "mult": ffn_mult}
        for _ in range(n_blocks):
            blocks.append({"mixers": [{"type": "gru"}], "ffn": dict(ffn)})
    elif fam == "conv":
        k = int(trial.suggest_categorical(f"{role}_conv_k", [3, 5, 7]))
        ffn_mult = float(trial.suggest_categorical(f"{role}_conv_ffn", [1.5, 2.0]))
        for i in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "conv", "kernel": k, "dilation": 2 ** i}],
                "ffn": {"kind": "swiglu", "mult": ffn_mult},
            })
    elif fam == "lru":
        state = int(trial.suggest_categorical(f"{role}_lru_state", [64, 128]))
        r_min = float(trial.suggest_categorical(f"{role}_lru_rmin", [0.8, 0.9, 0.96]))
        max_phase = float(trial.suggest_categorical(f"{role}_lru_phase", [round(math.pi / 10, 4), round(2 * math.pi, 4)]))
        ffn_mult = float(trial.suggest_categorical(f"{role}_lru_ffn", [0.0, 2.0]))
        ffn = {"kind": "none"} if ffn_mult == 0.0 else {"kind": "swiglu", "mult": ffn_mult}
        for _ in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "lru", "state": state, "r_min": r_min, "max_phase": max_phase}],
                "ffn": dict(ffn),
            })
    elif fam == "attn":
        heads = int(trial.suggest_categorical(f"{role}_attn_heads", [2, 4]))
        ffn_mult = float(trial.suggest_categorical(f"{role}_attn_ffn", [1.5, 2.0]))
        for _ in range(n_blocks):
            blocks.append({
                "mixers": [{"type": "attn", "heads": heads, "causal": True}],
                "ffn": {"kind": "swiglu", "mult": ffn_mult},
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

    signal_slice = str(trial.suggest_categorical("signal_slice", list(slices)))
    actor = _suggest_net(trial, "actor", signal_slice, families)
    critic = _suggest_net(trial, "critic", signal_slice, families)

    # Step-0 actor output prior (all 1..40x and SL/TP remain 100% reachable & trainable)
    use_prior = bool(trial.suggest_categorical("use_actor_prior", [True, False]))
    if use_prior:
        actor_init = {
            "weight_scale": float(trial.suggest_categorical("prior_w_scale", [0.05, 0.1, 0.25])),
            "noop_bias": round(float(trial.suggest_float("prior_noop_bias", 0.5, 3.0)), 3),
            "lev_decay": round(float(trial.suggest_float("prior_lev_decay", 0.2, 1.0)), 3),
            "tpsl_keep_bias": round(float(trial.suggest_float("prior_tpsl_keep", 1.0, 3.0)), 3),
        }
        actor["init_prior"] = actor_init
    else:
        actor_init = None

    # PPO hyperparameters — wide, principled ranges for 1-minute continuous trading over 14-day episodes
    num_envs = int(trial.suggest_categorical("num_envs", list(NUM_ENVS_CHOICES)))
    rollout_len = int(trial.suggest_categorical("rollout_len", list(ROLLOUT_CHOICES)))
    # Keep rollout batch B * H <= 131_072 so updates happen often enough inside the budget
    while num_envs * rollout_len > 131_072 and rollout_len > 60:
        rollout_len //= 2
    minibatch = int(trial.suggest_categorical("minibatch", list(MINIBATCH_CHOICES)))
    minibatch = min(minibatch, num_envs * rollout_len)
    ppo_epochs = int(trial.suggest_categorical("ppo_epochs", [2, 3, 4, 6]))

    # Discount & GAE lambda sampled on log(1 - x) scale so 0.99..0.9998 and 0.90..0.997 are cleanly resolved!
    one_minus_gamma = float(trial.suggest_float("one_minus_gamma", 2e-4, 1e-2, log=True))
    gamma = round(1.0 - one_minus_gamma, 6)
    one_minus_lam = float(trial.suggest_float("one_minus_gae_lambda", 3e-3, 0.15, log=True))
    gae_lambda = round(1.0 - one_minus_lam, 5)

    clip_epsilon = round(float(trial.suggest_float("clip_epsilon", 0.1, 0.3)), 3)
    ent_on = bool(trial.suggest_categorical("entropy_on", [True, False]))
    if ent_on:
        entropy_coef = float(trial.suggest_float("entropy_coef", 5e-4, 2e-2, log=True))
        anneal = bool(trial.suggest_categorical("entropy_anneal", [True, False]))
        entropy_coef_end = 0.0 if anneal else None
    else:
        entropy_coef = 0.0
        entropy_coef_end = None

    critic_loss = str(trial.suggest_categorical("critic_loss", ["smooth_l1", "l2"]))
    critic_coef = round(float(trial.suggest_float("critic_coef", 0.25, 2.0, log=True)), 3)
    adv_norm = str(trial.suggest_categorical("adv_norm", ["both", "minibatch", "rollout"]))
    grad_clip = float(trial.suggest_categorical("grad_clip", [0.5, 1.0, 2.0]))
    lr_actor = float(trial.suggest_float("lr_actor", 3e-5, 1e-3, log=True))
    lr_ratio = float(trial.suggest_float("lr_critic_ratio", 0.5, 3.0, log=True))
    lr_critic = float(min(3e-3, max(3e-5, lr_actor * lr_ratio)))
    use_wd = bool(trial.suggest_categorical("use_weight_decay", [False, True]))
    if use_wd:
        optimizer = "adamw"
        weight_decay = float(trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True))
    else:
        optimizer = "adam"
        weight_decay = 0.0

    ppo = {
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
        "critic_loss": critic_loss,
        "critic_coef": critic_coef,
        "value_clip": None,
        "adv_norm": adv_norm,
        "grad_clip": grad_clip,
        "optimizer": optimizer,
        "lr_actor": lr_actor,
        "lr_critic": lr_critic,
        "weight_decay": weight_decay,
        "beta1": 0.9,
        "beta2": 0.999,
        "adam_eps": 1e-8,
        "reward": "log_growth_open_free_no_funding",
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
    pr = (
        f"spokojny start(noop={cfg['actor_init']['noop_bias']:.1f}, dźw={cfg['actor_init']['lev_decay']:.1f})"
        if cfg.get("actor_init") else "start surowy"
    )
    gae_h = int(round(1.0 / max(1e-6, 1.0 - pp["gamma"] * pp["gae_lambda"])))
    return (
        f"wejście={sig} | aktor={_desc_net(cfg['actor'])} | krytyk={_desc_net(cfg['critic'])} | "
        f"konta={pp['num_envs']} rollout={pp['rollout_len']}m paczka={pp['minibatch']} epoki={pp['ppo_epochs']} | "
        f"horyzont_oceny~{gae_h}m (γ={pp['gamma']:.4f}, λ={pp['gae_lambda']:.3f}) | "
        f"krok_uczenia={pp['lr_actor']:.1e}/{pp['lr_critic']:.1e} entropia={ent} | {pr}"
    )


def default_startup_baselines(space_cfg: dict | None = None) -> list[tuple[str, dict[str, Any], dict]]:
    """6 clean, diverse anchor configurations (all 5 architecture families + both 12 and 140 inputs),
    defined as exact Optuna parameter dicts so TPE learns from every anchor seamlessly."""
    common_ppo = {
        "use_actor_prior": True,
        "prior_w_scale": 0.1,
        "prior_noop_bias": 2.2,
        "prior_lev_decay": 0.7,
        "prior_tpsl_keep": 2.5,
        "num_envs": 256,
        "rollout_len": 240,
        "minibatch": 2048,
        "ppo_epochs": 4,
        "one_minus_gamma": 0.0007,      # gamma = 0.9993
        "one_minus_gae_lambda": 0.015,  # lam   = 0.985 (~64m memory)
        "clip_epsilon": 0.2,
        "entropy_on": True,
        "entropy_coef": 0.004,
        "entropy_anneal": True,
        "critic_loss": "smooth_l1",
        "critic_coef": 1.0,
        "adv_norm": "both",
        "grad_clip": 1.0,
        "lr_actor": 3e-4,
        "lr_critic_ratio": 1.0,
        "use_weight_decay": False,
    }

    raw_anchors: list[tuple[str, dict[str, Any]]] = [
        ("anchor_gru_w32_sig12", {
            **common_ppo,
            "signal_slice": "summary12",
            "actor_family": "gru", "actor_act": "SiLU", "actor_head_hidden": 128,
            "actor_seq_w": 32, "actor_d": 96, "actor_blocks": 1, "actor_readout": "last", "actor_norm": "ln",
            "actor_patch_32": 2, "actor_gru_ffn": 0.0,
            "critic_family": "gru", "critic_act": "SiLU", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 96, "critic_blocks": 1, "critic_readout": "last", "critic_norm": "ln",
            "critic_patch_64": 4, "critic_gru_ffn": 0.0,
        }),
        ("anchor_gru_w32_sig140", {
            **common_ppo,
            "signal_slice": "all",
            "actor_family": "gru", "actor_act": "SiLU", "actor_head_hidden": 128,
            "actor_seq_w": 32, "actor_d": 128, "actor_blocks": 1, "actor_readout": "last", "actor_norm": "ln",
            "actor_patch_32": 2, "actor_gru_ffn": 0.0,
            "critic_family": "gru", "critic_act": "SiLU", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 128, "critic_blocks": 1, "critic_readout": "last", "critic_norm": "ln",
            "critic_patch_64": 4, "critic_gru_ffn": 0.0,
        }),
        ("anchor_conv_w64_sig12", {
            **common_ppo,
            "one_minus_gamma": 0.001, "one_minus_gae_lambda": 0.02,
            "signal_slice": "summary12",
            "actor_family": "conv", "actor_act": "SiLU", "actor_head_hidden": 128,
            "actor_seq_w": 64, "actor_d": 96, "actor_blocks": 2, "actor_readout": "last", "actor_norm": "ln",
            "actor_patch_64": 4, "actor_conv_k": 5, "actor_conv_ffn": 2.0,
            "critic_family": "conv", "critic_act": "SiLU", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 96, "critic_blocks": 1, "critic_readout": "last", "critic_norm": "ln",
            "critic_patch_64": 4, "critic_conv_k": 5, "critic_conv_ffn": 2.0,
        }),
        ("anchor_lru_w64_sig12", {
            **common_ppo,
            "one_minus_gamma": 0.0005, "one_minus_gae_lambda": 0.01,
            "signal_slice": "summary12",
            "actor_family": "lru", "actor_act": "SiLU", "actor_head_hidden": 128,
            "actor_seq_w": 64, "actor_d": 96, "actor_blocks": 1, "actor_readout": "last", "actor_norm": "ln",
            "actor_patch_64": 4, "actor_lru_state": 64, "actor_lru_rmin": 0.9,
            "actor_lru_phase": round(math.pi / 10, 4), "actor_lru_ffn": 2.0,
            "critic_family": "lru", "critic_act": "SiLU", "critic_head_hidden": 128,
            "critic_seq_w": 128, "critic_d": 96, "critic_blocks": 1, "critic_readout": "last", "critic_norm": "ln",
            "critic_lru_state": 64, "critic_lru_rmin": 0.9,
            "critic_lru_phase": round(math.pi / 10, 4), "critic_lru_ffn": 2.0,
        }),
        ("anchor_attn_w64_sig12", {
            **common_ppo,
            "one_minus_gamma": 0.001, "one_minus_gae_lambda": 0.02,
            "signal_slice": "summary12",
            "actor_family": "attn", "actor_act": "GELU", "actor_head_hidden": 128,
            "actor_seq_w": 64, "actor_d": 96, "actor_blocks": 1, "actor_readout": "last", "actor_norm": "rms",
            "actor_patch_64": 4, "actor_attn_heads": 4, "actor_attn_ffn": 2.0,
            "critic_family": "attn", "critic_act": "GELU", "critic_head_hidden": 128,
            "critic_seq_w": 64, "critic_d": 96, "critic_blocks": 1, "critic_readout": "last", "critic_norm": "rms",
            "critic_patch_64": 4, "critic_attn_heads": 4, "critic_attn_ffn": 2.0,
        }),
        ("anchor_mlp_w16_sig12", {
            **common_ppo,
            "one_minus_gamma": 0.001, "one_minus_gae_lambda": 0.02,
            "signal_slice": "summary12",
            "actor_family": "mlp", "actor_act": "SiLU", "actor_head_hidden": 128,
            "actor_mlp_w_summary12": 16, "actor_mlp_layers": 2,
            "critic_family": "mlp", "critic_act": "SiLU", "critic_head_hidden": 128,
            "critic_mlp_w_summary12": 32, "critic_mlp_layers": 2,
        }),
    ]

    sc = space_cfg or {}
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
