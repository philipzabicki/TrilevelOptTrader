"""Search space of the PPO study (configs/rl_ppo_study_v1.json): one definition used by the startup sampler, by the
conditional TPE and by the plan description.

`suggest(trial)` asks every parameter through the Optuna trial API (conditional parameters only when their condition
holds) and returns the canonical configuration {"actor": net spec, "critic": net spec, "ppo": {...}}. The startup
configurations are drawn with the same function on an in-memory study with optuna.samplers.RandomSampler (independent
draws from exactly these distributions), the family pair fixed by enqueueing it.
"""
from __future__ import annotations

import math

FAMILIES = ("mlp", "gru", "tcn", "transformer")
ACTS = ("tanh", "relu", "silu", "gelu")
NUM_ENVS = (128, 256, 512, 1024, 2048)
ROLLOUT = (16, 32, 60, 120, 240)
MINIBATCH = (512, 1024, 2048, 4096, 8192)
ADV_NORM = ("none", "rollout", "minibatch", "both")
CRITIC_LOSS = ("smooth_l1", "l2", "l1")
GRU_HIDDEN = (16, 32, 64, 96, 128, 192)
TCN_CHANNELS = (8, 16, 32, 48, 64, 96)
TCN_KERNEL = (2, 3, 5, 7)
TF_WIDTH = (32, 64, 96, 128, 192)
TF_HEADS = (2, 4, 8)
TF_FFN = (2, 4)


def describe() -> dict:
    """Human-readable space and sampling (written into plan.json)."""
    net = {
        "family": {"type": "categorical", "choices": list(FAMILIES), "sampled_by": "actor and critic separately"},
        "window": {"type": "int", "low": 1, "high": 120, "log": True, "unit": "minutes of t136 signals"},
        "mlp": {"layers": {"type": "int", "low": 1, "high": 3},
                "units_per_layer": {"type": "int", "low": 16, "high": 256, "log": True, "per_layer": True},
                "act": {"type": "categorical", "choices": list(ACTS), "shared_by_the_layers": True}},
        "gru": {"layers": {"type": "int", "low": 1, "high": 2}, "hidden": {"type": "categorical", "choices": list(GRU_HIDDEN)}},
        "tcn": {"blocks": {"type": "int", "low": 1, "high": 3}, "channels": {"type": "categorical", "choices": list(TCN_CHANNELS)},
                "kernel": {"type": "categorical", "choices": list(TCN_KERNEL)}},
        "transformer": {"blocks": {"type": "int", "low": 1, "high": 2}, "width": {"type": "categorical", "choices": list(TF_WIDTH)},
                        "heads": {"type": "categorical", "choices": list(TF_HEADS),
                                  "compatible": "every width is divisible by every head count"},
                        "ffn": {"type": "categorical", "choices": list(TF_FFN), "meaning": "x model width"}},
        "head_of_gru_tcn_transformer": {"layers": {"type": "int", "low": 0, "high": 1},
                                        "units": {"type": "int", "low": 16, "high": 256, "log": True, "if": "layers = 1"},
                                        "act": {"type": "categorical", "choices": list(ACTS), "if": "layers = 1"}},
    }
    ppo = {
        "lr_actor": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "lr_critic": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "gamma": {"type": "float", "via": "1 - gamma", "low": 1e-4, "high": 1e-2, "log": True, "range": [0.99, 0.9999]},
        "gae_lambda": {"type": "float", "low": 0.85, "high": 1.0, "log": False},
        "entropy_coef": {"switch": {"type": "categorical", "choices": [False, True], "False": 0.0},
                         "value": {"type": "float", "low": 1e-4, "high": 3e-2, "log": True, "if": "switch"}},
        "clip_epsilon": {"type": "float", "low": 0.05, "high": 0.30, "log": False},
        "critic_loss": {"type": "categorical", "choices": list(CRITIC_LOSS)},
        "critic_coef": {"type": "float", "low": 0.1, "high": 2.0, "log": True},
        "value_clip": {"switch": {"type": "categorical", "choices": [False, True], "False": "off"},
                       "value": {"type": "float", "low": 0.05, "high": 2.0, "log": True, "unit": "USDC", "if": "switch"}},
        "num_envs": {"type": "categorical", "choices": list(NUM_ENVS)},
        "rollout_len": {"type": "categorical", "choices": list(ROLLOUT)},
        "ppo_epochs": {"type": "int", "low": 1, "high": 8},
        "minibatch": {"type": "categorical", "choices": list(MINIBATCH),
                      "effective": "min(minibatch, samples of the rollout); the last minibatch of an epoch takes the rest"},
        "adv_norm": {"type": "categorical", "choices": list(ADV_NORM),
                     "meaning": "none / once over the rollout / in every minibatch / both (the earlier pilots: both)"},
        "grad_clip": {"switch": {"type": "categorical", "choices": [False, True], "False": "off"},
                      "value": {"type": "float", "low": 0.25, "high": 5.0, "log": True, "if": "switch",
                                "meaning": "global norm over actor + critic parameters"}},
        "weight_decay": {"switch": {"type": "categorical", "choices": [False, True], "False": 0.0},
                         "value": {"type": "float", "low": 1e-6, "high": 1e-2, "log": True, "if": "switch"}},
        "optimizer": {"type": "categorical", "choices": ["adam", "adamw"], "if": "weight_decay > 0",
                      "else": "adam (identical to AdamW at weight decay 0)"},
        "beta1": {"type": "float", "low": 0.80, "high": 0.95, "log": False},
        "beta2": {"type": "float", "via": "1 - beta2", "low": 1e-4, "high": 5e-2, "log": True, "range": [0.95, 0.9999]},
        "adam_eps": {"type": "float", "low": 1e-8, "high": 1e-5, "log": True},
    }
    return {"network": net, "ppo": ppo,
            "conditional_parameters": "asked only when their condition holds (Optuna define-by-run); TPE "
                                      "multivariate, group=True"}


def _net(trial, role: str) -> dict:
    fam = trial.suggest_categorical(f"{role}_family", FAMILIES)
    s = {"family": fam, "window": trial.suggest_int(f"{role}_window", 1, 120, log=True)}
    if fam == "mlp":
        n = trial.suggest_int(f"{role}_mlp_layers", 1, 3)
        s["units"] = [trial.suggest_int(f"{role}_mlp_units{i}", 16, 256, log=True) for i in range(n)]
        s["act"] = trial.suggest_categorical(f"{role}_mlp_act", ACTS)
        return s
    if fam == "gru":
        s["layers"] = trial.suggest_int(f"{role}_gru_layers", 1, 2)
        s["hidden"] = trial.suggest_categorical(f"{role}_gru_hidden", GRU_HIDDEN)
    elif fam == "tcn":
        s["blocks"] = trial.suggest_int(f"{role}_tcn_blocks", 1, 3)
        s["channels"] = trial.suggest_categorical(f"{role}_tcn_channels", TCN_CHANNELS)
        s["kernel"] = trial.suggest_categorical(f"{role}_tcn_kernel", TCN_KERNEL)
    else:
        s["blocks"] = trial.suggest_int(f"{role}_tf_blocks", 1, 2)
        s["width"] = trial.suggest_categorical(f"{role}_tf_width", TF_WIDTH)
        s["heads"] = trial.suggest_categorical(f"{role}_tf_heads", TF_HEADS)
        s["ffn"] = trial.suggest_categorical(f"{role}_tf_ffn", TF_FFN)
        if s["width"] % s["heads"]:
            raise ValueError("width not divisible by heads")
    s["head_layers"] = trial.suggest_int(f"{role}_head_layers", 0, 1)
    if s["head_layers"] == 1:
        s["head_units"] = trial.suggest_int(f"{role}_head_units", 16, 256, log=True)
        s["head_act"] = trial.suggest_categorical(f"{role}_head_act", ACTS)
    return s


def suggest(trial) -> dict:
    actor, critic = _net(trial, "actor"), _net(trial, "critic")
    return {"actor": actor, "critic": critic, "ppo": suggest_ppo(trial)}


def suggest_ppo(trial) -> dict:
    """PPO part of the space (also used alone by the n155 study, whose networks are fixed)."""
    p = {"lr_actor": trial.suggest_float("lr_actor", 1e-5, 1e-3, log=True),
         "lr_critic": trial.suggest_float("lr_critic", 1e-5, 1e-3, log=True)}
    omg = trial.suggest_float("one_minus_gamma", 1e-4, 1e-2, log=True)
    p["gamma"] = 1.0 - omg
    p["gae_lambda"] = trial.suggest_float("gae_lambda", 0.85, 1.0)
    p["entropy_coef"] = trial.suggest_float("entropy_coef", 1e-4, 3e-2, log=True) \
        if trial.suggest_categorical("entropy_on", (False, True)) else 0.0
    p["clip_epsilon"] = trial.suggest_float("clip_epsilon", 0.05, 0.30)
    p["critic_loss"] = trial.suggest_categorical("critic_loss", CRITIC_LOSS)
    p["critic_coef"] = trial.suggest_float("critic_coef", 0.1, 2.0, log=True)
    p["value_clip"] = trial.suggest_float("value_clip", 0.05, 2.0, log=True) \
        if trial.suggest_categorical("value_clip_on", (False, True)) else None
    p["num_envs"] = trial.suggest_categorical("num_envs", NUM_ENVS)
    p["rollout_len"] = trial.suggest_categorical("rollout_len", ROLLOUT)
    p["ppo_epochs"] = trial.suggest_int("ppo_epochs", 1, 8)
    p["minibatch"] = trial.suggest_categorical("minibatch", MINIBATCH)
    p["adv_norm"] = trial.suggest_categorical("adv_norm", ADV_NORM)
    p["grad_clip"] = trial.suggest_float("grad_clip", 0.25, 5.0, log=True) \
        if trial.suggest_categorical("grad_clip_on", (False, True)) else None
    if trial.suggest_categorical("wd_on", (False, True)):
        p["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        p["optimizer"] = trial.suggest_categorical("optimizer", ("adam", "adamw"))
    else:
        p["weight_decay"] = 0.0
        p["optimizer"] = "adam"
    p["beta1"] = trial.suggest_float("beta1", 0.80, 0.95)
    p["beta2"] = 1.0 - trial.suggest_float("one_minus_beta2", 1e-4, 5e-2, log=True)
    p["adam_eps"] = trial.suggest_float("adam_eps", 1e-8, 1e-5, log=True)
    return p


def startup(n_per_pair: int = 2, seed: int = 37) -> list[dict]:
    """2 configurations per ordered (actor family, critic family) pair = 32; order: first draw of the 16 pairs
    (actor family outer, critic family inner), then the second draw. Returns [{"pair", "draw", "params", "config"}]."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed), direction="maximize")
    out = []
    for draw in range(n_per_pair):
        for fa in FAMILIES:
            for fc in FAMILIES:
                st.enqueue_trial({"actor_family": fa, "critic_family": fc})
                t = st.ask()
                cfgd = suggest(t)
                out.append({"pair": [fa, fc], "draw": draw, "params": dict(t.params), "config": cfgd})
                st.tell(t, 0.0)
    return out


def net_size(spec: dict, F: int = 87, out: int = 1) -> int:
    """Parameter count of a network spec (without building it)."""
    import torch
    from .ppo_nets import Net, _Holder
    with torch.device("meta"):
        n = Net(spec, F, [out], _Holder(None))
    return sum(p.numel() for p in n.parameters())


def canon(cfg: dict) -> str:
    """Comparable string of a configuration (floats rounded to 12 significant digits) for the uniqueness check."""
    import json

    def r(x):
        if isinstance(x, float):
            return float(f"{x:.12g}")
        if isinstance(x, dict):
            return {k: r(v) for k, v in sorted(x.items())}
        if isinstance(x, list):
            return [r(v) for v in x]
        return x
    return json.dumps(r(cfg), sort_keys=True)


def log_mid(lo: float, hi: float) -> float:
    return math.exp((math.log(lo) + math.log(hi)) / 2)
