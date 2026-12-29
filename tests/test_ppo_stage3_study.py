"""Tests for the unified Stage-3 PPO study stack (`FlatWindowPolicyNet`, `ppo_space`, `ppo_study`)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

from trilevel_v1.extopt import common as C
from trilevel_v1.nets2 import ens as EN, model as MOD, ppo as PPO, ppo_space as PSP, ppo_study as PS
from trilevel_v1.rl import cont_action as CA, ppo_n155 as PN155


def _sp():
    return CA.spec(PN155.env_cfg())


def test_flat_window_policy_member_independence_and_prior():
    sp = _sp()
    out_dim = sum(CA.sizes(sp))
    net = MOD.build_flat_window_policy(12, 8, [10, 11, 12], PPO.ACCOUNT_DIM, 64, out_dim, "SiLU", device="cpu", layers=2)
    prior = {"weight_scale": 0.1, "noop_bias": 2.4, "lev_decay": 0.7, "tpsl_keep_bias": 2.5}
    MOD.apply_actor_init_prior(net, sp, prior)

    x = torch.randn(3, 4, 8, 12)
    acc = torch.randn(3, 4, PPO.ACCOUNT_DIM)
    y = net(x, acc)
    assert y.shape == (3, 4, out_dim)
    assert torch.isfinite(y).all()

    # Check step-0 prior effect on NOOP and 1x vs 40x leverage logits
    sz = CA.sizes(sp)
    order_logits = y[..., :sz[0]].detach()
    lev_logits = y[..., sz[0]:sz[0] + sz[1]].detach()
    assert float(order_logits[..., 0].mean()) > float(order_logits[..., 2].mean()) + 1.5
    assert float(lev_logits[..., 0].mean()) > float(lev_logits[..., -1].mean()) + 15.0

    # Check member independence: perturbing member 1 input cannot change member 0 or 2 output
    x2 = x.clone()
    x2[1] = torch.randn_like(x2[1]) * 5.0
    y2 = net(x2, acc)
    assert torch.allclose(y[0], y2[0], atol=0.0)
    assert torch.allclose(y[2], y2[2], atol=0.0)
    assert not torch.allclose(y[1], y2[1])

    # Check stack_members round-trip parity
    states = [EN.member_state(net, e) for e in range(3)]
    spec = {"kind": "flat_mlp", "family": "mlp", "window": 8, "head_hidden": 64, "head_layers": 2, "head_act": "SiLU"}
    rebuilt = PPO.stack_members(states, spec, 12, sp, torch.device("cpu"))
    assert torch.allclose(rebuilt(x, acc), y, atol=1e-6)


def test_all_five_families_build_forward_backward_and_stack():
    sp = _sp()
    anchors = PSP.default_startup_baselines()
    fams = {cfg["actor"]["family"] for _, _, cfg in anchors}
    assert fams == set(PSP.FAMILIES)
    slices = {cfg["signal_slice"] for _, _, cfg in anchors}
    assert slices == {"summary12", "all"}

    for tag, params, cfg in anchors:
        # Round-trip materialize must match bit-for-bit
        cfg2, dists = PSP.materialize(params)
        assert PSP.config_id(cfg2) == PSP.config_id(cfg), tag
        assert len(dists) == len(params), tag

        F_ = 12 if cfg["signal_slice"] == "summary12" else 140
        actor, critic = PPO.build(cfg, F_, [90, 91, 92], sp, torch.device("cpu"))
        assert actor.L == cfg["actor"]["window"], tag
        assert critic.L == cfg["critic"]["window"], tag

        # _should_compile_policy must disable compile for GRU only
        is_gru_a = cfg["actor"]["family"] == "gru"
        assert PPO._should_compile_policy(cfg["actor"]) == (not is_gru_a), tag

        xa = torch.randn(3, 5, actor.L, F_)
        xc = torch.randn(3, 5, critic.L, F_)
        acc = torch.randn(3, 5, PPO.ACCOUNT_DIM)
        ya = actor(xa, acc)
        yc = critic(xc, acc)
        astyle = cfg["ppo"].get("action_style", "impulse")
        assert ya.shape == (3, 5, sum(CA.sizes(sp, action_style=astyle))), tag
        assert yc.shape == (3, 5, 1), tag
        assert torch.isfinite(ya).all() and torch.isfinite(yc).all(), tag

        # Verify backward gradients are finite on all parameters
        (ya.mean() + yc.mean()).backward()
        for p in list(actor.parameters()) + list(critic.parameters()):
            assert p.grad is not None and torch.isfinite(p.grad).all(), tag

        # Verify stack_members reproduces actor outputs exactly
        st = [EN.member_state(actor, e) for e in range(3)]
        actor_re = PPO.stack_members(st, cfg["actor"], F_, sp, torch.device("cpu"), action_style=astyle)
        with torch.no_grad():
            assert torch.allclose(actor_re(xa, acc), ya.detach(), atol=1e-5), tag


def test_ppo_space_random_and_tpe_proposals_60_trials():
    sp = _sp()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=20, multivariate=True, group=True),
    )
    seen_fams = set()
    seen_rollouts = set()
    for i in range(60):
        t = study.ask()
        cfg = PSP.suggest(t)
        pp = cfg["ppo"]
        seen_fams.add(cfg["actor"]["family"])
        seen_rollouts.add(pp["rollout_len"])
        assert pp["num_envs"] * pp["rollout_len"] <= PSP.MAX_ROLLOUT_BATCH
        assert 0.9980 <= pp["gamma"] <= 0.9999
        assert 0.950 <= pp["gae_lambda"] <= 0.999
        assert pp["entropy_coef_end"] == 0.0
        assert pp["reward_scale"] == pytest.approx(100.0)
        assert pp["action_style"] == "target_side"
        desc = PSP.describe(cfg)
        assert "wejście=" in desc and "aktor=" in desc and "krytyk=" in desc

        # Verify materialize reproduces exact config
        cfg_re, _ = PSP.materialize(t.params)
        assert PSP.config_id(cfg_re) == PSP.config_id(cfg)

        # Spot-check real forward pass on first 15 diverse proposals (incl. all 5 families)
        if i < 15:
            F_ = 12 if cfg["signal_slice"] == "summary12" else 140
            actor, critic = PPO.build(cfg, F_, [1, 2], sp, torch.device("cpu"))
            xa = torch.randn(2, 2, actor.L, F_)
            xc = torch.randn(2, 2, critic.L, F_)
            acc = torch.randn(2, 2, PPO.ACCOUNT_DIM)
            assert torch.isfinite(actor(xa, acc)).all()
            assert torch.isfinite(critic(xc, acc)).all()

        study.tell(t, float(-0.2 + 0.01 * (i % 7)))

    assert seen_fams == set(PSP.FAMILIES)
    assert 720 in seen_rollouts


def test_reward_scale_tiny_gae_std_and_lr_annealing():
    # 1. Verify _gae rollout standardization with tiny log_growth scale (std ~ 2e-5 << old eps 1e-4)
    tr = object.__new__(PPO.EnsTrainer)
    tr.pp = {"gamma": 0.9997, "gae_lambda": 0.99, "adv_norm": "rollout", "lr_end_frac": 0.1}
    tr.E = 2
    tr._target_T = 1000
    tr.decisions = 0
    g = torch.Generator().manual_seed(7)
    r_raw = torch.randn(2, 4, 30, generator=g) * 1e-5
    v_raw = torch.zeros_like(r_raw)
    done = torch.zeros(2, 4, 30, dtype=torch.bool)
    b1 = {"reward": r_raw.clone(), "value": v_raw.clone(), "next_value": v_raw.clone(), "done": done, "terminated": done}
    b100 = {"reward": r_raw * 100.0, "value": v_raw.clone(), "next_value": v_raw.clone(), "done": done, "terminated": done}
    tr._gae(b1)
    tr._gae(b100)
    # Standardized advantages must have unit std (NOT crushed by 1e-4) and match between scale=1 and scale=100!
    assert torch.allclose(b1["advantage"].std(dim=(1, 2)), torch.ones(2), atol=1e-3)
    assert torch.allclose(b1["advantage"], b100["advantage"], atol=1e-5)
    # Value targets scale cleanly by 100x for smooth_l1 / Adam numerical health
    assert torch.allclose(b100["value_target"], b1["value_target"] * 100.0, atol=1e-6)

    # 2. Verify linear LR annealing multiplier 1.0 -> 0.1 across training
    assert tr._current_lr_mult() == pytest.approx(1.0)
    tr.decisions = 1000  # 500 per member = 50%
    assert tr._current_lr_mult() == pytest.approx(0.55)
    tr.decisions = 2000  # 1000 per member = 100%
    assert tr._current_lr_mult() == pytest.approx(0.1)


def test_template_config_null_guard():
    cfg_path = C.ROOT / "configs" / "ppo_stage3_study_v1.json"
    cfg = C.jread(cfg_path)
    assert cfg is not None
    # Approved study config must pass validation cleanly
    assert PS.missing_decisions(cfg) == []
    PS.validate_run_config(cfg)

    # Any undecided (null) budget field must still be rejected by the null-guard
    blank = copy.deepcopy(cfg)
    blank["study"]["n_startup"] = None
    blank["rung1"]["decisions_per_seed"] = None
    blank["rung1"]["checkpoint_step"] = None
    blank["rung2"]["decisions_per_seed"] = None
    blank["rung2"]["checkpoint_step"] = None
    blank["rules"]["fold1_min_admissible_seeds"] = None
    miss = PS.missing_decisions(blank)
    assert set(miss) == {
        "study.n_startup",
        "rung1.decisions_per_seed",
        "rung1.checkpoint_step",
        "rung2.decisions_per_seed",
        "rung2.checkpoint_step",
        "rules.fold1_min_admissible_seeds",
    }
    with pytest.raises(RuntimeError, match="undecided"):
        PS.validate_run_config(blank)


def test_thresholds_validation():
    assert PS.make_thresholds(4_096_000, 1_024_000) == [1_024_000, 2_048_000, 3_072_000, 4_096_000]
    with pytest.raises(ValueError):
        PS.make_thresholds(4_000_000, 1_000_000)  # not divisible by 512
    with pytest.raises(ValueError):
        PS.make_thresholds(3_072_000, 2_048_000)  # total not multiple of step


def test_study_fold1_pruning_promotion_and_resume(tmp_path: Path):
    base_cfg = C.jread(C.ROOT / "configs" / "ppo_stage3_study_v1.json")
    cfg = copy.deepcopy(base_cfg)
    cfg["run"] = {"root": str(tmp_path), "run_label": "synth_study"}
    cfg["study"]["total_trials"] = 10
    cfg["study"]["n_startup"] = 6
    cfg["rung1"]["decisions_per_seed"] = 2_048_000
    cfg["rung1"]["checkpoint_step"] = 1_024_000
    cfg["rung2"]["decisions_per_seed"] = 4_096_000
    cfg["rung2"]["checkpoint_step"] = 1_024_000
    cfg["rung2"]["eta"] = 3.0
    cfg["rung2"]["min_completed"] = 3
    cfg["rung2"]["max_promotions"] = 3
    cfg["rules"]["fold1_min_admissible_seeds"] = 2

    cfg_path = tmp_path / "study.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Mock Rung-1 & Rung-2 evaluators: even trials pass Fold 1 with good log_growth; odd trials fail Fold 1 -> pruned
    r2_calls = []

    def mock_r1(t: dict):
        n = t["number"]
        seeds = cfg["rung1"]["seeds"]
        if n % 2 == 1:
            # 0 admissible on Fold 1 -> PRUNED_FOLD1
            f1 = {
                "val": {str(s): None for s in seeds},
                "seed_scores": {str(s): -1.0 for s in seeds},
                "admissible_seeds": 0,
            }
            t["rung1_folds"] = {"1": f1}
            t["rung1"] = PS.aggregate_rung_metrics(t["rung1_folds"], [1], seeds, 1)
            t["state"] = "PRUNED_FOLD1"
            t["tpe_score"] = -1.0
            return
        # Pass all 3 folds with deterministic score increasing with n
        lg = 0.02 * (n + 1)
        fmap = {}
        for fid in (1, 2, 3):
            fmap[str(fid)] = {
                "val": {
                    str(s): {
                        "log_growth": lg, "pnl_usd": 1000.0 * (np.exp(lg) - 1.0),
                        "sqn": 1.2, "closes": 5, "max_drawdown": 0.05,
                        "liquidations": 0, "fees_usd": 4.0, "minutes_in_position": 5000.0,
                    }
                    for s in seeds
                },
                "seed_scores": {str(s): lg for s in seeds},
                "admissible_seeds": len(seeds),
            }
        t["rung1_folds"] = fmap
        t["rung1"] = PS.aggregate_rung_metrics(fmap, [1, 2, 3], seeds, 1)
        t["state"] = "COMPLETE_RUNG1"
        t["tpe_score"] = t["rung1"]["score"]

    def mock_r2(t: dict):
        r2_calls.append(t["name"])
        seeds = cfg["rung2"]["seeds"]
        lg = float(t["rung1"]["score"]) + 0.01
        fmap = {
            str(fid): {
                "val": {
                    str(s): {
                        "log_growth": lg, "pnl_usd": 1000.0 * (np.exp(lg) - 1.0),
                        "sqn": 1.4, "closes": 6, "max_drawdown": 0.04,
                        "liquidations": 0, "fees_usd": 4.5, "minutes_in_position": 5200.0,
                    }
                    for s in seeds
                },
                "seed_scores": {str(s): lg for s in seeds},
                "admissible_seeds": len(seeds),
            }
            for fid in (1, 2, 3)
        }
        t["rung2_folds"] = fmap
        t["rung2"] = PS.aggregate_rung_metrics(fmap, [1, 2, 3], seeds, 1)
        t["state"] = "COMPLETE_RUNG2"
        t["tpe_score"] = t["rung2"]["score"]

    # Run first 5 trials, pause, then resume to 10!
    led1 = PS.run_study(cfg_path, total_override=5, device="cpu", compile_=False, eval_r1_fn=mock_r1, eval_r2_fn=mock_r2)
    assert len(led1["trials"]) == 5
    led2 = PS.run_study(cfg_path, total_override=10, device="cpu", compile_=False, eval_r1_fn=mock_r1, eval_r2_fn=mock_r2)
    assert len(led2["trials"]) == 10

    st = PS.summarize_status(cfg)
    assert st["state_counts"]["PRUNED_FOLD1"] == 5
    assert st["state_counts"]["COMPLETE_RUNG2"] == 2  # ceil(5 / 3) = 2 promoted
    assert st["state_counts"]["COMPLETE_RUNG1"] == 3
    assert len(r2_calls) == 2
    assert len(st["top_rung2"]) == 2
    assert st["top_rung2"][0]["score_log_growth"] > st["top_rung2"][1]["score_log_growth"]
