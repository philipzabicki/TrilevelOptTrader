"""Tests for the unified Stage-3 PPO study stack (`FlatWindowPolicyNet`, `ppo_space`, `ppo_study`)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

from trilevel_v1.extopt import common as C, meta5_pnl_measures as PM
from trilevel_v1.nets2 import ens as EN, model as MOD, ppo as PPO, ppo_space as PSP, ppo_stage3 as P3, ppo_study as PS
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


def test_integer_window_ranges_and_lossless_patching_all_families():
    sp = _sp()
    # 1. Every multiple-of-8 window in [8, 128] must map losslessly with 8 <= T <= 16
    for W in range(8, 129, 8):
        stem = PSP.seq_stem_for_window(W)
        patch = 1 if stem["kind"] == "minute" else int(stem["patch"])
        assert W % patch == 0
        T = W // patch
        assert 8 <= T <= 16

    # 2. Spot-check real forward/backward across odd/non-power-of-2 token counts (T=9, 10, 11, 12, 15, 16)
    test_windows = [8, 24, 40, 48, 72, 88, 120, 128]
    for fam in ("gru", "conv", "lru", "attn"):
        for W in test_windows:
            params = {
                "signal_slice": "all",
                "actor_family": fam, "actor_head_hidden": 64, "actor_seq_w": W,
                "actor_d": 64, "actor_blocks": 1, "actor_readout": "attn" if W == 72 else "last",
                "critic_family": "mlp", "critic_head_hidden": 64, "critic_mlp_w_all": 7, "critic_mlp_layers": 1,
                "prior_lev_decay": 0.7, "rollout_len": 240, "num_envs": 64, "minibatch": 1024, "ppo_epochs": 2,
                "one_minus_gamma": 0.0003, "one_minus_gae_lambda": 0.01, "clip_epsilon": 0.2,
                "entropy_coef": 0.02, "critic_coef": 1.0, "lr_actor": 3e-4, "lr_critic_ratio": 1.0,
                "lr_anneal": True, "weight_decay": 0.0,
            }
            if fam == "conv":
                params["actor_conv_k"] = 5
            elif fam == "lru":
                params["actor_lru_rmin"] = 0.95
            elif fam == "attn":
                params["actor_attn_heads"] = 4
            cfg, _ = PSP.materialize(params, {"signal_slices": ["all"]})
            assert cfg["actor"]["window"] == W
            assert cfg["critic"]["window"] == 7
            actor, critic = PPO.build(cfg, 140, [100, 101], sp, torch.device("cpu"))
            xa = torch.randn(2, 2, W, 140)
            xc = torch.randn(2, 2, 7, 140)
            acc = torch.randn(2, 2, PPO.ACCOUNT_DIM)
            ya, yc = actor(xa, acc), critic(xc, acc)
            assert torch.isfinite(ya).all() and torch.isfinite(yc).all()
            (ya.mean() + yc.mean()).backward()

    # 3. 140-feature-only startup anchors: exactly 5 anchors (1 per family), all signal_slice == "all"
    anchors_all = PSP.default_startup_baselines({"signal_slices": ["all"]})
    assert len(anchors_all) == 5
    assert {c["actor"]["family"] for _, _, c in anchors_all} == set(PSP.FAMILIES)
    assert {c["signal_slice"] for _, _, c in anchors_all} == {"all"}
    assert anchors_all[0][0] == "anchor_conv_w32_sig140"


def test_sharpe_h_and_es_checkpoint_selection():
    e0 = 1000.0
    rng = np.random.default_rng(123)
    # 14-day synthetic 1-minute equity curve (20,160 steps) with positive drift
    n_steps = 14 * 1440
    r_1m = rng.normal(5e-6, 2e-4, size=n_steps)
    eq_after = e0 * np.exp(np.cumsum(r_1m))
    item = {"days": 14, "equity_end": float(eq_after[-1]), "records": {"equity_after": eq_after}}
    sh = P3._sharpe_h_from_replay(item, e0)
    assert sh is not None and np.isfinite(sh)

    # Exact parity with meta5_pnl.py hourly equity extraction + PM.m_sharpe
    eq_full = np.concatenate([[e0], eq_after])
    eq_h = eq_full[np.arange(14 * 24 + 1) * 60]
    expected = PM.m_sharpe(PM.hourly(eq_h), None)
    assert sh == pytest.approx(expected, rel=1e-12, abs=1e-12)

    # Early-terminated account (exhausted at hour 10) carries final equity through 14 days
    eq_short = np.linspace(e0, 8.0, 600)
    item_exh = {"days": 14, "equity_end": 8.0, "records": {"equity_after": eq_short}}
    sh_exh = P3._sharpe_h_from_replay(item_exh, e0)
    assert sh_exh is not None and sh_exh < 0.0

    # ES checkpoint selection with es_min_closes = 2 and metric = "sharpe_h"
    thrs = [1_024_000, 2_048_000, 3_072_000, 4_096_000]
    es_map = {
        1_024_000: {"closes": 1, "sharpe_h": 9.9, "pnl_usd": 50.0},   # excluded: closes < 2
        2_048_000: {"closes": 4, "sharpe_h": 1.8, "pnl_usd": 10.0},   # eligible, tied best sharpe_h -> wins tie!
        3_072_000: {"closes": 6, "sharpe_h": 1.8, "pnl_usd": 25.0},   # tied sharpe_h, later ckpt -> loses tie
        4_096_000: {"closes": 5, "sharpe_h": None, "pnl_usd": 30.0},  # excluded: non-finite sharpe_h
    }
    assert P3._choose_es_checkpoint(es_map, thrs, min_closes=2, metric="sharpe_h") == 2_048_000
    assert P3._choose_es_checkpoint(es_map, thrs, min_closes=10, metric="sharpe_h") is None


def test_flat_pooled_sqn_per_seed_never_pools_across_seeds():
    seeds = [100, 101]
    folds = [1, 2, 3]
    # Distinct per-(fold, seed) trade return lists
    tr_map = {
        (1, 100): [0.012, -0.004, 0.009, 0.005],
        (2, 100): [0.007, 0.015, -0.006],
        (3, 100): [0.010, -0.002, 0.008],
        (1, 101): [0.006, 0.008, -0.003],
        (2, 101): [0.011, -0.005, 0.004, 0.009],
        (3, 101): [0.005, 0.007, -0.001],
    }
    fold_results = {}
    for fid in folds:
        val_d = {}
        for s in seeds:
            rets = tr_map[(fid, s)]
            val_d[str(s)] = {
                "log_growth": float(np.sum(np.log1p(rets))),
                "pnl_usd": float(1000.0 * (np.prod(1.0 + np.asarray(rets)) - 1.0)),
                "closes": len(rets),
                "max_drawdown": 0.03,
                "liquidations": 0,
                "sl_exits": 1,
                "tp_exits": 1,
                "fees_usd": 2.0,
                "minutes_in_position": 4000.0,
                "mean_lev_in_pos": 1.5,
                "trade_rets": rets,
            }
        fold_results[str(fid)] = {
            "chosen": {str(s): 2_048_000 for s in seeds},
            "val": val_d,
            "admissible_seeds": 2,
        }

    agg = PS.aggregate_flat_metrics(fold_results, folds, seeds, val_min_closes=1, val_objective="pooled_sqn")
    assert agg["admissible"] is True
    assert agg["violation"] == 0
    assert agg["passed_pairs"] == 6

    s100_all = tr_map[(1, 100)] + tr_map[(2, 100)] + tr_map[(3, 100)]
    s101_all = tr_map[(1, 101)] + tr_map[(2, 101)] + tr_map[(3, 101)]
    sqn_100 = PM.m_trade_t(np.asarray(s100_all, dtype=np.float64))
    sqn_101 = PM.m_trade_t(np.asarray(s101_all, dtype=np.float64))
    expected_mean = float(np.mean([sqn_100, sqn_101]))
    wrong_cross_seed = PM.m_trade_t(np.asarray(s100_all + s101_all, dtype=np.float64))

    assert agg["pooled_sqn"] == pytest.approx(expected_mean, rel=1e-5)
    assert agg["objective"] == pytest.approx(expected_mean, rel=1e-5)
    assert abs(agg["pooled_sqn"] - wrong_cross_seed) > 0.5  # proves we NEVER inflate sqrt(N) across seeds!


def test_flat_study_config_validation_and_null_guard():
    cfg_path = C.ROOT / "configs" / "ppo_stage3_study_v2.json"
    cfg = C.jread(cfg_path)
    assert cfg is not None
    assert PS.is_flat_mode(cfg) is True
    assert PS.missing_decisions(cfg) == []
    PS.validate_run_config(cfg)
    plan = PS.summarize_plan(cfg_path, cfg)
    assert plan["mode"] == "flat"
    assert len(plan["startup_anchors"]) == 5

    blank = copy.deepcopy(cfg)
    blank["eval"]["decisions_per_seed"] = None
    blank["rules"]["es_metric"] = None
    assert set(PS.missing_decisions(blank)) == {"eval.decisions_per_seed", "rules.es_metric"}
    with pytest.raises(RuntimeError, match="undecided"):
        PS.validate_run_config(blank)


def test_flat_study_early_stop_constrained_tpe_and_resume(tmp_path: Path):
    base_cfg = C.jread(C.ROOT / "configs" / "ppo_stage3_study_v2.json")
    cfg = copy.deepcopy(base_cfg)
    cfg["run"] = {"root": str(tmp_path), "run_label": "synth_flat"}
    cfg["study"]["total_trials"] = 20
    cfg["study"]["n_startup"] = 10  # 5 anchors + 5 random -> then constrained TPE
    cfg_path = tmp_path / "study_v2.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    seeds = cfg["eval"]["seeds"]
    folds = cfg["folds"]

    def _val_ok(rets):
        return {
            "log_growth": float(np.sum(np.log1p(rets))),
            "pnl_usd": float(1000.0 * (np.prod(1.0 + np.asarray(rets)) - 1.0)),
            "closes": len(rets),
            "max_drawdown": 0.04,
            "liquidations": 0,
            "sl_exits": 1,
            "tp_exits": 1,
            "fees_usd": 3.0,
            "minutes_in_position": 4500.0,
            "mean_lev_in_pos": 1.4,
            "trade_rets": list(rets),
        }

    # Mock flat evaluator:
    # - actor_family == "conv" or "lru": feasible 6/6 with positive pooled_sqn (conv highest)
    # - actor_family == "attn": passes Fold 1 (2/2), fails Fold 2 (1/2) -> early stop at Fold 2 (violation = 3)
    # - actor_family == "mlp" or "gru": fails Fold 1 (0/2) -> early stop at Fold 1 (violation = 6)
    def mock_flat(t: dict):
        fam = t["config"]["actor"]["family"]
        t["eval_folds"] = {}
        if fam in ("mlp", "gru"):
            t["eval_folds"]["1"] = {
                "chosen": {str(s): None for s in seeds},
                "val": {str(s): None for s in seeds},
                "admissible_seeds": 0,
            }
            agg = PS.aggregate_flat_metrics(t["eval_folds"], folds, seeds, 1, "pooled_sqn")
            t["eval"] = agg
            t["admissible"] = False
            t["violation"] = agg["violation"]
            t["failed_fold"] = 1
            t["state"] = "INFEASIBLE"
            t["tpe_score"] = None
            return
        if fam == "attn":
            t["eval_folds"]["1"] = {
                "chosen": {str(s): 2_048_000 for s in seeds},
                "val": {str(s): _val_ok([0.01, -0.002, 0.005]) for s in seeds},
                "admissible_seeds": 2,
            }
            t["eval_folds"]["2"] = {
                "chosen": {str(seeds[0]): 2_048_000, str(seeds[1]): None},
                "val": {str(seeds[0]): _val_ok([0.008, -0.003]), str(seeds[1]): None},
                "admissible_seeds": 1,
            }
            agg = PS.aggregate_flat_metrics(t["eval_folds"], folds, seeds, 1, "pooled_sqn")
            t["eval"] = agg
            t["admissible"] = False
            t["violation"] = agg["violation"]
            t["failed_fold"] = 2
            t["state"] = "INFEASIBLE"
            t["tpe_score"] = None
            return
        # Feasible 6/6 ("conv" higher SQN than "lru")
        base_r = [0.015, 0.010, -0.002] if fam == "conv" else [0.008, 0.005, -0.004]
        for fid in folds:
            t["eval_folds"][str(fid)] = {
                "chosen": {str(s): 3_072_000 for s in seeds},
                "val": {str(s): _val_ok([r + 0.0005 * fid for r in base_r]) for s in seeds},
                "admissible_seeds": 2,
            }
        agg = PS.aggregate_flat_metrics(t["eval_folds"], folds, seeds, 1, "pooled_sqn")
        t["eval"] = agg
        t["admissible"] = True
        t["violation"] = 0
        t["state"] = "COMPLETE"
        t["tpe_score"] = float(agg["objective"])

    # Run first 8 trials (5 anchors + 3 random), pause, resume to 20 (hits constrained TPE!)
    led1 = PS.run_study(cfg_path, total_override=8, device="cpu", compile_=False, eval_flat_fn=mock_flat)
    assert len(led1["trials"]) == 8
    assert [t["origin"] for t in led1["trials"][:5]] == ["anchor"] * 5
    assert [t["origin"] for t in led1["trials"][5:8]] == ["random_startup"] * 3

    led2 = PS.run_study(cfg_path, total_override=20, device="cpu", compile_=False, eval_flat_fn=mock_flat)
    assert len(led2["trials"]) == 20
    assert [t["origin"] for t in led2["trials"][8:10]] == ["random_startup"] * 2
    assert all(t["origin"] == "tpe" for t in led2["trials"][10:])

    # Verify strict violation counts & zero artificial -1.0 tpe_scores on infeasible trials
    for t in led2["trials"]:
        if t["state"] == "INFEASIBLE":
            assert t["tpe_score"] is None
            assert t["admissible"] is False
            if t["failed_fold"] == 1:
                assert t["violation"] == 6 and len(t["eval_folds"]) == 1
            elif t["failed_fold"] == 2:
                assert t["violation"] == 3 and len(t["eval_folds"]) == 2
        else:
            assert t["state"] == "COMPLETE"
            assert t["admissible"] is True and t["violation"] == 0
            assert t["tpe_score"] > 0.0

    # Verify constrained TPE strongly favors feasible families (conv/lru) over infeasible ones (mlp/gru/attn)
    tpe_fams = [t["config"]["actor"]["family"] for t in led2["trials"][10:]]
    feasible_tpe_hits = sum(1 for f in tpe_fams if f in ("conv", "lru"))
    assert feasible_tpe_hits >= 5, f"constrained TPE should favor feasible families, got {tpe_fams}"

    st = PS.summarize_status(cfg)
    assert st["mode"] == "flat"
    assert st["feasible_trials"] >= 2
    assert st["top_feasible"][0]["pooled_sqn"] > 0.0
    assert st["near_misses"][0]["violation"] == 3  # attn Fold-2 near-miss ranks ahead of Fold-1 viol=6!
    assert "1" in st["infeasible_by_failed_fold"] and "2" in st["infeasible_by_failed_fold"]
