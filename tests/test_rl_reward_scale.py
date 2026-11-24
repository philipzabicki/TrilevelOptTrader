"""Reward-scale comparison (configs/rl_reward_scale_v1.json): reward = net equity change, GAE / end-of-episode
masking / value clipping of the PPO setup, critic diagnostics, chronological split, fee / turnover source split.

Environment tests need the compiled `hlsim` module and the dev fragment btc_20260701 with its t221 feature table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torch import nn

hlsim = pytest.importorskip("hlsim")

from trilevel_v1.rl import data as rldata  # noqa: E402

FRAG = "btc_20260701"
CFG = Path("configs/rl_reward_scale_v1.json")
have_frag = (rldata.RL_ROOT / "fragments" / FRAG / "market.npz").exists()


def _manual_gae(r, v, nv, done, term, gamma, lmbda):
    """Reference: delta = r + gamma * (1 - terminated) * V(s'), A_t = delta_t + gamma * lambda * (1 - done_t) * A_t+1."""
    T = r.shape[-1]
    adv = np.zeros_like(r)
    run = np.zeros(r.shape[:-1])
    for t in range(T - 1, -1, -1):
        delta = r[..., t] + gamma * (1 - term[..., t]) * nv[..., t] - v[..., t]
        run = delta + gamma * lmbda * (1 - done[..., t]) * run
        adv[..., t] = run
    return adv, adv + v


def test_gae_bootstraps_on_truncation_not_on_termination_and_cuts_the_trace():
    """The value estimator of train.py (torchrl GAE, gamma 0.999, lambda 0.95, average_gae) on a hand-made batch
    [B=3, T=6]: env 0 truncated at t=2, env 1 terminated at t=3, env 2 never done. Value network = identity on a
    1-d observation, so V(s) and V(s') are chosen freely."""
    from torchrl.modules import ValueOperator
    from torchrl.objectives.value import GAE
    lin = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    critic = ValueOperator(lin, in_keys=["observation"])
    gamma, lmbda = 0.999, 0.95
    rng = np.random.default_rng(0)
    B, T = 3, 6
    obs = rng.normal(size=(B, T)) * 5
    nobs = np.roll(obs, -1, axis=1)
    nobs[:, -1] = rng.normal(size=B) * 5
    trunc = np.zeros((B, T), bool)
    term = np.zeros((B, T), bool)
    trunc[0, 2] = True
    term[1, 3] = True
    nobs[0, 2] = 7.0       # final observation of the truncated episode (bootstrap value)
    nobs[1, 3] = -9.0      # final observation of the terminated episode (must not be used)
    done = trunc | term
    r = rng.normal(size=(B, T))
    td = TensorDict({"observation": torch.tensor(obs, dtype=torch.float32)[..., None],
                     "next": {"observation": torch.tensor(nobs, dtype=torch.float32)[..., None],
                              "reward": torch.tensor(r, dtype=torch.float32)[..., None],
                              "done": torch.tensor(done)[..., None], "terminated": torch.tensor(term)[..., None],
                              "truncated": torch.tensor(trunc)[..., None]}},
                    batch_size=[B, T], names=[None, "time"])
    est = GAE(gamma=gamma, lmbda=lmbda, value_network=critic, average_gae=True)
    with torch.no_grad():
        est(td)
    adv_ref, vt_ref = _manual_gae(r, obs, nobs, done.astype(float), term.astype(float), gamma, lmbda)
    vt = td["value_target"][..., 0].double().numpy()
    np.testing.assert_allclose(vt, vt_ref, rtol=1e-5, atol=1e-5)
    # average_gae normalises only the advantage, never the value target
    a = td["advantage"][..., 0].double().numpy()
    np.testing.assert_allclose(a, (adv_ref - adv_ref.mean()) / adv_ref.std(ddof=1), rtol=1e-4, atol=1e-4)
    # truncated step bootstraps with V(final obs) = 7, terminated step uses r only
    assert abs(vt[0, 2] - (r[0, 2] + gamma * 7.0)) < 1e-4
    assert abs(vt[1, 3] - r[1, 3]) < 1e-5


def test_ppo_loss_does_not_clip_values_and_reward_scale_is_the_only_variant_difference():
    from trilevel_v1.rl import reward_scale as R
    from trilevel_v1.rl.train import ValueNet, make_actor
    from torchrl.modules import ValueOperator
    from torchrl.objectives import ClipPPOLoss
    a = make_actor(8, 10, 7, 16, "cpu", 7, 7)
    c = ValueOperator(ValueNet(8, 16), in_keys=["observation"])
    loss = ClipPPOLoss(a, c, clip_epsilon=0.2, entropy_coeff=0.01, normalize_advantage=True)
    assert loss.clip_value is None and loss.loss_critic_type == "smooth_l1"
    cfg = R._cfg(CFG)
    v0, v1 = (R.variant_config(cfg, v) for v in cfg["variants"])
    assert v0["reward"]["scale"] == 0.0001 and v1["reward"]["scale"] == 1.0
    assert {k: x for k, x in v0.items() if k not in ("reward", "_comment")} == \
           {k: x for k, x in v1.items() if k not in ("reward", "_comment")}
    assert v1["env"]["leverages"] == [1, 2, 3, 5, 10, 20, 40] and v1["env"]["ioc_protection"] == 0.01


def test_explained_variance_is_zero_for_the_constant_forecast():
    from trilevel_v1.rl.train import explained_variance
    t = torch.randn(1000, dtype=torch.float64)
    assert abs(explained_variance(t, torch.full_like(t, float(t.mean())))) < 1e-12
    assert explained_variance(t, t) == 1.0
    assert explained_variance(t, -t) < 0


def test_split_is_chronological_partitions_the_old_training_period_and_stays_before_the_holdout():
    from trilevel_v1.rl import reward_scale as R
    cfg = R._cfg(CFG)
    sp = R.plan_split(cfg)
    tr, va = sp["train"], sp["validation"]
    assert max(b["end"] for b in tr) <= min(b["start"] for b in va)
    assert all(b["end"] <= "2026-04-01T00:00:00+00:00" for b in va)
    for k in ("A", "B", "C"):
        assert all(b["end"] <= "2026-08-01T00:00:00+00:00" for b in sp[k])
    b = cfg["budget"]
    assert b["max_iterations"] * b["decisions_per_iteration"] <= b["max_decisions"] == 69_000_000


@pytest.mark.skipif(not have_frag, reason=f"dev fragment {FRAG} not built")
def test_usd_reward_equals_the_net_equity_change_and_fees_count_once():
    """Reward (scale 1) = equity_after - equity_before, which already contains fees and funding; the SL / TP and
    liquidation parts of fees / turnover never exceed the totals."""
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl import features as F
    from trilevel_v1.rl import reward_scale as R
    from trilevel_v1.rl.rollout import random_action
    cfg = R._cfg(CFG)
    vc = R.variant_config(cfg, cfg["variants"][1])
    vc["env"] = E.resolve_exec(vc["env"])
    if not (F.out_dir("t221", FRAG) / "features.npz").exists():
        pytest.skip("feature table t221 not built")
    env = E.HlEnvTorch(E.make_market(FRAG)[0], vc, 32, 4, 7, features=E.make_features(vc, FRAG))
    rng = np.random.default_rng(1)
    td = env.reset()
    for _ in range(120):
        td.set("action", torch.from_numpy(random_action(td, rng)))
        nxt = env.step(td)["next"]
        tr = nxt["transition"]
        de = (tr["equity_after"] - tr["equity_before"]).double()
        assert torch.allclose(nxt["reward"][:, 0].double(), de, atol=1e-4, rtol=1e-6)
        assert torch.allclose(de, (tr["pnl_move"] + tr["exec_vs_mark"] - tr["fees"] + tr["funding"]
                                   + tr["bad_debt"]).double(), atol=1e-9)
        assert (tr["fees_tpsl"] + tr["fees_liq"] <= tr["fees"] + 1e-12).all()
        assert (tr["turnover_tpsl"] + tr["turnover_liq"] <= tr["turnover"] + 1e-9).all()
        done = nxt["done"].reshape(-1)
        td = env.reset(nxt.set("_reset", done.reshape(-1, 1))) if done.any() else nxt


@pytest.mark.skipif(not have_frag, reason=f"dev fragment {FRAG} not built")
def test_collector_batch_time_axis_is_the_one_gae_uses():
    """Real collector output of HlEnvTorch: the time axis is the last batch dimension and is named 'time', so the
    estimator recurses along episodes (next observation at t == observation at t + 1 unless the step ended)."""
    from torchrl.collectors import Collector
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl import features as F
    from trilevel_v1.rl import reward_scale as R
    from trilevel_v1.rl.train import make_actor
    if not (F.out_dir("t221", FRAG) / "features.npz").exists():
        pytest.skip("feature table t221 not built")
    cfg = R._cfg(CFG)
    vc = R.variant_config(cfg, cfg["variants"][1])
    vc["env"] = E.resolve_exec(vc["env"])
    env = E.HlEnvTorch(E.make_market(FRAG)[0], vc, 8, 4, 3, features=E.make_features(vc, FRAG))
    actor = make_actor(env.D, env.A, env.L, 16, "cpu", env.S, env.T)
    col = Collector(env, actor, frames_per_batch=8 * 70, total_frames=8 * 70, env_device="cpu", policy_device="cpu",
                    auto_register_policy_transforms=False)
    batch = next(iter(col))
    col.shutdown()
    assert tuple(batch.batch_size) == (8, 70) and batch.names[-1] == "time"
    done = batch["next", "done"][..., 0]
    assert done.any()
    same = (batch["next", "observation"][:, :-1] == batch["observation"][:, 1:]).all(-1)
    assert same[~done[:, :-1]].all()
