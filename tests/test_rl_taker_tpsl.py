"""Taker-only action set with position-bound Market SL / TP (configs/rl_env_taker_tpsl_v1.json).

Needs the compiled `hlsim` module and the dev fragment btc_20260701 with its t221 feature table. Engine-level
execution cases (long / short, set / change / cancel, trigger between decisions, gap, partial fill, manual close /
reversal, calibrated execution, variant-independent observation with active triggers) are Rust tests in
rust/hlsim/src/tests.rs; these tests cover the Python environment, the policy and the study plan.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

hlsim = pytest.importorskip("hlsim")

from trilevel_v1.rl import data as rldata  # noqa: E402

FRAG = "btc_20260701"
CFG = Path("configs/rl_env_taker_tpsl_v1.json")

pytestmark = pytest.mark.skipif(not (rldata.RL_ROOT / "fragments" / FRAG / "market.npz").exists(),
                                reason=f"dev fragment {FRAG} not built")


@pytest.fixture(scope="module")
def market():
    from trilevel_v1.rl import env as E
    return E.make_market(FRAG)[0]


def _feats(cfg):
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl import features as F
    if not (F.out_dir("t221", FRAG) / "features.npz").exists():
        pytest.skip("feature table t221 not built")
    return E.make_features(cfg, FRAG)


def test_config_action_set_and_observation_names(market):
    from trilevel_v1.rl import env as E
    cfg = E.load_config(CFG)
    env = E.HlEnvTorch(market, cfg, 4, 2, 1, features=_feats(cfg))
    cat = env.core.catalog()
    ops = np.asarray(cat["op"])
    # noop, close, IOC buy / sell x sizes; no cancel-all, GTC or ALO, no price-step choice
    assert set(ops.tolist()) == {0, 2, 5} and (np.asarray(cat["step"]) == 0).all()
    assert env.A == 2 + 2 * len(cfg["env"]["size_fracs"])
    assert (env.S, env.T, env.K) == (2 + len(cfg["env"]["sl_bps"]), 2 + len(cfg["env"]["tp_bps"]), 4)
    names = E.obs_names(cfg["env"]["obs_levels"], env.features, True, "account", "taker_tpsl")
    assert len(names) == env.D == hlsim.OBS_ACCOUNT + hlsim.OBS_TPSL + env.features.dim
    assert set(cfg["research_parameters"]["keys"]) - set(cfg["env"]) - {"reward", "study"} == set()


def test_policy_input_and_masks_do_not_depend_on_the_execution_variant(market):
    """Same t221 rows and the same own state (no order, SL / TP sets refused without a position): central and
    adverse calibration give the same input tensor and the same four masks."""
    from trilevel_v1.rl import env as E
    seen = {}
    for v in ("central", "adverse", "simple"):
        cfg = E.load_config(CFG, exec_variant=v)
        env = E.HlEnvTorch(market, cfg, 8, 2, 21, features=_feats(cfg))
        levs = list(env.core.leverages)
        td = env.reset()
        keys = ("observation", "action_mask", "lev_mask", "sl_mask", "tp_mask")
        rows = [torch.cat([td[k].float() for k in keys], 1).clone()]
        for k in range(20):
            act = np.stack([np.zeros(8, np.int64), E.keep_leverage({"lev": env.cur_lev}, levs),
                            np.full(8, 2 + k % 3), np.full(8, 2 + (k + 1) % 3)], 1)
            td.set("action", torch.from_numpy(act))
            td = env.step(td)["next"]
            assert (td["transition", "sl_reject"] != 0).all()
            rows.append(torch.cat([td[k].float() for k in keys], 1).clone())
        seen[v] = torch.stack(rows)
    for v in ("adverse", "simple"):
        assert torch.equal(seen[v], seen["central"]), v


def test_random_rollout_is_taker_only_with_consistent_triggers(market, tmp_path):
    from trilevel_v1.rl import rollout, taker
    info = rollout.run(str(CFG), FRAG, 32, 4, 5, 1, list(range(32)), "random", tmp_path / "r", features="t221")
    t = pl.read_parquet(tmp_path / "r" / "transitions.parquet")
    assert info["n_transitions"] == t.height > 0
    assert t["n_maker_fills"].sum() == 0 and t["n_taker_fills"].sum() > 0
    # equity change = BTC move + execution vs mark - fees + funding + bad debt, every step
    lhs = (t["equity_after"] - t["equity_before"]).to_numpy()
    rhs = (t["pnl_move"] + t["exec_vs_mark"] - t["fees"] + t["funding"] + t["bad_debt"]).to_numpy()
    assert np.abs(lhs - rhs).max() < 1e-9
    trig = taker.trigger_table(t)
    assert trig.height > 0
    assert (trig["fill_lots"] <= trig["req_lots"]).all()
    # a trigger fires only on a mark at or beyond its threshold: SL against the position (>= 0 bps, positive = worse
    # for the trader), TP in its favour (<= 0)
    sl, tp = trig.filter(pl.col("kind") == "SL"), trig.filter(pl.col("kind") == "TP")
    assert (sl["mark_vs_threshold_bps"] >= -1e-9).all() and (tp["mark_vs_threshold_bps"] <= 1e-9).all()
    # a cancel happens only on the cancel choice (the trigger may already be gone at arrival: fired at the minute
    # mark or removed by the order element's close, then the cancel does nothing); sets fail only without a position
    assert (t["sl_cancel"] <= (t["sl_action"] == 1)).all() and (t["tp_cancel"] <= (t["tp_action"] == 1)).all()
    assert (t.filter(pl.col("sl_reject") != 0)["sl_action"] >= 2).all()


def test_four_head_policy_roundtrip(tmp_path, market):
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl.train import load_policy, make_actor
    cfg = E.load_config(CFG)
    env = E.HlEnvTorch(market, cfg, 4, 2, 3, features=_feats(cfg))
    actor = make_actor(env.D, env.A, env.L, 16, torch.device("cpu"), env.S, env.T)
    td = env.reset()
    out = actor(td.clone())
    assert out["action"].shape == (4, 4)
    for k, m in enumerate(("action_mask", "lev_mask", "sl_mask", "tp_mask")):
        assert td[m].gather(1, out["action"][:, k:k + 1]).all()
    torch.save({"actor": actor.state_dict(), "obs_dim": env.D, "n_actions": env.A, "n_leverages": env.L,
                "n_sl": env.S, "n_tp": env.T, "hidden": 16, "features": "t221", "policy_input": "account",
                "action_set": "taker_tpsl"}, tmp_path / "p.pt")
    pol = load_policy(str(tmp_path / "p.pt"))
    a = pol(td)
    assert a.shape == (4, 4)


def test_training_schedule_and_study_plan():
    from trilevel_v1.rl import taker
    from trilevel_v1.rl.train import schedule
    s1, s2 = schedule(["a", "b", "c"], 2, 5, 37), schedule(["a", "b", "c"], 2, 5, 37)
    assert s1 == s2 and len(s1) == 6
    for p in (0, 1):
        assert sorted(f for q, f, _ in s1 if q == p) == ["a", "b", "c"]
    plan = taker.plan(taker._cfg())
    ends = [rldata._utc(b["end"]) for v in plan.values() for b in v]
    assert max(ends) <= rldata.HOLDOUT_START
    tr_end = max(rldata._utc(b["end"]) for b in plan["train"])
    assert all(rldata._utc(b["start"]) >= tr_end for k in ("A", "B", "C") for b in plan[k])
