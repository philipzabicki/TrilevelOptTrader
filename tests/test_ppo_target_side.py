"""Tests for state-based Target-Side PPO action space (`action_style = "target_side"`, Option A)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from trilevel_v1.nets2 import ens as EN, model as MOD, ppo as PPO
from trilevel_v1.rl import cont_action as CA, data as rldata, env as ENV, ppo_n155 as PN155


def _sp():
    return CA.spec(PN155.env_cfg())


def test_target_to_engine_all_nine_transitions():
    # Rows: all 9 combinations of (pos_side, target_side) in {0=FLAT, 1=LONG, 2=SHORT}
    pos = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    tgt = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    act = np.zeros((9, 7), dtype=np.float32)
    act[:, 0] = tgt.astype(np.float32)
    act[:, 1] = 3.0   # lev idx -> 4x
    act[:, 4:] = 0.6

    eng = CA.target_to_engine_action(act, pos)
    # Expected engine kinds: 0=NOOP, 1=CLOSE, 2=BUY, 3=SELL
    # FLAT->FLAT=NOOP, FLAT->LONG=BUY, FLAT->SHORT=SELL
    # LONG->FLAT=CLOSE, LONG->LONG=NOOP, LONG->SHORT=CLOSE (clean 1-step margin release)
    # SHORT->FLAT=CLOSE, SHORT->LONG=CLOSE, SHORT->SHORT=NOOP
    expected = np.array([0, 2, 3, 1, 0, 1, 1, 1, 0], dtype=np.int64)
    np.testing.assert_array_equal(np.rint(eng[:, 0]).astype(np.int64), expected)
    # Other action fields preserved verbatim; input array untouched
    np.testing.assert_array_equal(eng[:, 1:], act[:, 1:])
    np.testing.assert_array_equal(np.rint(act[:, 0]).astype(np.int64), tgt)


def test_target_action_dist_log_prob_inactive_size_and_entropy_grad():
    sp = _sp()
    B = 4
    logits = torch.zeros(B, 3, requires_grad=True)
    lev_l = torch.zeros(B, int(sp["lev_max"]), requires_grad=True)
    sl_l = torch.zeros(B, 3, requires_grad=True)
    tp_l = torch.zeros(B, 3, requires_grad=True)
    size_ab = torch.zeros(B, 2, requires_grad=True)
    slv_ab = torch.zeros(B, 2, requires_grad=True)
    tpv_ab = torch.zeros(B, 2, requires_grad=True)

    # Row 0: FLAT, Row 1: LONG, Row 2: SHORT, Row 3: FLAT
    pos_side = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    order_mask = torch.tensor([
        [True, False, True, True],   # FLAT: CLOSE illegal
        [True, True, True, True],    # LONG
        [True, True, True, True],    # SHORT
        [True, False, True, True],   # FLAT
    ])
    lev_mask = torch.ones(B, int(sp["lev_max"]), dtype=torch.bool)
    sl_mask = torch.tensor([[True, False, False], [True, True, True], [True, True, True], [True, False, False]])
    tp_mask = sl_mask.clone()

    d = CA.TargetActionDist(logits, order_mask, pos_side, lev_l, lev_mask, sl_l, sl_mask, tp_l, tp_mask,
                            size_ab, slv_ab, tpv_ab)

    # Action: row 0 FLAT->LONG (open!), row 1 LONG->LONG (hold!), row 2 SHORT->FLAT (close!), row 3 FLAT->FLAT (hold!)
    val1 = torch.tensor([
        [1.0, 2.0, 0.0, 0.0, 0.25, 0.5, 0.5],
        [1.0, 2.0, 0.0, 0.0, 0.25, 0.5, 0.5],
        [0.0, 2.0, 0.0, 0.0, 0.25, 0.5, 0.5],
        [0.0, 2.0, 0.0, 0.0, 0.25, 0.5, 0.5],
    ])
    val2 = val1.clone()
    val2[:, 4] = 0.85  # perturb u_size on ALL rows!

    lp1 = d.log_prob(val1)
    lp2 = d.log_prob(val2)
    # Row 0 opened from FLAT -> size WAS active (log_prob changes if Beta non-uniform; let's check with non-zero ab)
    # Rows 1, 2, 3 did NOT open from FLAT -> log_prob MUST be bitwise identical when u_size changes!
    assert torch.equal(lp1[1:], lp2[1:])

    # Check entropy_normalized_active_lev has ZERO gradient into leverage when holding LONG (row 1) or SHORT (row 2)
    h = d.entropy_normalized_active_lev()
    h[1:3].sum().backward()
    assert torch.all(lev_l.grad[1:3] == 0.0)
    assert torch.all(size_ab.grad[1:3] == 0.0)


def test_target_side_unified_and_legacy_split_head_parity():
    sp = _sp()
    prior = {"weight_scale": 0.1, "lev_decay": 0.7, "tpsl_keep_bias": 2.5}
    spec_conv = {
        "kind": "seq_genome", "family": "conv", "window": 8,
        "genome": {
            "window": 8, "d": 32, "d_z": 32, "stem": {"kind": "minute", "pos": "none"}, "norm": "ln",
            "blocks": [{"mixers": [{"type": "conv", "kernel": 3, "dilation": 1}],
                        "ffn": {"kind": "swiglu", "mult": 1.5}}],
            "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "SiLU",
        },
        "head_hidden": 32, "head_act": "SiLU", "init_prior": prior,
    }
    spec_mlp = {"kind": "flat_mlp", "family": "mlp", "window": 4, "head_hidden": 32, "head_layers": 2,
                "head_act": "SiLU", "init_prior": prior}
    spec_froz = {"kind": "frozen_head", "head_hidden": 32, "head_layers": 2, "head_act": "SiLU", "init_prior": prior}

    # 1. Default target_side = ONE unified head seeing full [market, account], zero stay_bonus
    for spec in (spec_conv, spec_mlp, spec_froz):
        P = {"actor": spec, "critic": dict(spec, init_prior=None), "ppo": {"action_style": "target_side"}}
        actor, critic = PPO.build(P, 12, [10, 11, 12], sp, torch.device("cpu"))
        assert actor.target_side and not actor.split_direction and actor.dir_h1 is None and not hasattr(actor, "stay_bonus")
        assert not critic.target_side and not critic.split_direction and critic.dir_h1 is None

        x = torch.randn(3, 4, actor.L, 12)
        acc_flat = torch.zeros(3, 4, PPO.ACCOUNT_DIM)
        acc_flat[..., 6] = 1.0  # free_rel = 1.0 (FLAT)
        acc_long = torch.randn(3, 4, PPO.ACCOUNT_DIM)
        acc_long[..., 0] = 2.5  # in LONG position

        out_flat = actor(x, acc_flat)
        out_long = actor(x, acc_long)
        assert out_flat.shape == (3, 4, sum(CA.sizes(sp, action_style="target_side")))

        # Unified head: BOTH direction logits and risk logits see account state
        assert not torch.allclose(out_flat[..., :3], out_long[..., :3])
        assert not torch.allclose(out_flat[..., 3:], out_long[..., 3:])

        # Step-0 leverage prior active (~2x calm start), direction logits symmetric near 0 (no noop_bias!)
        lev_logits = out_flat[..., 3:3 + int(sp["lev_max"])].detach()
        assert float(lev_logits[..., 0].mean()) > float(lev_logits[..., -1].mean()) + 15.0
        assert float(out_flat[..., :3].detach().abs().mean()) < 0.5

        out_long.sum().backward()
        for p in actor.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

        # stack_members auto-detects unified target_side even without explicit action_style and matches outputs
        states = [EN.member_state(actor, e) for e in range(3)]
        rebuilt = PPO.stack_members(states, spec, 12, sp, torch.device("cpu"))
        assert rebuilt.target_side and not rebuilt.split_direction
        with torch.no_grad():
            assert torch.allclose(rebuilt(x, acc_long), out_long.detach(), atol=1e-5)

    # 2. Optional legacy split_direction=True still loads & stays bitwise account-invariant on direction head
    for spec_base in (spec_conv, spec_mlp, spec_froz):
        spec = dict(spec_base, split_direction=True)
        P = {"actor": spec, "critic": dict(spec_base, init_prior=None), "ppo": {"action_style": "target_side"}}
        actor, _ = PPO.build(P, 12, [10, 11, 12], sp, torch.device("cpu"))
        assert actor.target_side and actor.split_direction and actor.dir_h1 is not None
        x = torch.randn(3, 4, actor.L, 12)
        acc_flat = torch.zeros(3, 4, PPO.ACCOUNT_DIM); acc_flat[..., 6] = 1.0
        acc_long = torch.randn(3, 4, PPO.ACCOUNT_DIM); acc_long[..., 0] = 2.5
        out_flat, out_long = actor(x, acc_flat), actor(x, acc_long)
        assert torch.equal(out_flat[..., :3], out_long[..., :3])
        assert not torch.allclose(out_flat[..., 3:], out_long[..., 3:])
        states = [EN.member_state(actor, e) for e in range(3)]
        rebuilt = PPO.stack_members(states, spec_base, 12, sp, torch.device("cpu"))
        assert rebuilt.target_side and rebuilt.split_direction
        with torch.no_grad():
            assert torch.allclose(rebuilt(x, acc_long), out_long.detach(), atol=1e-5)


def test_target_side_real_hlsim_hold_zero_fees_and_clean_reversal():
    hlsim = pytest.importorskip("hlsim")
    frag = "s3_es1"
    if not (rldata.RL_ROOT / "fragments" / frag / "market.npz").exists():
        pytest.skip(f"fragment {frag} not present")
    env_c = PN155.env_cfg()
    sp = CA.spec(env_c)
    mkt, _ = ENV.make_market(frag, book=False)
    core = hlsim.HlEnv(mkt, env_c, 1, 2)
    o = core.reset_masked([42], [True])
    assert int(CA.pos_side_from_account_np(o["obs"])[0]) == 0

    def _step(tgt_side: int, lev_idx: int = 1):
        nonlocal o
        ps = CA.pos_side_from_account_np(o["obs"])
        a = np.array([[float(tgt_side), float(lev_idx), 0.0, 0.0, 0.5, 0.5, 0.5]], dtype=np.float32)
        o = CA.step_target(core, a, ps, sp)
        return o

    # 1. FLAT -> LONG opens position
    o1 = _step(1, lev_idx=1)
    assert float(o1["pos_after"][0]) > 0.0
    assert int(CA.pos_side_from_account_np(o1["obs"])[0]) == 1

    # 2. LONG -> LONG holds with EXACTLY 0 fees and unchanged position!
    pos_long = float(o1["pos_after"][0])
    o2 = _step(1, lev_idx=1)
    assert float(o2["fees"][0]) == 0.0
    assert float(o2["pos_after"][0]) == pos_long

    # 3. LONG -> SHORT closes cleanly to FLAT first, then next minute opens SHORT cleanly!
    o3 = _step(2, lev_idx=1)
    assert float(o3["pos_after"][0]) == 0.0
    o4 = _step(2, lev_idx=1)
    assert float(o4["pos_after"][0]) < 0.0
    assert int(CA.pos_side_from_account_np(o4["obs"])[0]) == 2

    # 4. SHORT -> SHORT holds with EXACTLY 0 fees!
    o5 = _step(2, lev_idx=1)
    assert float(o5["fees"][0]) == 0.0
    assert float(o5["pos_after"][0]) == float(o4["pos_after"][0])

    # 5. SHORT -> FLAT closes cleanly to 0
    o6 = _step(0, lev_idx=1)
    assert float(o6["pos_after"][0]) == 0.0


def test_ppo_env_cfg_size_frac_min_override_and_hlsim():
    from trilevel_v1.nets2 import ppo_stage3 as P3

    base_cfg = {"env": {"account_usd": 1000.0, "min_equity_terminate_usd": 10.0, "liquidation_model": "taker_backstop_v1"}}
    e_def = P3.ppo_env_cfg(base_cfg)
    assert e_def["size_frac_min"] == pytest.approx(0.01)

    cfg_10 = {"env": {**base_cfg["env"], "size_frac_min": 0.10}}
    e_10 = P3.ppo_env_cfg(cfg_10)
    assert e_10["size_frac_min"] == pytest.approx(0.10)

    for bad in (0.0, -0.05, 1.05):
        with pytest.raises(ValueError, match="size_frac_min"):
            P3.ppo_env_cfg({"env": {**base_cfg["env"], "size_frac_min": bad}})

    hlsim = pytest.importorskip("hlsim")
    frag = "s3_es1"
    if not (rldata.RL_ROOT / "fragments" / frag / "market.npz").exists():
        pytest.skip(f"fragment {frag} not present")
    mkt, _ = ENV.make_market(frag, book=False)
    core = hlsim.HlEnv(mkt, e_10, 1, 2)
    o = core.reset_masked([42], [True])
    ps = CA.pos_side_from_account_np(o["obs"])
    # Open LONG at 1x leverage (lev_idx=0) with minimum u_size=EPS -> notional must be ~10% of $1000 (~$100), not ~$10
    a = np.array([[1.0, 0.0, 0.0, 0.0, CA.EPS, 0.5, 0.5]], dtype=np.float32)
    o1 = CA.step_target(core, a, ps, CA.spec(e_10))
    notional = float(o1["turnover"][0])
    pos_rel = float(o1["obs"][0, 0])
    assert 85.0 <= notional <= 115.0
    assert 0.085 <= pos_rel <= 0.115


def test_symmetric_and_mtc_rewards_telescoping_and_zero_close_shock():
    hlsim = pytest.importorskip("hlsim")
    frag = "s3_es1"
    if not (rldata.RL_ROOT / "fragments" / frag / "market.npz").exists():
        pytest.skip(f"fragment {frag} not present")
    env_c = dict(PN155.env_cfg())
    mkt, meta = ENV.make_market(frag, book=False)
    rate = float(meta["taker_rate"])
    env_c["taker_rate"] = rate  # verify HlEnv accepts extra taker_rate key cleanly
    sp = CA.spec(env_c)
    core = hlsim.HlEnv(mkt, env_c, 1, 2)
    o = core.reset_masked([123], [True])
    eq0 = float(o["equity_after"][0]) if "equity_after" in o else float(env_c["equity0_usd"])

    # Full closed round-trip: OPEN LONG (t=0), HOLD (t=1..4), CLOSE to FLAT (t=5)
    seq = [1, 1, 1, 1, 1, 0]
    r_sym, r_mtc, r_of = [], [], []
    outs = []
    for tgt in seq:
        ps = CA.pos_side_from_account_np(o["obs"])
        a = np.array([[float(tgt), 2.0, 0.0, 0.0, 0.5, 0.5, 0.5]], dtype=np.float32)
        o = CA.step_target(core, a, ps, sp)
        outs.append(o)
        r_sym.append(float(PPO.reward("log_growth_no_funding", o, {}, taker_rate=rate)[0]))
        r_mtc.append(float(PPO.reward("log_growth_mtc_no_funding", o, {}, taker_rate=rate)[0]))
        r_of.append(float(PPO.reward("log_growth_open_free_no_funding", o, {}, taker_rate=rate)[0]))

    # Ensure no funding occurred on these 6 minutes (pick a seed/step if needed; usually 6m has 0 funding)
    tot_fund = sum(float(x["funding"][0]) for x in outs)
    if abs(tot_fund) < 1e-12:
        eq_end = float(outs[-1]["equity_after"][0])
        true_lg = float(np.log(eq_end / eq0))
        # Both symmetric AND mark-to-close MUST telescope to exact true log(equity_end / equity_0)!
        assert sum(r_sym) == pytest.approx(true_lg, abs=1e-11)
        assert sum(r_mtc) == pytest.approx(true_lg, abs=1e-11)
        # Meanwhile open_free overstates true log-growth because open fee/slippage were refunded!
        assert sum(r_of) > true_lg + 1e-4

    # On the CLOSE step (index -1), mark-to-close has ZERO taker-fee shock vs symmetric:
    # r_mtc[-1] - r_sym[-1] must be strictly positive (approximately +close_fee / equity)
    close_out = outs[-1]
    assert float(close_out["fees"][0]) > 0.0
    assert r_mtc[-1] > r_sym[-1] + 0.5 * (float(close_out["fees"][0]) / float(close_out["equity_before"][0]))
    # On the OPEN step (index 0), mark-to-close books the full round-trip fee upfront (strictly below symmetric)
    assert r_mtc[0] < r_sym[0] - 0.5 * (float(outs[0]["fees"][0]) / float(outs[0]["equity_before"][0]))


