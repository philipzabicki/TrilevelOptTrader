"""Target-exposure trading head (action_set "taker_target", configs/rl_s00_budget_v1.json action comparison).

Engine cases (KEEP, increase, partial reduction, reversal, close, masks) are Rust tests in rust/hlsim/src/tests.rs
(target_*); this test runs the same sequence through the Python binding on a real dev fragment with the study's
environment (hyb + replay_depth, central) and checks that taker_tpsl is unchanged by the override.
"""
from __future__ import annotations

import numpy as np
import pytest

hlsim = pytest.importorskip("hlsim")

from trilevel_v1.rl import data as rldata  # noqa: E402

FRAG = "btc_20260701"

pytestmark = pytest.mark.skipif(not (rldata.RL_ROOT / "fragments" / FRAG / "market.npz").exists(),
                                reason=f"dev fragment {FRAG} not built")


def _env(action_set):
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl import hpo_v2 as V2
    c = V2.cfg()
    if action_set is not None:
        c["research_parameters"]["action_set"] = action_set
    from trilevel_v1.rl import hpo_data as HD
    env = dict(HD.env_config(c, "central")["env"])
    env["data_limit_continue"] = True
    market, meta = E.make_market(FRAG)
    return hlsim.HlEnv(market, env, 1, 2), env, meta


def test_override_only_switches_the_action_set():
    from trilevel_v1.rl import hpo_data as HD
    from trilevel_v1.rl import hpo_v2 as V2
    a = HD.env_config(V2.cfg())["env"]
    c = V2.cfg()
    c["research_parameters"]["action_set"] = "taker_target"
    b = HD.env_config(c)["env"]
    assert a["action_set"] == "taker_tpsl" and b["action_set"] == "taker_target"
    assert {k: v for k, v in a.items() if k != "action_set"} == {k: v for k, v in b.items() if k != "action_set"}
    c["research_parameters"]["action_set"] = "limit"
    with pytest.raises(ValueError):
        HD.env_config(c)


def test_keep_partial_reduction_reversal_close_on_real_data():
    core, env, meta = _env("taker_target")
    n = len(env["size_fracs"])
    assert env["size_fracs"][-1] == 1.0 and 0.5 in env["size_fracs"]
    long_ = {f: 2 + i for i, f in enumerate(env["size_fracs"])}
    short = {f: 2 + n + i for i, f in enumerate(env["size_fracs"])}
    core.reset_masked([37], [True])
    pos = []
    for a in (long_[1.0], 0, long_[0.5], short[0.5], short[1.0], 1, 0):
        out = core.step(np.ascontiguousarray([[a, 0, 0, 0]], np.int64))
        pos.append(float(np.asarray(out["pos_after"])[0]))
    p_long, p_keep, p_half, p_short, p_short_full, p_close, p_keep2 = pos
    assert p_long > 0 and p_keep == p_long                 # target long 1.0, then KEEP
    assert 0 < p_half < p_long                             # partial reduction to half of the reachable long
    assert p_short < 0                                     # reversal to a short target
    assert p_short_full < p_short                          # increase to the whole reachable short
    assert p_close == 0 and p_keep2 == 0                   # target 0, then KEEP
