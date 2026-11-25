"""Hand-made reward pilot (trilevel_v1.rl.reward fee_bonus_v1 / log_growth_v1 / drawdown_penalty_v1 and the per-step
driver of trilevel_v1.rl.handmade_reward): extra fee penalty, log growth at account exhaustion, drawdown reset."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from trilevel_v1.rl import handmade_reward as H  # noqa: E402
from trilevel_v1.rl import reward as RW  # noqa: E402

FEE = {"module": "trilevel_v1.rl.reward", "name": "fee_bonus_v1", "scale": 1.0, "fee_penalty": 0.5}
LOG = {"module": "trilevel_v1.rl.reward", "name": "log_growth_v1", "scale": 1.0, "multiplier": 100.0, "floor_usd": 1.0}
DD = {"module": "trilevel_v1.rl.reward", "name": "drawdown_penalty_v1", "scale": 1.0, "penalty": 0.25}


def _step(spec, eb, ea, fees, st=None, done=None, funding=None):
    fn, _ = RW.resolve(spec)
    n = len(eb)
    return H.step_reward(fn, spec, eb, ea, fees, np.zeros(n) if funding is None else funding, st or {},
                         np.zeros(n, bool) if done is None else done)


def test_fee_bonus_adds_half_of_paid_fees():
    # equity change already contains the fee (-0.04 of the -0.10); the reward subtracts another 0.5 x 0.04
    r, c, st = _step(FEE, [100.0, 100.0, 100.0], [99.90, 100.0, 100.01], [0.04, 0.0, -0.02])
    np.testing.assert_allclose(r, [-0.10 - 0.02, 0.0, 0.01], atol=1e-6)    # rebate (fee < 0) not penalised
    np.testing.assert_allclose(c["fee_penalty"], [0.02, 0.0, 0.0])
    assert st == {}


def test_log_growth_at_exhaustion_uses_floor():
    r, c, _ = _step(LOG, [100.0, 2.0, 0.5], [101.0, 0.0, 0.2], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(r, [100 * math.log(1.01), 100 * (math.log(1.0) - math.log(2.0)), 0.0], rtol=1e-6)
    assert np.isfinite(r).all()


def test_log_growth_matches_delta_locally():
    r, _, _ = _step(LOG, [100.0], [100.05], [0.0])
    assert abs(float(r[0]) - 0.05) < 2e-5


def test_drawdown_increase_and_per_slot_reset():
    # step 1: both slots 100 -> 102 (new peak), step 2: 102 -> 101 (drawdown +1) -> reward -1 - 0.25
    r1, _, st = _step(DD, [100.0, 100.0], [102.0, 102.0], [0.0, 0.0])
    np.testing.assert_allclose(r1, [2.0, 2.0])
    r2, c2, st = _step(DD, [102.0, 102.0], [101.0, 101.0], [0.0, 0.0], st, done=np.array([True, False]))
    np.testing.assert_allclose(r2, [-1.25, -1.25])
    np.testing.assert_allclose(c2["drawdown_increase"], [1.0, 1.0])
    assert math.isnan(float(st["peak"][0])) and float(st["peak"][1]) == 102.0
    # step 3: slot 0 starts a new episode from 100 (peak reset), slot 1 keeps its peak 102
    r3, c3, st = _step(DD, [100.0, 101.0], [99.0, 100.0], [0.0, 0.0], st)
    np.testing.assert_allclose(c3["drawdown_increase"], [1.0, 1.0])
    np.testing.assert_allclose(st["peak"].numpy(), [100.0, 102.0])
    # recovery inside a drawdown is not rewarded beyond DeltaE
    r4, c4, st = _step(DD, [99.0, 100.0], [99.5, 100.5], [0.0, 0.0], st)
    np.testing.assert_allclose(r4, [0.5, 0.5])
    np.testing.assert_allclose(c4["drawdown_increase"], [0.0, 0.0])


def test_expected_matches_runner_for_trace():
    rng = np.random.default_rng(0)
    trace, st = [], {}
    fn, _ = RW.resolve(DD)
    for k in range(30):
        eb = 100 + rng.normal(0, 1, 4)
        ea = eb + rng.normal(0, 0.5, 4)
        done = np.array([k % 7 == 6, False, k % 5 == 4, False])
        peak_in = st.get("peak")
        r, _, st = H.step_reward(fn, DD, eb, ea, np.zeros(4), np.zeros(4), st, done)
        trace.append({"eb": eb, "ea": ea, "fees": np.zeros(4), "done": done, "reward": r,
                      "peak_in": None if peak_in is None else peak_in.numpy()})
    np.testing.assert_allclose(np.stack([t["reward"] for t in trace]), H._expected("drawdown", DD, trace), atol=1e-4)


def test_train_tasks():
    t = H.train_tasks()
    assert len(t) == 25 and len(set(t)) == 25
    assert sum(1 for v, _, _ in t if v in H.VARIANTS) == 24
