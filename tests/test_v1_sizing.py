import math

import pytest

from trilevel_v1.config import V1Config
from trilevel_v1.sizing import (Account, Order, Position, check_order, drift_order, gross_leverage,
                                liquidation_estimate, max_increase_qty)

CFG = V1Config()


def test_config_rejects_more_than_1x():
    with pytest.raises(ValueError):
        V1Config(max_gross_leverage=2.0)
    with pytest.raises(ValueError):
        V1Config(venue_leverage_setting=3)


def test_max_qty_after_fees_slippage_and_rounding_never_breaches_cap():
    acct = Account(10_000.0)
    px = 100_000.0
    q = max_increase_qty(acct, "B", px, CFG)
    assert q == round(q, 5) and q > 0
    worst_px = px * (1 + CFG.slippage_reserve_bps / 1e4)
    fee = q * worst_px * CFG.fee_reserve_rate
    assert q * worst_px <= 1.0 * (10_000.0 - fee) + 1e-9   # cap holds at the worst fill
    assert (q + 1e-5) * worst_px > 1.0 * (10_000.0 - (q + 1e-5) * worst_px * CFG.fee_reserve_rate)  # tight


def test_equity_non_positive_blocks_new_risk_but_allows_reduce_only():
    acct = Account(-5.0, {"BTC": Position(0.1, 100_000.0)})
    assert max_increase_qty(acct, "B", 100_000.0, CFG) == 0.0
    assert max_increase_qty(acct, "A", 100_000.0, CFG) == 0.0
    ok, why, o = check_order(acct, Order("A", 0.1, reduce_only=True), 100_000.0, CFG)
    assert ok and o.qty == 0.1
    d = drift_order(acct, {"BTC": 100_000.0}, CFG)
    assert d.reduce_only and d.qty == 0.1  # close everything


def test_pending_risk_increasing_orders_consume_capacity():
    acct = Account(10_000.0)
    free = max_increase_qty(acct, "B", 100_000.0, CFG)
    with_pending = max_increase_qty(acct, "B", 100_000.0, CFG, pending=[Order("B", 0.05)])
    assert with_pending <= free - 0.05 + 1e-5
    # reduce-only and opposite-side pending orders are not assumed to free capacity
    assert max_increase_qty(acct, "B", 100_000.0, CFG, pending=[Order("A", 0.05)]) <= free


def test_reduce_only_never_flips_or_increases():
    acct = Account(10_000.0, {"BTC": Position(0.05, 100_000.0)})
    ok, _, o = check_order(acct, Order("A", 0.2, reduce_only=True), 100_000.0, CFG)
    assert ok and o.qty == 0.05
    ok, why, _ = check_order(acct, Order("B", 0.01, reduce_only=True), 100_000.0, CFG)
    assert not ok and why == "reduce_only_would_increase"


def test_order_above_cap_rejected_and_reducing_order_accepted():
    acct = Account(10_000.0)
    ok, why, _ = check_order(acct, Order("B", 0.2), 100_000.0, CFG)
    assert not ok and why.startswith("exceeds_cap")
    acct = Account(10_000.0, {"BTC": Position(0.09, 100_000.0)})
    ok, why, _ = check_order(acct, Order("A", 0.05), 100_000.0, CFG)
    assert ok and why == "reduces_exposure"


def test_short_leverage_grows_with_price_and_drift_reduces():
    acct = Account(10_000.0, {"BTC": Position(-0.099, 100_000.0)})
    assert gross_leverage(acct, {"BTC": 100_000.0}) < 1.0
    marks = {"BTC": 120_000.0}        # BTC +20%: short loses, exposure grows
    lev = gross_leverage(acct, marks)
    assert lev > 1.4
    d = drift_order(acct, marks, CFG)
    assert d.side == "B" and d.reduce_only
    acct.pos().qty += d.qty
    assert gross_leverage(acct, marks) <= CFG.max_gross_leverage + 1e-9
    liq = liquidation_estimate(Account(10_000.0, {"BTC": Position(-0.1, 100_000.0)}), {"BTC": 100_000.0}, CFG)
    assert liq["liquidation_possible"] and 190_000 < liq["liq_px"] < 200_000  # ~+97.5%: possible, not excluded


def test_gross_is_not_netted_across_legs():
    acct = Account(10_000.0, {"BTC": Position(0.05, 100_000.0), "ETH": Position(-1.0, 5_000.0)})
    assert math.isclose(gross_leverage(acct, {"BTC": 100_000.0, "ETH": 5_000.0}), 1.0)
