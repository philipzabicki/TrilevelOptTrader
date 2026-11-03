import numpy as np
import pandas as pd
import pytest

from hlhist.fees import UncertainFeeError
from trilevel_v1 import costs

MS = 1_000_000


def _oracle(times, px):
    return pd.DataFrame({"time": pd.to_datetime(times, utc=True), "oracle_px": px})


def test_fee_per_leg_on_actual_notional():
    r = costs.fill_fee("2025-08-01T12:00Z", 0.1, 100_000.0, "taker")
    assert r.status == "exact_schedule" and r.version.startswith("v3") and abs(r.amount - 4.5) < 1e-9
    entry = costs.fill_fee("2025-08-01T12:00Z", 0.1, 100_000.0, "taker").amount
    exit_ = costs.fill_fee("2025-08-02T12:00Z", 0.1, 90_000.0, "taker").amount
    assert abs(entry + exit_ - (4.5 + 4.05)) < 1e-9  # not a flat 0.09% of equity


def test_fee_boundary_may_2025_requires_explicit_policy():
    ts = "2025-05-05T03:30Z"   # inside the v2 -> v3 uncertainty window
    with pytest.raises(UncertainFeeError):
        costs.fill_fee(ts, 1.0, 100_000.0, "taker")
    ex = costs.fill_fee(ts, 1.0, 100_000.0, "taker", policy="exclude")
    assert ex.amount is None and ex.status == "uncertain_fee"
    assert sorted(round(a, 6) for _, a in ex.candidates) == [35.0, 45.0]
    assert costs.fill_fee(ts, 1.0, 100_000.0, "taker", policy="max").amount == 45.0
    assert costs.fill_fee(ts, 1.0, 100_000.0, "taker", policy="earlier").amount == 35.0
    assert costs.fill_fee("2025-04-20T00:00Z", 1.0, 100_000.0, "taker").amount == 35.0  # v2 exact


def test_funding_once_per_settlement_sign_and_no_lookahead():
    t0 = pd.Timestamp("2025-08-01T01:00:00.009Z")
    funding = pd.DataFrame({"time": [t0.value // MS, (t0 + pd.Timedelta(hours=1)).value // MS],
                            "funding_rate_f64": [0.0001, 0.0001]})
    oracle = _oracle(["2025-08-01T00:59:00Z", "2025-08-01T01:00:30Z", "2025-08-01T01:59:00Z"], [100.0, 999.0, 110.0])
    fills = pd.DataFrame({"time_ns": [pd.Timestamp("2025-08-01T00:30Z").value], "qty": [2.0]})
    out = costs.funding_cashflows(fills, funding, oracle)
    assert len(out) == 2
    assert out.payment.iloc[0] == pytest.approx(-2.0 * 100.0 * 0.0001)  # long pays; later 999 snapshot unused
    assert out.payment.iloc[1] == pytest.approx(-2.0 * 110.0 * 0.0001)
    short = costs.funding_cashflows(fills.assign(qty=-2.0), funding, oracle)
    assert short.payment.iloc[0] == pytest.approx(+2.0 * 100.0 * 0.0001)


def test_missing_oracle_is_no_price_not_zero_and_same_ms_fill_flagged():
    t = pd.Timestamp("2025-08-01T01:00:00.009Z")
    funding = pd.DataFrame({"time": [t.value // MS], "funding_rate_f64": [0.0001]})
    oracle = _oracle(["2025-08-01T00:40:00Z"], [100.0])  # 20 min old > 5 min tolerance
    fills = pd.DataFrame({"time_ns": [pd.Timestamp("2025-08-01T00:30Z").value, t.value], "qty": [1.0, 5.0]})
    out = costs.funding_cashflows(fills, funding, oracle)
    assert out.status.iloc[0] == "no_price" and np.isnan(out.payment.iloc[0])
    assert out.position_qty.iloc[0] == 1.0 and bool(out.same_ms_fill.iloc[0])  # same-ms fill counted after
