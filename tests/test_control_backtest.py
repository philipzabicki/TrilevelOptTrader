"""Stage-4 control benchmark: FLAT / HOLD_LONG / HOLD_SHORT accounting on small synthetic inputs."""
import math

import numpy as np
import pandas as pd
import pytest

from hlhist import control_backtest as cb
from trilevel_v1 import benchmark as bm

CFG = bm.BenchmarkConfig()


def bars(start="2025-08-01", n=300, slope=10.0, gap=None):
    ms = pd.date_range(start, periods=n, freq="min", tz="UTC")
    c = 100_000.0 + slope * np.arange(n)
    b = pd.DataFrame({"minute_start": ms, "open": c - slope / 2, "close": c, "status": "trades", "quality": "valid"})
    b["high"], b["low"] = b[["open", "close"]].max(axis=1) + 5, b[["open", "close"]].min(axis=1) - 5
    if gap:
        b.loc[gap[0]:gap[1] - 1, ["status", "quality"]] = ["source_gap", "source_gap"]
        b.loc[gap[0]:gap[1] - 1, ["open", "high", "low", "close"]] = np.nan
    return b


def funding(start="2025-08-01", hours=6, rate=1e-4, offset_ms=5):
    t = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=hours, freq="h") + pd.Timedelta(milliseconds=offset_ms)
    return pd.DataFrame({"time": t.as_unit("ns").asi8 // 1_000_000, "funding_rate_f64": rate})


def oracle_of(b, drop=None):
    o = pd.DataFrame({"time": b.minute_start + pd.Timedelta(seconds=1), "oracle_px": b.close.ffill() + 3.0})
    return o if drop is None else o[~o.time.between(*drop)]


def run(b, f, o, cfg=CFG):
    return bm.run_all(b, f, o, cfg)


def test_flat_is_exactly_constant_with_zero_costs():
    r = run(bars(), funding(), oracle_of(bars()))
    s = r["summary"]["FLAT"]
    assert s["equity_final"] == CFG.equity0 and s["fees"] == 0 and s["funding_net"] == 0 and s["price_pnl"] == 0
    assert (r["path"]["FLAT"].equity == CFG.equity0).all()
    led = r["ledger"][r["ledger"].scenario == "FLAT"]
    assert set(led.event_type) == {"start", "end"}


def test_rising_price_long_wins_short_loses_with_opposite_price_pnl():
    b = bars(slope=10.0)
    r = run(b, funding(rate=0.0), oracle_of(b))
    L, S = r["summary"]["HOLD_LONG"], r["summary"]["HOLD_SHORT"]
    assert L["qty_btc"] == -S["qty_btc"] > 0
    assert L["price_pnl"] > 0 > S["price_pnl"] and math.isclose(L["price_pnl"], -S["price_pnl"], rel_tol=0, abs_tol=1e-9)
    w = r["window"]                                    # settlement 00:00:00.005 sits in minute 0 -> entry at 00:01
    assert w["entry_idx"] == 1 and w["exit_idx"] == len(b) - 1
    assert L["entry_fill_px"] == b.open.iloc[1] and L["exit_fill_px"] == b.close.iloc[-1]   # open in, close out


def test_funding_signs_only_while_open_once_per_settlement():
    b = bars(n=300)                                    # 00:00 .. 04:59
    for rate, sign_long in ((2e-4, -1), (-2e-4, 1)):
        f = funding(hours=7, rate=rate)                # 00:00 (entry minute) .. 06:00 (after the exit)
        r = run(b, f, oracle_of(b))
        led = r["ledger"]
        for s, sgn in (("HOLD_LONG", sign_long), ("HOLD_SHORT", -sign_long)):
            fr = led[(led.scenario == s) & (led.event_type == "funding")]
            # 00:00 settlement is inside the entry minute -> entry moved to 00:01; 05:00 and 06:00 after the exit
            assert len(fr) == 4 and fr.event_time.is_unique
            assert (np.sign(fr.funding_cashflow) == sgn).all()
            q = r["summary"][s]["qty_btc"]
            assert np.allclose(fr.funding_cashflow, -q * fr.funding_reference_price * rate)
        assert r["window"]["moved_for_settlement_ambiguity"]["entry"] == 1
        assert r["summary"]["FLAT"]["funding_net"] == 0


def test_two_fees_on_fill_notional_with_dated_rates_and_no_holding_fee():
    b = bars(start="2025-05-05T00:00", n=600)          # entry before the uncertain window, exit after it ...
    b = pd.concat([b.iloc[:60], bars(start="2025-05-05T08:00", n=60)], ignore_index=True)  # ... (jump over it)
    r = run(b, funding(start="2025-05-05T01:00", hours=1, rate=0.0), oracle_of(b))
    s = r["summary"]["HOLD_LONG"]
    assert s["entry_fee_rate"] == 0.00035 and s["exit_fee_rate"] == 0.00045
    assert math.isclose(s["fee_entry"], abs(s["qty_btc"]) * s["entry_fill_px"] * 0.00035)
    assert math.isclose(s["fee_exit"], abs(s["qty_btc"]) * s["exit_fill_px"] * 0.00045)
    led = r["ledger"][r["ledger"].scenario == "HOLD_LONG"]
    assert led.fee_amount.notna().sum() == 2 and set(led[led.fee_amount.notna()].event_type) == {"fill_entry", "fill_exit"}


def test_sizing_one_x_after_fee_and_lot_rounding():
    b = bars()
    r = run(b, funding(rate=0.0), oracle_of(b))
    s = r["summary"]["HOLD_LONG"]
    f, p, e = s["entry_fee_rate"], s["entry_fill_px"], CFG.equity0
    assert s["qty_btc"] <= e / (p * (1 + f)) < s["qty_btc"] + 1e-5      # largest lot within the bound
    assert s["entry_exposure_after_fee"] <= 1.0


def test_perpetual_cash_is_not_spot_and_exit_does_not_double_count():
    b = bars()
    r = run(b, funding(rate=1e-4), oracle_of(b))
    for sc in ("HOLD_LONG", "HOLD_SHORT"):
        s = r["summary"][sc]
        led = r["ledger"][r["ledger"].scenario == sc].set_index("event_type")
        assert math.isclose(led.loc["fill_entry", "cash_after"], CFG.equity0 - s["fee_entry"])   # not - notional
        assert math.isclose(s["equity_final"], CFG.equity0 + s["price_pnl"] - s["fees"] + s["funding_net"], abs_tol=1e-9)
        p = r["path"][sc]
        assert abs(p.equity.iloc[-1] - s["equity_final"]) < 1e-9 and p.unrealized_pnl.iloc[-1] == 0
        assert abs(s["accounting_residual"]) < 1e-9


def test_quantity_constant_while_open():
    b = bars()
    r = run(b, funding(), oracle_of(b))
    for sc in ("HOLD_LONG", "HOLD_SHORT"):
        q = r["path"][sc].qty
        held = q[q != 0]
        assert held.nunique() == 1 and held.iloc[0] == r["summary"][sc]["qty_btc"]
        assert (q.diff().fillna(q) != 0).sum() == 2        # one entry, one exit
    # repeated signals / drift on the generic simulator: see test_v1_smoke.test_quantity_constant_while_open_...


def test_funding_fallback_uses_past_close_and_never_turns_missing_into_zero():
    b = bars(n=300)
    o = oracle_of(b, drop=(pd.Timestamp("2025-08-01T01:30Z"), pd.Timestamp("2025-08-01T02:30Z")))
    f = funding(start="2025-08-01T01:00", hours=3, rate=1e-4)    # 01:00 oracle, 02:00 proxy, 03:00 oracle
    ref = bm.funding_reference(f.time.values * 1_000_000, o, b)
    assert list(ref.price_source) == ["oracle_snapshot", "trade_close_proxy", "oracle_snapshot"]
    # proxy = close of 01:59 (minute ended at 02:00:00.000 <= settlement 02:00:00.005), not the 02:00 bar
    assert ref.proxy_px[1] == b.set_index("minute_start").close[pd.Timestamp("2025-08-01T01:59Z")]
    assert 0 < ref.proxy_age_s[1] < 1 and not ref.proxy_after_gap[1]
    # no earlier price at all -> unpriced, not zero, and the funding status is not COMPLETE
    early = funding(start="2025-07-31T23:00", hours=1)
    r0 = bm.funding_reference(early.time.values * 1_000_000, o.iloc[:0], b)
    assert r0.price_source[0] == "no_price" and np.isnan(r0.ref_px[0])
    b2 = bars(n=200)
    b2.loc[0:100, ["status", "quality"]] = ["source_gap", "source_gap"]
    b2.loc[0:100, ["open", "high", "low", "close"]] = np.nan
    b2 = pd.concat([bars(start="2025-07-31T22:00", n=5), b2], ignore_index=True)    # one price long before
    r = run(b2, funding(start="2025-07-31T23:00", hours=5), oracle_of(b2).iloc[:0])    # 23:00 .. 03:00, no oracle
    led = r["ledger"][(r["ledger"].scenario == "HOLD_LONG") & (r["ledger"].event_type == "funding")]
    assert r["summary"]["HOLD_LONG"]["funding_status"] == "COMPLETE_UNDER_DECLARED_APPROXIMATION"
    assert led.quality_flags.str.contains("proxy_price").all() and len(led) == 5
    # 23:00 .. 01:00 are priced with the last close before the gap (22:04), flagged, never a later price
    assert (led.funding_reference_price.iloc[:3] == b2.close.iloc[4]).all()
    assert led.quality_flags.iloc[:3].str.contains("proxy_after_gap").all()
    # a missing settlement record (no rate) is reported as missing, not priced
    r2 = run(b2, funding(start="2025-07-31T23:00", hours=5).drop(index=[1]), oracle_of(b2).iloc[:0])
    s2 = r2["summary"]["HOLD_LONG"]
    assert s2["settlements_missing_rate"] == 1 and s2["funding_status"] == "PARTIAL"


def test_unpriced_settlement_is_reported_not_zero():
    b = bars(n=300)
    f = funding(start="2025-08-01T01:00", hours=2)
    ref_all = bm.funding_reference(f.time.values * 1_000_000, oracle_of(b).iloc[:0], b.iloc[:0])
    assert (ref_all.price_source == "no_price").all()
    win = bm.select_window(b, f.time.values * 1_000_000)
    led, path, s = bm.run_scenario("HOLD_SHORT", b, f, ref_all, win, CFG)
    assert s["settlements_unpriced"] == 2 and s["funding_status"] == "PARTIAL" and s["funding_net"] == 0.0
    assert led[led.event_type == "funding"].funding_cashflow.isna().all()


def test_gap_keeps_position_and_settlement():
    b = bars(n=300, gap=(110, 140))                     # 01:50 .. 02:19 missing, settlement 02:00 inside
    r = run(b, funding(start="2025-08-01T01:00", hours=3), oracle_of(b).iloc[:0])   # proxy only
    p = r["path"]["HOLD_LONG"]
    assert (p.qty.iloc[110:140] != 0).all() and p.stale.iloc[110:140].all() and p.equity_strict.iloc[110:140].isna().all()
    led = r["ledger"][(r["ledger"].scenario == "HOLD_LONG") & (r["ledger"].event_type == "funding")]
    g = led[led.event_time.dt.hour == 2].iloc[0]
    assert "proxy_after_gap" in g.quality_flags and g.funding_reference_price == b.close.iloc[109]
    assert len(led) == 3


def test_unready_tail_is_excluded():
    b = bars(start="2025-08-01T23:00", n=150)           # 23:00 .. 01:29 next day
    b["status"] = "trades"
    b.loc[140:, "status"] = "after_last_source"
    a, meta = cb.freeze_range(b)
    assert a.minute_start.max() == pd.Timestamp("2025-08-01T23:59Z")
    assert meta["range_end_exclusive"] == "2025-08-02 00:00:00+00:00" and meta["unready_tail_minutes_excluded"] == 80


def test_rerun_is_identical_and_analytic_check_agrees():
    b = bars(n=400, gap=(150, 160))
    f = funding(hours=7, rate=1.3e-5)
    o = oracle_of(b, drop=(pd.Timestamp("2025-08-01T02:30Z"), pd.Timestamp("2025-08-01T03:30Z")))
    r1, r2 = run(b, f, o), run(b, f, o)
    assert r1["digest"] == r2["digest"]
    for sc, side in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        a = cb.analytic_check(b, f, o, r1["window"], CFG, side)
        s = r1["summary"][sc]
        for k in ("qty_btc", "price_pnl", "fees", "funding_net", "equity_final"):
            assert s[k] == pytest.approx(a[k], abs=1e-9)
    ident = cb.path_identity(r1)
    assert max(ident.values()) < 1e-8


def test_slippage_worsens_fills_in_trade_direction():
    b = bars()
    r = run(b, funding(rate=0.0), oracle_of(b), bm.BenchmarkConfig(slippage_bps=10))
    L, S = r["summary"]["HOLD_LONG"], r["summary"]["HOLD_SHORT"]
    assert L["entry_fill_px"] > b.open.iloc[0] > S["entry_fill_px"]           # buy higher / sell lower
    assert L["exit_fill_px"] < b.close.iloc[-1] < S["exit_fill_px"]           # closing short buys higher
    with pytest.raises(ValueError):
        bm.BenchmarkConfig(market_impact_bps=1.0)
