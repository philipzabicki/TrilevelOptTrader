"""Synthetic end-to-end smoke test: bars with a gap -> features -> 1x sizing -> fees -> funding -> PnL.
An integration check, not an investment result."""
import numpy as np
import pandas as pd

from trilevel_v1 import features, sim
from trilevel_v1.config import V1Config


def synthetic_bars(n=600, gap=(200, 215), seed=1):
    rng = np.random.default_rng(seed)
    ms = pd.date_range("2025-08-01", periods=n, freq="min", tz="UTC")
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.0015, n)))
    b = pd.DataFrame({"minute_start": ms, "open": np.r_[px[0], px[:-1]], "close": px})
    b["high"], b["low"] = b[["open", "close"]].max(axis=1) * 1.0003, b[["open", "close"]].min(axis=1) * 0.9997
    b["status"], b["quality"] = "trades", "valid"
    b.loc[gap[0]:gap[1] - 1, ["status", "quality"]] = "source_gap"
    b.loc[gap[0]:gap[1] - 1, ["open", "high", "low", "close"]] = np.nan
    b.loc[50, ["status", "quality"]] = "no_trades_confirmed"
    b.loc[50, ["open", "high", "low", "close"]] = np.nan
    return b


def test_features_respect_gaps_and_warmup():
    b = synthetic_bars()
    r = features.log_return(b, 15)
    assert r.iloc[200:215 + 15].isna().all()      # inside the gap and the warm-up after it
    assert r.iloc[215 + 15:].notna().all()
    assert r.iloc[60:200].notna().all()            # confirmed-empty minute (50) does not break the window
    rep = features.warmup_report(b, {"ret_15m": 16, "vol_60m": 61})
    assert rep["unusable_minutes"] == 15 and rep["vol_60m"]["excluded_by_warmup"] > rep["ret_15m"]["excluded_by_warmup"]
    gs = features.gap_segments(b)
    assert len(gs) == 1 and gs.minutes.iloc[0] == 15


def test_smoke_flow_sizing_costs_pnl():
    b = synthetic_bars()
    tgt = pd.Series(np.where((np.arange(len(b)) // 120) % 2 == 0, 1.0, -1.0), index=b.index)  # exercise flips
    hours = pd.date_range("2025-08-01T01:00:00.005", periods=9, freq="h", tz="UTC")
    funding = pd.DataFrame({"time": hours.as_unit("ns").asi8 // 1_000_000, "funding_rate_f64": 0.0000125})
    oracle = pd.DataFrame({"time": b.minute_start, "oracle_px": b.close.ffill()})
    oracle = oracle[~oracle.time.between("2025-08-01T03:30Z", "2025-08-01T04:30Z")]  # missing oracle stretch
    res = sim.simulate(b, tgt, V1Config(), funding, oracle, equity0=10_000.0, slippage_bps=2.0)
    s = res.summary
    assert 4 <= s["n_fills"] <= 40 and s["fees"] > 0
    assert abs(s["accounting_residual"]) < 1e-6                 # PnL from qty, fees and funding reconcile
    assert s["max_gross_lev_at_fill"] <= 1.0 + 1e-9             # cap holds at every fill incl. costs/rounding
    assert s["funding_no_price_events"] >= 1                     # missing oracle is reported, not zero-priced
    assert (res.funding.status == "approx_oracle_snapshot").sum() >= 5
    assert s["path_uncertain_minutes"] >= 15                     # open position through the gap is flagged
    assert s["liquidation"]["liquidation_possible"] in (True, False)
    # every fill happens at a bar open (+/- slippage), never at the high/low
    opens = b.set_index(b.minute_start.dt.as_unit("ns").astype("int64"))["open"]
    for f in res.fills.itertuples():
        o = opens.loc[f.time_ns]
        assert abs(f.px / o - 1) <= 2.0 / 1e4 + 1e-12
    # fees per leg from actual notional (v3 base taker 0.045%)
    assert np.allclose(res.fills.fee, (res.fills.qty.abs() * res.fills.px * 0.00045))


def test_short_top_up_into_gap_up_open_is_clipped_at_execution():
    # short at the cap after a fall; the price then gaps up between decision close and next open
    # (a sell's price limit is satisfied, but the existing short loses equity): the fill must not breach 1x
    px = [100_000.0] * 9 + [95_000.0] + [96_500.0] * 5
    ms = pd.date_range("2025-08-01", periods=len(px), freq="min", tz="UTC")
    b = pd.DataFrame({"minute_start": ms, "close": px, "open": px})
    b.loc[10, "open"] = 96_500.0                       # gap: close 95,000 -> open 96,500
    b["high"], b["low"], b["status"], b["quality"] = b[["open", "close"]].max(axis=1),         b[["open", "close"]].min(axis=1), "trades", "valid"
    tgt = pd.Series(-1.0, index=b.index)
    empty_f = pd.DataFrame({"time": pd.Series([], dtype="int64"), "funding_rate_f64": pd.Series([], dtype=float)})
    res = sim.simulate(b, tgt, V1Config(), empty_f, pd.DataFrame({"time": ms, "oracle_px": px}),
                       slippage_bps=2.0, rebalance_band=0.01)
    assert res.summary["max_gross_lev_at_fill"] <= 1.0 + 1e-9
    assert res.summary["orders_clipped_at_execution"] + res.summary["orders_cancelled"] >= 1
