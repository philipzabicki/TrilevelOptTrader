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
    assert s["max_gross_lev_at_entry_fill"] <= 1.0 + 1e-9       # cap holds at every entry incl. costs/rounding
    assert s["n_entries"] >= 3 and s["n_flips"] >= 2 and s["n_drift_reductions"] == 0
    changed = res.log.qty.diff().fillna(res.log.qty).ne(0)       # the held qty changes only at fill minutes
    fill_min = res.log.minute_start.dt.as_unit("ns").astype("int64").isin(res.fills.time_ns)
    assert not (changed & ~fill_min).any()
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



def _bars(px, opens=None):
    ms = pd.date_range("2025-08-01", periods=len(px), freq="min", tz="UTC")
    b = pd.DataFrame({"minute_start": ms, "close": px, "open": px if opens is None else opens})
    b["high"], b["low"] = b[["open", "close"]].max(axis=1), b[["open", "close"]].min(axis=1)
    b["status"], b["quality"] = "trades", "valid"
    return b


def _run(b, sig, cfg=V1Config()):
    empty_f = pd.DataFrame({"time": pd.Series([], dtype="int64"), "funding_rate_f64": pd.Series([], dtype=float)})
    return sim.simulate(b, pd.Series(sig, index=b.index, dtype=float), cfg, empty_f,
                        pd.DataFrame({"time": b.minute_start, "oracle_px": b.close}), slippage_bps=2.0)


def test_entry_into_gap_up_open_is_resized_at_execution():
    # buy sized at close 100,000; next open is 2 bps higher (inside the protection price): the qty sized at
    # the close no longer fits 1x at the execution price and is clipped
    px = [100_000.0] * 6
    opens = list(px)
    opens[2] = 100_020.0
    res = _run(_bars(px, opens), [0, 1, 1, 1, 1, 1])
    assert res.summary["n_entries"] == 1 and res.summary["entries_clipped_at_execution"] == 1
    assert res.summary["max_gross_lev_at_entry_fill"] <= 1.0 + 1e-9


def test_quantity_constant_while_open_no_adding_no_drift_reduction():
    # long at 1x, price doubles (equity grows) and the entry signal repeats: no adding;
    # short at 1x, price rises 30% (realised leverage ~1.9x): no forced reduction in the V1 default
    up = [100_000.0] * 5 + list(np.linspace(100_000, 200_000, 30)) + [200_000.0] * 5
    for sig, side in ((1, "long"), (-1, "short")):
        px = up if side == "long" else [100_000.0] * 5 + list(np.linspace(100_000, 130_000, 30)) + [130_000.0] * 5
        res = _run(_bars(px), [sig] * len(px))
        assert res.summary["n_fills"] == 1 and res.summary["n_drift_reductions"] == 0
        held = res.log.qty.iloc[2:]
        assert held.nunique() == 1 and held.iloc[0] != 0
    assert res.summary["max_gross_lev_logged"] > 1.5          # drift above 1x is allowed and logged
    on = _run(_bars(px), [-1] * len(px), V1Config(drift_reduction=True))
    assert on.summary["n_drift_reductions"] >= 1             # optional policy still available


def test_flip_is_close_then_new_entry_with_two_fees_and_disabled_side_only_exits():
    px = [100_000.0] * 4 + [110_000.0] * 4
    res = _run(_bars(px), [1, 1, 1, 1, -1, -1, -1, -1])
    f = res.fills
    assert list(f.kind) == ["entry", "flip", "entry"] and res.summary["n_flips"] == 1
    assert f.time_ns.iloc[1] == f.time_ns.iloc[2] and (f.fee > 0).all()
    assert f.qty.iloc[1] == -f.qty.iloc[0] and f.qty.iloc[2] < 0   # the close is exactly the held qty
    assert res.summary["max_gross_lev_at_entry_fill"] <= 1.0 + 1e-9
    long_only = _run(_bars(px), [1, 1, 1, 1, -1, -1, -1, -1], V1Config(allow_short=False))
    assert list(long_only.fills.kind) == ["entry", "exit"] and long_only.log.qty.iloc[-1] == 0
