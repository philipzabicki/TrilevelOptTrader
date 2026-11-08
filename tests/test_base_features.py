"""BASE features: hand-computable candles, gaps, streak, chunking/restart, prefix invariance, calendar, idempotency,
extensions (docs/base_features_contract.md)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from trilevel_v1 import base_features as bf
from trilevel_v1 import base_pipeline as bp

UTC = timezone.utc
T0 = datetime(2026, 1, 5, 23, 55, tzinfo=UTC)   # Monday 23:55 -> rows cross midnight into Tuesday


def bars(rows, t0=T0):
    """rows: (o, h, l, c, v) or None (source gap) or 'empty' (confirmed no-trade minute), consecutive minutes."""
    out = []
    for i, r in enumerate(rows):
        ms = t0 + timedelta(minutes=i)
        if r is None:
            out.append((ms, None, None, None, None, None, "source_gap", "source_gap"))
        elif r == "empty":
            out.append((ms, None, None, None, None, None, "no_trades_confirmed", "no_trades_confirmed"))
        else:
            out.append((ms, *map(float, r), "trades", "valid"))
    return pl.DataFrame(out, schema={"minute_start": bf.TS, "open": pl.Float64, "high": pl.Float64,
                                     "low": pl.Float64, "close": pl.Float64, "volume_btc": pl.Float64,
                                     "status": pl.String, "quality": pl.String}, orient="row")


def core(rows, **kw):
    return bf.build_base(bars(rows), **kw)[0]


def test_hand_computed_up_down_doji_flat_zero_volume():
    df = core([(100, 110, 95, 105, 2.0),   # up
               (105, 106, 90, 92, 0.0),    # down, zero volume
               (92, 93, 91, 92, 1.0),      # doji
               (92, 92, 92, 92, 3.0)])     # valid flat candle H = L
    r = df.rows(named=True)
    assert r[0]["candle_body_log_return"] == pytest.approx(math.log(105) - math.log(100), abs=1e-15)
    assert r[0]["candle_range_relative"] == pytest.approx(15 / 100)
    assert r[0]["candle_body_pressure"] == pytest.approx(5 / 15)
    assert r[0]["candle_close_location"] == pytest.approx((210 - 110 - 95) / 15)
    assert r[0]["log_volume_btc"] == pytest.approx(math.log1p(2.0))
    assert r[0]["log_return_1m"] is None and r[0]["log_volume_change_1m"] is None   # no context before the range
    assert r[0]["signed_candle_streak"] == 1
    assert r[1]["log_return_1m"] == pytest.approx(math.log(92) - math.log(105))
    assert r[1]["log_volume_btc"] == 0.0                                            # valid V = 0 -> 0
    assert r[1]["log_volume_change_1m"] == pytest.approx(0.0 - math.log1p(2.0))
    assert r[1]["candle_body_pressure"] == pytest.approx(-13 / 16) and r[1]["signed_candle_streak"] == -1
    assert r[2]["signed_candle_streak"] == 0 and r[2]["candle_body_log_return"] == 0.0
    assert (r[3]["candle_range_relative"], r[3]["candle_body_pressure"], r[3]["candle_close_location"]) == (0.0, 0.0, 0.0)
    assert r[3]["signed_candle_streak"] == 0
    assert df["input_state"].to_list() == ["candle"] * 4
    assert df.schema["signed_candle_streak"] == pl.Int32 and df.schema["day_of_week"] == pl.Int8
    assert all(df.schema[c] == pl.Float64 for c in bf.CANDLE_FLOAT)


def test_missing_previous_minute_gives_null_changes_and_breaks_streak():
    df = core([(100, 101, 99, 101, 1), (101, 102, 100, 102, 1), None, (102, 104, 101, 103, 1), (103, 105, 102, 104, 2)])
    r = df.rows(named=True)
    assert r[1]["signed_candle_streak"] == 2
    assert all(r[2][c] is None for c in (*bf.CANDLE_FLOAT, "signed_candle_streak"))   # gap: null, never 0
    assert r[2]["time_of_day_sin"] is not None and r[2]["input_state"] == "missing"     # calendar still defined
    assert r[3]["log_return_1m"] is None and r[3]["log_volume_change_1m"] is None       # no jump over the gap
    assert r[3]["candle_body_log_return"] == pytest.approx(math.log(103 / 102))         # own candle still valid
    assert r[3]["signed_candle_streak"] == 1                                            # new observed series
    assert r[4]["signed_candle_streak"] == 2 and r[4]["log_return_1m"] == pytest.approx(math.log(104) - math.log(103))


def test_streak_direction_change_doji_and_invalid_input():
    rows = [(1, 2, 1, 2, 1), (2, 3, 2, 3, 1), (3, 3, 2, 2, 1), (2, 2, 1, 1, 1), (1, 1, 1, 1, 1), (1, 2, 1, 2, 1),
            (2, 1.5, 1, 2, 1),   # invalid OHLC (H < max(O, C))
            (2, 3, 2, 3, 1)]
    df = core(rows)
    assert df["signed_candle_streak"].to_list() == [1, 2, -1, -2, 0, 1, None, 1]
    assert df["input_state"][6] == "invalid" and df["log_return_1m"][7] is None


def test_confirmed_no_trade_minute():
    df = core([(10, 11, 9, 10.5, 1.0), "empty", (10.5, 11, 10, 10.8, 2.0)])
    r = df.rows(named=True)
    assert r[1]["log_volume_btc"] == 0.0 and r[1]["log_volume_change_1m"] == pytest.approx(-math.log1p(1.0))
    assert r[1]["log_return_1m"] is None and r[1]["signed_candle_streak"] is None
    assert r[2]["log_volume_change_1m"] == pytest.approx(math.log1p(2.0))
    assert r[2]["log_return_1m"] is None and r[2]["signed_candle_streak"] == 1


def _random_rows(n, seed=1):
    rng = np.random.default_rng(seed)
    rows, c = [], 100.0
    for _ in range(n):
        u = rng.random()
        if u < 0.05:
            rows.append(None)
            continue
        o = c
        c = o * math.exp(rng.normal(0, 1e-3)) if rng.random() > 0.1 else o
        h, l = max(o, c) * (1 + abs(rng.normal(0, 5e-4))), min(o, c) * (1 - abs(rng.normal(0, 5e-4)))
        rows.append((o, h, l, c, float(rng.exponential(3.0))))
    return rows


def test_chunking_restart_and_incremental_equal_batch():
    b = bars(_random_rows(3000), t0=datetime(2026, 3, 1, 22, 0, tzinfo=UTC))
    full, st_full = bf.build_base(b)
    for cuts in ([1], [1440 - 120, 1440 + 7], list(range(17, 3000, 113))):
        parts, st = [], None
        for lo, hi in zip([0, *cuts], [*cuts, b.height]):
            df, st = bf.build_base(b.slice(lo, hi - lo), st)
            st = bf.BaseState.from_json(json.loads(json.dumps(st.to_json())))   # restart from a checkpoint
            parts.append(df)
        assert pl.concat(parts).equals(full)
        assert st.state_key() == st_full.state_key()
    inp = bf.bar_inputs(b)
    st = bf.BaseState()
    for i in range(b.height):
        row = st.update_closed_candle(int(inp["minute_start_ns"][i]), inp["o"][i], inp["h"][i], inp["l"][i],
                                      inp["c"][i], inp["v"][i], bool(inp["has_minute"][i]), bool(inp["has_candle"][i]))
        want = full.row(i, named=True)
        assert {k: row[k] for k in (*bf.CANDLE_FLOAT, "signed_candle_streak")} == \
               {k: want[k] for k in (*bf.CANDLE_FLOAT, "signed_candle_streak")}


def test_prefix_invariance():
    b = bars(_random_rows(2000, seed=7))
    full, _ = bf.build_base(b)
    for p in (1, 500, 1999):
        assert bf.build_base(b.head(p))[0].equals(full.head(p))


def test_calendar_uses_decision_time_utc():
    df = core([(1, 2, 1, 2, 1)] * 6)   # minutes 23:55..00:00
    r = df.rows(named=True)
    # candle 23:59 -> decision 00:00 Tuesday: m = 0
    i = 4
    assert r[i]["minute_start"].hour == 23 and r[i]["decision_time"].hour == 0
    assert r[i]["time_of_day_sin"] == 0.0 and r[i]["time_of_day_cos"] == 1.0 and r[i]["day_of_week"] == 1
    assert r[3]["day_of_week"] == 0   # decision 23:59 Monday
    # seconds and sub-seconds count; Sunday -> 6
    d = np.array([int(datetime(2026, 1, 4, 6, 0, 30, 500000, tzinfo=UTC).timestamp() * 1e6) * 1000], np.int64)
    sn, cs, dw = bf.calendar(d)
    m = 360.0 + 30.5 / 60
    assert sn[0] == pytest.approx(math.sin(2 * math.pi * m / 1440), abs=1e-15) and dw[0] == 6
    # a local DST change does not exist in UTC: 2026-03-29 01:00 UTC (Europe DST) is plain minute 60
    d2 = np.array([int(datetime(2026, 3, 29, 1, 0, tzinfo=UTC).timestamp()) * bf.NS_S], np.int64)
    assert bf.calendar(d2)[1][0] == pytest.approx(math.cos(2 * math.pi * 60 / 1440))


def test_decision_view_and_features_at_availability():
    b = bars([(1, 2, 1, 2, 1), (2, 3, 2, 3, 1), (3, 3, 2, 2, 1)])
    full, _ = bf.build_base(b)
    t_end = T0 + timedelta(minutes=2)          # bar end of minute 1
    dv = bf.decision_view(full, pl.Series([t_end, t_end - timedelta(milliseconds=1), t_end + timedelta(seconds=30)]))
    assert dv["source_minute_start"].to_list() == [T0 + timedelta(minutes=1), T0, T0 + timedelta(minutes=1)]
    assert dv["signed_candle_streak"].to_list() == [2, 1, 2]
    dv_lag = bf.decision_view(full, pl.Series([t_end]), availability_lag_s=1.0)   # not available yet with lag 1 s
    assert dv_lag["source_minute_start"][0] == T0
    # live: an unfinished / late candle is not available before its commit time
    st = bf.BaseState()
    ns = lambda t: int(t.timestamp()) * bf.NS_S
    st.update_closed_candle(ns(T0), 1, 2, 1, 2, 1, committed_at_ns=ns(T0) + bf.NS_MIN + 2 * bf.NS_S)
    assert st.features_at(ns(T0) + bf.NS_MIN + bf.NS_S)["source_minute_start_ns"] is None
    f = st.features_at(ns(T0) + bf.NS_MIN + 3 * bf.NS_S)
    assert f["source_minute_start_ns"] == ns(T0) and f["source_lag_s"] == 3.0 and f["signed_candle_streak"] == 1
    assert f["time_of_day_sin"] == pytest.approx(math.sin(2 * math.pi * (1436 + 3 / 60) / 1440))


def test_idempotent_resend_and_explicit_correction():
    st = bf.BaseState()
    ns = int(T0.timestamp()) * bf.NS_S
    a = st.update_closed_candle(ns, 1, 2, 1, 2, 1.0)
    key = st.state_key()
    assert st.update_closed_candle(ns, 1, 2, 1, 2, 1.0) == a and st.state_key() == key
    with pytest.raises(bf.CorrectionConflict):
        st.update_closed_candle(ns, 1, 2, 1, 1.5, 1.0)
    assert st.state_key() == key
    st.update_closed_candle(ns + bf.NS_MIN, 2, 3, 2, 3, 1.0)
    with pytest.raises(bf.OutOfOrder):
        st.update_closed_candle(ns, 1, 2, 1, 2, 1.0)


def test_kernel_rejects_duplicate_minutes_in_batch():
    b = bars([(1, 2, 1, 2, 1), (2, 3, 2, 3, 1)])
    b = pl.concat([b, b.tail(1)])
    with pytest.raises(bf.OutOfOrder):
        bf.build_base(b)


def test_extensions_trade_funding_schedule():
    state = np.array([1, 1, 2, 0, 3, 1], np.int8)
    ltc, imb = bf.trade_extensions(state, np.array([3, 1, 0, 0, 0, 2]), np.array([400, 100, 0, 0, 0, 0]),
                                   np.array([300, 0, 0, 0, 0, 0]))
    assert ltc[0] == pytest.approx(math.log1p(3)) and ltc[2] == 0.0 and np.isnan(ltc[3]) and np.isnan(ltc[4])
    assert imb[0] == pytest.approx((300 - 100) / 400) and imb[1] == -1.0 and imb[2] == 0.0
    assert np.isnan(imb[3]) and imb[5] == 0.0
    h = bf.NS_HOUR
    rec = np.array([10 * h + 38_000_000, 11 * h + 40_000_000])                  # settlements 10:00:00.038, 11:00:00.040
    lag = 60 * bf.NS_S
    d = np.array([10 * h, 10 * h + bf.NS_MIN, 10 * h + 2 * bf.NS_MIN, 11 * h + 30 * bf.NS_MIN, 13 * h])
    x = bf.last_known(d, rec + lag, np.array([1e-5, 2e-5]), known_until_ns=12 * h)
    assert np.isnan(x[0]) and np.isnan(x[1]) and x[2] == 1e-5 and x[3] == 2e-5 and np.isnan(x[4])
    t = bf.time_to_next_funding(np.array([10 * h, 10 * h + 1, 10 * h + 59 * bf.NS_MIN + 59 * bf.NS_S]), 0)
    assert list(t) == [3600.0, 3600.0 - 1e-9, 1.0]
    with pytest.raises(ValueError):
        bf.last_known(d, rec[::-1], np.array([1.0, 2.0]))


def test_oracle_basis_causal_and_age_limited():
    sn = np.array([0, 60, 120, 600]) * bf.NS_S
    px = np.array([100.0, 101.0, -1.0, 102.0])
    d = np.array([59, 60, 130, 300, 610]) * bf.NS_S
    b, age = bf.oracle_basis(d, np.full(5, 101.0), np.ones(5, bool), sn, px, 65.0)
    assert b[0] == pytest.approx(math.log(101 / 100)) and b[1] == 0.0          # snapshot at d itself is usable
    assert age[2] == 70 and np.isnan(b[2])                                     # bad px skipped, too old
    assert np.isnan(b[3]) and b[4] == pytest.approx(math.log(101 / 102))       # no carry over a long gap


def test_reference_polars_agrees_with_kernel():
    b = bars(_random_rows(5000, seed=3))
    full, _ = bf.build_base(b)
    ref = bp.reference_polars(b)
    r = bp._cmp(full.select("minute_start", *bf.CANDLE_FLOAT, "signed_candle_streak"), ref,
                [*bf.CANDLE_FLOAT, "signed_candle_streak"], 1e-12, 1e-10)
    assert r["ok"], r


# ------------------------------------------------------------------------------------------------ live engine
def _cfg():
    return bf.load_config()


def _tr(tid, t_ms, px, sz, side="B", sys_=False):
    return {"coin": "BTC", "side": side, "px": px, "sz": sz, "time": t_ms, "tid": tid, "sys": sys_}


def test_live_engine_commit_rule_late_duplicate_reconnect_and_checkpoint():
    from trilevel_v1 import base_live as bl
    cfg = _cfg()
    m0 = 29_400_000                                   # epoch minute
    ms = lambda m, s=0.0: int((m * 60 + s) * 1000)    # exchange ms
    rt = lambda m, s: int((m * 60 + s) * bf.NS_S)     # local ns
    recs = [{"rt": rt(m0, 10), "ch": "open"}, {"rt": rt(m0, 11), "ch": "sub_trades"},
            {"rt": rt(m0, 20), "ch": "trades", "data": [_tr(1, ms(m0, 19), "100.0", "1.0")]},       # minute m0 incomplete
            {"rt": rt(m0 + 1, 5), "ch": "trades", "data": [_tr(2, ms(m0 + 1, 4), "101.0", "0.5", "A"),
                                                         _tr(3, ms(m0 + 1, 30), "103.0", "0.25"),
                                                         _tr(9, ms(m0 + 1, 31), "999.0", "5.0", sys_=True)]},
            {"rt": rt(m0 + 1, 40), "ch": "trades", "data": [_tr(3, ms(m0 + 1, 30), "103.0", "0.25")]},   # duplicate
            {"rt": rt(m0 + 2, 1), "ch": "trades", "data": [_tr(4, ms(m0 + 1, 59.9), "102.0", "0.25")]},  # before commit
            {"rt": rt(m0 + 2, 2.5), "ch": "tick"},                                                     # commits m0, m0+1
            {"rt": rt(m0 + 2, 3), "ch": "trades", "data": [_tr(5, ms(m0 + 1, 59.95), "50.0", "1.0")]},  # late
            {"rt": rt(m0 + 3, 2.5), "ch": "tick"},                                                     # m0+2: no trades
            {"rt": rt(m0 + 3, 10), "ch": "close"}, {"rt": rt(m0 + 3, 12), "ch": "open"},
            {"rt": rt(m0 + 3, 13), "ch": "sub_trades"},
            {"rt": rt(m0 + 4, 2.5), "ch": "tick"},                                                     # m0+3 incomplete
            {"rt": rt(m0 + 4, 30), "ch": "trades", "data": [_tr(6, ms(m0 + 4, 29), "104.0", "1.0")]},
            {"rt": rt(m0 + 5, 2.5), "ch": "tick"}]
    e = bl.replay(cfg, recs)
    st = [r["features"]["input_state"] for r in e.out]
    assert st == ["missing", "candle", "no_trade_minute", "missing", "candle"]
    c = e.out[1]
    assert (c["open"], c["high"], c["low"], c["close"], c["trade_count"]) == (101.0, 103.0, 101.0, 102.0, 3)
    assert c["volume_btc_e8"] == 100_000_000 and c["taker_buy_volume_btc_e8"] == 50_000_000
    assert c["ext"]["taker_imbalance_1m"] == 0.0 and c["ext"]["log_trade_count_1m"] == pytest.approx(math.log1p(3))
    assert c["committed_at_ns"] == rt(m0 + 2, 2.5) and c["view_at_bar_end"]["source_minute_start_ns"] != c["minute_start_ns"]
    assert c["view_at_commit"]["source_minute_start_ns"] == c["minute_start_ns"]
    assert e.out[2]["features"]["log_volume_btc"] == 0.0 and e.out[2]["ext"]["taker_imbalance_1m"] == 0.0
    assert e.out[4]["features"]["log_return_1m"] is None and e.out[4]["features"]["signed_candle_streak"] == 0  # one trade = doji
    assert e.counters["duplicates"] == 1 and e.counters["late_corrections"] == 1
    assert e.counters["excluded_party_trades"] == 1
    # restart from a checkpoint after every message, with and without an overlapping re-feed
    full = orjson_dump(e.out)
    for k in range(1, len(recs)):
        a = bl.replay(cfg, recs[:k])
        ck = json.loads(json.dumps(a.to_json()))
        b = bl.replay(cfg, recs[k:], bl.LiveEngine.from_json(cfg, ck))
        assert orjson_dump(a.out + b.out) == full
        b2 = bl.replay(cfg, recs[max(0, k - 3):], bl.LiveEngine.from_json(cfg, ck))
        assert orjson_dump(a.out + b2.out) == full


def orjson_dump(x):
    import orjson
    return orjson.dumps(x)


def test_live_recording_sample_replays_to_the_online_output():
    """2026-11-08 live session (bbo/candle payloads dropped, their receive times kept: they advance the commit clock; no user addresses): replaying the
    received messages reproduces the online committed rows byte for byte."""
    import gzip
    from pathlib import Path
    import orjson
    from trilevel_v1 import base_live as bl
    d = Path(__file__).parent / "data"
    recs = [orjson.loads(x) for x in gzip.decompress((d / "base_live_sample.jsonl.gz").read_bytes()).splitlines() if x]
    online = [orjson.loads(x) for x in gzip.decompress((d / "base_live_sample_online.jsonl.gz").read_bytes()).splitlines() if x]
    e = bl.replay(_cfg(), recs)
    assert len(online) >= 4 and sum(r["has_candle"] for r in online) >= 2
    assert orjson.dumps(e.out) == orjson.dumps(online)
