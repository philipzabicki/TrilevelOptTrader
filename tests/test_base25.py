"""BASE25 (base-2.0) HTF columns: independent brute-force reference, bucket boundaries, availability at the close,
first partial bucket, gaps, chunk / single-row / restart equality, future invariance (instruction 2026-11-14 §14.1-4).
Real-data equality with base-1.0 and the Polars reference: base25_check.check (checks.json)."""
from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from trilevel_v1 import base25 as b25
from trilevel_v1 import base_features as bf

NS_MIN = bf.NS_MIN
START = 1742640480 * 1_000_000_000          # 2025-03-22 10:48 UTC (the real grid start: partial 1h / 4h / 1d)


def synth_bars(n=3 * 1440, seed=0, gaps=(), start_ns=START, flat=()):
    rng = np.random.default_rng(seed)
    c = 80000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 2e-4, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 3e-4, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 3e-4, n)))
    for i in flat:
        o[i] = h[i] = l[i] = c[i] = 81234.5
    st = np.array(["trades"] * n, dtype=object)
    for g in gaps:
        st[g] = "source_gap"
    ok = st == "trades"
    ms = start_ns + np.arange(n, dtype=np.int64) * NS_MIN
    df = pl.DataFrame({"minute_start": pl.Series(ms).cast(pl.Datetime("ns", "UTC")).cast(pl.Datetime("us", "UTC")),
                       "open": np.where(ok, o, np.nan), "high": np.where(ok, h, np.nan),
                       "low": np.where(ok, l, np.nan), "close": np.where(ok, c, np.nan),
                       "volume_btc": np.where(ok, 1.5, np.nan), "status": st.tolist(),
                       "quality": np.where(ok, "valid", "source_gap").tolist(),
                       "trade_count": np.where(ok, 7, 0), "volume_btc_e8": np.where(ok, 150000000, 0),
                       "taker_buy_volume_btc_e8": np.where(ok, 70000000, 0)})
    return df.with_columns(pl.col(c).fill_nan(None) for c in ("open", "high", "low", "close", "volume_btc"))


def brute(df: pl.DataFrame):
    """Independent reference: for row t the bucket [e - I, e) with e = the largest multiple of I <= minute + 1."""
    m = df["minute_start"].dt.epoch("ns").to_numpy() // NS_MIN
    st = df["status"].to_list()
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    first = int(m[0])
    pos = {int(mm): i for i, mm in enumerate(m)}
    out = {}
    for s, I in b25.HTF:
        body = np.full(len(m), np.nan)
        rng_ = np.full(len(m), np.nan)
        stat = np.zeros(len(m), np.int8)
        for t in range(len(m)):
            e = ((int(m[t]) + 1) // I) * I
            b0 = e - I
            if b0 < first:
                stat[t] = 1
                continue
            idx = [pos.get(x) for x in range(b0, e)]
            if any(i is None or st[i] != "trades" for i in idx):
                stat[t] = 2
                continue
            body[t] = math.log(c[idx[-1]] / o[idx[0]])
            rng_[t] = math.log(max(h[i] for i in idx) / min(l[i] for i in idx))
        out[s] = (body, rng_, stat)
    return out


def htf(df, state=None):
    inp = bf.bar_inputs(df)
    bs = bf.BaseState()
    res = bf.run_kernel(inp, bs)
    st = state or b25.HTFState()
    f, s = b25.run_htf(inp, res["state"], st)
    return f, s, st


def check_against_brute(df):
    f, s, _ = htf(df)
    ref = brute(df)
    for k, (sname, _) in enumerate(b25.HTF):
        body, rng_, stat = ref[sname]
        assert np.array_equal(s[:, k], stat), sname
        assert np.array_equal(np.isnan(f[:, 2 * k]), np.isnan(body)), sname
        ok = ~np.isnan(body)
        assert np.allclose(f[ok, 2 * k], body[ok], rtol=0, atol=1e-12)
        assert np.allclose(f[ok, 2 * k + 1], rng_[ok], rtol=0, atol=1e-12)
    return f, s


def test_feature_list_order():
    cfg = b25.load_config()
    cfg1 = bf.load_config()
    assert len(b25.FEATURES) == 25 and len(b25.HTF_COLUMNS) == 10
    assert list(b25.FEATURES[:15]) == cfg1["core_feature_columns"] + cfg1["enabled_extension_columns"]
    assert list(b25.FEATURES) == cfg["feature_columns"]
    assert not set(b25.TECH) & set(b25.FEATURES)


def test_brute_reference_all_intervals_partial_start():
    df = synth_bars()
    f, s = check_against_brute(df)
    # start 10:48: the first bucket of every interval is partial; first complete close (row = its last minute):
    # 5m [10:50, 10:55) -> row 6; 15m [11:00, 11:15) -> 26; 1h [11:00, 12:00) -> 71; 4h [12:00, 16:00) -> 311;
    # 1D next UTC day -> 2231 (the same counts as the initial nulls of the real development range)
    first_valid = [int(np.argmax(s[:, k] == 0)) for k in range(len(b25.HTF))]
    assert first_valid == [6, 26, 71, 311, 2231]
    assert np.all(s[:6, 0] == 1) and np.all(np.isnan(f[:6, 0]))


def test_availability_exactly_at_close_and_constant_between():
    df = synth_bars(n=2 * 1440, seed=3)
    f, s, _ = htf(df)
    m = df["minute_start"].dt.epoch("ns").to_numpy() // NS_MIN
    for k, (_, I) in enumerate(b25.HTF[:4]):
        closes = np.flatnonzero((m + 1) % I == 0)
        for t in closes[2:6]:
            assert f[t, 2 * k] != f[t - 1, 2 * k] or I == 1      # new value at the row of the close
            nxt = t + I
            if nxt < len(m):
                seg = f[t:nxt, 2 * k]
                assert np.all(seg == seg[0])                     # constant until the next close


def test_gap_inside_4h_bucket_no_zero_no_older_value():
    n = 2 * 1440
    g = 700                                                  # inside the 4h bucket [20:00, 24:00) of day 1
    df = synth_bars(n=n, seed=5, gaps=(g,))
    f, s = check_against_brute(df)
    m = df["minute_start"].dt.epoch("ns").to_numpy() // NS_MIN
    k4 = [x for x, _ in b25.HTF].index("4h")
    b = (m[g] // 240) * 240
    after = np.flatnonzero((m + 1 >= b + 240) & (m + 1 < b + 480))
    assert np.all(s[after, k4] == 2) and np.all(np.isnan(f[after, 2 * k4]))
    assert not np.any(f[after, 2 * k4] == 0.0)
    # without the gap the same rows have values (the gap does not hide behind an older valid bucket)
    f0, s0, _ = htf(synth_bars(n=n, seed=5))
    assert np.all(s0[after, k4] == 0)
    # 5m: only the rows of the one affected 5m bucket are null
    k5 = 0
    assert int((s[:, k5] == 2).sum()) == 5


def test_flat_bucket_range_zero():
    df = synth_bars(n=1440, seed=7, flat=range(662, 667))     # one complete 5m bucket [21:50, 21:55) of flat candles
    f, s = check_against_brute(df)
    m = df["minute_start"].dt.epoch("ns").to_numpy() // NS_MIN
    t = 666
    assert (m[t] + 1) % 5 == 0
    assert f[t, 1] == 0.0 and f[t, 0] == 0.0 and s[t, 0] == 0


def test_chunks_single_rows_restart_equal_batch():
    df = synth_bars(n=2 * 1440, seed=11, gaps=(100, 101, 1500))
    f, s, st = htf(df)
    inp = bf.bar_inputs(df)
    res = bf.run_kernel(inp, bf.BaseState())
    code = res["state"]
    rng = np.random.default_rng(1)
    cuts = np.sort(rng.choice(np.arange(1, len(code)), size=9, replace=False))
    st2 = b25.HTFState()
    parts_f, parts_s = [], []
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(code)]):
        sub = {k: v[lo:hi] for k, v in inp.items()}
        a, b = b25.run_htf(sub, code[lo:hi], st2)
        parts_f.append(a)
        parts_s.append(b)
        st2 = b25.HTFState.from_json(json.loads(json.dumps(st2.to_json())))
    assert np.array_equal(np.vstack(parts_f), f, equal_nan=True) and np.array_equal(np.vstack(parts_s), s)
    st3 = b25.HTFState()
    for i in range(len(code)):
        if i % 997 == 0:
            st3 = b25.HTFState.from_json(json.loads(json.dumps(st3.to_json())))
        row = st3.update(int(inp["minute_start_ns"][i]), int(code[i]), inp["o"][i], inp["h"][i], inp["l"][i],
                         inp["c"][i])
        for j, kname in enumerate(b25.HTF_COLUMNS):
            v = row[kname]
            assert (v is None and np.isnan(f[i, j])) or v == f[i, j]
        assert [row[k] for k in b25.HTF_STATUS_COLUMNS] == list(s[i])
    assert st3.key() == st.key() == st2.key()


def test_future_jump_does_not_change_past():
    df = synth_bars(n=2 * 1440, seed=13)
    f, s, _ = htf(df)
    j = 2000
    df2 = df.with_columns(pl.when(pl.int_range(pl.len()) >= j).then(pl.col(c) * 3).otherwise(pl.col(c)).alias(c)
                          for c in ("open", "high", "low", "close"))
    f2, s2, _ = htf(df2)
    assert np.array_equal(f2[:j], f[:j], equal_nan=True) and np.array_equal(s2[:j], s[:j])


def test_absent_rows_incremental_close_unfinished_bucket_as_gap():
    """Incremental path without rows for some minutes (live outage): the unfinished bucket closes as a gap."""
    df = synth_bars(n=600, seed=17)
    keep = np.ones(600, bool)
    keep[400:403] = False
    f_full, s_full, _ = htf(df.with_columns(pl.when(pl.Series(~keep)).then(pl.lit("source_gap"))
                                            .otherwise(pl.col("status")).alias("status")))
    sub = df.filter(pl.Series(keep))
    f, s, _ = htf(sub)
    idx = np.flatnonzero(keep)
    assert np.array_equal(s, s_full[idx]) and np.array_equal(f, f_full[idx], equal_nan=True)


@pytest.mark.skipif(not (b25.output_root() / "checks.json").exists(), reason="BASE25 not built")
def test_real_checks_ok():
    chk = json.loads((b25.output_root() / "checks.json").read_text())
    assert chk["ok"] and chk["old15_vs_base_1_0"]["ok"] and chk["htf_vs_independent_reference"]["ok"]
