"""Composite indicators (featgen.indicators, ind-2.0): causality, chunk / per-candle invariance with state handoff,
gap handling, TA-Lib parity of the building blocks (TRANGE, STOCHF, AD) and of source-compatible outputs."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from trilevel_v1.featgen import indicators as ind


def _ohlcv(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    c = 100000.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 2e-4, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 5e-4, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 5e-4, n)))
    v = rng.uniform(0.0, 30.0, n)
    return {"open": o, "high": h, "low": l, "close": c, "volume": v}


def _slice(cols, a, b):
    return {k: v[a:b] for k, v in cols.items()}


CASES = [
    ("MACD", dict(fast_source="close", slow_source="hl2", fast_period=12, slow_period=26, signal_period=9,
                  fast_ma_type="EMA", slow_ma_type="VWMA", signal_ma_type="KAMA")),
    ("MACD", dict(fast_source="hlc3", slow_source="close", fast_period=5, slow_period=40, signal_period=7,
                  fast_ma_type="HMA", slow_ma_type="GMA", signal_ma_type="T3")),
    ("BB", dict(ma_type="SMA", ma_period=20, ma_source="close", std_ma_type="EMA", std_ma_period=30,
                std_source="ohlc4")),
    ("KC", dict(ma_type="LINREG", ma_period=25, atr_ma_type="RMA", atr_period=14, source="hlcc4")),
    ("ADX", dict(atr_period=14, posDM_period=14, negDM_period=10, adx_period=14, ma_type_atr="RMA",
                 ma_type_posDM="RMA", ma_type_negDM="SMA", ma_type_adx="WMA")),
    ("STOCH", dict(fastK_period=14, slowK_period=3, slowD_period=3, slowK_ma_type="SMA", slowD_ma_type="EMA")),
    ("STOCH", dict(fastK_period=30, slowK_period=1, slowD_period=5, slowK_ma_type="SMA", slowD_ma_type="WMA")),
    ("CHAIKIN", dict(fast_period=3, slow_period=10, fast_ma_type="EMA", slow_ma_type="EMA")),
]


@pytest.mark.parametrize("family,params", CASES)
def test_chunks_steps_causality(family, params):
    cols = _ohlcv()
    for k in ("high", "low", "close", "open"):
        cols[k][500] = np.nan                  # a source gap
    cols["volume"][500] = np.nan
    full, obj = ind.run_batch(family, params, cols)
    assert full.shape == (1200, len(ind.FAMILIES[family].outputs))
    assert np.isfinite(full[-200:]).all()      # recovers after the gap
    # chunks with deep-copied (serialised) state between them
    x = ind.make(family, params)
    parts = []
    for a, b in ((0, 1), (1, 77), (77, 500), (500, 501), (501, 900), (900, 1200)):
        x = copy.deepcopy(x)
        parts.append(x.run(_slice(cols, a, b)))
    assert np.array_equal(np.vstack(parts), full, equal_nan=True)
    y = ind.make(family, params)
    steps = np.vstack([y.run(_slice(cols, i, i + 1)) for i in range(300)])
    assert np.array_equal(steps, full[:300], equal_nan=True)
    # causality: future shocks never change the past
    shocked = {k: v.copy() for k, v in cols.items()}
    for k in ("high", "close", "open"):
        shocked[k][800:] *= 1.5
    shocked["high"][800:] = np.maximum(shocked["high"][800:], shocked["close"][800:])
    shocked["volume"][800:] = 0.0
    assert np.array_equal(ind.run_batch(family, params, shocked)[0][:800], full[:800], equal_nan=True)
    assert obj.state_bytes() > 0


talib = pytest.importorskip("talib")


def test_blocks_match_talib():
    c = _ohlcv(3000)
    n = 3000
    tr, up, dn = np.empty(n), np.empty(n), np.empty(n)
    ind._true_range_dm(np.full(3, np.nan), c["high"], c["low"], c["close"], tr, up, dn)
    ref = talib.TRANGE(c["high"], c["low"], c["close"])
    assert np.isnan(tr[0]) and np.allclose(tr[1:], ref[1:], rtol=1e-14, atol=0)
    for p in (2, 5, 14, 100):
        hh, ll = np.empty(n), np.empty(n)
        ind._rolling_hl(ind._rolling_hl_state(p), p, c["high"], c["low"], hh, ll)
        fk = np.where(hh > ll, (c["close"] - ll) / (hh - ll) * 100, 0.0)
        rk, _ = talib.STOCHF(c["high"], c["low"], c["close"], fastk_period=p, fastd_period=1, fastd_matype=0)
        m = ~np.isnan(rk)
        assert np.array_equal(np.isnan(hh), ~m)
        assert np.allclose(fk[m], rk[m], rtol=1e-12, atol=1e-9)
    adl = np.empty(n)
    ind._adl(np.zeros(1), c["high"], c["low"], c["close"], c["volume"], adl)
    assert np.allclose(adl, talib.AD(c["high"], c["low"], c["close"], c["volume"]), rtol=1e-12, atol=1e-9)


def test_source_compatible_outputs():
    """BB / KC z and ADX equal the historical formulas (TA-Lib MA) where the MA kinds coincide."""
    c = _ohlcv(3000)
    bb = ind.run_batch("BB", dict(ma_type="SMA", ma_period=20, ma_source="close", std_ma_type="SMA",
                                  std_ma_period=20, std_source="close"), c)[0][:, 0]
    mid = talib.SMA(c["close"], 20)
    std = np.sqrt(talib.SMA((c["close"] - mid) ** 2, 20))
    ref = (mid - c["close"]) / std
    m = ~np.isnan(ref)
    assert np.array_equal(np.isnan(bb), ~m) and np.allclose(bb[m], ref[m], rtol=1e-9)
    kc = ind.run_batch("KC", dict(ma_type="EMA", ma_period=20, atr_ma_type="SMA", atr_period=10,
                                  source="close"), c)[0][:, 0]
    tr = talib.TRANGE(c["high"], c["low"], c["close"])
    tr[0] = np.nan
    ref = (talib.EMA(c["close"], 20) - c["close"]) / talib.SMA(tr, 10)
    m = ~np.isnan(ref)
    assert np.allclose(kc[m], ref[m], rtol=1e-9)


@pytest.mark.parametrize("kind", ["VP", "RP"])
def test_profiles_chunks_causality(kind):
    from trilevel_v1.featgen import profiles as pr
    cols = _ohlcv(3000)
    for k in ("high", "low", "close", "open"):
        cols[k][1000] = np.nan
    mk = (lambda: pr.VolumeProfile(dict(step=7, half_life=300, local_window=3, neighbor_bins=2))) if kind == "VP" \
        else (lambda: pr.ReactionProfile(dict(bin_size=6.0, half_life=200, local_window=40, neighbor_bins=2.5)))
    full = mk().run(cols)
    assert np.isnan(full[1000]).all() and np.isfinite(full[1001:, :5]).all()
    x = mk()
    parts = []
    for a, b in ((0, 1), (1, 999), (999, 1001), (1001, 2500), (2500, 3000)):
        x = copy.deepcopy(x)
        parts.append(x.run(_slice(cols, a, b)))
    assert np.array_equal(np.vstack(parts), full, equal_nan=True)
    shocked = {k: v.copy() for k, v in cols.items()}
    shocked["close"][2000:] *= 1.2
    shocked["high"][2000:] = np.maximum(shocked["high"][2000:] * 1.2, shocked["close"][2000:])
    shocked["volume"][2000:] *= 5
    y = mk().run(shocked)
    assert np.array_equal(y[:2000], full[:2000], equal_nan=True)


@pytest.mark.parametrize("family,params", CASES + [("MA", dict(ma_type="KAMA", ma_period=20, source="hl2"))])
def test_gap_minutes_are_skipped(family, params):
    """A gap minute gives NaN and changes no state: valid rows equal the run on the series without the gap."""
    cols = _ohlcv(900)
    gapped = {k: v.copy() for k, v in cols.items()}
    gapped["close"][400] = np.nan
    a = ind.run_batch(family, params, gapped)[0]
    keep = np.r_[0:400, 401:900]
    b = ind.run_batch(family, params, {k: v[keep] for k, v in cols.items()})[0]
    assert np.isnan(a[400]).all()
    assert np.array_equal(a[keep], b, equal_nan=True)
