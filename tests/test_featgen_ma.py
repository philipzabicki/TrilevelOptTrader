"""Stateful MA kernels (featgen.ma, semantics ma-2.1): causality, batch = chunks = per-step with state handoff,
state round trip, NaN windows / skipped recursions, domains, drift, warm-up index, constants, TA-Lib parity.
Tolerances fixed before the comparisons: identical code paths must be bit-identical; independent references
(TA-Lib, numpy convolution) rel <= 1e-12 (TA-Lib odd TRIMA: its own running-sum drift, rel <= 1e-9)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from trilevel_v1.featgen import ma

ALL = list(range(len(ma.KIND_NAMES)))
PERIODS = (4, 7, 30)


def _series(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    return 100000.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))), rng.uniform(0.0, 20.0, n)


def _run(kind, p, x, v):
    return ma.ma_batch(kind, p, x, v if kind == ma.VWMA else None)[0]


def _eq(a, b):
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("p", PERIODS)
def test_causal_prefix_with_future_shocks(kind, p):
    x, v = _series()
    full = _run(kind, p, x, v)
    for cut in (p, 3 * p, 700):
        assert _eq(_run(kind, p, x[:cut], v[:cut]), full[:cut])
        y = x.copy()
        y[cut] = y[cut] * 3.0          # future jump
        y[cut + 1] = 0.0               # future zero
        y[cut + 2] = -5.0              # future negative (outside the positive domain of GMA / MGD)
        assert _eq(_run(kind, p, y, v)[:cut], full[:cut])


@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("p", PERIODS)
def test_batch_equals_chunks_steps_and_restart(kind, p):
    x, v = _series()
    x[400] = np.nan                    # a gap inside the run
    full = _run(kind, p, x, v)
    rng = np.random.default_rng(kind * 100 + p)
    cuts = np.sort(rng.choice(np.arange(1, len(x)), 9, replace=False))
    st = ma.new_state(kind, p)
    parts = []
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(x)]):
        st = np.frombuffer(st.tobytes(), dtype=np.float64).copy()      # save / load between chunks
        out, st = ma.ma_batch(kind, p, x[a:b], v[a:b] if kind == ma.VWMA else None, state=st)
        parts.append(out)
    assert _eq(np.concatenate(parts), full)
    st = ma.new_state(kind, p)
    steps = np.empty(len(x))
    for i in range(len(x)):
        o, st = ma.ma_batch(kind, p, x[i:i + 1], v[i:i + 1] if kind == ma.VWMA else None, state=st)
        steps[i] = o[0]
    assert _eq(steps, full)


@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("p", (4, 9, 30, 101))
def test_first_valid_index_matches_formula_and_constant(kind, p):
    x = np.full(2000, 123.25)
    v = np.full(2000, 2.0)
    out = _run(kind, p, x, v)
    fv = ma.first_valid_index_formula(kind, p)
    assert np.isnan(out[:fv]).all()
    assert np.isfinite(out[fv:]).all()
    assert np.allclose(out[fv:], 123.25, rtol=1e-12, atol=0)


@pytest.mark.parametrize("kind", ALL)
def test_nan_recovery(kind):
    p = 10
    x, v = _series(800)
    x[300] = np.nan
    out = _run(kind, p, x, v)
    assert np.isnan(out[300])
    assert np.isfinite(out[300 + p + 40:]).all()          # recovers once the gap has left every window
    clean = _run(kind, p, np.r_[x[:300], x[301:]], np.r_[v[:300], v[301:]])
    if kind in (ma.EMA, ma.RMA, ma.DEMA, ma.TEMA, ma.T3, ma.MGD, ma.FBA, ma.VIDYA):
        # pure recursions skip the missing minute: identical to the series without it
        assert _eq(np.r_[out[:300], out[301:]], clean)
    else:
        # finite windows: NaN while the gap is inside the window, exact window values afterwards
        lb = ma.first_valid_index_formula(kind, p) + 1
        assert np.isnan(out[300:300 + min(lb, p + 1)]).all()


def test_domain_positive_only():
    x, _ = _series(300)
    y = x.copy()
    y[100] = -1.0
    g = ma.ma_batch(ma.GMA, 10, y)[0]
    assert np.isnan(g[100:110]).all() and np.isfinite(g[110:]).all()
    assert np.isfinite(g[9:100]).all()
    m = ma.ma_batch(ma.MGD, 10, y)[0]
    assert np.isnan(m[100])                                 # skipped, recursion continues
    m_clean = ma.ma_batch(ma.MGD, 10, np.r_[y[:100], y[101:]])[0]
    assert _eq(np.r_[m[:100], m[101:]], m_clean)


def test_long_run_drift_bounded():
    rng = np.random.default_rng(11)
    n = 400_000
    x = 100000.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    v = rng.uniform(0, 10, n)
    p = 50
    tail = slice(n - 500, n)
    win = np.lib.stride_tricks.sliding_window_view(x, p)[n - 500 - p + 1:]
    vwin = np.lib.stride_tricks.sliding_window_view(v, p)[n - 500 - p + 1:]
    ref = {ma.SMA: win.mean(axis=1),
           ma.WMA: (win * np.arange(1, p + 1)).sum(axis=1) / (p * (p + 1) / 2),
           ma.GMA: np.exp(np.log(win).mean(axis=1)),
           ma.VWMA: (win * vwin).sum(axis=1) / vwin.sum(axis=1)}
    k = np.arange(p)
    slope = ((win * k).sum(axis=1) * p - k.sum() * win.sum(axis=1)) / (p * (k * k).sum() - k.sum() ** 2)
    ref[ma.LINREG] = win.mean(axis=1) + slope * (p - 1) / 2
    for kind, r in ref.items():
        out = ma.ma_batch(kind, p, x, v if kind == ma.VWMA else None)[0][tail]
        assert np.max(np.abs(out - r) / np.abs(r)) <= 1e-12, ma.KIND_NAMES[kind]


def _fir_ref_weights(kind, p):
    """Independent numpy re-derivation of the source weights (oldest -> newest)."""
    if kind in (ma.NW_GAUSS, ma.NW_EPAN, ma.NW_BIW, ma.NW_COS):
        if p == 1:
            return np.ones(1)
        u = np.arange(p - 1, -1, -1, dtype=float) / p
        return {ma.NW_GAUSS: np.exp(-0.5 * u ** 2) / np.sqrt(2 * np.pi),
                ma.NW_EPAN: np.where(u <= 1, 0.75 * (1 - u ** 2), 0.0),
                ma.NW_BIW: np.where(u <= 1, 15 / 16 * (1 - u ** 2) ** 2, 0.0),
                ma.NW_COS: np.where(u <= 1, np.pi / 4 * np.cos(np.pi / 2 * u), 0.0)}[kind]
    if kind == ma.ALMA:
        m, s = 0.85 * (p - 1), p / 6
        return np.exp(-((np.arange(p) - m) ** 2) / (2 * s * s))
    if kind in (ma.SWMA, ma.SWMA_INV):
        h = p // 2
        raw = np.r_[np.arange(1, h + 2), np.arange(h, 0, -1)] if p % 2 else np.r_[np.arange(1, h + 1), np.arange(h, 0, -1)]
        raw = raw.astype(float)
        return raw.max() + 1 - raw if kind == ma.SWMA_INV else raw
    if kind == ma.HAMMING:
        return np.hamming(p)
    if kind == ma.FWMA:
        f = np.empty(p + 1)
        f[0], f[1] = 1, 2
        for i in range(2, p + 1):
            f[i] = f[i - 1] + f[i - 2]
        return ((f - f.min()) / (f.max() - f.min()))[1:]
    raise AssertionError


@pytest.mark.parametrize("kind", ma.FIR_KINDS)
@pytest.mark.parametrize("p", (1, 2, 5, 16, 33))
def test_fir_against_convolution(kind, p):
    if kind == ma.HAMMING and p == 1:
        pass
    x, _ = _series(600)
    w = _fir_ref_weights(kind, p)
    ref = np.full(len(x), np.nan)
    ref[p - 1:] = np.convolve(x, w[::-1] / w.sum(), mode="valid")
    out = ma.ma_batch(kind, p, x)[0]
    assert np.isnan(out[:p - 1]).all()
    assert np.max(np.abs(out[p - 1:] - ref[p - 1:]) / ref[p - 1:]) <= 1e-12


def test_invalid_parameters_raise():
    for kind, p in ((ma.SMA, 0), (ma.LINREG, 1), (ma.FBA, 1), (ma.HMA, 3), (ma.VIDYA, 1)):
        with pytest.raises(ValueError):
            ma.new_state(kind, p)
    with pytest.raises(ValueError):
        ma.ma_batch(ma.VWMA, 5, np.ones(10), np.ones(9))


def test_empty_input():
    for kind in ALL:
        out, st = ma.ma_batch(kind, 5, np.empty(0), np.empty(0) if kind == ma.VWMA else None)
        assert out.shape == (0,) and np.array_equal(st, ma.new_state(kind, 5))


talib = pytest.importorskip("talib")


@pytest.mark.parametrize("p", (2, 3, 4, 7, 30, 200))
def test_talib_parity(p):
    x, _ = _series(5000)
    ref = {ma.SMA: talib.SMA, ma.EMA: talib.EMA, ma.WMA: talib.WMA, ma.KAMA: talib.KAMA, ma.DEMA: talib.DEMA,
           ma.TEMA: talib.TEMA, ma.T3: lambda s, q: talib.T3(s, q, 0.7), ma.LINREG: talib.LINEARREG,
           ma.TRIMA: talib.TRIMA}
    for kind, f in ref.items():
        if kind == ma.LINREG and p < 2:
            continue
        a = ma.ma_batch(kind, p, x)[0]
        b = f(x, p)
        assert _eq(np.isnan(a), np.isnan(b)), ma.KIND_NAMES[kind]
        m = ~np.isnan(b)
        tol = 1e-9 if (kind == ma.TRIMA and p % 2 == 1) else 1e-12
        assert np.max(np.abs(a[m] - b[m]) / np.abs(b[m])) <= tol, ma.KIND_NAMES[kind]


def test_hma_lookback_formula_edges():
    for p in (4, 8, 9, 15, 16, 17, 100):
        assert ma.first_valid_index_formula(ma.HMA, p) == p + int(math.floor(math.sqrt(p))) - 2


def _source_vidya(close, k, period):
    """features/ta_custom_ma.py VIDYA of the source (commit 949acb1), verbatim loop, with the documented
    k = talib.CMO(close, period); warm-up slots that the source left uninitialised are NaN here."""
    alpha = 2 / (period + 1)
    k = np.abs(k) / 100
    out = np.full_like(close, np.nan)
    out[period - 1] = close[period - 1]
    for i in range(period, len(close)):
        out[i] = alpha * k[i] * close[i] + (1 - alpha * k[i]) * out[i - 1]
    return out


@pytest.mark.parametrize("p", (2, 3, 7, 30, 200))
def test_vidya_matches_source_with_talib_cmo(p):
    x, _ = _series(5000)
    a = ma.ma_batch(ma.VIDYA, p, x)[0]
    b = _source_vidya(x, talib.CMO(x, p), p)
    assert _eq(np.isnan(a), np.isnan(b))
    m = ~np.isnan(b)
    assert np.max(np.abs(a[m] - b[m]) / np.abs(b[m])) <= 1e-12


def test_vwma_volume_rules():
    x, _ = _series(200)
    v = np.ones(200)
    v[50:60] = 0.0                                  # zero volume over a whole window of 5 -> NaN (0/0)
    out = ma.ma_batch(ma.VWMA, 5, x, v)[0]
    assert np.isnan(out[54:60]).all() and np.isfinite(out[60:]).all() and np.isfinite(out[50:54]).all()
    v2 = np.ones(200)
    v2[100] = -1.0                                  # negative volume = invalid input: NaN inside the window
    out2 = ma.ma_batch(ma.VWMA, 5, x, v2)[0]
    assert np.isnan(out2[100:105]).all() and np.isfinite(out2[105:]).all()
