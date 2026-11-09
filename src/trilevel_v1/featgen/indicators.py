"""Composite indicators on the stateful MA kernels (semantics `ind-2.0`, docs/feature_generators_contract.md §4).

Every indicator is a causal graph of stages; its state is the list of all stage states plus small scalars
(previous close / high / low, accumulated ADL, rolling-extremum deques). `Indicator.run(cols)` processes a chunk of
OHLCV columns and returns a 2-D float64 output [n, k] — batch, chunks and single candles use the same code, so the
result does not depend on the chunking (tested). Gaps (non-finite OHLCV) are skipped: the indicator runs on the
sequence of valid candles and outputs NaN at a gap minute. Outputs are scale-free (no absolute price / volume levels):

  MA       log(close / MA(src))                                                            [log price]
  MACD     hist = line - MA_sig(line), line = (MA_f(src_f) - MA_s(src_s)) / close          [fraction of price]
  BB       z = (MA(src) - close) / sqrt(MA_std((src_std - MA(src))^2))                      [std units]
  KC       z = (MA(src) - close) / MA_atr(TR)                                               [ATR units]
  ADX      adx, di_spread, di_spread_prev, d_plus_di, d_minus_di                            [0..100 points]
  STOCH    slowK - slowD (fastK = TA-Lib STOCHF over n minutes)                              [0..100 points]
  CHAIKIN  osc / SMA(volume, slow), diff of that (osc = MA_f(ADL) - MA_s(ADL))               [minutes of volume]

Kind domains (registry): GMA/MGD only on positive inputs (price sources); smoothing of non-negative quantities
(variance, TR, DM, volume) only with non-negativity-preserving kinds; Chaikin only with shift-equivariant kinds
(ADL has an arbitrary origin: the start of the data must cancel).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import ma

SEMANTICS = "ind-2.0"
SOURCES = ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4")
NAN = np.nan


def source(cols: dict, name: str) -> np.ndarray:
    o, h, l, c = cols["open"], cols["high"], cols["low"], cols["close"]
    if name == "close":
        return c
    if name == "open":
        return o
    if name == "high":
        return h
    if name == "low":
        return l
    if name == "hl2":
        return (h + l) * 0.5
    if name == "hlc3":
        return (h + l + c) / 3.0
    if name == "ohlc4":
        return (o + h + l + c) / 4.0
    if name == "hlcc4":
        return (h + l + 2.0 * c) / 4.0
    raise ValueError(f"unknown source {name}")


class Stage:
    """One MA kernel with its state."""
    __slots__ = ("kind", "p", "st")

    def __init__(self, kind, p):
        self.kind = ma.KIND_BY_NAME[kind] if isinstance(kind, str) else int(kind)
        self.p = int(p)
        self.st = ma.new_state(self.kind, self.p)

    def __call__(self, x, v=None):
        x = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty(x.shape[0])
        vv = np.ascontiguousarray(v, dtype=np.float64) if v is not None else x
        ma.ma_run(self.st, x, vv, out)
        return out

    def nbytes(self):
        return self.st.nbytes


# ------------------------------------------------------------------------------------------------ kernels
@njit(cache=True, nogil=True)
def _true_range_dm(st, h, l, c, tr, up, dn):
    """st = [prev_high, prev_low, prev_close] (NaN at start). TA-Lib TRANGE / Wilder DM; NaN after a gap."""
    for i in range(h.shape[0]):
        ph, pl, pc = st[0], st[1], st[2]
        hi, lo, cl = h[i], l[i], c[i]
        if hi == hi and lo == lo and pc == pc:
            a = hi - lo
            b = abs(hi - pc)
            d = abs(lo - pc)
            tr[i] = max(a, max(b, d))
        else:
            tr[i] = NAN
        if hi == hi and lo == lo and ph == ph and pl == pl:
            hd = hi - ph
            ld = pl - lo
            up[i] = hd if (hd > ld and hd > 0.0) else 0.0
            dn[i] = ld if (ld > hd and ld > 0.0) else 0.0
        else:
            up[i] = NAN
            dn[i] = NAN
        st[0], st[1], st[2] = hi, lo, cl


@njit(cache=True, nogil=True)
def _rolling_hl(st, p, h, l, out_hh, out_ll):
    """Highest high / lowest low over the last p minutes (incl. current) with monotonic deques.
    st = [t, last_nan_t, max_head, max_len, min_head, min_len] + H ring[p] + L ring[p] + max dq[p] + min dq[p]."""
    rh = 6
    rl = 6 + p
    dqx = 6 + 2 * p
    dqn = 6 + 3 * p
    for i in range(h.shape[0]):
        t = int(st[0])
        hi, lo = h[i], l[i]
        st[rh + t % p] = hi
        st[rl + t % p] = lo
        if not (hi == hi and lo == lo):
            st[1] = t
            st[3] = 0.0
            st[5] = 0.0
        else:
            # max deque: drop expired, drop smaller tail values
            head, ln = int(st[2]), int(st[3])
            while ln > 0 and int(st[dqx + head]) <= t - p:
                head = (head + 1) % p
                ln -= 1
            while ln > 0 and st[rh + int(st[dqx + (head + ln - 1) % p]) % p] <= hi:
                ln -= 1
            st[dqx + (head + ln) % p] = t
            ln += 1
            st[2], st[3] = head, ln
            head, ln = int(st[4]), int(st[5])
            while ln > 0 and int(st[dqn + head]) <= t - p:
                head = (head + 1) % p
                ln -= 1
            while ln > 0 and st[rl + int(st[dqn + (head + ln - 1) % p]) % p] >= lo:
                ln -= 1
            st[dqn + (head + ln) % p] = t
            ln += 1
            st[4], st[5] = head, ln
        if t + 1 >= p and t - st[1] >= p:
            out_hh[i] = st[rh + int(st[dqx + int(st[2])]) % p]
            out_ll[i] = st[rl + int(st[dqn + int(st[4])]) % p]
        else:
            out_hh[i] = NAN
            out_ll[i] = NAN
        st[0] = t + 1


def _rolling_hl_state(p):
    st = np.zeros(6 + 4 * p)
    st[1] = -1e18
    return st


@njit(cache=True, nogil=True)
def _adl(st, h, l, c, v, out):
    """TA-Lib AD accumulation; st = [adl]. A gap (NaN) adds nothing and outputs NaN."""
    for i in range(h.shape[0]):
        hi, lo, cl, vo = h[i], l[i], c[i], v[i]
        if hi == hi and lo == lo and cl == cl and vo == vo:
            r = hi - lo
            if r > 0.0:
                st[0] += ((cl - lo) - (hi - cl)) / r * vo
            out[i] = st[0]
        else:
            out[i] = NAN


def _lag1(x, prev):
    """x shifted by one minute; prev = last value of the previous chunk (state)."""
    out = np.empty_like(x)
    if x.shape[0]:
        out[0] = prev
        out[1:] = x[:-1]
    return out


# ------------------------------------------------------------------------------------------------ indicators
class Indicator:
    family = ""
    outputs: tuple = ()

    def __init__(self, params: dict):
        self.params = dict(params)

    def run(self, cols: dict) -> np.ndarray:
        """Runs on the sequence of valid candles: a minute with any non-finite OHLCV is a gap — NaN output, no
        state change (every stage, previous-candle values, deques, lags continue across the gap)."""
        ok = np.ones(cols["close"].shape[0], dtype=bool)
        for k in ("open", "high", "low", "close", "volume"):
            ok &= np.isfinite(cols[k])
        if ok.all():
            return self._run(cols)
        out = np.full((ok.shape[0], len(self.outputs)), NAN)
        if ok.any():
            out[ok] = self._run({k: np.ascontiguousarray(cols[k][ok]) for k in ("open", "high", "low", "close", "volume")})
        return out

    def _run(self, cols: dict) -> np.ndarray:
        raise NotImplementedError

    def state_bytes(self) -> int:
        tot = 0
        for v in self.__dict__.values():
            if isinstance(v, Stage):
                tot += v.nbytes()
            elif isinstance(v, np.ndarray):
                tot += v.nbytes
        return tot


class MADIST(Indicator):
    family = "MA"
    outputs = ("log_close_over_ma",)

    def __init__(self, params):
        super().__init__(params)
        self.m = Stage(params["ma_type"], params["ma_period"])

    def _run(self, cols):
        m = self.m(source(cols, self.params["source"]), cols["volume"])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(m > 0.0, np.log(cols["close"] / m), NAN)[:, None]


class MACD(Indicator):
    family = "MACD"
    outputs = ("hist", "line")

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.f = Stage(p["fast_ma_type"], p["fast_period"])
        self.s = Stage(p["slow_ma_type"], p["slow_period"])
        self.g = Stage(p["signal_ma_type"], p["signal_period"])

    def _run(self, cols):
        p = self.params
        v = cols["volume"]
        fast = self.f(source(cols, p["fast_source"]), v)
        slow = self.s(source(cols, p["slow_source"]), v)
        line = (fast - slow) / cols["close"]
        sig = self.g(line)
        return np.column_stack((line - sig, line))


def _channel_z(center, close, scale):
    num = center - close
    with np.errstate(divide="ignore", invalid="ignore"):
        z = num / scale
    z = np.where(scale == 0.0, np.where(num == 0.0, 0.0, NAN), z)
    return z


class BB(Indicator):
    family = "BB"
    outputs = ("z",)

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.m = Stage(p["ma_type"], p["ma_period"])
        self.sd = Stage(p["std_ma_type"], p["std_ma_period"])

    def _run(self, cols):
        p = self.params
        center = self.m(source(cols, p["ma_source"]), cols["volume"])
        d2 = (source(cols, p["std_source"]) - center) ** 2
        var = self.sd(d2)
        std = np.sqrt(np.where(var >= 0.0, var, NAN))
        return _channel_z(center, cols["close"], std)[:, None]


class KC(Indicator):
    family = "KC"
    outputs = ("z",)

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.m = Stage(p["ma_type"], p["ma_period"])
        self.atr = Stage(p["atr_ma_type"], p["atr_period"])
        self.prev = np.full(3, NAN)

    def _run(self, cols):
        p = self.params
        n = cols["close"].shape[0]
        tr, up, dn = np.empty(n), np.empty(n), np.empty(n)
        _true_range_dm(self.prev, cols["high"], cols["low"], cols["close"], tr, up, dn)
        center = self.m(source(cols, p["source"]), cols["volume"])
        return _channel_z(center, cols["close"], self.atr(tr))[:, None]


class ADX(Indicator):
    family = "ADX"
    outputs = ("adx", "di_spread", "di_spread_prev", "d_plus_di", "d_minus_di")

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.atr = Stage(p["ma_type_atr"], p["atr_period"])
        self.pdm = Stage(p["ma_type_posDM"], p["posDM_period"])
        self.ndm = Stage(p["ma_type_negDM"], p["negDM_period"])
        self.adx = Stage(p["ma_type_adx"], p["adx_period"])
        self.prev = np.full(3, NAN)
        self.lag = np.full(3, NAN)  # previous di_spread, plus_di, minus_di

    def _run(self, cols):
        n = cols["close"].shape[0]
        tr, up, dn = np.empty(n), np.empty(n), np.empty(n)
        _true_range_dm(self.prev, cols["high"], cols["low"], cols["close"], tr, up, dn)
        trs = self.atr(tr)
        ps = np.maximum(self.pdm(up), 0.0)
        ns = np.maximum(self.ndm(dn), 0.0)
        tiny = 1e-12
        ok = np.abs(trs) > tiny
        with np.errstate(divide="ignore", invalid="ignore"):
            plus = np.where(ok, ps / trs, np.where(np.isnan(trs), NAN, 0.0)) * 100.0
            minus = np.where(ok, ns / trs, np.where(np.isnan(trs), NAN, 0.0)) * 100.0
            den = np.abs(plus) + np.abs(minus)
            dx = np.where(den > tiny, np.abs(plus - minus) / den, np.where(np.isnan(den), NAN, 0.0))
        dx = np.clip(dx, 0.0, 1.0) * 100.0
        adx = self.adx(dx)
        spread = plus - minus
        out = np.column_stack((adx, spread, _lag1(spread, self.lag[0]),
                               plus - _lag1(plus, self.lag[1]), minus - _lag1(minus, self.lag[2])))
        if n:
            self.lag[:] = (spread[-1], plus[-1], minus[-1])
        return out


class STOCH(Indicator):
    family = "STOCH"
    outputs = ("kd",)

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.fk = int(p["fastK_period"])
        self.hl = _rolling_hl_state(self.fk)
        self.k = Stage(p["slowK_ma_type"], p["slowK_period"]) if int(p["slowK_period"]) > 1 else None
        self.d = Stage(p["slowD_ma_type"], p["slowD_period"])

    def _run(self, cols):
        n = cols["close"].shape[0]
        hh, ll = np.empty(n), np.empty(n)
        _rolling_hl(self.hl, self.fk, cols["high"], cols["low"], hh, ll)
        rng = hh - ll
        with np.errstate(divide="ignore", invalid="ignore"):
            fast_k = np.where(rng > 0.0, (cols["close"] - ll) / rng * 100.0, np.where(np.isnan(rng), NAN, 0.0))
        slow_k = self.k(fast_k) if self.k is not None else fast_k
        return (slow_k - self.d(slow_k))[:, None]


class CHAIKIN(Indicator):
    family = "CHAIKIN"
    outputs = ("osc_rel", "osc_rel_diff")

    def __init__(self, params):
        super().__init__(params)
        p = self.params
        self.f = Stage(p["fast_ma_type"], p["fast_period"])
        self.s = Stage(p["slow_ma_type"], p["slow_period"])
        self.vol = Stage("SMA", p["slow_period"])
        self.acc = np.zeros(1)
        self.lag = np.full(1, NAN)

    def _run(self, cols):
        n = cols["close"].shape[0]
        adl = np.empty(n)
        _adl(self.acc, cols["high"], cols["low"], cols["close"], cols["volume"], adl)
        osc = self.f(adl) - self.s(adl)
        vm = self.vol(cols["volume"])
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(vm > 0.0, osc / vm, NAN)
        out = np.column_stack((rel, rel - _lag1(rel, self.lag[0])))
        if n:
            self.lag[0] = rel[-1]
        return out


FAMILIES = {c.family: c for c in (MADIST, MACD, BB, KC, ADX, STOCH, CHAIKIN)}


def make(family: str, params: dict) -> Indicator:
    return FAMILIES[family](params)


def run_batch(family: str, params: dict, cols: dict) -> tuple[np.ndarray, Indicator]:
    ind = make(family, params)
    return ind.run(cols), ind
