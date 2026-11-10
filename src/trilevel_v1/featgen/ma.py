"""Stateful moving-average kernels (semantics `ma-2.0`, docs/feature_generators_contract.md §3).

One Numba step per kind; batch, chunked and per-candle (live) processing all call the SAME `ma_run` on a float64
state vector, so equal inputs give bit-identical outputs for any chunking (tested). The state holds everything a
continuation needs (ring buffers, running sums, recursion values, warm-up counters, FIR weights).

Missing values (NaN) — two rules, fixed for the semantics version:
  * finite windows (SMA, WMA, LINREG, TRIMA, HMA, GMA, VWMA, FIR kernels, KAMA window): a NaN enters the
    window like any minute (time stays aligned); the output is NaN while a NaN is inside the window;
  * pure recursions (EMA chains, RMA, MGD, FBA, VIDYA): a NaN input is skipped (output NaN, state unchanged).
Running sums exclude NaNs and are rebuilt exactly from the ring buffer each time the ring wraps (every `p` steps),
which bounds the floating-point drift and restores the sums after a NaN has left the window.

Domains: GMA and MGD are defined only for strictly positive inputs; a non-positive input is a domain violation and
behaves like NaN (GMA: in-window NaN, MGD: skipped). The historical GMA_or_SMA chose SMA/GMA from the minimum of
the WHOLE input (future-dependent) — removed, not emulated.

Warm-up: the first output appears after the kind's lookback on clean data (`first_valid_index`); recursive kinds
additionally forget their initialisation only gradually (measured in the audit, reports/feature_generators_ma_audit.md).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

SEMANTICS = "ma-2.1"   # 2.1: VIDYA k = |TA-Lib CMO| (Wilder) as documented in the source; 2.0 used a window CMO

# kind ids (stable: they appear in checkpoints and parameter hashes)
SMA, EMA, WMA, KAMA, TRIMA, DEMA, TEMA, T3, LINREG, HMA, RMA, GMA, MGD, FBA, VIDYA = range(15)
NW_GAUSS, NW_EPAN, NW_BIW, NW_COS, ALMA, SWMA, SWMA_INV, HAMMING, FWMA, VWMA = range(15, 25)

KIND_NAMES = ("SMA", "EMA", "WMA", "KAMA", "TRIMA", "DEMA", "TEMA", "T3", "LINREG", "HMA", "RMA", "GMA", "MGD",
              "FBA", "VIDYA", "NW_GAUSS", "NW_EPAN", "NW_BIW", "NW_COS", "ALMA", "SWMA", "SWMA_INV", "HAMMING",
              "FWMA", "VWMA")
KIND_BY_NAME = {n: i for i, n in enumerate(KIND_NAMES)}
FIR_KINDS = (NW_GAUSS, NW_EPAN, NW_BIW, NW_COS, ALMA, SWMA, SWMA_INV, HAMMING, FWMA)
POSITIVE_DOMAIN = (GMA, MGD)
NEEDS_VOLUME = (VWMA,)
# source names that are exact duplicates of a kind above (deduplicated, docs §3.3)
SOURCE_ALIASES = {"LWMA": "WMA", "LSMA": "LINREG", "NWMA_UNIF": "SMA", "NWMA_TRIA": "WMA", "VWMA_PTA": "VWMA",
                  "HAMMING": "HAMMING", "CWMA": "FIR (explicit weights)"}
NOT_PORTED = {"MAMA": "TA-Lib MAMA ignores the period (one parameterless curve); Hilbert-transform state not ported",
              "EHMA": "tindicators (ti.ehma) not installed: source semantics cannot be verified",
              "LMA": "tindicators (ti.lma) not installed: source semantics cannot be verified",
              "SHMMA": "tindicators (ti.shmma) not installed: source semantics cannot be verified",
              "AHMA": "tindicators (ti.ahma) not installed: source semantics cannot be verified"}

H = 3  # header: kind, period, valid inputs seen
NAN = np.nan
TA_EPS = 1e-8  # TA-Lib TA_IS_ZERO


# ------------------------------------------------------------------------------------------------ layout
@njit(cache=True, nogil=True)
def _fib_count(p):
    n = 0
    a, b = 1, 2
    while b <= p:
        n += 1
        a, b = b, a + b
    return n


@njit(cache=True, nogil=True)
def _trima_n(p):
    if p % 2 == 1:
        return (p + 1) // 2, (p + 1) // 2
    return p // 2, p // 2 + 1


@njit(cache=True, nogil=True)
def _ring_size(p):
    return p + 3                    # pos, filled, nan_count, ring[p]


@njit(cache=True, nogil=True)
def _sum_size(p):
    return p + 4                    # ring + S


@njit(cache=True, nogil=True)
def _wma_size(p):
    return p + 5                    # ring + S + W


@njit(cache=True, nogil=True)
def state_size(kind, p):
    if kind == SMA or kind == GMA:
        return H + _sum_size(p)
    if kind == WMA or kind == LINREG:
        return H + _wma_size(p)
    if kind == EMA or kind == RMA:
        return H + 3
    if kind == DEMA:
        return H + 6
    if kind == TEMA:
        return H + 9
    if kind == T3:
        return H + 18
    if kind == KAMA:
        return H + _ring_size(p + 1) + 4
    if kind == VIDYA:
        return H + 5                # valid count, previous input, Wilder gain, Wilder loss, value
    if kind == TRIMA:
        n1, n2 = _trima_n(p)
        return H + _sum_size(n1) + _sum_size(n2)
    if kind == HMA:
        s = int(math.floor(math.sqrt(p)))
        return H + _wma_size(p // 2) + _wma_size(p) + _wma_size(s)
    if kind == MGD:
        return H + 2
    if kind == FBA:
        return H + 3 * _fib_count(p)
    if kind == VWMA:
        return H + 2 * _sum_size(p)
    # FIR: weights[p], weight sum, ring
    return H + p + 1 + _ring_size(p)


@njit(cache=True, nogil=True)
def _fir_weights(kind, p, w):
    """Weights oldest -> newest (w[p-1] multiplies the current input)."""
    if kind in (NW_GAUSS, NW_EPAN, NW_BIW, NW_COS):
        if p == 1:
            w[0] = 1.0
            return
        for j in range(p):
            u = (p - 1 - j) / p          # lag / p, newest lag 0 (source scale kept)
            if kind == NW_GAUSS:
                w[j] = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
            elif kind == NW_EPAN:
                w[j] = 0.75 * (1.0 - u * u) if u <= 1.0 else 0.0
            elif kind == NW_BIW:
                w[j] = (15.0 / 16.0) * (1.0 - u * u) ** 2 if u <= 1.0 else 0.0
            else:
                w[j] = (math.pi / 4.0) * math.cos((math.pi / 2.0) * u) if u <= 1.0 else 0.0
    elif kind == ALMA:
        m = 0.85 * (p - 1)
        s = p / 6.0
        for j in range(p):
            w[j] = math.exp(-((j - m) ** 2) / (2.0 * s * s))
    elif kind == SWMA or kind == SWMA_INV:
        half = p // 2
        k = 0
        top = half + 1 if p % 2 == 1 else half
        for v in range(1, top + 1):
            w[k] = v
            k += 1
        for v in range(half, 0, -1):
            w[k] = v
            k += 1
        if kind == SWMA_INV:
            mx = 0.0
            for j in range(p):
                mx = max(mx, w[j])
            for j in range(p):
                w[j] = mx + 1.0 - w[j]
    elif kind == HAMMING:
        if p == 1:
            w[0] = 1.0
        else:
            for j in range(p):
                w[j] = 0.54 - 0.46 * math.cos(2.0 * math.pi * j / (p - 1))
    elif kind == FWMA:
        # fib_to(p + 1, normalization=True)[1:] of the source: 1, 2, 3, 5 ... min-max normalised, first (0) dropped
        f = np.empty(p + 1)
        f[0] = 1.0
        if p >= 1:
            f[1] = 2.0
        for i in range(2, p + 1):
            f[i] = f[i - 1] + f[i - 2]
        lo, hi = f[0], f[p]
        for j in range(p):
            w[j] = (f[j + 1] - lo) / (hi - lo)


@njit(cache=True, nogil=True)
def ma_init(kind, p):
    st = np.zeros(state_size(kind, p))
    st[0] = kind
    st[1] = p
    if kind in FIR_KINDS:
        _fir_weights(kind, p, st[H:H + p])
        s = 0.0
        for j in range(p):
            s += st[H + j]
        st[H + p] = s
    return st


def new_state(kind: int, p: int) -> np.ndarray:
    if p < 1:
        raise ValueError("period must be >= 1")
    if kind == LINREG and p < 2:
        raise ValueError("LINREG needs period >= 2")
    if kind == FBA and p < 2:
        raise ValueError("FBA needs period >= 2 (no Fibonacci period <= 1)")
    if kind == HMA and p < 4:
        raise ValueError("HMA needs period >= 4 (half >= 2, sqrt >= 2)")
    if kind == VIDYA and p < 2:
        raise ValueError("VIDYA needs period >= 2 (TA-Lib CMO period >= 2)")
    return ma_init(kind, p)


# ------------------------------------------------------------------------------------------------ blocks
@njit(cache=True, nogil=True, inline="always")
def _ring_push(st, o, p, x):
    """Push x; return (evicted value or 0.0, evicted_is_valid, ring_was_full)."""
    pos = int(st[o])
    filled = int(st[o + 1])
    full = filled == p
    old = st[o + 3 + pos]
    old_valid = full and old == old
    if full and old != old:
        st[o + 2] -= 1.0
    st[o + 3 + pos] = x
    if x != x:
        st[o + 2] += 1.0
    pos += 1
    if pos == p:
        pos = 0
    st[o] = pos
    if not full:
        st[o + 1] = filled + 1
    return (old if old_valid else 0.0), old_valid, full


@njit(cache=True, nogil=True, inline="always")
def _ring_ready(st, o, p):
    return int(st[o + 1]) == p and st[o + 2] == 0.0


@njit(cache=True, nogil=True)
def _sum_step(st, o, p, x):
    """Window sum block; returns S/p (mean) or NaN."""
    old, old_valid, full = _ring_push(st, o, p, x)
    si = o + 3 + p
    if old_valid:
        st[si] -= old
    if x == x:
        st[si] += x
    if st[o] == 0.0:  # ring wrapped: exact rebuild
        acc = 0.0
        for j in range(p):
            v = st[o + 3 + j]
            if v == v:
                acc += v
        st[si] = acc
    if _ring_ready(st, o, p):
        return st[si] / p
    return NAN


@njit(cache=True, nogil=True)
def _wma_step(st, o, p, x):
    """Linear-weight block (weights 1..p, newest p). Returns (wma, S, W) or NaNs."""
    filled_before = int(st[o + 1])
    si = o + 3 + p
    wi = si + 1
    s_old = st[si]
    old, old_valid, full = _ring_push(st, o, p, x)
    x0 = x if x == x else 0.0
    if full:
        st[wi] = st[wi] - s_old + p * x0
        st[si] = s_old - old + x0
    else:
        st[wi] = st[wi] + (filled_before + 1) * x0
        st[si] = s_old + x0
    if st[o] == 0.0:
        # ring wrapped (full, chronological order = slots 0..p-1): exact rebuild
        acc_s = 0.0
        acc_w = 0.0
        for j in range(p):
            v = st[o + 3 + j]
            if v == v:
                acc_s += v
                acc_w += (j + 1) * v
        st[si] = acc_s
        st[wi] = acc_w
    if _ring_ready(st, o, p):
        return st[wi] / (p * (p + 1) / 2.0), st[si], st[wi]
    return NAN, NAN, NAN


@njit(cache=True, nogil=True)
def _ema_step(st, o, p, alpha, form, x):
    """[value, count, seed_sum]; seeded by the SMA of the first p valid inputs; NaN input skipped.
    form 0: (x - prev) * alpha + prev (TA-Lib EMA/DEMA/TEMA); form 1: alpha * x + (1 - alpha) * prev (T3, RMA)."""
    if x != x:
        return NAN
    c = st[o + 1]
    if c < p:
        st[o + 2] += x
        st[o + 1] = c + 1.0
        if c + 1.0 == p:
            st[o] = st[o + 2] / p
            return st[o]
        return NAN
    if form == 0:
        st[o] = (x - st[o]) * alpha + st[o]
    else:
        st[o] = alpha * x + (1.0 - alpha) * st[o]
    return st[o]


@njit(cache=True, nogil=True)
def _fir_step(st, p, x):
    o = H + p + 1
    _ring_push(st, o, p, x)
    if not _ring_ready(st, o, p):
        return NAN
    pos = int(st[o])
    acc = 0.0
    for j in range(p):
        acc += st[H + j] * st[o + 3 + (pos + j) % p]
    return acc / st[H + p]


@njit(cache=True, nogil=True)
def _kama_vidya_step(st, kind, p, x):
    """KAMA (TA-Lib: ER over p, fast 2, slow 30, first value seeded with the previous input) and VIDYA
    (alpha = 2/(p+1) scaled by |CMO| over the last p differences, simple-window CMO, seeded like KAMA).
    The VIDYA branch is the HISTORICAL ma-2.0 definition (window CMO): no longer dispatched by ma_run (ma-2.1 uses
    _vidya_step); kept only to quantify the 2.0 -> 2.1 change in the MA change report.
    Window of p+1 inputs; while a NaN is inside the window the output is NaN and the recursion is frozen."""
    o = H
    q = p + 1
    pos_before = int(st[o])
    filled_before = int(st[o + 1])
    prev_x = st[o + 3 + (pos_before - 1 + q) % q] if filled_before > 0 else NAN
    old, old_valid, full = _ring_push(st, o, q, x)
    a = o + 3 + q          # sum |d| (KAMA) or sum of up-moves (VIDYA)
    b = a + 1              # sum of down-moves (VIDYA)
    v = a + 2              # recursion value
    ini = a + 3            # initialised flag
    if full and old_valid:
        de = st[o + 3 + int(st[o])] - old       # difference leaving the window: oldest remaining - evicted
        if de == de:
            if kind == KAMA:
                st[a] -= abs(de)
            elif de > 0:
                st[a] -= de
            else:
                st[b] += de
    d = x - prev_x
    if d == d:
        if kind == KAMA:
            st[a] += abs(d)
        elif d > 0:
            st[a] += d
        else:
            st[b] -= d
    if st[o] == 0.0:
        # ring wrapped (it is full, chronological order = slots 0..q-1): exact rebuild
        sa = 0.0
        sb = 0.0
        for j in range(1, q):
            dd = st[o + 3 + j] - st[o + 3 + j - 1]
            if dd == dd:
                if kind == KAMA:
                    sa += abs(dd)
                elif dd > 0:
                    sa += dd
                else:
                    sb -= dd
        st[a] = sa
        st[b] = sb
    if not _ring_ready(st, o, q):
        return NAN
    if st[ini] == 0.0:
        st[v] = prev_x
        st[ini] = 1.0
    pos = int(st[o])
    x_back = st[o + 3 + pos]        # input p minutes ago (oldest in the window)
    if kind == KAMA:
        roc = x - x_back
        s = st[a]
        if s <= roc or (s > -TA_EPS and s < TA_EPS):
            er = 1.0
        else:
            er = abs(roc / s)
        const_max = 2.0 / 31.0
        const_diff = 2.0 / 3.0 - const_max
        sc = er * const_diff + const_max
        sc *= sc
        st[v] = (x - st[v]) * sc + st[v]
    else:
        up = st[a]
        dn = st[b]
        tot = up + dn
        k = abs(up - dn) / tot if tot > 0.0 else 0.0
        al = 2.0 / (p + 1.0) * k
        st[v] = al * x + (1.0 - al) * st[v]
    return st[v]


@njit(cache=True, nogil=True)
def _vidya_step(st, p, x):
    """VIDYA of the source (features/ta_custom_ma.py VIDYA(close, k, period) with k = talib.CMO(close, period), the
    call documented in the source): alpha = 2/(p+1); value at the p-th valid input = that input (source seed
    VIDYA[p-1] = close[p-1]); afterwards v = alpha*k*x + (1 - alpha*k)*v with k = |CMO| / 100, CMO = TA-Lib CMO
    (sum of the first p gains / losses divided by p, then Wilder smoothing g = (g*(p-1) + gain)/p, CMO =
    100*(g-l)/(g+l), 0 when |g+l| < 1e-8). Pure recursion: a NaN input is skipped (state unchanged)."""
    if x != x:
        return NAN
    o = H
    c = st[o]
    if c == 0.0:
        st[o + 1] = x
        st[o] = 1.0
        if p == 1:
            st[o + 4] = x
            return x
        return NAN
    d = x - st[o + 1]
    st[o + 1] = x
    if c <= p:                      # first p differences: plain sums
        if d < 0.0:
            st[o + 3] -= d
        else:
            st[o + 2] += d
        if c == p:
            st[o + 3] /= p
            st[o + 2] /= p
    else:                           # Wilder smoothing (TA-Lib order of operations)
        st[o + 3] *= (p - 1)
        st[o + 2] *= (p - 1)
        if d < 0.0:
            st[o + 3] -= d
        else:
            st[o + 2] += d
        st[o + 3] /= p
        st[o + 2] /= p
    st[o] = c + 1.0
    if c + 1.0 == p:                # source seed
        st[o + 4] = x
        return x
    if c + 1.0 < p:
        return NAN
    g = st[o + 2]
    l_ = st[o + 3]
    t = g + l_
    cmo = 100.0 * ((g - l_) / t) if not (t > -TA_EPS and t < TA_EPS) else 0.0
    a = 2.0 / (p + 1.0) * (abs(cmo) / 100.0)
    st[o + 4] = a * x + (1.0 - a) * st[o + 4]
    return st[o + 4]


# ------------------------------------------------------------------------------------------------ dispatcher
@njit(cache=True, nogil=True)
def ma_run(st, x, v, out):
    """Process x (and volume v for VWMA; ignored otherwise) from state st; writes out; mutates st."""
    kind = int(st[0])
    p = int(st[1])
    n = x.shape[0]
    for i in range(n):
        xi = x[i]
        if xi == xi:
            st[2] += 1.0
        y = NAN
        if kind == SMA:
            y = _sum_step(st, H, p, xi)
        elif kind == GMA:
            lx = math.log(xi) if (xi == xi and xi > 0.0) else NAN
            m = _sum_step(st, H, p, lx)
            y = math.exp(m) if m == m else NAN
        elif kind == WMA:
            y, _, _ = _wma_step(st, H, p, xi)
        elif kind == LINREG:
            _, s, w = _wma_step(st, H, p, xi)
            if s == s:
                sxy = w - s                       # sum k*y, k = 0 (oldest) .. p-1 (newest)
                sx = 0.5 * p * (p - 1)
                sx2 = p * (p - 1) * (2 * p - 1) / 6.0
                m = (p * sxy - sx * s) / (p * sx2 - sx * sx)
                y = s / p + m * 0.5 * (p - 1)
        elif kind == EMA:
            y = _ema_step(st, H, p, 2.0 / (p + 1.0), 0, xi)
        elif kind == RMA:
            y = _ema_step(st, H, p, 1.0 / p, 1, xi)
        elif kind == DEMA or kind == TEMA:
            al = 2.0 / (p + 1.0)
            e1 = _ema_step(st, H, p, al, 0, xi)
            e2 = _ema_step(st, H + 3, p, al, 0, e1)
            if kind == DEMA:
                y = 2.0 * e1 - e2 if e2 == e2 else NAN
            else:
                e3 = _ema_step(st, H + 6, p, al, 0, e2)
                y = 3.0 * e1 - 3.0 * e2 + e3 if e3 == e3 else NAN
        elif kind == T3:
            al = 2.0 / (p + 1.0)
            e = xi
            es = np.empty(6)
            for k in range(6):
                e = _ema_step(st, H + 3 * k, p, al, 1, e)
                es[k] = e
            if es[5] == es[5]:
                vf = 0.7
                c1 = -vf * vf * vf
                c2 = 3.0 * (vf * vf + vf * vf * vf)
                c3 = -6.0 * vf * vf - 3.0 * (vf + vf * vf * vf)
                c4 = 1.0 + 3.0 * vf + vf * vf * vf + 3.0 * vf * vf
                y = c1 * es[5] + c2 * es[4] + c3 * es[3] + c4 * es[2]
        elif kind == TRIMA:
            n1, n2 = _trima_n(p)
            m1 = _sum_step(st, H, n1, xi)
            y = _sum_step(st, H + _sum_size(n1), n2, m1)
        elif kind == HMA:
            hp = p // 2
            s = int(math.floor(math.sqrt(p)))
            a, _, _ = _wma_step(st, H, hp, xi)
            b, _, _ = _wma_step(st, H + _wma_size(hp), p, xi)
            raw = 2.0 * a - b if (a == a and b == b) else NAN
            y, _, _ = _wma_step(st, H + _wma_size(hp) + _wma_size(p), s, raw)
        elif kind == MGD:
            if xi == xi and xi > 0.0:
                c = st[H + 1]
                if c == 0.0:
                    st[H] = xi
                else:
                    prev = st[H]
                    r = xi / prev
                    scale = p * r * r * r * r
                    if math.isfinite(scale) and abs(scale) >= 1e-12:
                        st[H] = prev + (xi - prev) / scale
                st[H + 1] = c + 1.0
                if c + 1.0 >= p:
                    y = st[H]
        elif kind == FBA:
            nf = _fib_count(p)
            acc = 0.0
            ok = True
            a_, b_ = 1, 2
            for k in range(nf):
                e = _ema_step(st, H + 3 * k, b_, 2.0 / (b_ + 1.0), 0, xi)
                if e != e:
                    ok = False
                acc += e
                a_, b_ = b_, a_ + b_
            if ok and xi == xi:
                y = acc / nf
        elif kind == KAMA:
            y = _kama_vidya_step(st, kind, p, xi)
        elif kind == VIDYA:
            y = _vidya_step(st, p, xi)
        elif kind == VWMA:
            vi = v[i]
            cv = xi * vi if (xi == xi and vi == vi and vi >= 0.0) else NAN
            vv = vi if (xi == xi and vi == vi and vi >= 0.0) else NAN
            num = _sum_step(st, H, p, cv)
            den = _sum_step(st, H + _sum_size(p), p, vv)
            if num == num and den == den and den > 0.0:
                y = num / den
        else:
            y = _fir_step(st, p, xi)
        out[i] = y


def ma_batch(kind: int, p: int, x: np.ndarray, v: np.ndarray | None = None, state: np.ndarray | None = None):
    """Run one kind over x from `state` (fresh if None). Returns (out, state_after)."""
    st = new_state(kind, p) if state is None else state.copy()
    x = np.ascontiguousarray(x, dtype=np.float64)
    vv = np.ascontiguousarray(v, dtype=np.float64) if v is not None else np.empty(0)
    if kind == VWMA and vv.shape[0] != x.shape[0]:
        raise ValueError("VWMA needs a volume array of the same length")
    if kind != VWMA:
        vv = np.empty(x.shape[0])  # unused
    out = np.empty(x.shape[0])
    ma_run(st, x, vv, out)
    return out, st


@njit(cache=True, nogil=True)
def first_valid_index_formula(kind, p):
    """Index of the first output on clean (NaN-free, positive) data from a fresh state."""
    if kind == EMA or kind == RMA or kind == SMA or kind == WMA or kind == LINREG or kind == GMA or kind == VWMA:
        return p - 1
    if kind in (NW_GAUSS, NW_EPAN, NW_BIW, NW_COS, ALMA, SWMA, SWMA_INV, HAMMING, FWMA):
        return p - 1
    if kind == DEMA:
        return 2 * (p - 1)
    if kind == TEMA:
        return 3 * (p - 1)
    if kind == T3:
        return 6 * (p - 1)
    if kind == TRIMA:
        n1, n2 = _trima_n(p)
        return n1 + n2 - 2
    if kind == HMA:
        return p - 1 + int(math.floor(math.sqrt(p))) - 1
    if kind == KAMA:
        return p
    if kind == VIDYA:
        return p - 1
    if kind == MGD:
        return p - 1
    if kind == FBA:
        nf = _fib_count(p)
        a, b = 1, 2
        mx = 2
        for _ in range(nf):
            mx = b
            a, b = b, a + b
        return mx - 1
    return p - 1
