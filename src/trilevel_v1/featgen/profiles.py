"""Volume profile (VP) and reaction profile (RP), stateful (semantics `vp-2.1`, `rp-2.1`; contract §5).

Ported from 5min_up_down_pred features/volume_profile_fixed_range.py (vp_fixed_range_v3) and
features/reaction_profile_fixed_grid.py (rp_fixed_grid_v1): the per-candle mathematics (Gaussian split of the
candle volume over fixed USD price bins, exponential decay with lazy global scale and renormalisation; wick-based
support / resistance strengths with a triangular kernel) is unchanged. Differences (versioned):
  * one horizon per generator (the source fixed 4 horizons in one config) — the half-life is a parameter;
    `half_life = None` is the source horizon `all` (decay 1.0: no decay, no scale change, no renormalisation);
  * the profile accumulates from a FIXED anchor (the first minute of the frozen data range, contract §5): history
    and live are one continuous state (save / load, featgen/state.py); a process started elsewhere without the state
    is a different value (reported as the restart-without-state error, never hidden by a short window);
  * explicit state object (buffer + scale) for chunk / live continuation; pandas adapters removed;
  * price grid: the source bin edges (VP: price_min 1, step; RP: price_min 0, bin_size); the upper bound of the
    stored grid is a memory bound (VP 200 000 as the source, RP 400 000 instead of 2 000 000 — identical bins and
    values while every price is below the bound; a price at or above it raises, never clipped silently);
  * rp-2.1 (vs rp-2.0): `min_reaction_strength` (source default 0) and the source out-of-range output row
    (close outside the grid: 0, 0, 0, 0, 0, NaN, NaN) restored; vp-2.1 / rp-2.1 add the `all` horizon.
The candle t is closed at the decision time (decision = bar_end), so features at t include candle t.
Missing candles (NaN): VP neither updates nor decays (decay counts traded candles, as the source); RP decays on every
minute row and adds nothing (as the source). Outputs at a missing candle are NaN.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

VP_SEMANTICS = "vp-2.1"
RP_SEMANTICS = "rp-2.1"
_SQRT2 = math.sqrt(2.0)
_RENORM = 1e-3


def _decay(half_life):
    """Source rule: half_life None (horizon `all`) -> 1.0; else 0.5 ** (1 / half_life), half_life a positive int."""
    if half_life is None:
        return 1.0
    h = int(half_life)
    if h <= 0 or h != half_life:
        raise ValueError("half_life must be a positive integer or None (horizon all)")
    return math.exp(math.log(0.5) / float(h))


def _check_grid(cols, names, pmax):
    for k in names:
        x = cols[k]
        if x.size and np.nanmax(np.where(np.isfinite(x), x, -np.inf)) >= pmax:
            raise ValueError(f"price {k} >= stored grid bound {pmax}: enlarge price_max (new semantics version)")


@njit(cache=True, nogil=True)
def _bin(price, pmin, step, bins):
    idx = int((price - pmin) / step)
    if idx < 0:
        return 0
    if idx >= bins:
        return bins - 1
    return idx


@njit(cache=True, nogil=True)
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


@njit(cache=True, nogil=True)
def _vp_run(buf, scale, high, low, volume, pmin, step, sigma_div, min_sigma, decay, nb, lw, eps, wbuf, out):
    bins = buf.shape[0]
    for i in range(high.shape[0]):
        hi, lo, vo = high[i], low[i], volume[i]
        if np.isfinite(hi) and np.isfinite(lo) and np.isfinite(vo) and vo != 0.0:
            hl2 = 0.5 * (hi + lo)
            start = 0
            length = 1
            tot = 1.0
            if hi <= lo or abs(hi - lo) <= 1e-12:
                start = _bin(hl2, pmin, step, bins)
                wbuf[0] = 1.0
            else:
                start = _bin(lo, pmin, step, bins)
                end = _bin(hi, pmin, step, bins)
                length = end - start + 1
                sig = (hi - lo) / sigma_div
                if sig < min_sigma:
                    sig = min_sigma
                tot = 0.0
                for k in range(length):
                    bl = pmin + float(start + k) * step
                    br = bl + step
                    left = lo if lo > bl else bl
                    right = hi if hi < br else br
                    if right <= left:
                        wbuf[k] = 0.0
                        continue
                    w = _ncdf((right - hl2) / sig) - _ncdf((left - hl2) / sig)
                    if w <= 0.0 or not np.isfinite(w):
                        wbuf[k] = 0.0
                        continue
                    wbuf[k] = w
                    tot += w
                if tot <= 0.0 or not np.isfinite(tot):
                    start = _bin(hl2, pmin, step, bins)
                    length = 1
                    tot = 1.0
                    wbuf[0] = 1.0
            scale[0] *= decay
            if scale[0] < _RENORM:
                for b in range(bins):
                    buf[b] *= scale[0]
                scale[0] = 1.0
            inc = vo / tot / scale[0]
            for k in range(length):
                buf[start + k] += wbuf[k] * inc
        # features from the profile after candle i (needs the candle's price)
        if not (np.isfinite(hi) and np.isfinite(lo)):
            for j in range(out.shape[1]):
                out[i, j] = np.nan
            continue
        s = scale[0]
        cb = _bin(0.5 * (hi + lo), pmin, step, bins)
        curr = buf[cb] * s
        c = 0
        for sh in range(-nb, nb + 1):
            if sh == 0:
                continue
            j = cb + sh
            if j < 0:
                j = 0
            elif j >= bins:
                j = bins - 1
            out[i, c] = math.log((buf[j] * s + eps) / (curr + eps))
            c += 1
        left = max(cb - lw, 0)
        right = min(cb + lw + 1, bins)
        above = 0.0
        below = 0.0
        lsum = 0.0
        lmax = 0.0
        for j in range(left, right):
            val = buf[j] * s
            lsum += val
            if val > lmax:
                lmax = val
            if j < cb:
                below += val
            elif j > cb:
                above += val
        out[i, c] = math.log((above + eps) / (below + eps))
        out[i, c + 1] = curr / (lsum + eps)
        out[i, c + 2] = curr / (lmax + eps)


class VolumeProfile:
    family = "VP"

    def __init__(self, params: dict, price_min=1.0, price_max=200000.0, eps=1e-6):
        p = self.params = dict(params)
        self.step = float(p["step"])
        self.bins = int(math.ceil((price_max - price_min) / self.step))
        self.pmin = float(price_min)
        self.nb = int(p.get("neighbor_bins", 2))
        self.lw = int(p.get("local_window", 2))
        self.sigma_div = float(p.get("sigma_divisor", 4.0))
        self.min_sigma = float(p.get("min_sigma", 2.5))
        self.decay = _decay(p["half_life"])
        self.pmax = float(price_max)
        self.eps = eps
        self.buf = np.zeros(self.bins)
        self.scale = np.ones(1)
        self.outputs = tuple([f"ldr_m{k}" for k in range(self.nb, 0, -1)] + [f"ldr_p{k}" for k in range(1, self.nb + 1)]
                             + ["above_below_lr", "share_local", "share_peak"])

    def run(self, cols):
        n = cols["close"].shape[0]
        _check_grid(cols, ("high", "low"), self.pmax)
        out = np.empty((n, len(self.outputs)))
        wbuf = np.empty(self.bins)
        _vp_run(self.buf, self.scale, np.ascontiguousarray(cols["high"]), np.ascontiguousarray(cols["low"]),
                np.ascontiguousarray(cols["volume"]), self.pmin, self.step, self.sigma_div, self.min_sigma,
                self.decay, self.nb, self.lw, self.eps, wbuf, out)
        return out

    def state_bytes(self):
        return self.buf.nbytes + self.scale.nbytes


@njit(cache=True, nogil=True)
def _rp_strengths(o, h, l, c, eps, wick_power, min_strength):
    if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
        return 0.0, 0.0
    r = h - l
    if r <= eps or l <= 0.0 or h <= 0.0 or c <= 0.0:
        return 0.0, 0.0
    lw = max(min(o, c) - l, 0.0) / r
    s_log = max(math.log(c / l), 0.0)
    uw = max(h - max(o, c), 0.0) / r
    r_log = max(math.log(h / c), 0.0)
    ss = (lw ** wick_power) * s_log
    rs = (uw ** wick_power) * r_log
    if ss < min_strength:
        ss = 0.0
    if rs < min_strength:
        rs = 0.0
    return ss, rs


@njit(cache=True, nogil=True)
def _rp_bin(price, pmin, pmax, bsize, bins):
    if not np.isfinite(price) or price < pmin or price > pmax:
        return -1
    idx = int(math.floor((price - pmin) / bsize))
    if idx < 0 or idx >= bins:
        return -1
    return idx


@njit(cache=True, nogil=True)
def _rp_kernel(buf, center, strength, nbf, radius, eps, scale):
    if center < 0 or strength <= 0.0 or not np.isfinite(strength):
        return
    bins = buf.shape[0]
    for k in range(-radius, radius + 1):
        t = center + k
        if t < 0 or t >= bins:
            continue
        d = abs(k)
        if nbf <= eps:
            w = 1.0 if d == 0 else 0.0
        else:
            w = max(1.0 - float(d) / nbf, 0.0)
        if w > 0.0:
            buf[t] += strength * w / scale


@njit(cache=True, nogil=True)
def _rp_run(sup, res, scale, op, hi, lo, cl, pmin, pmax, bsize, nbf, radius, eps, wick_power, dist_power, decay,
            lw, min_strength, out):
    bins = sup.shape[0]
    for i in range(cl.shape[0]):
        ss, rs = _rp_strengths(op[i], hi[i], lo[i], cl[i], eps, wick_power, min_strength)
        valid = np.isfinite(op[i]) and np.isfinite(hi[i]) and np.isfinite(lo[i]) and np.isfinite(cl[i])
        # decay on every minute row (source behaviour; strengths of an invalid candle are 0)
        if decay != 1.0:
            scale[0] *= decay
        if scale[0] < _RENORM:
            for b in range(bins):
                sup[b] *= scale[0]
                res[b] *= scale[0]
            scale[0] = 1.0
        if valid:
            _rp_kernel(sup, _rp_bin(lo[i], pmin, pmax, bsize, bins), ss, nbf, radius, eps, scale[0])
            _rp_kernel(res, _rp_bin(hi[i], pmin, pmax, bsize, bins), rs, nbf, radius, eps, scale[0])
        cb = _rp_bin(cl[i], pmin, pmax, bsize, bins)
        if not valid:                       # missing candle (contract: NaN, no update)
            for j in range(7):
                out[i, j] = np.nan
            continue
        if cb < 0:                          # source out-of-range row
            for j in range(5):
                out[i, j] = 0.0
            out[i, 5] = np.nan
            out[i, 6] = np.nan
            continue
        s = scale[0]
        left = max(cb - lw, 0)
        right = min(cb + lw, bins - 1)
        sb = ra = sa = rb = scn = rcn = 0.0
        for b in range(left, right + 1):
            if b == cb:
                continue
            db = abs(b - cb)
            dw = 1.0 / ((1.0 + float(db)) ** dist_power)
            sv = sup[b] * s * dw
            rv = res[b] * s * dw
            if b < cb:
                sb += sv
                rb += rv
                scn += float(db) * sv
            else:
                sa += sv
                ra += rv
                rcn += float(db) * rv
        out[i, 0] = sb
        out[i, 1] = ra
        out[i, 2] = sa
        out[i, 3] = rb
        out[i, 4] = sb + rb - ra - sa
        out[i, 5] = scn / sb if sb > 0.0 else np.nan
        out[i, 6] = rcn / ra if ra > 0.0 else np.nan


class ReactionProfile:
    family = "RP"
    outputs = ("support_below", "resistance_above", "support_above", "resistance_below", "imbalance",
               "support_center_dist", "resistance_center_dist")

    def __init__(self, params: dict, price_min=0.0, price_max=400000.0, eps=1e-12):
        p = self.params = dict(params)
        self.bsize = float(p["bin_size"])
        self.bins = int(math.ceil((price_max - price_min) / self.bsize)) + 1
        self.pmin, self.pmax = float(price_min), float(price_max)
        self.nbf = float(p.get("neighbor_bins", 3.0))
        self.radius = int(math.ceil(self.nbf))
        self.eps = eps
        self.wick_power = float(p.get("wick_power", 1.0))
        self.dist_power = float(p.get("distance_power", 1.0))
        self.decay = _decay(p["half_life"])
        self.lw = int(p.get("local_window", 64))
        self.min_strength = float(p.get("min_reaction_strength", 0.0))
        self.sup = np.zeros(self.bins)
        self.res = np.zeros(self.bins)
        self.scale = np.ones(1)

    def run(self, cols):
        n = cols["close"].shape[0]
        out = np.empty((n, 7))
        c = {k: np.ascontiguousarray(cols[k]) for k in ("open", "high", "low", "close")}
        _check_grid(c, ("high", "low", "close"), self.pmax)
        _rp_run(self.sup, self.res, self.scale, c["open"], c["high"], c["low"], c["close"], self.pmin, self.pmax,
                self.bsize, self.nbf, self.radius, self.eps, self.wick_power, self.dist_power, self.decay, self.lw,
                self.min_strength, out)
        return out

    def state_bytes(self):
        return self.sup.nbytes + self.res.nbytes + self.scale.nbytes
