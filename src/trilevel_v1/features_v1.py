"""Causal features for the Oracle V1 Students (RAW -> BASE + parametrised families).

RAW = the frozen 1-minute bars and settled funding rates (all reproducible live). Every value at minute t
uses only bars <= t (decision after the close of t) and settlements at or before the end of minute t.
Rolling windows are valid only when every minute of the window is a valid bar (a gap breaks the window
and starts a fresh warm-up; no return across a gap). Values are float32 with NaN where invalid
(LightGBM routes missing values natively).

BASE is small, fixed and Oracle independent (no window tuned to any target). The families have parameters
that each Oracle's own feature-fit selects (population.json: student.feature_candidates). The cache key of a
transform is its name with all parameters; transforms never depend on a fit window, so cached arrays are
shared read-only (np.load mmap) and never carry labels."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from numba import njit

from .market import NS_MIN, Market

BASE = ("ret_1", "ret_5", "ret_15", "ret_60", "rv_15", "rv_60", "range_1", "volz_60", "tod_sin", "tod_cos")


@njit(cache=True)
def _runlen(valid):
    n = valid.shape[0]
    out = np.zeros(n, np.int64)
    r = 0
    for i in range(n):
        r = r + 1 if valid[i] else 0
        out[i] = r
    return out


@njit(cache=True)
def _ret(c, run, w):
    n = c.shape[0]
    out = np.full(n, np.nan)
    for i in range(w, n):
        if run[i] >= w + 1:
            out[i] = np.log(c[i] / c[i - w])
    return out


@njit(cache=True)
def _rv(r1, run, w):
    """Sample std of the 1-minute log returns over the last w minutes (window of w+1 valid bars)."""
    n = r1.shape[0]
    out = np.full(n, np.nan)
    s = 0.0
    q = 0.0
    cnt = 0
    for i in range(n):
        x = r1[i]
        if run[i] >= 2:
            s += x
            q += x * x
            cnt += 1
            if cnt > w:
                y = r1[i - w]
                s -= y
                q -= y * y
                cnt = w
            if cnt == w and run[i] >= w + 1:
                v = (q - s * s / w) / (w - 1)
                out[i] = np.sqrt(v) if v > 0 else 0.0
        else:
            s = 0.0
            q = 0.0
            cnt = 0
    return out


@njit(cache=True)
def _ema_dev(c, run, span):
    n = c.shape[0]
    out = np.full(n, np.nan)
    a = 2.0 / (span + 1.0)
    e = np.nan
    for i in range(n):
        if run[i] == 0:
            e = np.nan
            continue
        e = c[i] if run[i] == 1 else a * c[i] + (1 - a) * e
        if run[i] >= span:
            out[i] = c[i] / e - 1.0
    return out


@njit(cache=True)
def _range_pos(h, l, c, run, w):
    """(c - min low) / (max high - min low) over the last w valid bars (monotonic deques, O(n))."""
    n = c.shape[0]
    out = np.full(n, np.nan)
    qmax = np.empty(n, np.int64)
    qmin = np.empty(n, np.int64)
    a0 = a1 = b0 = b1 = 0
    for i in range(n):
        if run[i] == 0:
            a0 = a1 = b0 = b1 = 0
            continue
        while a1 > a0 and h[qmax[a1 - 1]] <= h[i]:
            a1 -= 1
        qmax[a1] = i
        a1 += 1
        while b1 > b0 and l[qmin[b1 - 1]] >= l[i]:
            b1 -= 1
        qmin[b1] = i
        b1 += 1
        while qmax[a0] <= i - w:
            a0 += 1
        while qmin[b0] <= i - w:
            b0 += 1
        if run[i] >= w:
            hi, lo = h[qmax[a0]], l[qmin[b0]]
            out[i] = (c[i] - lo) / (hi - lo) if hi > lo else 0.5
    return out


@njit(cache=True)
def _flow(tb, v, run, w):
    n = v.shape[0]
    out = np.full(n, np.nan)
    st = 0.0
    sv = 0.0
    cnt = 0
    for i in range(n):
        if run[i] == 0:
            st = sv = 0.0
            cnt = 0
            continue
        st += tb[i]
        sv += v[i]
        cnt += 1
        if cnt > w:
            st -= tb[i - w]
            sv -= v[i - w]
            cnt = w
        if cnt == w:
            out[i] = 2.0 * st / sv - 1.0 if sv > 0 else 0.0
    return out


@njit(cache=True)
def _volz(lv, run, w):
    n = lv.shape[0]
    out = np.full(n, np.nan)
    s = q = 0.0
    cnt = 0
    for i in range(n):
        if run[i] == 0:
            s = q = 0.0
            cnt = 0
            continue
        s += lv[i]
        q += lv[i] * lv[i]
        cnt += 1
        if cnt > w:
            s -= lv[i - w]
            q -= lv[i - w] * lv[i - w]
            cnt = w
        if cnt == w:
            var = (q - s * s / w) / (w - 1)
            out[i] = (lv[i] - s / w) / np.sqrt(var) if var > 1e-18 else 0.0
    return out


def candidate_names(cands: dict) -> list[str]:
    out = []
    for w in cands["ret"]["w"]:
        out.append(f"ret_{w}")
    for a, b in cands["rvr"]["pair"]:
        out.append(f"rvr_{a}_{b}")
    for w in cands["rng"]["w"]:
        out.append(f"rng_{w}")
    for s in cands["ema"]["span"]:
        out.append(f"ema_{s}")
    for w in cands["flow"]["w"]:
        out.append(f"flow_{w}")
    for k in cands["fund"]["kind"]:
        out.append(f"fund_{k}")
    return out


class FeatureBuilder:
    """Computes named causal transforms on the full frozen grid (memoising shared intermediates)."""

    def __init__(self, m: Market):
        self.m = m
        self.c = np.where(m.valid, m.close, np.nan)
        self.h = np.where(m.valid, m.high, np.nan)
        self.l = np.where(m.valid, m.low, np.nan)
        self.run = _runlen(m.valid)
        self.r1 = np.where(self.run >= 2, np.log(self.c / np.r_[np.nan, self.c[:-1]]), 0.0)
        self._rv: dict[int, np.ndarray] = {}

    def rv(self, w: int) -> np.ndarray:
        if w not in self._rv:
            self._rv[w] = _rv(self.r1, self.run, w)
        return self._rv[w]

    def compute(self, name: str) -> np.ndarray:
        m, run = self.m, self.run
        kind, *par = name.split("_")
        if kind == "ret":
            x = _ret(self.c, run, int(par[0]))
        elif kind == "rv":
            x = self.rv(int(par[0]))
        elif kind == "rvr":
            x = np.log(self.rv(int(par[0])) / self.rv(int(par[1])))
        elif kind == "range":
            x = (self.h - self.l) / self.c
        elif kind == "volz":
            x = _volz(np.log1p(np.where(m.valid, m.volume_btc, 0.0)), run, int(par[0]))
        elif kind == "tod":
            mod = (m.t_ns // NS_MIN) % 1440
            ang = 2 * np.pi * mod / 1440.0
            x = np.sin(ang) if par[0] == "sin" else np.cos(ang)
        elif kind == "rng":
            x = _range_pos(self.h, self.l, self.c, run, int(par[0]))
        elif kind == "ema":
            x = _ema_dev(self.c, run, int(par[0]))
        elif kind == "flow":
            tb = np.where(m.valid, m.taker_buy_volume_btc, 0.0)
            v = np.where(m.valid, m.volume_btc, 0.0)
            x = _flow(tb, v, run, int(par[0]))
        elif kind == "fund":
            # settled rates known at the end of minute t (settlement time <= decision time)
            k = np.searchsorted(m.settle_ns, m.t_ns + NS_MIN, side="right")
            if par[0] == "last":
                x = np.where(k > 0, m.rate[np.clip(k - 1, 0, None)], np.nan)
            else:
                cs = np.r_[0.0, np.cumsum(m.rate)]
                lo = np.clip(k - 24, 0, None)
                x = np.where(k >= 24, (cs[k] - cs[lo]) / 24.0, np.nan)
        else:
            raise KeyError(name)
        x = np.asarray(x, dtype=np.float64)
        if kind not in ("tod", "fund"):
            x = np.where(m.valid, x, np.nan)
        return x.astype(np.float32)


def feature_code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def build_cache(m: Market, names: list[str], root: Path) -> Path:
    """Write every transform once as <root>/<name>.npy (atomic rename); returns the directory."""
    import os
    root.mkdir(parents=True, exist_ok=True)
    fb = None
    for nm in names:
        p = root / f"{nm}.npy"
        if p.exists():
            continue
        fb = fb or FeatureBuilder(m)
        tmp = root / f".tmp_{nm}.npy"
        np.save(tmp, fb.compute(nm))
        os.replace(tmp, p)
    return root


def load_matrix(root: Path, names: list[str], rows: np.ndarray) -> np.ndarray:
    """Feature matrix for the given global row indices from the read-only memory-mapped cache."""
    out = np.empty((len(rows), len(names)), dtype=np.float32)
    for j, nm in enumerate(names):
        out[:, j] = np.load(root / f"{nm}.npy", mmap_mode="r")[rows]
    return out
