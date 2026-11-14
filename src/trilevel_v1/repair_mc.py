"""Repair of the real source gaps of the 1m market candles for the feature input (market_feature_repair_mc_v1).

Contract: docs/market_feature_repair_mc_contract.md, configs/market_feature_repair_mc_v1.json (instruction
TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md v1, sections 3-6).

Method = the modified Monte Carlo repair of philipzabicki/5min_up_down_pred data/raw_ohlcv_repair.py (commit
3d95f641288f57e5f7d4c9ed77c621b5f678daaf, BTC profile of configs/datasets.json), translated to NumPy (no pandas) and
extended:
  * gaps are the explicitly flagged non-observed minutes (status != trades or quality != valid), runs of any length
    (also 1 and 2); the source detection of >= 3 identical candles is not used;
  * calibration per gap from the 30 days of REAL minutes before the gap (never synthetic minutes, never the masked
    minutes of the hidden check); a one-off set of the first 30 days only when the prefix is shorter than 1 440 real
    minutes (initial gap);
  * prices: histograms (256 bins, tails clipped at the 0.001 / 0.999 quantiles) of ln(C/O) and of the upper / lower
    wicks per candle direction, bridge correction with weights (1..n)^1.5 so that the last synthetic C equals the O of
    the first real candle after the gap; backward path for the initial gap, forward one-sided path for a trailing gap;
  * volume: the source mean-volume-by-relative-range map (256 bins);
  * extra fields (trade_count, taker_buy_volume_btc, volume_quote): one joint donor draw of (average trade size,
    taker-buy share, VWAP location in the candle) among real calibration minutes of a similar range and volume;
  * RNG per durable gap id (gap start minute), fixed draw order; integer USD prices, 1e-5 BTC volumes, e8 integers;
  * availability: a bridged repair is available at the bar end of the right anchor (RepairStream reproduces it step
    by step: buffer the unresolved gap, repair when the right anchor arrives, emit synthetic rows then the real one).

Observed candles (including the 88 valid flat candles) are copied unchanged. Nothing here reads q, an Oracle, a
selected configuration or a metric result."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import base_features as bf

REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "market_feature_repair_mc_v1.json"
UTC = timezone.utc
NS_MIN = bf.NS_MIN
VERSION = "market_feature_repair_mc_v1"
SRC_COLUMNS = ["minute_start", "open", "high", "low", "close", "volume_btc", "volume_quote", "taker_buy_volume_btc",
               "trade_count", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
               "status", "quality", "gap_kind"]
PRICE = ("open", "high", "low", "close")
ANCHOR_KINDS = ("bridge", "right_only_backward", "left_only_forward")
# relative tolerance of the implied VWAP check: the observed data itself has 43 flat candles whose float
# volume_quote / volume_btc lies <= 6.7e-16 (relative) outside [low, high]; a few ulps, never a real violation
VWAP_REL_TOL = 4e-15
NEVER = np.iinfo(np.int64).max


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def out_root(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return REPO / cfg["output"]["root"]


# ------------------------------------------------------------------------------------------------ source
def load_source(cfg: dict | None = None) -> tuple[pl.DataFrame, dict]:
    """Canonical bars of the frozen range (one row per minute) + identity (day partition sha chain)."""
    from hlhist import bars as barsmod
    from . import base_pipeline as bp
    cfg = cfg or load_config()
    cfg1 = bf.load_config()
    if cfg1["input"]["bar_version"] != cfg["source"]["bar_version"]:
        raise RuntimeError("bar version of base-1.0 differs from the repair contract")
    root = bp.bar_root(cfg1)
    s, e = (bf.utc(x) for x in cfg["source"]["range"])
    shas = []
    for day in bf.days_between(s, e):
        _, sha = bp.bar_day_file(root, day)
        shas.append(sha)
    files = [str(root / f"date={d:%Y-%m-%d}" / "part-0.parquet") for d in bf.days_between(s, e)]
    df = (pl.scan_parquet(files, schema=barsmod.BAR_SCHEMA, hive_partitioning=False).select(SRC_COLUMNS)
          .filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e)).sort("minute_start").collect())
    if df.height != int(cfg["source"]["expected_minutes"]):
        raise RuntimeError(f"source rows {df.height} != {cfg['source']['expected_minutes']}")
    ms = df["minute_start"].dt.epoch("ns").to_numpy()
    if np.any(np.diff(ms) != NS_MIN):
        raise RuntimeError("source minute grid is not continuous")
    ident = {"bar_version": cfg["source"]["bar_version"], "days": len(shas),
             "partition_chain_sha256": hashlib.sha256("".join(shas).encode()).hexdigest()}
    return df, ident


def arrays(df: pl.DataFrame) -> dict:
    """NumPy view of the source (observed values; NaN / 0 placeholders on gap minutes)."""
    obs = ((df["status"] == "trades") & (df["quality"] == "valid")).fill_null(False).to_numpy()
    a = {"ms": df["minute_start"].dt.epoch("ns").to_numpy().astype(np.int64), "obs": obs}
    for k in (*PRICE, "volume_btc", "volume_quote", "taker_buy_volume_btc"):
        a[k] = df[k].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    for k in ("trade_count", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8"):
        a[k] = df[k].fill_null(0).to_numpy().astype(np.int64).copy()
    return a


def gap_runs(missing: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, missing.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


# ------------------------------------------------------------------------------------------------ calibration
def _clip_q(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Source _clip_by_quantiles (numpy default linear quantiles)."""
    x = np.asarray(x, np.float64)
    c = x[np.isfinite(x)]
    if c.size == 0 or (lo <= 0.0 and hi >= 1.0):
        return x
    a, b = float(np.quantile(c, lo)), float(np.quantile(c, hi))
    if not np.isfinite(a) or not np.isfinite(b) or b < a:
        return x
    return np.clip(x, a, b)


class Hist:
    """Source HistogramSampler (bin probability by count, uniform inside the bin); vectorised draws of n values."""

    def __init__(self, values: np.ndarray, bins: int):
        c = np.asarray(values, np.float64)
        c = c[np.isfinite(c)]
        if c.size == 0:
            raise ValueError("histogram sampler without finite observations")
        self.n_obs = int(c.size)
        self.const = None
        if np.all(c == c[0]):
            self.const = float(c[0])
            return
        cnt, edges = np.histogram(c, bins=max(1, int(bins)))
        m = cnt > 0
        p = cnt[m].astype(np.float64)
        self.p = p / p.sum()
        self.left = edges[:-1][m].astype(np.float64)
        self.right = edges[1:][m].astype(np.float64)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.const is not None:
            return np.full(n, self.const)
        k = rng.choice(len(self.p), size=n, p=self.p)
        return rng.uniform(self.left[k], self.right[k])


class VolumeMap:
    """Source VolumeRangeMeanMap: mean volume per bin of the clipped relative range; nearest populated bin fallback."""

    def __init__(self, ranges: np.ndarray, vols: np.ndarray, bins: int):
        r, v = np.asarray(ranges, np.float64), np.asarray(vols, np.float64)
        ok = np.isfinite(r) & (r >= 0) & np.isfinite(v) & (v > 0)
        r, v = r[ok], v[ok]
        if r.size == 0:
            raise ValueError("volume map without observations")
        self.n_obs = int(r.size)
        self.gmean = float(v.mean())
        self.const = None
        if np.all(r == r[0]):
            self.const = self.gmean
            return
        _, e = np.histogram(r, bins=max(1, int(bins)))
        nb = len(e) - 1
        k = np.clip(np.searchsorted(e, r, side="right") - 1, 0, nb - 1)
        s = np.bincount(k, weights=v, minlength=nb)
        c = np.bincount(k, minlength=nb)
        self.means = np.full(nb, np.nan)
        self.means[c > 0] = s[c > 0] / c[c > 0]
        self.edges = e
        self.pop = np.flatnonzero(c > 0)

    def estimate(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(r, np.float64)
        if self.const is not None:
            return np.full(r.shape, self.const), np.zeros(r.shape, bool)
        k = np.clip(np.searchsorted(self.edges, r, side="right") - 1, 0, len(self.means) - 1)
        out = self.means[k]
        fb = ~np.isfinite(out)
        if fb.any():
            near = self.pop[np.argmin(np.abs(self.pop[None, :] - k[fb][:, None]), axis=1)]
            out = out.copy()
            out[fb] = self.means[near]
        return out, fb


class Calib:
    """All fitted pieces of one gap's calibration set (real observed minutes only)."""

    def __init__(self, a: dict, idx: np.ndarray, cfg: dict):
        pc, vc, ec = cfg["prices"], cfg["volume"], cfg["extra_fields"]["donor_grid"]
        lo, hi = float(pc["clip_lower_q"]), float(pc["clip_upper_q"])
        o, h, l, c = (a[k][idx] for k in PRICE)
        v = a["volume_btc"][idx]
        if not (np.all(np.isfinite(o)) and np.all(o > 0) and np.all(l > 0)):
            raise ValueError("calibration set contains a non-positive / non-finite price")
        self.n = int(idx.size)
        ret = _clip_q(np.log(c / o), lo, hi)
        bull = c >= o
        bh, bl = np.maximum(o, c), np.minimum(o, c)
        up = _clip_q(np.maximum(h / bh - 1.0, 0.0), lo, hi)
        dn = _clip_q(np.maximum(bl / l - 1.0, 0.0), lo, hi)
        bm = bull if bull.any() else np.ones_like(bull)
        sm = ~bull if (~bull).any() else np.ones_like(bull)
        nb = int(pc["histogram_bins"])
        self.ret = Hist(ret, nb)
        self.up = (Hist(up[bm], nb), Hist(up[sm], nb))     # (bullish, bearish)
        self.dn = (Hist(dn[bm], nb), Hist(dn[sm], nb))
        rng_rel = (h - l) / c
        self.vmap = VolumeMap(_clip_q(rng_rel, lo, hi), v, int(vc["volume_range_bins"]))
        # donors of the extra fields (joint draw)
        self.d_size = v / a["trade_count"][idx]
        self.d_share = a["taker_buy_volume_btc_e8"][idx] / a["volume_btc_e8"][idx]
        vw = a["volume_quote"][idx] / v
        with np.errstate(invalid="ignore", divide="ignore"):
            loc = np.where(h > l, (vw - l) / (h - l), 0.5)
        self.d_loc = np.clip(loc, 0.0, 1.0)
        self.d_flat = ~(h > l)
        nr, nv = int(ec["range_bins"]), int(ec["volume_bins"])
        lr = np.full(self.n, -np.inf)
        pos = rng_rel > 0
        lr[pos] = np.log(rng_rel[pos])
        lv = np.log(v)
        qs = np.arange(1, nr) / nr
        self.e_r = np.quantile(lr[pos], qs) if pos.any() else np.zeros(nr - 1)
        self.e_v = np.quantile(lv, np.arange(1, nv) / nv)
        cr = np.searchsorted(self.e_r, lr, side="right")
        cv = np.searchsorted(self.e_v, lv, side="right")
        cell = cr * nv + cv
        self.order = np.argsort(cell, kind="stable")          # donors grouped by cell, ascending row inside
        self.cell_start = np.searchsorted(cell[self.order], np.arange(nr * nv + 1))
        self.nr, self.nv = nr, nv
        self.min_donors = int(ec["min_donors"])
        self.vol_median = float(np.median(v))
        self.tc_median = float(np.median(a["trade_count"][idx]))

    def donor_pool(self, lr: float, lv: float) -> tuple[np.ndarray, int]:
        r0 = int(np.searchsorted(self.e_r, lr, side="right"))
        v0 = int(np.searchsorted(self.e_v, lv, side="right"))
        for ring in range(max(self.nr, self.nv)):
            rows = []
            for r in range(max(0, r0 - ring), min(self.nr, r0 + ring + 1)):
                for v in range(max(0, v0 - ring), min(self.nv, v0 + ring + 1)):
                    k = r * self.nv + v
                    rows.append(self.order[self.cell_start[k]:self.cell_start[k + 1]])
            pool = np.sort(np.concatenate(rows))
            if pool.size >= self.min_donors or ring == max(self.nr, self.nv) - 1:
                return pool, ring
        raise AssertionError

    def summary(self) -> dict:
        return {"real_minutes": self.n, "volume_map_obs": self.vmap.n_obs,
                "return_hist_obs": self.ret.n_obs, "bull_obs": self.up[0].n_obs, "bear_obs": self.up[1].n_obs}


# ------------------------------------------------------------------------------------------------ one gap
def gap_rng(seed: int, start_ns: int) -> np.random.Generator:
    m = int(start_ns // NS_MIN)
    return np.random.default_rng(np.random.SeedSequence([int(seed), m & 0xFFFFFFFF, (m >> 32) & 0xFFFFFFFF]))


def bridge(raw: np.ndarray, target: float, power: float) -> tuple[np.ndarray, float]:
    """Source _bridge_returns: correction spread with weights (1..n)^power, exact residual on the last candle."""
    adj = raw.astype(np.float64).copy()
    w = np.power(np.arange(1, adj.size + 1, dtype=np.float64), float(power))
    w /= w.sum()
    corr = float(target - adj.sum())
    adj += w * corr
    adj[-1] += float(target - adj.sum())
    return adj, corr


def synth(cal: Calib, n: int, left_close: float | None, right_open: float | None, rng: np.random.Generator,
          cfg: dict) -> dict:
    """n synthetic candles of one gap. Draw order fixed: n returns, 4 x n wicks, n donor uniforms."""
    pc = cfg["prices"]
    raw = cal.ret.sample(rng, n)
    up = np.vstack([cal.up[0].sample(rng, n), cal.up[1].sample(rng, n)])
    dn = np.vstack([cal.dn[0].sample(rng, n), cal.dn[1].sample(rng, n)])
    u = rng.random(n)
    rec = {"rows": n, "raw_return_sum": float(raw.sum())}
    if left_close is not None and right_open is not None:
        target = float(np.log(right_open / left_close))
        adj, corr = bridge(raw, target, float(pc["bridge_weight_power"]))
        lc = np.log(left_close) + np.cumsum(adj)
        C = np.round(np.exp(lc))
        if abs(C[-1] - right_open) >= 0.5:
            raise AssertionError("bridge did not reach the right anchor")
        C[-1] = right_open
        O = np.r_[left_close, C[:-1]]
        rec.update(anchor_kind="bridge", target_return_sum=target, bridge_correction_total=corr)
    elif right_open is not None:                  # initial gap: backward from the first real open
        lc = np.log(right_open) - np.r_[np.cumsum(raw[::-1][:-1])[::-1], 0.0]
        C = np.round(np.exp(lc))
        C[-1] = right_open
        lo_ = lc - raw                             # ln O_k = ln C_k - r_k
        O = np.r_[np.round(np.exp(lo_[0])), C[:-1]]
        rec.update(anchor_kind="right_only_backward", target_return_sum=None, bridge_correction_total=0.0)
    elif left_close is not None:                  # trailing gap: forward, one-sided
        C = np.round(np.exp(np.log(left_close) + np.cumsum(raw)))
        O = np.r_[left_close, C[:-1]]
        rec.update(anchor_kind="left_only_forward", target_return_sum=None, bridge_correction_total=0.0)
    else:
        raise ValueError("gap without any anchor (empty series)")
    if np.any(~np.isfinite(C)) or np.any(C <= 0) or np.any(O <= 0):
        raise ValueError("Monte Carlo repair produced a non-positive price")
    bull = C >= O
    k = np.where(bull, 0, 1)
    w_up = np.maximum(up[k, np.arange(n)], 0.0)
    w_dn = np.maximum(dn[k, np.arange(n)], 0.0)
    bh, bl = np.maximum(O, C), np.minimum(O, C)
    H = np.maximum(np.round(bh * (1.0 + w_up)), bh)
    L = np.minimum(np.round(bl / (1.0 + w_dn)), bl)
    if np.any(L <= 0):
        raise ValueError("Monte Carlo repair produced a non-positive low")
    rel = (H - L) / C
    v, fb = cal.vmap.estimate(rel)
    ve8 = np.maximum(1000, np.round(v * 1e5).astype(np.int64) * 1000)
    vol = ve8 / 1e8
    tc = np.empty(n, np.int64)
    tbe8 = np.empty(n, np.int64)
    vq = np.empty(n)
    rings = np.empty(n, np.int64)
    pools = np.empty(n, np.int64)
    flat_donor = 0
    for i in range(n):
        lr = np.log(rel[i]) if rel[i] > 0 else -np.inf
        pool, ring = cal.donor_pool(lr, float(np.log(vol[i])))
        d = pool[min(int(u[i] * pool.size), pool.size - 1)]
        rings[i], pools[i] = ring, pool.size
        tc[i] = max(1, int(np.round(vol[i] / cal.d_size[d])))
        tbe8[i] = int(min(max(np.round(cal.d_share[d] * ve8[i] / 1000.0) * 1000, 0), ve8[i]))
        loc = 0.5 if cal.d_flat[d] else float(cal.d_loc[d])
        flat_donor += int(cal.d_flat[d])
        vw = L[i] + loc * (H[i] - L[i])
        q = vw * vol[i]
        for _ in range(8):                          # a few ulps (a flat candle may have no exact float q)
            if q / vol[i] > H[i]:
                q = np.nextafter(q, 0.0)
            elif q / vol[i] < L[i]:
                q = np.nextafter(q, np.inf)
        vq[i] = q
    rec.update(volume_map_fallbacks=int(fb.sum()), donor_ring_max=int(rings.max()),
               donor_ring_expanded=int((rings > 0).sum()), donor_pool_min=int(pools.min()), flat_donors=flat_donor)
    return {"open": O, "high": H, "low": L, "close": C, "volume_btc_e8": ve8, "trade_count": tc,
            "taker_buy_volume_btc_e8": tbe8, "volume_quote": vq, "rec": rec}


# ------------------------------------------------------------------------------------------------ batch
def calib_index(real: np.ndarray, s: int, cfg: dict) -> tuple[np.ndarray, str, int]:
    """Real rows of the calibration of a gap starting at row s; (rows, kind, end row exclusive)."""
    W = int(cfg["calibration"]["window_minutes"])
    lo = max(0, s - W)
    idx = np.flatnonzero(real[lo:s]) + lo
    if idx.size >= int(cfg["calibration"]["min_prefix_real_minutes"]):
        return idx, "prefix_30d", s
    idx = np.flatnonzero(real[:W])
    return idx, "initial_first_30d", W


def repair(a: dict, cfg: dict, seed: int, hidden: np.ndarray | None = None, only: list | None = None,
           end_ns: int | None = None) -> tuple[dict, list[dict]]:
    """Repair every gap of `a` (rows not observed, plus `hidden` masked observed rows). Returns the repaired arrays
    (copies) and the gap records. `only`: restrict to gaps whose (start, end) is listed (hidden check).
    end_ns = exclusive end of the processed range (availability of a trailing one-sided repair)."""
    n = a["ms"].size
    real = a["obs"].copy()
    if hidden is not None:
        real &= ~hidden
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    syn = np.zeros(n, bool)
    gap_id = np.full(n, -1, np.int64)
    gap_avail = np.full(n, np.iinfo(np.int64).min, np.int64)
    end_ns = int(a["ms"][-1] + NS_MIN) if end_ns is None else int(end_ns)
    recs = []
    for s, e in gap_runs(~real):
        if only is not None and (s, e) not in only:
            continue
        idx, kind, cend = calib_index(real, s, cfg)
        if kind == "initial_first_30d" and cend > n:
            # the one-off initial calibration set is not complete inside the processed range: unresolved
            gap_avail[s:e] = NEVER
            recs.append({"gap_id": gap_iso(int(a["ms"][s])), "start_row": int(s), "end_row": int(e), "rows": e - s,
                         "status": "PENDING_CALIBRATION", "anchor_kind": None, "seed": int(seed)})
            continue
        cal = Calib(a, idx, cfg)
        left = float(a["close"][s - 1]) if s > 0 else None
        right = float(a["open"][e]) if e < n else None
        r = synth(cal, e - s, left, right, gap_rng(seed, int(a["ms"][s])), cfg)
        sl = slice(s, e)
        for k in PRICE:
            out[k][sl] = r[k]
            out[f"{k}_e8"][sl] = (r[k].astype(np.int64)) * 100_000_000
        out["volume_btc_e8"][sl] = r["volume_btc_e8"]
        out["volume_btc"][sl] = r["volume_btc_e8"] / 1e8
        out["taker_buy_volume_btc_e8"][sl] = r["taker_buy_volume_btc_e8"]
        out["taker_buy_volume_btc"][sl] = r["taker_buy_volume_btc_e8"] / 1e8
        out["trade_count"][sl] = r["trade_count"]
        out["volume_quote"][sl] = r["volume_quote"]
        syn[sl] = True
        cal_end_ns = int(a["ms"][0] + cend * NS_MIN) if kind == "initial_first_30d" else int(a["ms"][s])
        avail = max(int(a["ms"][e] + NS_MIN), cal_end_ns) if e < n else end_ns
        gap_id[sl] = int(a["ms"][s] // NS_MIN)
        gap_avail[sl] = avail
        rec = dict(r["rec"], gap_id=gap_iso(int(a["ms"][s])), start_row=int(s), end_row=int(e),
                   start=gap_iso(int(a["ms"][s])), end_exclusive=gap_iso(int(a["ms"][s] + (e - s) * NS_MIN)),
                   left_anchor_close=left, right_anchor_open=right, calibration_kind=kind,
                   calibration_rows=[int(idx[0]), int(idx[-1]) + 1], calibration_available_at=gap_iso(cal_end_ns),
                   available_at=gap_iso(avail), seed=int(seed), calibration=cal.summary(), status="REPAIRED")
        recs.append(rec)
    out["synthetic"] = syn
    out["gap_id"] = gap_id
    out["repair_available_ns"] = gap_avail
    dec = a["ms"] + NS_MIN
    out["row_available_ns"] = np.maximum.accumulate(np.maximum(dec, gap_avail))
    return out, recs


def gap_iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_frame(df_src: pl.DataFrame, r: dict, recs: list[dict], cfg: dict) -> pl.DataFrame:
    """The versioned feature-input view (observed rows copied from the source, synthetic rows flagged)."""
    syn = r["synthetic"]
    kinds = {}
    for g in recs:
        if g["status"] == "REPAIRED":
            kinds[int(bf.utc(g["gap_id"]).timestamp() // 60)] = g["anchor_kind"]
    gid = r["gap_id"]
    ak = np.array([kinds.get(int(x), None) if x >= 0 else None for x in gid], dtype=object) if syn.any() else None
    TS = pl.Datetime("us", "UTC")
    cols = {"minute_start": df_src["minute_start"]}
    for k in (*PRICE, "volume_btc", "volume_quote", "taker_buy_volume_btc"):
        cols[k] = pl.Series(k, np.where(syn | r["obs"], r[k], np.nan)).fill_nan(None)
    for k in ("trade_count", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8"):
        cols[k] = pl.Series(k, r[k]).set(pl.Series(~(syn | r["obs"])), None)
    cols["status"] = pl.Series("status", np.where(syn, cfg["output"]["status_synthetic"],
                                                  df_src["status"].to_numpy().astype(object)), pl.String)
    cols["quality"] = pl.Series("quality", np.where(syn, cfg["output"]["quality_synthetic"],
                                                    df_src["quality"].to_numpy().astype(object)), pl.String)
    cols["origin"] = pl.Series("origin", np.where(syn, "synthetic", np.where(r["obs"], "observed", "missing")),
                               pl.String)
    cols["original_gap_kind"] = df_src["gap_kind"]
    cols["original_observed"] = pl.Series("original_observed", r["obs"])
    cols["gap_id"] = (pl.Series("gap_id", np.where(gid >= 0, gid, 0) * 60_000_000).cast(pl.Int64)
                      .set(pl.Series(gid < 0), None).cast(TS))
    cols["anchor_kind"] = pl.Series("anchor_kind", ak.tolist() if ak is not None else [None] * len(syn), pl.String)
    ra = r["repair_available_ns"]
    bad = (ra <= 0) | (ra == NEVER)
    cols["repair_available_at"] = pl.Series(np.where(bad, 0, ra // 1000)).set(pl.Series(bad), None).cast(TS)
    rr = r["row_available_ns"]
    cols["row_available_at"] = pl.Series(np.where(rr == NEVER, 0, rr // 1000)).set(pl.Series(rr == NEVER), None)         .cast(TS)
    return pl.DataFrame(cols)


# ------------------------------------------------------------------------------------------------ checks
def check_physics(r: dict, rows: np.ndarray) -> dict:
    """Mandatory conditions of section 4.2 on the given (synthetic) rows."""
    o, h, l, c = (r[k][rows] for k in PRICE)
    v, ve8, tb8, tc, vq = (r[k][rows] for k in ("volume_btc", "volume_btc_e8", "taker_buy_volume_btc_e8",
                                                 "trade_count", "volume_quote"))
    vw = vq / v
    tol = VWAP_REL_TOL
    out = {
        "rows": int(rows.size),
        "positive_finite_prices": int(np.sum(~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
                                               & (o > 0) & (h > 0) & (l > 0) & (c > 0)))),
        "ohlc_bounds": int(np.sum(~((l <= np.minimum(o, c)) & (np.maximum(o, c) <= h)))),
        "positive_volume": int(np.sum(~(np.isfinite(v) & (v > 0)))),
        "trade_count_ge_1": int(np.sum(tc < 1)),
        "taker_in_0_volume": int(np.sum(~((tb8 >= 0) & (tb8 <= ve8)))),
        "vwap_in_low_high": int(np.sum(~((vw >= l * (1 - tol)) & (vw <= h * (1 + tol))))),
        "vwap_exact_float_outside_low_high_info": int(np.sum(~((vw >= l) & (vw <= h)))),
        "e8_prices": int(sum(np.sum(np.round(r[k][rows] * 1e8).astype(np.int64) != r[f"{k}_e8"][rows])
                             + np.sum(r[k][rows] != np.round(r[k][rows])) for k in PRICE)),
        "e8_volumes": int(np.sum(np.round(v * 1e8).astype(np.int64) != ve8) + np.sum(ve8 % 1000 != 0)
                          + np.sum(np.round(r["taker_buy_volume_btc"][rows] * 1e8).astype(np.int64) != tb8)
                          + np.sum(tb8 % 1000 != 0)),
    }
    out["ok"] = all(v == 0 for k, v in out.items() if k not in ("rows", "vwap_exact_float_outside_low_high_info"))
    return out


def check_view(a: dict, r: dict, recs: list[dict], view: pl.DataFrame, df_src: pl.DataFrame) -> dict:
    n = a["ms"].size
    obs = a["obs"]
    res = {"rows": int(n), "observed": int(obs.sum()), "missing_before": int((~obs).sum()),
           "gap_runs_before": len(gap_runs(~obs)), "repaired_rows": int(r["synthetic"].sum()),
           "missing_after": int((~(obs | r["synthetic"])).sum()), "gap_records": len(recs)}
    # observed rows unchanged (every source column of the view), flat candles unchanged
    src_obs = df_src.filter((pl.col("status") == "trades") & (pl.col("quality") == "valid")).select(SRC_COLUMNS[:15])
    v_obs = view.filter(pl.col("origin") == "observed").select(SRC_COLUMNS[:15])
    res["observed_rows_identical"] = bool(src_obs.equals(v_obs))
    flat_src = df_src.filter((pl.col("status") == "trades") & (pl.col("high") == pl.col("low")))
    flat_v = view.filter((pl.col("origin") == "observed") & (pl.col("high") == pl.col("low")))
    res["flat_candles"] = {"source": flat_src.height, "view": flat_v.height,
                           "identical": bool(flat_src.select(SRC_COLUMNS[:15]).equals(flat_v.select(SRC_COLUMNS[:15])))}
    ms = view["minute_start"].dt.epoch("ns").to_numpy()
    res["continuous_unique"] = bool(np.all(np.diff(ms) == NS_MIN) and view["minute_start"].n_unique() == n)
    res["physics"] = check_physics(r, np.flatnonzero(r["synthetic"]))
    anc = {"bridge_first_open_eq_left_close": 0, "bridge_last_close_eq_right_open": 0, "backward_last_close": 0,
           "forward_first_open": 0}
    for g in recs:
        s, e = g["start_row"], g["end_row"]
        if g["left_anchor_close"] is not None:
            anc["forward_first_open" if g["right_anchor_open"] is None else "bridge_first_open_eq_left_close"] += \
                int(r["open"][s] != g["left_anchor_close"])
        if g["right_anchor_open"] is not None:
            anc["backward_last_close" if g["left_anchor_close"] is None else "bridge_last_close_eq_right_open"] += \
                int(r["close"][e - 1] != g["right_anchor_open"])
        # path continuity inside the gap
        anc["bridge_first_open_eq_left_close"] += int(np.any(r["open"][s + 1:e] != r["close"][s:e - 1]))
    res["anchors_failures"] = anc
    res["anchor_kinds"] = {k: sum(1 for g in recs if g["anchor_kind"] == k) for k in ANCHOR_KINDS}
    res["calibration_kinds"] = {k: sum(1 for g in recs if g["calibration_kind"] == k)
                                for k in ("prefix_30d", "initial_first_30d")}
    res["ok"] = bool(res["missing_after"] == 0 and res["observed_rows_identical"] and res["flat_candles"]["identical"]
                     and res["flat_candles"]["source"] == 88 and res["continuous_unique"] and res["physics"]["ok"]
                     and all(v == 0 for v in anc.values()))
    return res


# ------------------------------------------------------------------------------------------------ stream
class RepairStream:
    """Step-by-step reproduction of the batch repair from data available at each minute: rows are fed one by one
    (minute order); an unresolved gap is buffered; it is repaired when its right anchor arrived and its calibration
    end passed, then its synthetic rows and the buffered real rows are emitted (in minute order). The stream keeps
    the fed history (it physically cannot read a minute that was not fed yet). State round trip: to_npz / from_npz."""

    FIELDS = ("ms", "obs", *PRICE, "volume_btc", "volume_quote", "taker_buy_volume_btc", "trade_count", "open_e8",
              "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8")

    def __init__(self, cfg: dict, seed: int, capacity: int):
        self.cfg, self.seed = cfg, int(seed)
        self.h = {k: np.zeros(capacity, np.float64 if k in (*PRICE, "volume_btc", "volume_quote",
                                                                 "taker_buy_volume_btc") else
                               (bool if k == "obs" else np.int64)) for k in self.FIELDS}
        self.n = 0                       # rows fed
        self.emitted = 0                 # rows emitted
        self.out = {k: v.copy() for k, v in self.h.items()}
        self.syn = np.zeros(capacity, bool)
        self.emit_ns = np.zeros(capacity, np.int64)

    def feed(self, row: dict) -> int:
        """Append one minute; returns the number of rows emitted by this step."""
        i = self.n
        for k in self.FIELDS:
            self.h[k][i] = row[k]
        self.n += 1
        return self._advance(int(row["ms"]) + NS_MIN)

    def _advance(self, now_ns: int) -> int:
        """Emit everything that is resolvable at `now_ns` (bar end of the last fed minute)."""
        before = self.emitted
        W = int(self.cfg["calibration"]["window_minutes"])
        while self.emitted < self.n:
            i = self.emitted
            if self.h["obs"][i]:
                self._copy(i, i + 1, now_ns)
                continue
            e = i
            while e < self.n and not self.h["obs"][e]:
                e += 1
            if e == self.n:
                return self.emitted - before             # gap still open: wait for the right anchor
            real = self.h["obs"][:self.n]
            idx, kind, cend = calib_index(real, i, self.cfg)
            if kind == "initial_first_30d" and self.n < W:
                return self.emitted - before             # initial calibration set not complete yet
            cal = Calib({k: v[:self.n] for k, v in self.h.items()}, idx, self.cfg)
            left = float(self.h["close"][i - 1]) if i > 0 else None
            r = synth(cal, e - i, left, float(self.h["open"][e]), gap_rng(self.seed, int(self.h["ms"][i])), self.cfg)
            sl = slice(i, e)
            for k in PRICE:
                self.out[k][sl] = r[k]
                self.out[f"{k}_e8"][sl] = r[k].astype(np.int64) * 100_000_000
            self.out["volume_btc_e8"][sl] = r["volume_btc_e8"]
            self.out["volume_btc"][sl] = r["volume_btc_e8"] / 1e8
            self.out["taker_buy_volume_btc_e8"][sl] = r["taker_buy_volume_btc_e8"]
            self.out["taker_buy_volume_btc"][sl] = r["taker_buy_volume_btc_e8"] / 1e8
            self.out["trade_count"][sl] = r["trade_count"]
            self.out["volume_quote"][sl] = r["volume_quote"]
            self.out["ms"][sl] = self.h["ms"][sl]
            self.out["obs"][sl] = False
            self.syn[sl] = True
            self.emit_ns[sl] = now_ns
            self.emitted = e
        return self.emitted - before

    def _copy(self, a: int, b: int, now_ns: int) -> None:
        for k in self.FIELDS:
            self.out[k][a:b] = self.h[k][a:b]
        self.emit_ns[a:b] = now_ns
        self.emitted = b

    def to_npz(self, path: Path) -> None:
        np.savez(path, n=self.n, emitted=self.emitted, syn=self.syn, emit_ns=self.emit_ns,
                 **{f"h_{k}": v for k, v in self.h.items()}, **{f"o_{k}": v for k, v in self.out.items()})

    @classmethod
    def from_npz(cls, path: Path, cfg: dict, seed: int) -> "RepairStream":
        z = np.load(path)
        s = cls(cfg, seed, z["syn"].size)
        s.n, s.emitted = int(z["n"]), int(z["emitted"])
        s.syn, s.emit_ns = z["syn"].copy(), z["emit_ns"].copy()
        for k in cls.FIELDS:
            s.h[k] = z[f"h_{k}"].copy()
            s.out[k] = z[f"o_{k}"].copy()
        return s


# ------------------------------------------------------------------------------------------------ build / load
def view_dir(seed: int, cfg: dict | None = None) -> Path:
    return out_root(cfg) / f"seed={int(seed)}"


def build(seed: int | None = None, cfg: dict | None = None, force: bool = False, log=print) -> dict:
    """Repair the full frozen range with `seed`, write view.parquet + gaps.json + manifest.json + checks.json."""
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    cfg = cfg or load_config()
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    df, ident = load_source(cfg)
    key = hashlib.sha256(json.dumps({"source": ident, "code": code_id(), "seed": seed, "version": VERSION},
                                    sort_keys=True).encode()).hexdigest()[:16]
    mp = d / "manifest.json"
    if not force and mp.exists() and (d / "view.parquet").exists():
        m = json.loads(mp.read_text())
        if m.get("view_key") == key and m.get("checks_ok"):
            log(f"repair seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    a = arrays(df)
    r, recs = repair(a, cfg, seed)
    t_rep = time.perf_counter() - t0
    view = to_frame(df, r, recs, cfg)
    chk = check_view(a, r, recs, view, df)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(view, d / "view.parquet")
    atomic_write_json({"gaps": recs}, d / "gaps.json")
    atomic_write_json(chk, d / "checks.json")
    dev_end = bf.utc(cfg["source"]["development_end"])
    dev_n = int((dev_end - bf.utc(cfg["source"]["range"][0])).total_seconds() // 60)
    man = {"version": VERSION, "view_key": key, "seed": seed, "source": ident, "code_id": code_id(),
           "config": "configs/market_feature_repair_mc_v1.json", "built_at": datetime.now(UTC).isoformat(),
           "git_head": bf.git_head(), "rows": view.height, "development_rows": dev_n,
           "gap_runs": len(recs), "synthetic_rows": int(r["synthetic"].sum()),
           "development_gap_runs": sum(1 for g in recs if g["start_row"] < dev_n),
           "development_synthetic_rows": int(r["synthetic"][:dev_n].sum()),
           "view_sha256": sha256_file(d / "view.parquet"), "repair_s": round(t_rep, 3), "checks_ok": chk["ok"]}
    atomic_write_json(man, mp)
    log(f"repair seed {seed}: {len(recs)} gaps, {man['synthetic_rows']} rows, checks ok={chk['ok']} ({t_rep:.1f}s)")
    return man


def load_view(seed: int | None = None, cfg: dict | None = None, end: str | None = None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or load_config()
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    if not man.get("checks_ok"):
        raise RuntimeError(f"repair view seed {seed}: checks not ok")
    lf = pl.scan_parquet(str(d / "view.parquet"))
    if end is not None:
        lf = lf.filter(pl.col("minute_start") < bf.utc(end))
    return lf.collect(), man
