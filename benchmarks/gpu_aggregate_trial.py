"""GPU / Numba trial for the per-minute trade aggregation of the bar build (vs the Polars CPU path).

    python benchmarks/gpu_aggregate_trial.py --day 2025-10-10 [--backend cpu|numba|gpu|both|all] [--repeat 7]

The day's market trades (event class in bars.MAIN_CLASSES) are loaded and ordered on the CPU exactly as
build_day does; then the core minute aggregates (open/high/low/close, volume, quote volume, count,
taker-buy volume, first/last trade time) are computed
  * cpu: Polars group_by (as in bars.aggregate),
  * numba: one serial nopython pass over the sorted rows (njit, cache=True; compile time reported),
  * gpu: CuPy segment reductions on the device (data are already sorted by minute).
GPU timings are taken with device synchronisation and split into host->device copy, kernels and
device->host copy; `total` is input-on-host -> result-on-host. Integer outputs must match exactly,
quote volume within rel 1e-12. `--backend gpu` fails loudly if CuPy or a device is missing (no silent
CPU fallback). Requires the optional GPU environment; the main venv runs `--backend cpu` only."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import timedelta

import numpy as np
import polars as pl

from hlhist import bars, config


def load_day(day: str) -> pl.DataFrame:
    t0 = bars._utc(day)
    t1 = t0 + timedelta(days=1)
    parts = []
    for s in config.TRADE_SOURCES:
        if not bars._sidecars(s, t0, t1):
            continue
        tr = bars.load_trades(s, t0, t1, columns=bars.build_columns(s))
        tr, _ = bars.dedup(tr, s)
        parts.append(bars.order_trades(tr, s))
        break   # first source with data (precedence), enough for a timing trial
    df = parts[0].filter(pl.col("event_class").is_in(bars.MAIN_CLASSES))
    return df.with_columns(minute=pl.col("time_ns") // bars.NS_MIN)


def cpu_agg(df: pl.DataFrame) -> dict:
    px, sz, t = pl.col("px_e8"), pl.col("sz_e8"), pl.col("time_ns")
    g = df.with_columns(_q=pl.Series(df["px_e8"].to_numpy() / 1e8 * (df["sz_e8"].to_numpy() / 1e8))).group_by(
        "minute", maintain_order=True).agg(
        open=px.first(), high=px.max(), low=px.min(), close=px.last(), vol=sz.sum(), quote=pl.col("_q").sum(),
        n=pl.len().cast(pl.Int64), buy=pl.when(pl.col("side") == "B").then(sz).otherwise(0).sum(),
        first=t.min(), last=t.max())
    return {c: g[c].to_numpy() for c in g.columns}


def _numba_kernel():
    from numba import njit

    @njit(cache=True, nogil=True)
    def agg(minute, px, sz, t, is_buy):
        n = minute.size
        k = 0
        for i in range(n):
            if i == 0 or minute[i] != minute[i - 1]:
                k += 1
        out_m = np.empty(k, np.int64)
        o = np.empty(k, np.int64)
        h = np.empty(k, np.int64)
        lo = np.empty(k, np.int64)
        c = np.empty(k, np.int64)
        vol = np.zeros(k, np.int64)
        buy = np.zeros(k, np.int64)
        cnt = np.zeros(k, np.int64)
        q = np.zeros(k, np.float64)
        first = np.empty(k, np.int64)
        last = np.empty(k, np.int64)
        j = -1
        for i in range(n):
            if i == 0 or minute[i] != minute[i - 1]:
                j += 1
                out_m[j] = minute[i]
                o[j] = px[i]
                h[j] = px[i]
                lo[j] = px[i]
                first[j] = t[i]
                last[j] = t[i]
            p = px[i]
            if p > h[j]:
                h[j] = p
            if p < lo[j]:
                lo[j] = p
            c[j] = p
            vol[j] += sz[i]
            buy[j] += sz[i] * is_buy[i]
            cnt[j] += 1
            q[j] += (p / 1e8) * (sz[i] / 1e8)
            if t[i] < first[j]:
                first[j] = t[i]
            if t[i] > last[j]:
                last[j] = t[i]
        return out_m, o, h, lo, c, vol, q, cnt, buy, first, last
    return agg


def numba_agg(arrays: dict, kernel) -> dict:
    r = kernel(arrays["minute"], arrays["px"], arrays["sz"], arrays["t"], arrays["is_buy"])
    return dict(zip(["minute", "open", "high", "low", "close", "vol", "quote", "n", "buy", "first", "last"], r))


def gpu_agg(arrays: dict, cp) -> tuple[dict, dict]:
    ev = [cp.cuda.Event() for _ in range(4)]
    ev[0].record()
    d = {k: cp.asarray(v) for k, v in arrays.items()}                 # host -> device
    ev[1].record()
    m = d["minute"]
    start = cp.flatnonzero(cp.concatenate([cp.ones(1, bool), m[1:] != m[:-1]]))
    seg = cp.cumsum(cp.concatenate([cp.ones(1, cp.int64), (m[1:] != m[:-1]).astype(cp.int64)])) - 1
    k = int(start.size)
    end = cp.concatenate([start[1:], cp.asarray([m.size])]) - 1
    out_d = {"minute": m[start], "open": d["px"][start], "close": d["px"][end]}
    hi = cp.full(k, cp.iinfo(cp.int64).min, cp.int64)
    lo = cp.full(k, cp.iinfo(cp.int64).max, cp.int64)
    import cupyx
    cupyx.scatter_max(hi, seg, d["px"])
    cupyx.scatter_min(lo, seg, d["px"])
    vol = cp.zeros(k, cp.int64)
    cupyx.scatter_add(vol, seg, d["sz"])
    buy = cp.zeros(k, cp.int64)
    cupyx.scatter_add(buy, seg, d["sz"] * d["is_buy"])
    q = cp.zeros(k, cp.float64)
    cupyx.scatter_add(q, seg, (d["px"] / 1e8) * (d["sz"] / 1e8))
    first = cp.full(k, cp.iinfo(cp.int64).max, cp.int64)
    last = cp.full(k, cp.iinfo(cp.int64).min, cp.int64)
    cupyx.scatter_min(first, seg, d["t"])
    cupyx.scatter_max(last, seg, d["t"])
    out_d |= {"high": hi, "low": lo, "vol": vol, "quote": q, "n": end - start + 1, "buy": buy,
              "first": first, "last": last}
    ev[2].record()
    out = {kk: cp.asnumpy(v) for kk, v in out_d.items()}              # device -> host
    ev[3].record()
    ev[3].synchronize()
    ms = [cp.cuda.get_elapsed_time(ev[i], ev[i + 1]) for i in range(3)]
    return out, {"h2d_ms": ms[0], "kernels_ms": ms[1], "d2h_ms": ms[2]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2025-10-10")
    ap.add_argument("--backend", choices=["cpu", "numba", "gpu", "both", "all"], default="both")
    ap.add_argument("--repeat", type=int, default=7)
    a = ap.parse_args()
    df = load_day(a.day)
    res = {"day": a.day, "rows": df.height, "minutes": int(df["minute"].n_unique())}
    ref = None
    arrays = {"minute": df["minute"].to_numpy(), "px": df["px_e8"].to_numpy(), "sz": df["sz_e8"].to_numpy(),
              "t": df["time_ns"].to_numpy(), "is_buy": (df["side"] == "B").to_numpy().astype(np.int64)}
    if a.backend in ("cpu", "both", "all"):
        cpu_agg(df)                                                    # warm-up
        ts = []
        for _ in range(a.repeat):
            t = time.perf_counter()
            ref = cpu_agg(df)
            ts.append(time.perf_counter() - t)
        res["cpu_ms"] = {"median": 1e3 * statistics.median(ts), "min": 1e3 * min(ts), "max": 1e3 * max(ts),
                         "polars_threads": pl.thread_pool_size()}
    if a.backend in ("numba", "all"):
        t = time.perf_counter()
        kern = _numba_kernel()
        numba_agg(arrays, kern)                                        # first call: compile or load the cache
        first_call = time.perf_counter() - t
        ts = []
        for _ in range(a.repeat):
            t = time.perf_counter()
            out = numba_agg(arrays, kern)
            ts.append(time.perf_counter() - t)
        res["numba_ms"] = {"median": 1e3 * statistics.median(ts), "min": 1e3 * min(ts), "max": 1e3 * max(ts),
                           "first_call_incl_compile_or_cache_ms": 1e3 * first_call,
                           "nopython_signatures": [str(s) for s in kern.signatures]}
        if ref is not None:
            exact = all(np.array_equal(ref[c], out[c]) for c in ("minute", "open", "high", "low", "close", "vol",
                                                                "n", "buy", "first", "last"))
            rel = float(np.max(np.abs(ref["quote"] - out["quote"]) / np.abs(ref["quote"])))
            res["numba_agreement"] = {"integers_exact": exact, "quote_max_rel": rel, "ok": exact and rel <= 1e-12}
    if a.backend in ("gpu", "both", "all"):
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
        except Exception as e:  # explicit GPU request: report the missing support, never fall back silently
            raise SystemExit(f"GPU backend requested but unavailable: {e!r}")
        gpu_agg(arrays, cp)                                            # warm-up (kernel compilation, pool)
        ts, parts = [], []
        for _ in range(a.repeat):
            t = time.perf_counter()
            out, p = gpu_agg(arrays, cp)
            ts.append(time.perf_counter() - t)
            parts.append(p)
        res["gpu_ms"] = {"total_median": 1e3 * statistics.median(ts), "total_min": 1e3 * min(ts),
                         "total_max": 1e3 * max(ts),
                         **{k: statistics.median(p[k] for p in parts) for k in parts[0]},
                         "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                         "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "cupy": cp.__version__,
                         "peak_pool_mb": cp.get_default_memory_pool().total_bytes() / 2**20}
        if ref is not None:
            exact = all(np.array_equal(ref[c], out[c]) for c in ("minute", "open", "high", "low", "close", "vol",
                                                                "n", "buy", "first", "last"))
            rel = float(np.max(np.abs(ref["quote"] - out["quote"]) / np.abs(ref["quote"])))
            res["agreement"] = {"integers_exact": exact, "quote_max_rel": rel, "ok": exact and rel <= 1e-12}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
