"""Fill-price curve model without a per-account order book: training examples from the real S3 l2Book snapshots.

    python -m trilevel_v1.rl.fillcurve labels [--workers 8]

Agreed with the user 2026-12-12: the order book is used only to fit an execution model; the simulator gets, for every
minute and side, the average execution price of a taker order as a function of its size (10 USDC .. 1 M USDC),
relative to the mark. Missing l2Book hours are not reconstructed: they simply give no training examples.

Example of minute m (ctx minute series, modelled gaps included for the mark): the first real snapshot at or after the
minute's mark time (within MAX_AGE_S, same UTC day file), walked statically for every size of SIZES_USD:

    cost_bps = side * (avg_px / mark - 1) * 1e4      (side +1 buy walks the asks, -1 sell walks the bids)

The same walk is also stored relative to the last trade at or before the snapshot (`ref_last`, columns `lcost_*`):
on sample days the mark (one value per minute) is 0.2 bps (median) / 1.5-2.4 bps (p95) away from the book mid,
the last trade 0.04-0.08 / 0.07-0.27 bps. Which reference the simulator uses is the user's choice.

A size larger than the 20 shown levels is completed at the worst shown price (a lower bound of the true cost) and the
unfilled share is kept in `unfilled_*` so those examples can be told apart. Development rows only (< 2026-11-01).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import polars as pl

from . import data as rldata
from . import history

SIZES_USD = np.array([10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6], dtype=np.float64)
MAX_AGE_S = 10.0
DEV_START = history.DEV_START
DEV_END = rldata.HOLDOUT_START_PIPELINE
OUT = rldata.WT_ROOT / "data" / "results" / "fillcurve" / "labels_v1.parquet"
PX, SZ = 10.0, 1e5           # integer scales of the parsed snapshots (rl.data)


@nb.njit(cache=True)
def _walk(px, sz, sizes, mark, side, cost, unfilled):
    """px, sz: one side's 20 levels (int64, 0 = absent), best first. Writes cost (bps) and unfilled share per size."""
    L = px.shape[0]
    worst = 0.0
    for i in range(sizes.shape[0]):
        need = sizes[i]
        got_usd = 0.0
        got_btc = 0.0
        for j in range(L):
            if px[j] <= 0 or sz[j] <= 0:
                continue
            p = px[j] / PX
            worst = p
            lv = p * (sz[j] / SZ)
            take = min(lv, need - got_usd)
            got_usd += take
            got_btc += take / p
            if got_usd >= need:
                break
        rest = need - got_usd
        if rest > 0 and worst > 0:
            got_btc += rest / worst
        if got_btc > 0:
            cost[i] = side * (need / got_btc / mark - 1.0) * 1e4
            unfilled[i] = rest / need
        else:
            cost[i] = np.nan
            unfilled[i] = 1.0


@nb.njit(cache=True)
def _day(snap_t, bid_px, bid_sz, ask_px, ask_sz, m_t, mark, tr_t, tr_px, sizes, max_age_ns, out_cost, out_unf, out_age,
         out_ok, out_last, out_lcost):
    n = m_t.shape[0]
    k = sizes.shape[0]
    tmp_c = np.empty(k)
    tmp_u = np.empty(k)
    for i in range(n):
        j = np.searchsorted(snap_t, m_t[i])
        if j >= snap_t.shape[0] or snap_t[j] - m_t[i] > max_age_ns or not mark[i] > 0:
            out_ok[i] = False
            continue
        out_ok[i] = True
        out_age[i] = (snap_t[j] - m_t[i]) * 1e-9
        _walk(ask_px[j], ask_sz[j], sizes, mark[i], 1.0, tmp_c, tmp_u)
        out_cost[i, :k] = tmp_c
        out_unf[i, :k] = tmp_u
        _walk(bid_px[j], bid_sz[j], sizes, mark[i], -1.0, tmp_c, tmp_u)
        out_cost[i, k:] = tmp_c
        out_unf[i, k:] = tmp_u
        q = np.searchsorted(tr_t, snap_t[j], side="right") - 1
        if q >= 0:
            last = tr_px[q] / PX
            out_last[i] = last
            for s in range(2):
                sg = 1.0 if s == 0 else -1.0
                for z in range(k):
                    # avg / mark = 1 + sg*c/1e4  ->  relative to the last trade
                    avg = mark[i] * (1.0 + sg * out_cost[i, s * k + z] * 1e-4)
                    out_lcost[i, s * k + z] = sg * (avg / last - 1.0) * 1e4


def _labels_day(day: dt.date, ctx: pl.DataFrame) -> pl.DataFrame | None:
    lo = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    hi = min(lo + dt.timedelta(days=1), DEV_END)
    rldata._guard(lo, hi, boundary=DEV_END)
    b = history.load_snapshots(lo, hi)
    try:
        tr = rldata.load_trades(lo - dt.timedelta(hours=1), hi)
    except FileNotFoundError:
        return None
    c = ctx.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
    if not b or c.is_empty():
        return None
    m_t = c["t"].dt.epoch("ns").to_numpy()
    mark = c["mark_px"].to_numpy().astype(np.float64)
    n, k = len(m_t), len(SIZES_USD)
    cost = np.full((n, 2 * k), np.nan)
    unf = np.full((n, 2 * k), np.nan)
    age = np.full(n, np.nan)
    ok = np.zeros(n, dtype=np.bool_)
    last = np.full(n, np.nan)
    lcost = np.full((n, 2 * k), np.nan)
    _day(b["snap_t"], b["bid_px"], b["bid_sz"], b["ask_px"], b["ask_sz"], m_t, mark, tr["tr_t"], tr["tr_px"],
         SIZES_USD, int(MAX_AGE_S * rldata.NS), cost, unf, age, ok, last, lcost)
    cols = {"t": c["t"].filter(pl.Series(ok)), "mark": mark[ok], "modelled_mark": c["modelled"].filter(pl.Series(ok)),
            "snap_age_s": age[ok], "ref_last": last[ok]}
    for s, name in ((0, "buy"), (1, "sell")):
        for i, q in enumerate(SIZES_USD):
            cols[f"cost_{name}_{int(q)}"] = cost[ok, s * k + i]
            cols[f"unfilled_{name}_{int(q)}"] = unf[ok, s * k + i]
            cols[f"lcost_{name}_{int(q)}"] = lcost[ok, s * k + i]
    return pl.DataFrame(cols)


def build_labels(workers: int = 8) -> dict:
    from hlhist.io import atomic_write_parquet
    ctx = (pl.scan_parquet(rldata.CTX_MODEL_TABLE).select("t", "mark_px", "modelled")
           .filter((pl.col("t") >= DEV_START.replace(minute=0)) & (pl.col("t") < DEV_END)).sort("t").collect())
    days, d = [], DEV_START.date()
    while d < DEV_END.date():
        days.append(d)
        d += dt.timedelta(days=1)
    with ThreadPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(lambda x: _labels_day(x, ctx), days) if p is not None]
    df = pl.concat(parts).sort("t")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, OUT)
    summary = {"rows": df.height, "ctx_minutes": ctx.height, "days": len(days), "days_with_rows": len(parts),
               "sizes_usd": SIZES_USD.tolist(), "max_age_s": MAX_AGE_S, "range": [str(DEV_START), str(DEV_END)],
               "path": str(OUT)}
    OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.fillcurve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    print(json.dumps(build_labels(a.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
