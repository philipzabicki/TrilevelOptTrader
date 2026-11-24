"""Denser L2 for the hlsim engine from Tardis.dev (free first-day-of-month files, no API key).

    python -m trilevel_v1.rl.tardis download --day 2026-07-01
    python -m trilevel_v1.rl.tardis build --day 2026-07-01 --name btc_20260701_tardis --like btc_20260701

Source: datasets.tardis.dev/v1/hyperliquid/incremental_book_L2/YYYY/MM/DD/BTC.csv.gz (recorded from the public
websocket; every row has is_snapshot = true, i.e. each update is a full book). Measured on 2026-07-01: an update
every ~538 ms (median; p10 500 ms, p90 597 ms, max 3.8 s), **5 levels per side** (the S3 l2Book archive used by the
current replay has 20 levels every ~5.4 s). `timestamp` is the exchange time of the book (the same clock as the S3
l2Book `time`); `local_timestamp` is Tardis' receive time and is not used by the engine.

The fragment differs from the S3 fragment ONLY in the book snapshots: trades (node fills), mark / oracle,
funding, fees and contract meta are copied from the reference fragment (`--like`), so both replays share every
other input. Levels 6..20 are empty (price 0) and the meta records `levels_present = 5`: the engine treats them
as absent, so liquidity beyond the 5th level is unknown to this replay (an IOC that runs past it reports NO_DATA).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata

URL = "https://datasets.tardis.dev/v1/hyperliquid/{ds}/{d:%Y/%m/%d}/BTC.csv.gz"
RAW = rldata.RL_ROOT / "tardis" / "raw"


def raw_path(ds: str, day: dt.date) -> Path:
    return RAW / f"hyperliquid_{ds}_{day:%Y-%m-%d}_BTC.csv.gz"


def download(day: dt.date, datasets=("incremental_book_L2",)) -> list[dict]:
    """GET (Tardis redirects to a signed object URL; HEAD is not supported). Generic client name only."""
    import urllib.request
    rldata._guard(dt.datetime.combine(day, dt.time(), dt.timezone.utc),
                  dt.datetime.combine(day + dt.timedelta(days=1), dt.time(), dt.timezone.utc))
    if day.day != 1:
        raise ValueError("without an API key Tardis serves only the first day of each month")
    out = []
    for ds in datasets:
        dst = raw_path(ds, day)
        if not dst.exists():
            req = urllib.request.Request(URL.format(ds=ds, d=day), headers={"User-Agent": "generic-client"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(dst)
        out.append({"dataset": ds, "url": URL.format(ds=ds, d=day), "path": str(dst), "size": dst.stat().st_size,
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    return out


def load_book(day: dt.date, levels: int = rldata.LEVELS) -> tuple[dict, dict]:
    df = pl.read_csv(raw_path("incremental_book_L2", day),
                     schema_overrides={"price": pl.Utf8, "amount": pl.Utf8, "timestamp": pl.Int64,
                                       "local_timestamp": pl.Int64})
    if not df["is_snapshot"].all():
        raise ValueError("incremental rows present: this builder expects full-book rows only")
    # exact decimal -> integer ticks / lots (refuse anything off the BTC-PERP grid)
    df = df.with_columns(
        (pl.col("price").str.to_decimal(scale=1) * 10).cast(pl.Int64).alias("px"),
        (pl.col("amount").str.to_decimal(scale=5) * 100_000).cast(pl.Int64).alias("sz"),
        pl.col("price").str.to_decimal(scale=6).alias("p6"), pl.col("amount").str.to_decimal(scale=8).alias("a8"))
    if ((df["p6"] * 10).cast(pl.Float64) != df["px"].cast(pl.Float64)).any() or \
            ((df["a8"] * 100_000).cast(pl.Float64) != df["sz"].cast(pl.Float64)).any():
        raise ValueError("price/size not on the tick/lot grid")
    df = df.with_columns((pl.col("timestamp") * 1000).alias("t"))
    # the same exchange time received twice (e.g. after a reconnect): keep the last received copy
    n0 = df.height
    df = df.filter(pl.col("local_timestamp") == pl.col("local_timestamp").max().over("t"))
    dup_rows = n0 - df.height
    df = df.with_columns(
        pl.when(pl.col("side") == "bid").then(-pl.col("px")).otherwise(pl.col("px")).alias("key"))
    df = df.sort(["t", "side", "key"])
    df = df.with_columns(pl.col("key").cum_count().over(["t", "side"]).alias("lvl") - 1)
    ts = df["t"].unique().sort().to_numpy()
    S = len(ts)
    row = np.searchsorted(ts, df["t"].to_numpy())
    arr = {k: np.zeros((S, levels), np.int64) for k in ("bid_px", "bid_sz", "ask_px", "ask_sz")}
    lvl = df["lvl"].to_numpy()
    if lvl.max() >= levels:
        raise ValueError("more levels than the engine layout")
    side = df["side"].to_numpy()
    for sd in ("bid", "ask"):
        m = side == sd
        arr[f"{sd}_px"][row[m], lvl[m]] = df["px"].to_numpy()[m]
        arr[f"{sd}_sz"][row[m], lvl[m]] = df["sz"].to_numpy()[m]
    per = df.group_by(["t", "side"]).len()
    gaps = np.diff(ts) / 1e6
    stats = {"snapshots": int(S), "levels_present_max": int(lvl.max() + 1), "duplicate_rows_dropped": int(dup_rows),
             "levels_per_side_min": int(per["len"].min()), "levels_per_side_median": float(per["len"].median()),
             "gap_ms": {"median": float(np.median(gaps)), "p10": float(np.percentile(gaps, 10)),
                        "p90": float(np.percentile(gaps, 90)), "max": float(gaps.max())},
             "receive_minus_exchange_ms_median": float(np.median((df["local_timestamp"] - df["timestamp"]).to_numpy()) / 1e3)}
    return {"snap_t": ts.astype(np.int64), **arr}, stats


def compare_common_snapshots(tz: dict, s3: dict, levels: int = 5) -> dict:
    """Both sources record the exchange's book time: at timestamps present in both, compare the top levels."""
    common, it, is_ = np.intersect1d(tz["snap_t"], s3["snap_t"], return_indices=True)
    out = {"s3_snapshots": int(len(s3["snap_t"])), "tardis_snapshots": int(len(tz["snap_t"])),
           "common_timestamps": int(len(common))}
    if len(common):
        eq = np.ones(len(common), bool)
        for k in ("bid_px", "bid_sz", "ask_px", "ask_sz"):
            eq &= (tz[k][it, :levels] == s3[k][is_, :levels]).all(axis=1)
        out["top5_identical_share"] = float(eq.mean())
    return out


def build(day: dt.date, name: str, like: str) -> Path:
    start = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    end = start + dt.timedelta(days=1)
    ref_arrays, ref_meta = rldata.load_fragment(like)
    if rldata._utc(ref_meta["start"]) != start or rldata._utc(ref_meta["end"]) != end:
        raise ValueError("reference fragment must cover exactly the same day")
    book, stats = load_book(day)
    lo, hi = int(start.timestamp() * rldata.NS), int(end.timestamp() * rldata.NS)
    # one snapshot at or before the start seeds the book (the S3 fragment starts at its first in-range snapshot)
    k0 = max(int(np.searchsorted(book["snap_t"], lo, side="right")) - 1, 0)
    m = np.zeros(len(book["snap_t"]), bool)
    m[k0:] = True
    m &= book["snap_t"] < hi
    book = {k: v[m] for k, v in book.items()}
    check = compare_common_snapshots(book, ref_arrays)
    keep = {k: v for k, v in ref_arrays.items() if not k.startswith(("bid_", "ask_")) and k != "snap_t"}
    arrays = {**keep, **book}
    out = rldata.RL_ROOT / "fragments" / name
    out.mkdir(parents=True, exist_ok=True)
    from hlhist.array_cache import write_npz
    if not write_npz(out / "market.npz", arrays):
        raise OSError("market.npz not written")
    meta = {**{k: v for k, v in ref_meta.items() if k not in ("counts", "snapshot_gap_s", "sha256")},
            "schema": rldata.SCHEMA, "book_source": "tardis incremental_book_L2 (full-book rows, exchange timestamp)",
            "levels_present": stats["levels_present_max"], "inputs_copied_from": like,
            "inputs_copied_sha256": ref_meta["sha256"], "tardis": stats, "vs_reference_book": check,
            "raw": {"path": str(raw_path("incremental_book_L2", day)),
                    "sha256": hashlib.sha256(raw_path("incremental_book_L2", day).read_bytes()).hexdigest()},
            "counts": {"snapshots": int(len(book["snap_t"])), "trades": int(len(arrays["tr_t"])),
                       "ctx": int(len(arrays["mk_t"])), "funding": int(len(arrays["fund_t"]))},
            "sha256": hashlib.sha256((out / "market.npz").read_bytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.tardis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--day", required=True)
    b = sub.add_parser("build")
    b.add_argument("--day", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--like", required=True, help="S3 fragment of the same day (trades, ctx, funding, fees)")
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.day)
    if a.cmd == "download":
        print(json.dumps(download(day), indent=1))
    else:
        print(build(day, a.name, a.like))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
