"""Long-history inputs for the execution model (S3 l2Book over the whole dev range, Tardis BBO days).

    python -m trilevel_v1.rl.history download-l2 [--workers 16]     # every dev hour listed in S3
    python -m trilevel_v1.rl.history parse-l2                      # hourly lz4 -> daily snapshot npz
    python -m trilevel_v1.rl.history download-bbo                  # Tardis book_ticker (bbo channel), free days
    python -m trilevel_v1.rl.history coverage --out <json>          # hours / minutes / continuous segments

Dev range comes from the project configuration (AGENTS.md calendar, configs/trilevel_next_search_space.json):
first training minute 2025-04-21 10:48 UTC, holdout from 2026-08-01 00:00 UTC (never read here).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import data as rldata

DEV_START = dt.datetime(2025, 4, 21, 10, 48, tzinfo=dt.timezone.utc)
DEV_END = rldata.HOLDOUT_START
TARDIS_URL = "https://datasets.tardis.dev/v1/hyperliquid/{ds}/{d:%Y/%m/%d}/BTC.csv.gz"
BBO_DATASET = "book_ticker"     # Tardis: channel `bbo` is `sourceFor: book_ticker` (api.tardis.dev/v1/exchanges/hyperliquid)
BBO_SINCE = dt.date(2025, 6, 26)
SNAP_DIR = rldata.RL_ROOT / "history" / "l2book_daily"


HOLDOUT_END = dt.datetime(2026, 11, 3, tzinfo=dt.timezone.utc)   # end of the frozen trade / ctx source range


def dev_hours(start: dt.datetime = DEV_START, end: dt.datetime = DEV_END):
    t = start.replace(minute=0)
    while t < end:
        yield t
        t += dt.timedelta(hours=1)


def free_bbo_days() -> list[dt.date]:
    out, d = [], dt.date(BBO_SINCE.year, BBO_SINCE.month, 1)
    while d < DEV_END.date():
        if d >= BBO_SINCE:
            out.append(d)
        d = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


# --------------------------------------------------------------------------------------------- S3
def download_l2(workers: int = 16, holdout: bool = False) -> dict:
    """holdout=True: the hours 2026-08-01 -> 2026-11-03 for the final test of frozen policies only (explicit flag,
    instruction 2026-11-24); manifest_holdout.json."""
    import boto3
    from botocore.config import Config
    profile = os.environ.get("HLHIST_AWS_PROFILE", "hyperliquid-agent")
    s3 = boto3.Session(profile_name=profile).client("s3", config=Config(max_pool_connections=workers * 2,
                                                                         retries={"max_attempts": 8}))

    def one(h):
        key = f"market_data/{h:%Y%m%d}/{h.hour}/l2Book/BTC.lz4"
        dst = rldata.RL_ROOT / "raw" / "l2book" / f"{h:%Y%m%d}" / f"{h.hour:02d}_BTC.lz4"
        try:
            head = s3.head_object(Bucket=rldata.ARCHIVE_BUCKET, Key=key, RequestPayer="requester")
        except s3.exceptions.ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return {"hour": h.isoformat(), "missing": True}
            raise
        if not (dst.exists() and dst.stat().st_size == head["ContentLength"]):
            body = s3.get_object(Bucket=rldata.ARCHIVE_BUCKET, Key=key, RequestPayer="requester")["Body"].read()
            rldata._atomic_write(dst, body)
        return {"hour": h.isoformat(), "key": key, "size": head["ContentLength"], "etag": head["ETag"].strip('"')}

    rng = (DEV_END, HOLDOUT_END) if holdout else (DEV_START, DEV_END)
    hours = list(dev_hours(*rng))
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, hours))
    man = {"source": f"s3://{rldata.ARCHIVE_BUCKET}/market_data/<YYYYMMDD>/<H>/l2Book/BTC.lz4",
           "range": [rng[0].isoformat(), rng[1].isoformat()], "hours": len(hours),
           "present": [r for r in res if not r.get("missing")],
           "missing": [r["hour"] for r in res if r.get("missing")]}
    out = rldata.RL_ROOT / "raw" / "l2book" / ("manifest_holdout.json" if holdout else "manifest_dev.json")
    rldata._atomic_write(out, json.dumps(man, indent=1).encode())
    return {"hours": len(hours), "present": len(man["present"]), "missing": len(man["missing"]), "manifest": str(out)}


def _parse_day(day: str, paths: list[str]) -> tuple[str, str]:
    from hlhist.array_cache import write_npz
    dst = SNAP_DIR / f"{day}.npz"
    if dst.exists():
        return day, "kept"
    parts = [rldata.parse_l2book_file(Path(p)) for p in paths]
    arr = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    o = np.argsort(arr["snap_t"], kind="stable")
    arr = {k: v[o] for k, v in arr.items()}
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    if not write_npz(dst, arr):
        raise OSError(f"{dst} not written")
    return day, "built"


def parse_l2(workers: int = 8) -> dict:
    """Hourly lz4 JSONL -> one npz per UTC day (snap_t, 20 levels px/sz/n per side). Processes (the JSON
    parser holds the GIL)."""
    from concurrent.futures import ProcessPoolExecutor
    days: dict[str, list[str]] = {}
    for p in sorted((rldata.RL_ROOT / "raw" / "l2book").glob("*/*_BTC.lz4")):
        days.setdefault(p.parent.name, []).append(str(p))
    todo = sorted(days, key=lambda d: -sum(Path(p).stat().st_size for p in days[d]))
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(_parse_day, todo, [days[d] for d in todo]))
    return {"days": len(res), "built": sum(v == "built" for v in res.values())}


def load_snapshots(start: dt.datetime, end: dt.datetime, levels: int = rldata.LEVELS) -> dict:
    parts = []
    d = start.date()
    while d <= (end - dt.timedelta(microseconds=1)).date():
        p = SNAP_DIR / f"{d:%Y%m%d}.npz"
        if p.exists():
            with np.load(p) as z:
                parts.append({k: (z[k][:, :levels] if z[k].ndim == 2 else z[k]) for k in z.files})
        d += dt.timedelta(days=1)
    if not parts:
        return {}
    arr = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    lo, hi = int(start.timestamp() * rldata.NS), int(end.timestamp() * rldata.NS)
    m = (arr["snap_t"] >= lo) & (arr["snap_t"] < hi)
    return {k: v[m] for k, v in arr.items()}


# ------------------------------------------------------------------------------------------ Tardis
def tardis_path(ds: str, day: dt.date) -> Path:
    return rldata.RL_ROOT / "tardis" / "raw" / f"hyperliquid_{ds}_{day:%Y-%m-%d}_BTC.csv.gz"


def download_tardis(days, ds: str, holdout: bool = False) -> list[dict]:
    """Free first-of-month days; holdout=True also allows the holdout days (final test of frozen policies only)."""
    import urllib.request
    out = []
    for day in days:
        if day.day != 1 or (day >= DEV_END.date() and not holdout) or day >= HOLDOUT_END.date():
            raise ValueError("only free first-of-month days (holdout days only with holdout=True)")
        dst = tardis_path(ds, day)
        if not dst.exists():
            req = urllib.request.Request(TARDIS_URL.format(ds=ds, d=day), headers={"User-Agent": "generic-client"})
            with urllib.request.urlopen(req, timeout=600) as r:
                body = r.read()
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(dst)
        out.append({"dataset": ds, "day": day.isoformat(), "url": TARDIS_URL.format(ds=ds, d=day),
                    "path": str(dst), "size": dst.stat().st_size,
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    return out


def snap_times(day: str) -> np.ndarray:
    with np.load(SNAP_DIR / f"{day}.npz") as z:
        return z["snap_t"]


def coverage(arrival_ms: int = 300, gap_breaks_s=(30, 60), ctx_max_age_s: int = 120) -> dict:
    """Dev coverage for episodes: S3 hours, per-minute snapshot age at the order's arrival, mark/oracle
    (asset_ctxs) and trade availability, and continuous segments (no snapshot gap > G and no ctx gap)."""
    import polars as pl
    man = json.loads((rldata.RL_ROOT / "raw" / "l2book" / "manifest_dev.json").read_text())
    days = sorted(p.stem for p in SNAP_DIR.glob("*.npz"))
    st = np.concatenate([snap_times(d) for d in days])
    st = st[(st >= int(DEV_START.timestamp() * rldata.NS)) & (st < int(DEV_END.timestamp() * rldata.NS))]
    if (np.diff(st) <= 0).any():
        st = np.unique(st)
    # decision minutes of dev; arrival = minute + arrival_ms
    m0 = int(DEV_START.timestamp()) // 60
    m1 = int(DEV_END.timestamp()) // 60
    minutes = np.arange(m0, m1, dtype=np.int64) * 60 * rldata.NS
    arr = minutes + arrival_ms * 1_000_000
    k = np.searchsorted(st, arr, side="right") - 1
    age = np.where(k >= 0, (arr - st[np.maximum(k, 0)]) / rldata.NS, np.inf)
    # mark / oracle snapshots
    ctx_files = sorted((rldata.MARKET_ROOT / "BTC" / "oracle").glob("asset_ctxs_*.parquet"))
    ct = (pl.scan_parquet(ctx_files).select(pl.col("time").dt.epoch("ns").alias("t"))
          .filter((pl.col("t") >= minutes[0] - 3600 * rldata.NS) & (pl.col("t") < int(DEV_END.timestamp() * rldata.NS)))
          .unique().sort("t").collect()["t"].to_numpy())
    kc = np.searchsorted(ct, arr, side="right") - 1
    ctx_age = np.where(kc >= 0, (arr - ct[np.maximum(kc, 0)]) / rldata.NS, np.inf)
    # trades: hour files of any source
    root = rldata.MARKET_ROOT / "BTC" / "trades_v2"
    trade_hours = set()
    for src in ("node_trades", "node_fills", "node_fills_by_block"):
        for p in root.glob(f"{src}/date=*/*.parquet"):
            trade_hours.add(f"{p.parent.name[5:]}T{p.stem}")
    hr = np.array([dt.datetime.fromtimestamp(x // rldata.NS, dt.timezone.utc).strftime("%Y-%m-%dT%H")
                   for x in minutes[::60]])
    has_tr_hour = np.array([h in trade_hours for h in hr])
    has_tr = np.repeat(has_tr_hour, 60)[: len(minutes)]
    out = {"dev": [DEV_START.isoformat(), DEV_END.isoformat()], "arrival_after_minute_ms": arrival_ms,
           "s3_hours": {"calendar": man["hours"], "with_file": len(man["present"]), "missing": len(man["missing"])},
           "minutes": int(len(minutes)),
           "minutes_by_snapshot_age_at_arrival_s": {f"<={a}": int((age <= a).sum()) for a in (1, 6, 10, 30, 60, 300)},
           "minutes_with_ctx_age_le_s": {str(ctx_max_age_s): int((ctx_age <= ctx_max_age_s).sum())},
           "minutes_with_trade_hour_file": int(has_tr.sum())}
    # cadence by month
    mon = (st[1:] // rldata.NS).astype("datetime64[s]").astype("datetime64[M]").astype(str)
    gaps = np.diff(st) / 1e9
    cad = pl.DataFrame({"m": mon, "g": gaps}).group_by("m").agg(
        pl.col("g").median().alias("median_s"), pl.col("g").quantile(0.99).alias("p99_s"), pl.len().alias("n")).sort("m")
    out["snapshot_cadence_by_month"] = cad.to_dict(as_series=False)
    # continuous segments: a minute is usable when snapshot age <= G and ctx age <= ctx_max_age and trades exist
    segs = {}
    for G in gap_breaks_s:
        ok = (age <= G) & (ctx_age <= ctx_max_age_s) & has_tr
        # also break on any snapshot gap > G inside the minute before the arrival
        big = np.flatnonzero(np.diff(st) > G * rldata.NS)
        gap_end = st[big + 1]
        bad_min = np.unique(np.searchsorted(minutes, gap_end, side="left"))
        bad_min = bad_min[bad_min < len(ok)]
        ok[bad_min] = False
        d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        L = (ends - starts)  # minutes
        segs[f"G{G}s"] = {
            "usable_minutes": int(ok.sum()), "segments": int(len(L)),
            "length_min_quantiles": {q: float(np.percentile(L, q)) for q in (50, 90, 99)} if len(L) else {},
            "longest": {"minutes": int(L.max()), "start": dt.datetime.fromtimestamp(
                int(minutes[starts[L.argmax()]] // rldata.NS), dt.timezone.utc).isoformat()} if len(L) else {},
            "minutes_in_segments_ge": {f"{h}h": int(L[L >= h * 60].sum()) for h in (1, 6, 24, 72, 168)},
            "segments_ge": {f"{h}h": int((L >= h * 60).sum()) for h in (1, 6, 24, 72, 168)},
            "top10": [{"start": dt.datetime.fromtimestamp(int(minutes[s] // rldata.NS), dt.timezone.utc).isoformat(),
                       "hours": round(int(n) / 60, 2)} for s, n in sorted(zip(starts, L), key=lambda x: -x[1])[:10]]}
    # calibrated execution (hyb): IOC execution does not need a fresh snapshot (trade-based table from 1 s), so a
    # minute is usable with mark/oracle and trades; the observation's book levels are still the (stale) replay
    ok = (ctx_age <= ctx_max_age_s) & has_tr
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    L = ends - starts
    segs["hyb_exec_ctx_trades_only"] = {
        "usable_minutes": int(ok.sum()), "segments": int(len(L)),
        "minutes_in_segments_ge": {f"{h}h": int(L[L >= h * 60].sum()) for h in (1, 6, 24, 72, 168)},
        "segments_ge": {f"{h}h": int((L >= h * 60).sum()) for h in (1, 6, 24, 72, 168)},
        "minutes_with_snapshot_older_than_60s": int((ok & (age > 60)).sum()),
        "top10": [{"start": dt.datetime.fromtimestamp(int(minutes[s] // rldata.NS), dt.timezone.utc).isoformat(),
                   "hours": round(int(n) / 60, 2)} for s, n in sorted(zip(starts, L), key=lambda x: -x[1])[:10]]}
    out["segments"] = segs
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.history")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download-l2")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--holdout", action="store_true", help="hours 2026-08-01..2026-11-03 (final test only)")
    p = sub.add_parser("parse-l2")
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("download-bbo")
    p = sub.add_parser("coverage")
    p.add_argument("--out", required=True)
    p.add_argument("--arrival-ms", type=int, default=300)
    a = ap.parse_args(argv)
    if a.cmd == "download-l2":
        print(json.dumps(download_l2(a.workers, holdout=a.holdout), indent=1))
    elif a.cmd == "parse-l2":
        print(json.dumps(parse_l2(a.workers), indent=1))
    elif a.cmd == "download-bbo":
        res = download_tardis(free_bbo_days(), BBO_DATASET)
        man = rldata.RL_ROOT / "tardis" / "raw" / "manifest_bbo.json"
        rldata._atomic_write(man, json.dumps(res, indent=1).encode())
        print(json.dumps([{k: r[k] for k in ("day", "size")} for r in res], indent=1))
    elif a.cmd == "coverage":
        res = coverage(a.arrival_ms)
        rldata._atomic_write(Path(a.out), json.dumps(res, indent=1).encode())
        print(json.dumps({k: v for k, v in res.items() if k != "snapshot_cadence_by_month"}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
