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


def dev_hours():
    t = DEV_START.replace(minute=0)
    while t < DEV_END:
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
def download_l2(workers: int = 16) -> dict:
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

    hours = list(dev_hours())
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, hours))
    man = {"source": f"s3://{rldata.ARCHIVE_BUCKET}/market_data/<YYYYMMDD>/<H>/l2Book/BTC.lz4",
           "range": [DEV_START.isoformat(), DEV_END.isoformat()], "hours": len(hours),
           "present": [r for r in res if not r.get("missing")],
           "missing": [r["hour"] for r in res if r.get("missing")]}
    out = rldata.RL_ROOT / "raw" / "l2book" / "manifest_dev.json"
    rldata._atomic_write(out, json.dumps(man, indent=1).encode())
    return {"hours": len(hours), "present": len(man["present"]), "missing": len(man["missing"]), "manifest": str(out)}


def parse_l2(workers: int = 8) -> dict:
    """Hourly lz4 JSONL -> one npz per UTC day (snap_t, 20 levels px/sz/n per side)."""
    from hlhist.array_cache import write_npz
    days: dict[str, list[Path]] = {}
    for p in sorted((rldata.RL_ROOT / "raw" / "l2book").glob("*/*_BTC.lz4")):
        days.setdefault(p.parent.name, []).append(p)

    def one(day):
        dst = SNAP_DIR / f"{day}.npz"
        if dst.exists():
            return day, "kept"
        parts = [rldata.parse_l2book_file(p) for p in days[day]]
        arr = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        o = np.argsort(arr["snap_t"], kind="stable")
        arr = {k: v[o] for k, v in arr.items()}
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        if not write_npz(dst, arr):
            raise OSError(f"{dst} not written")
        return day, "built"

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, sorted(days)))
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


def download_tardis(days, ds: str) -> list[dict]:
    import urllib.request
    out = []
    for day in days:
        if day.day != 1 or day >= DEV_END.date():
            raise ValueError("only free first-of-month dev days")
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.history")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download-l2")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("parse-l2")
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("download-bbo")
    a = ap.parse_args(argv)
    if a.cmd == "download-l2":
        print(json.dumps(download_l2(a.workers), indent=1))
    elif a.cmd == "parse-l2":
        print(json.dumps(parse_l2(a.workers), indent=1))
    elif a.cmd == "download-bbo":
        res = download_tardis(free_bbo_days(), BBO_DATASET)
        man = rldata.RL_ROOT / "tardis" / "raw" / "manifest_bbo.json"
        rldata._atomic_write(man, json.dumps(res, indent=1).encode())
        print(json.dumps([{k: r[k] for k in ("day", "size")} for r in res], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
