"""Full paginated listing of the S3 sources we use; writes manifests/inventory_<source>.parquet."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config, s3util
from .io import atomic_write_json, atomic_write_parquet

log = logging.getLogger(__name__)

# source name -> (bucket, prefix). Hourly sources use <prefix>hourly/YYYYMMDD/H.lz4.
SOURCES = {
    "node_trades": (config.NODE_BUCKET, "node_trades/"),
    "node_fills": (config.NODE_BUCKET, "node_fills/"),
    "node_fills_by_block": (config.NODE_BUCKET, "node_fills_by_block/"),
    "asset_ctxs": (config.ARCHIVE_BUCKET, "asset_ctxs/"),
}
# Only probed (first keys), not fully listed: not needed for OHLCV/funding.
PROBE_ONLY = {
    "misc_events_by_block": (config.NODE_BUCKET, "misc_events_by_block/"),
    "explorer_blocks": (config.NODE_BUCKET, "explorer_blocks/"),
    "replica_cmds": (config.NODE_BUCKET, "replica_cmds/"),
    "market_data": (config.ARCHIVE_BUCKET, "market_data/"),
}

HOURLY_RE = re.compile(r"/hourly/(\d{8})/(\d{1,2})\.lz4$")
DAILY_RE = re.compile(r"(\d{8})\.csv\.lz4$")


def key_hour(key: str) -> datetime | None:
    m = HOURLY_RE.search(key)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d").replace(hour=int(m.group(2)), tzinfo=timezone.utc)
    m = DAILY_RE.search(key)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d").replace(tzinfo=timezone.utc)
    return None


def list_source(name: str) -> pd.DataFrame:
    bucket, prefix = SOURCES[name]
    rows = []
    for o in s3util.list_objects(bucket, prefix):
        rows.append({"source": name, "bucket": bucket, "key": o.key, "size": o.size, "etag": o.etag,
                     "last_modified": o.last_modified, "period_start": key_hour(o.key)})
        if len(rows) % 5000 == 0:
            log.info("%s: listed %d keys (at %s)", name, len(rows), o.key)
    df = pd.DataFrame(rows)
    df.attrs["listed_at"] = datetime.now(timezone.utc).isoformat()
    return df


def summarize(df: pd.DataFrame, hourly: bool) -> dict:
    p = df["period_start"].dropna().sort_values()
    unparsed = df.loc[df["period_start"].isna(), "key"].tolist()
    out = {"n_objects": int(len(df)), "total_bytes": int(df["size"].sum()),
           "first": p.iloc[0].isoformat() if len(p) else None,
           "last": p.iloc[-1].isoformat() if len(p) else None,
           "unparsed_keys": unparsed[:20], "n_unparsed": len(unparsed)}
    if len(p):
        step = timedelta(hours=1) if hourly else timedelta(days=1)
        expected = pd.date_range(p.iloc[0], p.iloc[-1], freq=step)
        missing = expected.difference(pd.DatetimeIndex(p))
        out["n_missing_periods"] = int(len(missing))
        out["missing_periods"] = [m.isoformat() for m in missing[:500]]
        out["n_duplicate_periods"] = int(p.duplicated().sum())
        out["median_bytes"] = int(df["size"].median())
    return out


def run(names: list[str] | None = None) -> dict:
    names = names or list(SOURCES)
    md = config.manifests_dir()
    md.mkdir(parents=True, exist_ok=True)
    summary_path = md / "inventory_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in names:
        log.info("listing %s ...", name)
        df = list_source(name)
        atomic_write_parquet(df, md / f"inventory_{name}.parquet")
        s = summarize(df, hourly=name != "asset_ctxs")
        s["listed_at"] = df.attrs["listed_at"]
        s["bucket"], s["prefix"] = SOURCES[name]
        summary[name] = s
        log.info("%s: %s objects, %.1f GB, %s .. %s, missing=%s", name, s["n_objects"],
                 s["total_bytes"] / 1e9, s["first"], s["last"], s.get("n_missing_periods"))
        atomic_write_json(summary, summary_path)
    probes = {}
    for name, (bucket, prefix) in PROBE_ONLY.items():
        try:
            it = s3util.list_objects(bucket, prefix)
            probes[name] = [next(it).key for _ in range(3)]
        except StopIteration:
            probes[name] = []
        except s3util.S3PermissionError as e:
            probes[name] = f"ERROR: {e}"
    summary["_probes"] = probes
    atomic_write_json(summary, summary_path)
    return summary


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(config.manifests_dir() / f"inventory_{name}.parquet")
