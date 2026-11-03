"""Full BTC fundingHistory download with millisecond pagination and gap analysis."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd

from . import config, hlapi
from .io import atomic_write_json, atomic_write_parquet, sha256_file

log = logging.getLogger(__name__)


def paginate(fetch, start_ms: int, end_ms: int, max_pages: int = 100_000) -> list[dict]:
    """Walk startTime forward to max(time)+1 until an empty page or end_ms is reached.

    `fetch(start, end)` returns a list of dicts with integer `time` (ms). Termination is based on
    an empty response / reaching end_ms, never on page size."""
    out: dict[tuple, dict] = {}
    cursor = start_ms
    for _ in range(max_pages):
        page = fetch(cursor, end_ms)
        if not page:
            break
        tmax = max(int(r["time"]) for r in page)
        for r in page:
            out[(int(r["time"]), r.get("coin"))] = r
        if tmax + 1 <= cursor:
            raise RuntimeError(f"pagination did not advance at {cursor}")
        cursor = tmax + 1
        if cursor > end_ms:
            break
    else:
        raise RuntimeError("max_pages exceeded")
    return [out[k] for k in sorted(out)]


def classify_gaps(times_ms: pd.Series) -> pd.DataFrame:
    """Label each interval between consecutive records. Spacing is nominal 8h early on and 1h later;
    anything else is reported rather than forced onto a grid."""
    t = pd.to_datetime(times_ms, unit="ms", utc=True).sort_values().reset_index(drop=True)
    d = t.diff()
    rows = []
    for i in range(1, len(t)):
        hours = d[i].total_seconds() / 3600
        nearest = round(hours)
        kind = ("1h" if nearest == 1 else "8h" if nearest == 8 else
                "missing_1h_slots" if nearest > 1 and nearest < 8 else
                "missing_8h_or_more" if nearest > 8 else "sub_hour")
        rows.append({"prev": t[i - 1], "time": t[i], "hours": hours, "kind": kind,
                     "jitter_s": (hours - nearest) * 3600})
    return pd.DataFrame(rows)


def run() -> int:
    end_ms = int(time.time() * 1000)  # frozen end of this run
    fetched_at = datetime.now(timezone.utc).isoformat()
    recs = paginate(lambda s, e: hlapi.info({"type": "fundingHistory", "coin": config.COIN,
                                              "startTime": s, "endTime": e}), 0, end_ms)
    df = pd.DataFrame(recs)
    assert set(df["coin"]) == {config.COIN}, set(df["coin"])
    df["time"] = df["time"].astype("int64")
    # keep the exact strings; decimals are derived columns
    df = df.rename(columns={"fundingRate": "funding_rate_str", "premium": "premium_str"})
    df["funding_rate"] = df["funding_rate_str"].map(Decimal).astype(str)
    df["funding_rate_f64"] = df["funding_rate_str"].astype("float64")
    df["premium_f64"] = df["premium_str"].astype("float64")
    df["time_utc"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df["source"] = "api:fundingHistory"
    df["fetched_at"] = fetched_at
    df["run_end_ms"] = end_ms
    gaps = classify_gaps(df["time"])
    df["interval_h_since_prev"] = [None] + gaps["hours"].round(4).tolist()
    out = config.btc_dir() / "funding_events" / "funding_events.parquet"
    atomic_write_parquet(df, out)
    gap_counts = gaps["kind"].value_counts().to_dict()
    switch = gaps[(gaps["kind"] == "1h")]["time"].min()
    eight = gaps[gaps["kind"] == "8h"]
    irregular = gaps[~gaps["kind"].isin(["1h", "8h"])]
    summary = {
        "fetched_at": fetched_at, "run_end_ms": end_ms,
        "run_end_utc": pd.Timestamp(end_ms, unit="ms", tz="UTC").isoformat(),
        "n_events": len(df), "first": df["time_utc"].min().isoformat(),
        "last": df["time_utc"].max().isoformat(), "first_rate": df["funding_rate_str"].iloc[0],
        "gap_kinds": gap_counts,
        "first_1h_interval_end": None if pd.isna(switch) else switch.isoformat(),
        "last_8h_interval_end": None if eight.empty else eight["time"].max().isoformat(),
        "n_8h_after_first_1h": int((eight["time"] > switch).sum()) if not pd.isna(switch) else 0,
        "irregular_intervals": irregular.assign(prev=irregular["prev"].astype(str),
                                                time=irregular["time"].astype(str)).to_dict("records")[:200],
        "max_abs_jitter_s": float(gaps["jitter_s"].abs().max()),
        "n_jitter_over_5s": int((gaps["jitter_s"].abs() > 5).sum()),
        "duplicate_times": int(df["time"].duplicated().sum()),
        "sha256": sha256_file(out),
    }
    atomic_write_json(summary, config.manifests_dir() / "funding_summary.json")
    log.info("funding: %d events %s .. %s; gaps %s", len(df), summary["first"], summary["last"], gap_counts)
    return 0
