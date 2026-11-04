"""Tardis.dev adapter (alternative source; no account, no purchase).

Tardis records the public websocket `trades` channel of wss://api.hyperliquid.xyz/ws (recorder in
Tokyo); BTC perp is listed from 2024-10-29. Without an API key only the first day of each month is
downloadable (datasets.tardis.dev/v1/hyperliquid/trades/YYYY/MM/01/BTC.csv.gz). CSV columns:
exchange,symbol,timestamp(us),local_timestamp(us),id(=tid),side,price,amount.

The websocket feed carries no event class, so Tardis-only bars are labelled with their own product
name (`tardis_ws_trades`) and never silently merged into the S3 market bars. `compare_day` joins on
tid to measure which S3 event classes the websocket feed contains."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import bars, config, parsers
from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
from .io import atomic_write_json

log = logging.getLogger(__name__)

SAMPLES = lambda: config.DATA_ROOT / "tardis" / "samples"  # noqa: E731
URL = "https://datasets.tardis.dev/v1/hyperliquid/trades/{d:%Y/%m/%d}/BTC.csv.gz"


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"price": str, "amount": str})
    out = pd.DataFrame({"time_ns": df["timestamp"].astype("int64") * 1000, "tid": df["id"].astype("int64"),
                        "px": df["price"], "sz": df["amount"],
                        "side": np.where(df["side"] == "buy", "B", "A"),
                        "local_ns": df["local_timestamp"].astype("int64") * 1000})
    out["px_e8"] = [parsers.to_e8(x) for x in out.px]
    out["sz_e8"] = [parsers.to_e8(x) for x in out.sz]
    out["event_class"] = parsers.UNKNOWN   # the feed has no liquidation / backstop marker
    out["seq"] = np.arange(len(out))
    return out


def bars_from(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["time_ns", "seq"], kind="stable")
    m = df.time_ns // 60_000_000_000
    g = df.groupby(m)
    out = pd.DataFrame({"open_e8": g.px_e8.first(), "high_e8": g.px_e8.max(), "low_e8": g.px_e8.min(),
                        "close_e8": g.px_e8.last(), "volume_btc_e8": g.sz_e8.sum(), "trade_count": g.size()})
    out.index = pd.to_datetime(out.index * 60, unit="s", utc=True)
    out.index.name = "minute_start"
    return out


def compare_day(day: pd.Timestamp, path: Path) -> dict:
    tz = load_csv(path)
    t0, t1 = day, day + pd.Timedelta(days=1)
    res = {"day": str(day.date()), "tardis_trades": int(len(tz)), "tardis_dup_tid": int(tz.tid.duplicated().sum())}
    s3 = []
    for src in config.TRADE_SOURCES:
        tr = bars.load_trades(src, t0, t1)
        if tr.height:
            tr, _ = bars.dedup(tr, src)
            s3.append(tr.to_pandas().assign(source=src))   # legacy pandas module (docs/performance_exceptions.md)
    if not s3:
        res["s3"] = "no S3 trades for this day"
        return res
    s3 = pd.concat(s3, ignore_index=True)
    res["s3_sources"] = sorted(s3.source.unique())
    res["s3_trades"] = int(len(s3))
    res["s3_by_class"] = s3.event_class.value_counts().to_dict()
    if s3.tid.isna().all():  # node_trades era has no tid: match on (time, px, sz, side) multiset
        key = ["time_ns", "px_e8", "sz_e8"]
        a = tz.assign(k=tz.groupby(key).cumcount())
        b = s3.assign(time_ns=s3.time_ns // 1_000_000 * 1_000_000)  # tardis has ms precision
        b = b.assign(k=b.groupby(key).cumcount())
        j = a.merge(b, on=key + ["k"], how="outer", indicator=True, suffixes=("_tz", ""))
        res["match_basis"] = "time_ms+px+sz multiset (node_trades has no tid)"
    else:
        j = tz.merge(s3, on="tid", how="outer", indicator=True, suffixes=("_tz", ""))
        res["match_basis"] = "tid"
    res["matched"] = int((j._merge == "both").sum())
    res["tardis_only"] = int((j._merge == "left_only").sum())
    res["s3_only"] = int((j._merge == "right_only").sum())
    res["s3_only_by_class"] = j[j._merge == "right_only"].event_class.value_counts().to_dict()
    res["matched_by_class"] = j[j._merge == "both"].event_class.value_counts().to_dict()
    if res["match_basis"] == "tid":
        mm = j[j._merge == "both"]
        res["matched_px_or_sz_differs"] = int(((mm.px_e8_tz != mm.px_e8) | (mm.sz_e8_tz != mm.sz_e8)).sum())
        res["matched_time_diff_ms_max"] = float((mm.time_ns_tz - mm.time_ns).abs().max() / 1e6)
    # bars: tardis vs S3 market bars of the current/staged version
    root = bars.build_dir(bars.dataset_version())
    own = load_bars_pandas(str(t0), str(t1), root=root if root.exists() else None)
    tb = bars_from(tz)
    j2 = own.set_index("minute_start").join(tb, rsuffix="_tz", how="outer")
    comp = j2[(j2.status == "trades") & j2.trade_count_tz.notna()]
    res["minutes_s3_trades"] = int((j2.status == "trades").sum())
    res["minutes_tardis"] = int(j2.trade_count_tz.notna().sum())
    res["minutes_compared"] = int(len(comp))
    for k in ("open", "high", "low", "close"):
        res[f"{k}_mismatch"] = int((comp[f"{k}_e8"].astype("float64") != comp[f"{k}_e8_tz"]).sum())
    res["volume_mismatch"] = int((comp["volume_btc_e8"].astype("float64") != comp["volume_btc_e8_tz"]).sum())
    res["trade_count_mismatch"] = int((comp["trade_count"].astype("float64") != comp["trade_count_tz"]).sum())
    gaps = j2[j2.status.eq("source_gap")]
    res["s3_gap_minutes"] = int(len(gaps))
    res["s3_gap_minutes_with_tardis_trades"] = int(gaps.trade_count_tz.notna().sum())
    res["s3_gap_minutes_list"] = [str(x) for x in gaps.index[:50]]
    return res


def run() -> int:
    out = {"source": "datasets.tardis.dev free first-of-month samples", "days": []}
    for p in sorted(SAMPLES().glob("trades_*_BTC.csv.gz")):
        day = pd.Timestamp(p.name.split("_")[1], tz="UTC")
        try:
            out["days"].append(compare_day(day, p))
        except Exception as e:  # keep going; record the failure
            out["days"].append({"day": str(day.date()), "error": repr(e)[:300]})
        log.info("tardis %s: %s", day.date(), {k: v for k, v in out["days"][-1].items() if not isinstance(v, (list, dict))})
    atomic_write_json(out, config.manifests_dir() / "tardis_compare.json")
    return 0
