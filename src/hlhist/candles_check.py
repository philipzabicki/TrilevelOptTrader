"""Compare own 1m bars against the public candleSnapshot (API keeps only the latest 5000 candles
per interval, so this validates only the recent end of the history)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import bars, config, hlapi
from .io import atomic_write_json, atomic_write_parquet

log = logging.getLogger(__name__)


def fetch_snapshot(interval: str = "1m") -> pd.DataFrame:
    now_ms = int(time.time() * 1000)
    raw = hlapi.info({"type": "candleSnapshot", "req": {"coin": config.COIN, "interval": interval,
                                                         "startTime": now_ms - 5100 * 60_000, "endTime": now_ms}})
    df = pd.DataFrame(raw)
    df["minute_start"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for c in "ohlcv":
        df[c + "_str"] = df[c]
        df[c] = df[c].astype("float64")
    df["fetched_at_ms"] = now_ms
    # drop the candle still forming
    df = df[df["T"] < now_ms]
    return df


def compare(own: pd.DataFrame, api: pd.DataFrame) -> dict:
    o = own[(own.status == "trades") & ~own.thin_source_minute & ~own.adjacent_to_gap]
    j = o.merge(api, on="minute_start", suffixes=("", "_api"))
    if j.empty:
        return {"common_minutes": 0}
    tol_px = 0.5  # BTC price tick in this era is >= 1 USD (5 significant figures); half a tick
    res = {"common_minutes": int(len(j)),
           "range": [str(j.minute_start.min()), str(j.minute_start.max())]}
    for c in ["open", "high", "low", "close"]:
        d = (j[c] - j[c[0]]).abs()
        res[f"{c}_mismatch"] = int((d > tol_px).sum())
        res[f"{c}_max_abs_diff"] = float(d.max())
    vd = (j["volume_btc"] - j["v"]).abs()
    res["volume_mismatch_gt_1e-6"] = int((vd > 1e-6).sum())
    res["volume_rel_diff_p99"] = float((vd / j["v"].replace(0, np.nan)).quantile(0.99))
    res["volume_total_own"] = float(j["volume_btc"].sum())
    res["volume_total_api"] = float(j["v"].sum())
    nd = j["trade_count"].astype("float64") - j["n"].astype("float64")
    res["trade_count_exact_match_frac"] = float((nd == 0).mean())
    res["trade_count_ratio_api_over_own_median"] = float((j["n"] / j["trade_count"].astype("float64")).median())
    bad = j[(j[["open", "high", "low", "close"]].values - j[["o", "h", "l", "c"]].values).__abs__().max(axis=1) > tol_px]
    res["ohlc_mismatch_sample"] = bad[["minute_start", "open", "o", "high", "h", "low", "l", "close", "c",
                                       "order_uncertain", "source"]].head(20).astype(str).to_dict("records")
    res["ohlc_mismatch_with_order_uncertain"] = int(bad["order_uncertain"].sum()) if len(bad) else 0
    return res


def run() -> int:
    api = fetch_snapshot()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    atomic_write_parquet(api, config.btc_dir() / "api_candles_1m" / f"snapshot_{ts}.parquet")
    lo = api.minute_start.min()
    own = bars.load_bars(start=str(lo))
    res = compare(own, api)
    res.update(api_candles=len(api), api_range=[str(api.minute_start.min()), str(api.minute_start.max())],
               own_last_minute=str(own.minute_start.max()) if len(own) else None, fetched_at=ts)
    atomic_write_json(res, config.manifests_dir() / "candles_check.json")
    log.info("candles check: %s", {k: v for k, v in res.items() if "sample" not in k})
    return 0
