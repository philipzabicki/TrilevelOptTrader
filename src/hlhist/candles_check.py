"""Compare own 1m bars against the public candleSnapshot. The API keeps only the latest 5000 candles
per interval, so every run stores its snapshot and comparisons use the union of all stored snapshots;
this validates only the recent end of the history.

Measured API definition (reports/hyperliquid_v1_1x_readiness.md): OHLC from ordinary trades only
(no liquidation fills at all), volume `v` and count `n` from all trades except backstop transfers.
The API publishes no quote volume, so quote volume cannot be validated against it."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import bars, config, hlapi
from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
from .io import atomic_write_json, atomic_write_parquet

log = logging.getLogger(__name__)

TOL_PX = 0.5  # BTC tick in this era is >= 1 USD; half a tick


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
    return df[df["T"] < now_ms]  # drop the candle still forming


def load_api_snapshots() -> pd.DataFrame:
    files = sorted((config.btc_dir() / "api_candles_1m").glob("snapshot_*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # a candle is final once T < fetched_at; keep the latest final fetch per minute
    df = df[df["T"] < df["fetched_at_ms"]].sort_values("fetched_at_ms")
    return df.drop_duplicates("minute_start", keep="last").sort_values("minute_start").reset_index(drop=True)


def compare(own: pd.DataFrame, api: pd.DataFrame, ohlc_cols=("open", "high", "low", "close"),
            label: str = "") -> dict:
    """Per-field mismatch counts on comparable minutes (valid, not thin, not at a gap edge)."""
    ok = own["status"].eq("trades") & ~own["thin_source_minute"] & ~own["adjacent_to_gap"]
    if "quality" in own:
        ok &= own["quality"].eq("valid")
    o = own[ok]
    j = o.merge(api, on="minute_start", suffixes=("", "_api"))
    res = {"label": label, "common_minutes": int(len(j))}
    if j.empty:
        return res
    res["range"] = [str(j.minute_start.min()), str(j.minute_start.max())]
    for name, c in zip(["open", "high", "low", "close"], ohlc_cols):
        d = (j[c].astype("float64") - j[name[0]]).abs()
        res[f"{name}_mismatch"] = int((d > TOL_PX).sum())
        res[f"{name}_max_abs_diff"] = float(d.max())
    vd = j["volume_btc"].astype("float64") - j["v"]
    res["volume_mismatch_gt_1e-8"] = int((vd.abs() > 1e-8).sum())
    res["volume_abs_diff_quantiles"] = {q: float(vd.abs().quantile(q)) for q in (0.5, 0.99, 0.999, 1.0)}
    res["volume_signed_sum"] = float(vd.sum())
    res["volume_abs_sum"] = float(vd.abs().sum())
    nd = j["trade_count"].astype("float64") - j["n"].astype("float64")
    res["trade_count_mismatch"] = int((nd != 0).sum())
    res["trade_count_abs_diff_max"] = float(nd.abs().max())
    px_bad = np.zeros(len(j), bool)
    for name, c in zip(["open", "high", "low", "close"], ohlc_cols):
        px_bad |= ((j[c].astype("float64") - j[name[0]]).abs() > TOL_PX).values
    bad = j[px_bad | (vd.abs() > 1e-8).values | (nd != 0).values]
    keep = ["minute_start", *ohlc_cols, "o", "h", "l", "c", "volume_btc", "v", "trade_count", "n", "source"]
    keep += [c for c in ("n_liq_book", "n_offbook", "n_unknown_class") if c in j]
    res["mismatch_minutes"] = bad[keep].astype(str).to_dict("records")[:200]
    return res


def with_float_ohlc(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    df = df.copy()
    for k in ("open", "high", "low", "close"):
        df[f"{k}{suffix}"] = df[f"{k}{suffix}_e8"].astype("float64") / 1e8
    return df


def run(fetch: bool = True, root=None) -> int:
    if fetch:
        api_new = fetch_snapshot()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        atomic_write_parquet(api_new, config.btc_dir() / "api_candles_1m" / f"snapshot_{ts}.parquet")
    api = load_api_snapshots()
    lo = str(api.minute_start.min())
    own = load_bars_pandas(start=lo, root=root)
    res = {"api_candles": len(api), "api_range": [lo, str(api.minute_start.max())],
           "own_root": str(root or bars.current_root()),
           "own_last_minute": str(own.minute_start.max()) if len(own) else None,
           "checked_at": datetime.now(timezone.utc).isoformat(), "variants": {}}
    res["variants"]["main_market"] = compare(own, api, label="main bars (book trades incl. on-book liquidations)")
    if "open_nonliq_e8" in own:
        own2 = with_float_ohlc(own, "_nonliq")
        res["variants"]["api_definition"] = compare(
            own2, api, ("open_nonliq", "high_nonliq", "low_nonliq", "close_nonliq"),
            label="OHLC from ordinary trades only, volume/count from main bars (= measured API definition)")
    v1 = config.ohlcv_v1_dir()
    if v1.exists():
        res["variants"]["v1_audit_all_trades"] = compare(load_bars_pandas(start=lo, root=v1), api,
                                                         label="v1 audit bars (all trades incl. off-book)")
    atomic_write_json(res, config.manifests_dir() / "candles_check.json")
    log.info("candles check: %s", {k: {kk: vv for kk, vv in v.items() if kk != "mismatch_minutes"}
                                   for k, v in res["variants"].items()})
    return 0
