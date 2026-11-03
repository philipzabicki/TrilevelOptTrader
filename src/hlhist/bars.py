"""Build strict 1-minute BTC-perp OHLCV per UTC day from extracted trades.

Every minute of a covered day gets one row with a `status`:
  trades               >=1 BTC trade in [minute, minute+60s)
  no_trades_confirmed  the source shows activity (any coin / any block) in that minute but no BTC trade
  source_gap           no source has any data for that minute
  before_first_source  earlier than the first available source data (NOT the same as pre-listing)
  after_last_source    later than the newest source data at build time (rebuilt on tail update)
OHLC is null unless status == trades. Nothing is forward-filled here; see `grid_view` for an
explicit fill policy."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, extract
from .io import atomic_write_json, atomic_write_parquet, sha256_file

log = logging.getLogger(__name__)

ORDER_BASIS = {"node_trades": "file_line", "node_fills": "file_line",
               "node_fills_by_block": "block_number+event_index"}
DEDUP_KEYS = {"node_trades": ["time_ns", "oid0", "oid1", "px", "sz", "side"],
              "node_fills": ["tid"], "node_fills_by_block": ["tid"]}


def _sidecars(source: str, t0: pd.Timestamp, t1: pd.Timestamp, pad_hours: int = 1) -> list[dict]:
    out = []
    h = (t0 - pd.Timedelta(hours=pad_hours)).floor("h")
    while h < t1 + pd.Timedelta(hours=pad_hours):
        _, js = extract.out_paths(source, h)
        if js.exists():
            out.append(json.loads(js.read_text()))
        h += pd.Timedelta(hours=1)
    return out


def minute_counts(sidecars: list[dict], field: str = "minute_counts") -> dict[int, int]:
    """All-coin records per minute summed over the source's files (proof the source was recording)."""
    out: dict[int, int] = {}
    for sc in sidecars:
        for k, n in sc["stats"].get(field, {}).items():
            out[int(k)] = out.get(int(k), 0) + n
    return out


def dedup(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, int]:
    n = len(df)
    df = df.drop_duplicates(DEDUP_KEYS[source], keep="first")
    return df, n - len(df)


def order_trades(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "node_fills_by_block":
        return df.sort_values(["time_ns", "block_number", "seq"], kind="stable")
    return df.sort_values(["time_ns", "file_hour", "seq"], kind="stable")


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """df ordered by execution; returns one row per minute that has trades."""
    if df.empty:
        return pd.DataFrame()
    m = (df.time_ns // 60_000_000_000).rename("minute")
    px = df.px_e8.astype("int64")
    sz = df.sz_e8.astype("int64")
    pxf, szf = px / 1e8, sz / 1e8
    g = pd.DataFrame({"minute": m, "px_e8": px, "sz_e8": sz, "quote": pxf * szf,
                      "buy_sz_e8": np.where(df.side == "B", sz, 0), "time_ns": df.time_ns}).groupby("minute", sort=True)
    out = pd.DataFrame({
        "open_e8": g.px_e8.first(), "high_e8": g.px_e8.max(), "low_e8": g.px_e8.min(), "close_e8": g.px_e8.last(),
        "volume_btc_e8": g.sz_e8.sum(), "volume_quote": g.quote.sum(), "trade_count": g.size(),
        "taker_buy_volume_btc_e8": g.buy_sz_e8.sum(),
        "first_trade_ns": g.time_ns.min(), "last_trade_ns": g.time_ns.max(),
    })
    # open/close ambiguity: several trades share the first/last timestamp with different prices
    # and the source gives no verified intra-timestamp execution order
    t = pd.DataFrame({"minute": m, "time_ns": df.time_ns, "px_e8": px})
    first_t = t.groupby("minute").time_ns.transform("min")
    last_t = t.groupby("minute").time_ns.transform("max")
    out["open_tie_prices"] = t[t.time_ns == first_t].groupby("minute").px_e8.nunique()
    out["close_tie_prices"] = t[t.time_ns == last_t].groupby("minute").px_e8.nunique()
    return out


AGG_COLUMNS = ["open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "volume_quote", "trade_count",
               "taker_buy_volume_btc_e8", "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices"]


def build_day(day: pd.Timestamp, first_source_minute: int | None,
              last_source_minute: int | None = None) -> tuple[pd.DataFrame, dict]:
    t0, t1 = day, day + pd.Timedelta(days=1)
    minutes = np.arange(t0.value // 60_000_000_000, t1.value // 60_000_000_000)
    per_min_source = pd.Series(index=minutes, dtype=object)
    covered = pd.Series(False, index=minutes)
    activity = pd.Series(np.nan, index=minutes)
    blocks_only = pd.Series(False, index=minutes)
    bars, meta = [], {"day": str(day.date()), "sources": {}}
    for source in config.TRADE_SOURCES:  # precedence order
        scs = _sidecars(source, t0, t1)
        if not scs:
            continue
        counts = minute_counts(scs)
        act = {m for m, n in counts.items() if n > 0}
        bmin = set(minute_counts(scs, "block_minute_counts")) - act
        trades = extract.load_trades(source, t0, t1)
        trades, ndup = dedup(trades, source)
        trades = order_trades(trades, source)
        agg = aggregate(trades)
        src_min = pd.Index(sorted(act | set(agg.index))).intersection(minutes)
        new = src_min[~covered.loc[src_min].values]
        if len(new) == 0:
            continue
        covered.loc[new] = True
        per_min_source.loc[new] = source
        activity.loc[new] = [counts.get(int(m), 0) for m in new]
        bo = pd.Index(sorted(bmin)).intersection(minutes)
        blocks_only.loc[bo[~covered.loc[bo].values]] = True
        if not agg.empty:
            agg = agg.loc[agg.index.intersection(new)]
            agg["source"] = source
            agg["order_basis"] = ORDER_BASIS[source]
            bars.append(agg)
        meta["sources"][source] = {
            "input_files": [sc["key"] for sc in scs],
            "input_sha256": {sc["output"]: sc["output_sha256"] for sc in scs},
            "trades": int(len(trades)), "duplicates_dropped": ndup, "minutes_assigned": int(len(new)),
        }
    grid = pd.DataFrame(index=pd.Index(minutes, name="minute"))
    if bars:
        grid = grid.join(pd.concat(bars))
    else:
        for c in AGG_COLUMNS + ["source", "order_basis"]:
            grid[c] = np.nan
    grid["source"] = grid["source"].astype(object).fillna(per_min_source)
    has_trades = grid["trade_count"].fillna(0) > 0
    status = np.where(has_trades, "trades", np.where(covered.values, "no_trades_confirmed", "source_gap"))
    if first_source_minute is not None:
        status = np.where(grid.index.values < first_source_minute, "before_first_source", status)
    if last_source_minute is not None:
        status = np.where(grid.index.values > last_source_minute, "after_last_source", status)
    # thin minute: the source recorded far fewer all-coin events than usual -> likely partial.
    # Without BTC trades such a minute is not evidence of "no trades" and is treated as a gap;
    # with BTC trades the bar is kept but flagged (it may be missing trades).
    med = pd.Series(activity.values).rolling(121, center=True, min_periods=10).median().values
    thin = (activity.values < 0.2 * med) & covered.values
    gap_kind = np.where(status == "source_gap",
                        np.where(blocks_only.values, "blocks_without_fills", "no_source_data"), None)
    degraded = thin & (status == "no_trades_confirmed")
    status = np.where(degraded, "source_gap", status)
    gap_kind = np.where(degraded, "degraded_source", gap_kind)
    grid["status"] = status
    grid["gap_kind"] = gap_kind
    grid["source_activity"] = activity.values
    grid["thin_source_minute"] = thin
    gap = grid["status"].isin(["source_gap"]).values
    adj = np.zeros(len(grid), bool)
    adj[1:] |= gap[:-1]
    adj[:-1] |= gap[1:]
    grid["adjacent_to_gap"] = adj & ~gap  # possibly partial minute at a gap edge
    grid = grid.reset_index()
    grid.insert(0, "minute_start", pd.to_datetime(grid["minute"] * 60, unit="s", utc=True))
    grid = grid.drop(columns="minute")
    for c in ["open", "high", "low", "close"]:
        grid[c] = grid[f"{c}_e8"] / 1e8
    grid["volume_btc"] = grid["volume_btc_e8"] / 1e8
    grid["taker_buy_volume_btc"] = grid["taker_buy_volume_btc_e8"] / 1e8
    for c in ["open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
              "trade_count", "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices"]:
        grid[c] = grid[c].astype("Int64")
    grid["order_uncertain"] = ((grid["open_tie_prices"] > 1) | (grid["close_tie_prices"] > 1)).fillna(False) \
        & (grid["order_basis"] != "block_number+event_index")
    meta["status_counts"] = grid["status"].value_counts().to_dict()
    return grid, meta


COLUMNS = ["minute_start", "open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count",
           "taker_buy_volume_btc", "status", "gap_kind", "source", "order_basis", "order_uncertain", "adjacent_to_gap",
           "thin_source_minute", "source_activity",
           "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
           "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices"]


def first_source_minute() -> int | None:
    from . import inventory
    firsts = []
    for s in config.TRADE_SOURCES:
        try:
            inv = inventory.load(s)
        except FileNotFoundError:
            continue
        p = inv.period_start.min()
        for sc in _sidecars(s, p, p + pd.Timedelta(hours=1), pad_hours=0):
            mc = [int(k) for k, n in sc["stats"].get("minute_counts", {}).items() if n > 0]
            if mc:
                firsts.append(min(mc))
    return min(firsts) if firsts else None


def last_source_minute() -> int | None:
    """Newest minute with any all-coin activity in the newest extracted hour files."""
    lasts = []
    for s in config.TRADE_SOURCES:
        d = config.trades_dir(s)
        if not d.exists():
            continue
        sidecars = sorted(d.glob("date=*/*.json"))[-3:]
        for js in sidecars:
            mc = [int(k) for k, n in json.loads(js.read_text())["stats"].get("minute_counts", {}).items() if n > 0]
            if mc:
                lasts.append(max(mc))
    return max(lasts) if lasts else None


def days_available() -> list[pd.Timestamp]:
    days = set()
    for s in config.TRADE_SOURCES:
        d = config.trades_dir(s)
        if d.exists():
            days.update(p.name.split("=", 1)[1] for p in d.iterdir() if p.name.startswith("date="))
    return [pd.Timestamp(x, tz="UTC") for x in sorted(days)]


def _needs_build(day: pd.Timestamp, out_meta) -> bool:
    if not out_meta.exists():
        return True
    meta = json.loads(out_meta.read_text())
    want = {}
    for s in config.TRADE_SOURCES:
        for sc in _sidecars(s, day, day + pd.Timedelta(days=1)):
            want[sc["output"]] = sc["output_sha256"]
    have = {}
    for v in meta.get("sources", {}).values():
        have.update(v["input_sha256"])
    return not set(want.items()) <= set(have.items()) or set(want) != set(have)


def run(start: str | None, end: str | None, force: bool = False) -> int:
    fsm = first_source_minute()
    lsm = last_source_minute()
    days = days_available()
    if start:
        days = [d for d in days if d >= pd.Timestamp(start, tz="UTC")]
    if end:
        days = [d for d in days if d < pd.Timestamp(end, tz="UTC")]
    built = skipped = 0
    for day in days:
        out_dir = config.ohlcv_dir() / f"date={day:%Y-%m-%d}"
        out_pq, out_meta = out_dir / "part-0.parquet", out_dir / "_meta.json"
        is_tail = lsm is not None and day + pd.Timedelta(days=1) > pd.Timestamp(lsm * 60, unit="s", tz="UTC")
        if not force and not is_tail and not _needs_build(day, out_meta):
            skipped += 1
            continue
        grid, meta = build_day(day, fsm, lsm)
        if (grid["status"] == "before_first_source").all():
            continue
        atomic_write_parquet(grid[COLUMNS], out_pq)
        meta.update(built_at=datetime.now(timezone.utc).isoformat(), sha256=sha256_file(out_pq), rows=len(grid))
        atomic_write_json(meta, out_meta)
        built += 1
        if built % 25 == 0:
            log.info("bars: built %d days (at %s)", built, day.date())
    log.info("bars: built %d, up-to-date %d, days with trade files %d", built, skipped, len(days))
    return 0


def load_bars(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    import pyarrow.dataset as ds
    d = ds.dataset(config.ohlcv_dir(), format="parquet", partitioning="hive")
    df = d.to_table().to_pandas()
    df = df.drop(columns=[c for c in ["date"] if c in df]).sort_values("minute_start").reset_index(drop=True)
    if start:
        df = df[df.minute_start >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.minute_start < pd.Timestamp(end, tz="UTC")]
    return df


def grid_view(bars: pd.DataFrame, fill_gaps: bool = False) -> pd.DataFrame:
    """Regular grid for backtests. Policy (explicit, flagged):
      - no_trades_confirmed minutes: OHLC = previous close, volume 0, `filled=True`
      - source_gap minutes: left NaN unless fill_gaps=True (then filled like above, `filled_gap=True`)
      - nothing before the first observed trade is ever filled."""
    v = bars.copy()
    fill_mask = v["status"].eq("no_trades_confirmed") | (fill_gaps & v["status"].eq("source_gap"))
    prev_close = v["close"].ffill()
    started = v["status"].eq("trades").cummax()
    fill_mask &= started & prev_close.notna()
    for c in ["open", "high", "low", "close"]:
        v.loc[fill_mask, c] = prev_close[fill_mask]
    for c in ["volume_btc", "volume_quote", "taker_buy_volume_btc"]:
        v.loc[fill_mask, c] = 0.0
    v.loc[fill_mask, "trade_count"] = 0
    v["filled"] = fill_mask
    v["filled_gap"] = fill_mask & v["status"].eq("source_gap")
    return v
