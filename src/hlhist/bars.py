"""Build strict 1-minute BTC-perp OHLCV per UTC day from extracted trades.

Every minute of a covered day gets one row with a `status`:
  trades               >=1 BTC trade in [minute, minute+60s)
  no_trades_confirmed  the source shows activity (any coin / any block) in that minute but no BTC trade
  source_gap           no source has any data for that minute
  before_first_source  earlier than the first available source data (NOT the same as pre-listing)
  after_last_source    later than the newest source data at build time (rebuilt on tail update)
OHLC is null unless status == trades. Nothing is forward-filled here; see `grid_view` for an
explicit fill policy.

Bar definition "market" (BAR_DEFINITION): OHLCV/trade_count are built from trades executed on the
order book = event_class ordinary_trade + liquidation_on_book (+ unknown, flagged). Off-book position
transfers (backstop_transfer, adl, vault_netting) are excluded and only counted. `*_nonliq` columns
hold OHLC from ordinary trades only: that is the definition the public candleSnapshot uses (measured,
see reports/hyperliquid_v1_1x_readiness.md) and serves validation only.

Versions: each bar version lives in ohlcv_1m_market/<version>/; a full rebuild writes to
ohlcv_1m_market/_build_<version>/ and becomes visible only through `promote` (pointer file
BTC/datasets.json). The v1 audit dataset (ohlcv_1m/, all trades incl. backstops) is kept unchanged.

Implementation: Polars (trade-level work) + NumPy (the 1440-row day grid); see docs/PERFORMANCE.md.
The pandas implementation it replaced is commit a1054b1; outputs are compared by
benchmarks/compare_bars.py."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import config, layout, parsers
from .io import atomic_write_json, atomic_write_parquet, sha256_file

log = logging.getLogger(__name__)

BAR_DEFINITION = "market-2"  # bump when the bar semantics change (forces a new version + promote)
MAIN_CLASSES = parsers.BOOK_CLASSES + (parsers.UNKNOWN,)
NS_MIN = 60_000_000_000
UTC = timezone.utc


def dataset_version() -> str:
    return f"{BAR_DEFINITION}_parser{parsers.PARSER_VERSION}_cls{parsers.CLASSIFIER_VERSION}"

ORDER_BASIS = {"node_trades": "file_line", "node_fills": "file_line",
               "node_fills_by_block": "block_number+event_index"}
DEDUP_KEYS = {"node_trades": ["time_ns", "oid0", "oid1", "px", "sz", "side"],
              "node_fills": ["tid"], "node_fills_by_block": ["tid"]}
ORDER_KEYS = {"node_fills_by_block": ["time_ns", "block_number", "seq"]}
# columns build_day needs from the hour files: ordering + aggregation + reclassification + the source's
# dedup keys (the exact px/sz strings are read only where they are part of the key)
_BASE_COLUMNS = ["time_ns", "px_e8", "sz_e8", "side", "block_number", "seq", "event_class", "trade_dir_override",
                 "involves_system_addr"]


def build_columns(source: str) -> list[str]:
    return _BASE_COLUMNS + [k for k in DEDUP_KEYS[source] if k not in _BASE_COLUMNS]


def _utc(ts) -> datetime:
    """datetime / pandas Timestamp / ISO string -> aware UTC datetime (naive input is taken as UTC)."""
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    ts = datetime.fromtimestamp(ts.timestamp(), UTC) if ts.tzinfo else ts.replace(tzinfo=UTC)
    return ts


def _hour_floor(ts: datetime) -> datetime:
    return ts.replace(minute=0, second=0, microsecond=0)


def _hours(t0: datetime, t1: datetime, pad_hours: int):
    h = _hour_floor(_utc(t0) - timedelta(hours=pad_hours))
    stop = _utc(t1) + timedelta(hours=pad_hours)
    while h < stop:
        yield h
        h += timedelta(hours=1)


def _ns(ts: datetime) -> int:
    ts = _utc(ts)
    return (int(ts.replace(microsecond=0).timestamp()) * 1_000_000 + ts.microsecond) * 1000


def _sidecars(source: str, t0, t1, pad_hours: int = 1) -> list[dict]:
    out = []
    for h in _hours(t0, t1, pad_hours):
        _, js = layout.out_paths(source, h)
        if js.exists():
            out.append(json.loads(js.read_text()))
    return out


def minute_counts(sidecars: list[dict], field: str = "minute_counts") -> dict[int, int]:
    """All-coin records per minute summed over the source's files (proof the source was recording)."""
    out: dict[int, int] = {}
    for sc in sidecars:
        for k, n in sc["stats"].get(field, {}).items():
            out[int(k)] = out.get(int(k), 0) + n
    return out


def _empty_trades(columns: list[str] | None) -> pl.DataFrame:
    df = pl.from_arrow(layout.TRADE_SCHEMA.empty_table())
    df = df.select(columns) if columns else df
    return df.with_columns(file_hour=pl.lit(None, pl.Int64))


def load_trades(source: str, t0, t1, pad_hours: int = 1, columns: list[str] | None = None) -> pl.DataFrame:
    """All extracted trades from `source` with time in [t0, t1), reading neighbour hour files too
    because a trade may land in the file of the adjacent hour. Rows keep file order; `file_hour` is the
    file's hour start in epoch ns. The current classifier is re-applied (parsers.reclassify)."""
    frames = []
    for h in _hours(t0, t1, pad_hours):
        p, _ = layout.out_paths(source, h)
        if p.exists():
            lf = pl.scan_parquet(p)
            frames.append((lf.select(columns) if columns else lf).with_columns(file_hour=pl.lit(_ns(h), pl.Int64)))
    if not frames:
        return _empty_trades(columns)
    # one plan: files are read in parallel, concatenated in file order, then filtered
    df = pl.concat(frames, how="vertical").filter((pl.col("time_ns") >= _ns(t0)) & (pl.col("time_ns") < _ns(t1)))
    return parsers.reclassify(df.collect())


def dedup(df: pl.DataFrame, source: str) -> tuple[pl.DataFrame, int]:
    # keep the first row of each key in file order (nulls compare equal, as in pandas drop_duplicates);
    # measured faster than DataFrame.unique(maintain_order=True) at equal output
    out = df.filter(pl.struct(DEDUP_KEYS[source]).is_first_distinct())
    return out, df.height - out.height


def order_trades(df: pl.DataFrame, source: str) -> pl.DataFrame:
    """Execution order (stable): block order where published, else file hour + line."""
    return df.sort(ORDER_KEYS.get(source, ["time_ns", "file_hour", "seq"]), maintain_order=True, nulls_last=True)


COUNT_COLUMNS = ["n_liq_book", "liq_book_volume_btc_e8", "n_offbook", "offbook_volume_btc_e8", "n_unknown_class",
                 "unknown_class_volume_btc_e8", "n_backstop_transfer", "n_adl", "n_vault_netting"]
AGG_COLUMNS = ["open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "volume_quote", "trade_count",
               "taker_buy_volume_btc_e8", "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
               "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"] + COUNT_COLUMNS + [
               "offbook_changes_ohlc", "unknown_changes_ohlc"]
AGG_SCHEMA = {"minute": pl.Int64, **{c: pl.Int64 for c in AGG_COLUMNS}, "volume_quote": pl.Float64,
              "offbook_changes_ohlc": pl.Boolean, "unknown_changes_ohlc": pl.Boolean}
O4 = ("open", "high", "low", "close")


def _ohlc(px: pl.Expr, mask: pl.Expr, suffix: str) -> list[pl.Expr]:
    p = px.filter(mask)
    return [p.first().alias(f"open{suffix}_e8"), p.max().alias(f"high{suffix}_e8"),
            p.min().alias(f"low{suffix}_e8"), p.last().alias(f"close{suffix}_e8")]


def div_e8(s: pl.Series) -> pl.Series:
    """Fixed-point e8 -> float with IEEE division (NumPy). Polars evaluates `column / scalar` as a
    multiplication by the reciprocal, which differs by 1 ulp for many values (measured 2026-11-04)."""
    return pl.Series(s.name, s.cast(pl.Float64).to_numpy() / 1e8).fill_nan(None)


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    """df ordered by execution (all event classes); returns one row per minute with a market trade
    (event class in MAIN_CLASSES), sorted by minute. Event counts of minutes without a market trade
    are not kept, unless the frame has no market trade at all (same as the pandas version)."""
    if df.is_empty():
        return pl.DataFrame(schema=AGG_SCHEMA)
    if "event_class" not in df.columns:
        df = df.with_columns(event_class=pl.lit(parsers.UNKNOWN))
    cls, px, sz, t = pl.col("event_class"), pl.col("px_e8").cast(pl.Int64), pl.col("sz_e8").cast(pl.Int64), pl.col("time_ns")
    d = df.with_columns(minute=t // NS_MIN,
                        _quote=pl.Series(df["px_e8"].to_numpy() / 1e8 * (df["sz_e8"].to_numpy() / 1e8)))
    main = cls.is_in(MAIN_CLASSES)
    pm, sm, tm = px.filter(main), sz.filter(main), t.filter(main)

    def count(c):
        return (cls == c).sum().cast(pl.Int64)

    g = d.group_by("minute", maintain_order=True).agg(
        pm.first().alias("open_e8"), pm.max().alias("high_e8"), pm.min().alias("low_e8"), pm.last().alias("close_e8"),
        sm.sum().alias("volume_btc_e8"), pl.col("_quote").filter(main).sum().alias("volume_quote"),
        main.sum().cast(pl.Int64).alias("trade_count"),
        pl.when(pl.col("side") == "B").then(sz).otherwise(0).filter(main).sum().alias("taker_buy_volume_btc_e8"),
        tm.min().alias("first_trade_ns"), tm.max().alias("last_trade_ns"),
        # open/close ambiguity: several trades share the first/last timestamp with different prices
        # and the source gives no verified intra-timestamp execution order
        pm.filter(tm == tm.min()).n_unique().cast(pl.Int64).alias("open_tie_prices"),
        pm.filter(tm == tm.max()).n_unique().cast(pl.Int64).alias("close_tie_prices"),
        *_ohlc(px, cls == parsers.ORDINARY, "_nonliq"),
        count(parsers.LIQ_BOOK).alias("n_liq_book"),
        sz.filter(cls == parsers.LIQ_BOOK).sum().alias("liq_book_volume_btc_e8"),
        cls.is_in(parsers.OFFBOOK_CLASSES).sum().cast(pl.Int64).alias("n_offbook"),
        sz.filter(cls.is_in(parsers.OFFBOOK_CLASSES)).sum().alias("offbook_volume_btc_e8"),
        count(parsers.UNKNOWN).alias("n_unknown_class"),
        sz.filter(cls == parsers.UNKNOWN).sum().alias("unknown_class_volume_btc_e8"),
        count("backstop_transfer").alias("n_backstop_transfer"), count("adl").alias("n_adl"),
        count("vault_netting").alias("n_vault_netting"),
        # would including off-book transfers (v1 definition) / excluding unknown change the OHLC?
        *_ohlc(px, cls.is_in(MAIN_CLASSES + parsers.OFFBOOK_CLASSES), "_all"),
        *_ohlc(px, cls.is_in(parsers.BOOK_CLASSES), "_book"),
    )
    if int(g["trade_count"].sum()) > 0:
        g = g.filter(pl.col("trade_count") > 0)
    else:
        # inherited pandas behaviour (docs/PERFORMANCE.md, "znaleziska"): with no market trade in the whole
        # source-day the event-count rows of all minutes are kept (trade_count 0, market columns null);
        # otherwise minutes without a market trade are dropped together with their event counts
        g = g.with_columns(pl.lit(None, pl.Int64).alias(c) for c in (
            "volume_btc_e8", "taker_buy_volume_btc_e8", "open_tie_prices", "close_tie_prices")).with_columns(
            volume_quote=pl.lit(None, pl.Float64))
    off = pl.any_horizontal([pl.col(f"{k}_e8").ne_missing(pl.col(f"{k}_all_e8")) & pl.col(f"{k}_all_e8").is_not_null()
                             for k in O4])
    unk = (pl.col("n_unknown_class") > 0) & pl.any_horizontal([pl.col(f"{k}_e8").ne_missing(pl.col(f"{k}_book_e8"))
                                                               for k in O4])
    return (g.with_columns(offbook_changes_ohlc=off, unknown_changes_ohlc=unk)
            .select(["minute"] + AGG_COLUMNS).sort("minute").cast(AGG_SCHEMA))


def build_day(day, first_source_minute: int | None,
              last_source_minute: int | None = None) -> tuple[pl.DataFrame, dict]:
    t0 = _utc(day)
    t1 = t0 + timedelta(days=1)
    m0 = _ns(t0) // NS_MIN
    n = 1440
    minutes = np.arange(m0, m0 + n, dtype=np.int64)
    src_code = np.full(n, -1, np.int64)            # index into config.TRADE_SOURCES, -1 = not covered
    covered = np.zeros(n, bool)
    activity = np.full(n, np.nan)
    blocks_only = np.zeros(n, bool)
    bars, meta = [], {"day": f"{t0:%Y-%m-%d}", "sources": {}}
    for k, source in enumerate(config.TRADE_SOURCES):  # precedence order
        scs = _sidecars(source, t0, t1)
        if not scs:
            continue
        counts = minute_counts(scs)
        act = np.array(sorted(m for m, c in counts.items() if c > 0), np.int64)
        bmin = np.setdiff1d(np.array(list(minute_counts(scs, "block_minute_counts")), np.int64), act)
        trades = load_trades(source, t0, t1, columns=build_columns(source))
        trades, ndup = dedup(trades, source)
        trades = order_trades(trades, source)
        agg = aggregate(trades)
        src_min = np.union1d(act, agg["minute"].to_numpy())
        idx = src_min[(src_min >= m0) & (src_min < m0 + n)] - m0
        new = idx[~covered[idx]]
        # every read input is recorded (also files that assign no minute) so validate() sees the same inputs
        meta["sources"][source] = {
            "input_files": [sc["key"] for sc in scs],
            "input_sha256": {sc["output"]: sc["output_sha256"] for sc in scs},
            "trades": int(trades.height), "duplicates_dropped": ndup, "minutes_assigned": int(len(new)),
            "_sidecars": scs,
        }
        if len(new) == 0:
            continue
        covered[new] = True
        src_code[new] = k
        activity[new] = [counts.get(int(m0 + i), 0) for i in new]
        bo = bmin[(bmin >= m0) & (bmin < m0 + n)] - m0
        blocks_only[bo[~covered[bo]]] = True
        if agg.height:
            agg = agg.filter(pl.col("minute").is_in(minutes[new]))
            bars.append(agg.with_columns(source=pl.lit(source), order_basis=pl.lit(ORDER_BASIS[source])))
    empty = pl.DataFrame(schema={**AGG_SCHEMA, "source": pl.String, "order_basis": pl.String})
    agg = pl.concat([empty] + bars, how="vertical")
    grid = pl.DataFrame({"minute": minutes}).join(agg, on="minute", how="left", validate="1:1", maintain_order="left")
    per_min_source = np.array([None, *config.TRADE_SOURCES], dtype=object)[src_code + 1]
    grid = grid.with_columns(pl.col("source").fill_null(pl.Series(per_min_source.tolist(), dtype=pl.String)))
    has_trades = grid["trade_count"].fill_null(0).to_numpy() > 0
    status = np.where(has_trades, "trades", np.where(covered, "no_trades_confirmed", "source_gap")).astype(object)
    if first_source_minute is not None:
        status = np.where(minutes < first_source_minute, "before_first_source", status)
    if last_source_minute is not None:
        status = np.where(minutes > last_source_minute, "after_last_source", status)
    # thin minute: the source recorded far fewer all-coin events than usual -> likely partial.
    # Without BTC trades such a minute is not evidence of "no trades" and is treated as a gap;
    # with BTC trades the bar is kept but flagged (it may be missing trades).
    med = (pl.Series(activity).fill_nan(None).rolling_median(window_size=121, center=True, min_samples=10)
           .fill_null(np.nan).to_numpy())
    with np.errstate(invalid="ignore"):
        thin = (activity < 0.2 * med) & covered
    gap_kind = np.where(status == "source_gap",
                        np.where(blocks_only, "blocks_without_fills", "no_source_data"), None)
    degraded = thin & (status == "no_trades_confirmed")
    status = np.where(degraded, "source_gap", status)
    gap_kind = np.where(degraded, "degraded_source", gap_kind)
    gap = status == "source_gap"
    adj = np.zeros(n, bool)
    adj[1:] |= gap[:-1]
    adj[:-1] |= gap[1:]
    is_trades = pl.col("status") == "trades"
    grid = grid.with_columns(
        status=pl.Series(status.tolist(), dtype=pl.String),
        gap_kind=pl.Series(gap_kind.tolist(), dtype=pl.String),
        source_activity=pl.Series(activity),
        thin_source_minute=pl.Series(thin),
        adjacent_to_gap=pl.Series(adj & ~gap),        # possibly partial minute at a gap edge
        minute_start=(pl.col("minute") * 60_000_000).cast(pl.Datetime("us", "UTC")),
    ).with_columns(
        *[div_e8(grid[f"{c}_e8"]).alias(c) for c in O4],
        volume_btc=div_e8(grid["volume_btc_e8"]),
        taker_buy_volume_btc=div_e8(grid["taker_buy_volume_btc_e8"]),
        *[pl.col(c).fill_null(0) for c in COUNT_COLUMNS],
        *[pl.col(c).fill_null(False) for c in ("offbook_changes_ohlc", "unknown_changes_ohlc")],
        trade_count=pl.when(is_trades).then(pl.col("trade_count")),
        order_uncertain=((pl.col("open_tie_prices") > 1) | (pl.col("close_tie_prices") > 1)).fill_null(False)
        & pl.col("order_basis").ne_missing(pl.lit("block_number+event_index")),
    ).with_columns(classification_uncertain=pl.col("unknown_changes_ohlc"))
    grid = grid.with_columns(quality=quality_mask(grid)).select(COLUMNS)
    meta["status_counts"] = _value_counts(grid["status"])
    meta["quality_counts"] = _value_counts(grid["quality"])
    meta["event_counts"] = {c: int(grid[c].sum()) for c in COUNT_COLUMNS if c.startswith("n_")}
    meta["bar_definition"] = BAR_DEFINITION
    meta["parser_versions"] = sorted({sc.get("parser_version", "1.x") for src in meta["sources"].values()
                                      for sc in src.pop("_sidecars", [])})
    meta["dataset_version"] = dataset_version()
    return grid, meta


def _value_counts(s: pl.Series) -> dict:
    vc = s.value_counts(sort=True)
    return {k: int(v) for k, v in zip(vc[s.name].to_list(), vc["count"].to_list())}


def quality_mask(grid: pl.DataFrame) -> pl.Series:
    """One label per minute (strictest wins):
       valid                     market trades, classification certain
       classification_uncertain  minute has events of unknown class that change OHLC
       no_trades_confirmed       source was recording, no market trade
       source_gap                no / degraded source data (gap_kind says which)
       before_first_source / after_last_source"""
    return grid.select(
        pl.when(pl.col("status") != "trades").then(pl.col("status"))
        .when(pl.col("classification_uncertain")).then(pl.lit("classification_uncertain"))
        .otherwise(pl.lit("valid")).alias("quality"))["quality"]


COLUMNS = ["minute_start", "open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count",
           "taker_buy_volume_btc", "status", "quality", "gap_kind", "source", "order_basis", "order_uncertain",
           "classification_uncertain", "adjacent_to_gap", "thin_source_minute", "source_activity",
           "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
           "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
           "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"] + COUNT_COLUMNS + [
           "offbook_changes_ohlc", "unknown_changes_ohlc"]
# nullable integer columns (null where the minute has no market trade); pandas readers get Int64
NULLABLE_INT = ["trade_count", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
                "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
                "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"]
BAR_SCHEMA = {"minute_start": pl.Datetime("us", "UTC"), **{c: pl.Float64 for c in (
                  "open", "high", "low", "close", "volume_btc", "volume_quote", "taker_buy_volume_btc", "source_activity")},
              **{c: pl.String for c in ("status", "quality", "gap_kind", "source", "order_basis")},
              **{c: pl.Boolean for c in ("order_uncertain", "classification_uncertain", "adjacent_to_gap",
                                         "thin_source_minute", "offbook_changes_ohlc", "unknown_changes_ohlc")},
              **{c: pl.Int64 for c in NULLABLE_INT + COUNT_COLUMNS}}


def first_source_minute() -> int | None:
    firsts = []
    for s in config.TRADE_SOURCES:
        f = config.manifests_dir() / f"inventory_{s}.parquet"   # written by inventory.run
        if not f.exists():
            continue
        p = _utc(pl.read_parquet(f, columns=["period_start"])["period_start"].min())
        for sc in _sidecars(s, p, p + timedelta(hours=1), pad_hours=0):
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


def days_available() -> list[datetime]:
    days = set()
    for s in config.TRADE_SOURCES:
        d = config.trades_dir(s)
        if d.exists():
            days.update(p.name.split("=", 1)[1] for p in d.iterdir() if p.name.startswith("date="))
    return [_utc(x) for x in sorted(days)]


def _needs_build(day, out_meta) -> bool:
    if not out_meta.exists():
        return True
    meta = json.loads(out_meta.read_text())
    if meta.get("dataset_version") != dataset_version():
        return True
    want = {}
    for s in config.TRADE_SOURCES:
        for sc in _sidecars(s, day, _utc(day) + timedelta(days=1)):
            want[sc["output"]] = sc["output_sha256"]
    have = {}
    for v in meta.get("sources", {}).values():
        have.update(v["input_sha256"])
    return set(want.items()) != set(have.items())


class VersionError(RuntimeError):
    pass


def read_pointer() -> dict:
    p = config.datasets_pointer()
    return json.loads(p.read_text()) if p.exists() else {}


def version_dir(version: str) -> Path:
    return config.ohlcv_market_root() / version


def build_dir(version: str) -> Path:
    return config.ohlcv_market_root() / f"_build_{version}"


def resolve_target(build: bool) -> Path:
    """build=True: staging dir of the code's version (full rebuild, invisible until `promote`).
    Otherwise (tail update): the promoted current version, only if its definition equals the code's.
    A mismatch means the definition changed: a full rebuild + promote is required, so old and new
    definitions are never mixed inside one dataset."""
    v = dataset_version()
    if build:
        return build_dir(v)
    cur = read_pointer().get("ohlcv_1m", {}).get("current")
    if cur is None:
        raise VersionError("no promoted bar version yet: run `bars --build` then `bars-promote`")
    if cur != v:
        raise VersionError(f"current bar version {cur} != code version {v}: run `bars --build` + `bars-promote`")
    return version_dir(v)


def _build_one(day, fsm, lsm, out_root: Path, data_root: Path) -> bool:
    config.DATA_ROOT = data_root  # worker processes (spawn) re-import config
    out_dir = out_root / f"date={day:%Y-%m-%d}"
    out_pq, out_meta = out_dir / "part-0.parquet", out_dir / "_meta.json"
    grid, meta = build_day(day, fsm, lsm)
    if (grid["status"] == "before_first_source").all():
        return False
    atomic_write_parquet(grid.cast(BAR_SCHEMA), out_pq)
    meta.update(built_at=datetime.now(timezone.utc).isoformat(), sha256=sha256_file(out_pq), rows=grid.height)
    atomic_write_json(meta, out_meta)  # meta last: its presence marks the day complete
    return True


def _pool_workers(workers: int, todo: int) -> int:
    """Processes are the parallel layer of the build (one day per task); each worker's Polars pool is
    limited (POLARS_MAX_THREADS, set before the worker imports polars) so workers x threads stays
    within the logical CPUs. Measured: docs/PERFORMANCE.md."""
    return max(1, min(workers, todo))


def _init_worker(polars_threads: int) -> None:
    import os
    os.environ.setdefault("POLARS_MAX_THREADS", str(polars_threads))


def run(start: str | None, end: str | None, force: bool = False, build: bool = False,
        out_root: Path | None = None, workers: int = 1) -> int:
    out_root = out_root or resolve_target(build)
    fsm = first_source_minute()
    lsm = last_source_minute()
    days = days_available()
    if start:
        days = [d for d in days if d >= _utc(start)]
    if end:
        days = [d for d in days if d < _utc(end)]
    todo = []
    lsm_ts = datetime.fromtimestamp(lsm * 60, UTC) if lsm is not None else None
    for day in days:
        out_meta = out_root / f"date={day:%Y-%m-%d}" / "_meta.json"
        is_tail = lsm_ts is not None and day + timedelta(days=1) > lsm_ts
        if force or is_tail or _needs_build(day, out_meta):
            todo.append(day)
    built = 0
    nw = _pool_workers(workers, len(todo))
    if nw > 1:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor
        threads = max(1, (os.cpu_count() or 1) // nw)
        # polars sizes its pool at import: the env var must be set in the child before `import polars`,
        # so it is passed through the spawn environment
        old = os.environ.get("POLARS_MAX_THREADS")
        os.environ["POLARS_MAX_THREADS"] = old or str(threads)
        try:
            with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn")) as ex:
                for ok in ex.map(_build_one, todo, [fsm] * len(todo), [lsm] * len(todo), [out_root] * len(todo),
                                 [config.DATA_ROOT] * len(todo), chunksize=4):
                    built += bool(ok)
                    if built % 50 == 0:
                        log.info("bars: built %d/%d days", built, len(todo))
        finally:
            if old is None:
                os.environ.pop("POLARS_MAX_THREADS", None)
    else:
        for day in todo:
            built += _build_one(day, fsm, lsm, out_root, config.DATA_ROOT)
    log.info("bars: built %d, up-to-date %d, days with trade files %d -> %s", built, len(days) - len(todo),
             len(days), out_root)
    return 0


def validate(root: Path) -> dict:
    """Checks a staged or promoted bar version: one complete day per trade day, 1440 unique minutes,
    a single dataset version, parquet sha256 equal to the day meta, meta inputs equal to the
    current extracted trade files (no stale day)."""
    days = days_available()
    fsm = first_source_minute()
    res = {"root": str(root), "days_expected": 0, "days_ok": 0, "problems": []}
    versions = set()
    for day in days:
        if fsm is not None and day + timedelta(days=1) <= datetime.fromtimestamp(fsm * 60, UTC):
            continue
        res["days_expected"] += 1
        d = root / f"date={day:%Y-%m-%d}"
        pq, mj = d / "part-0.parquet", d / "_meta.json"
        if not (pq.exists() and mj.exists()):
            res["problems"].append(f"{day:%Y-%m-%d}: missing")
            continue
        meta = json.loads(mj.read_text())
        versions.add(meta.get("dataset_version"))
        if sha256_file(pq) != meta.get("sha256"):
            res["problems"].append(f"{day:%Y-%m-%d}: sha256 mismatch")
            continue
        if _needs_build(day, mj):
            res["problems"].append(f"{day:%Y-%m-%d}: stale (inputs changed)")
            continue
        ms = pl.read_parquet(pq, columns=["minute_start"])["minute_start"]
        if len(ms) != 1440 or ms.n_unique() != len(ms):
            res["problems"].append(f"{day:%Y-%m-%d}: {len(ms)} rows / duplicates")
            continue
        res["days_ok"] += 1
    res["dataset_versions"] = sorted(map(str, versions))
    if len(versions) > 1:
        res["problems"].append(f"mixed dataset versions {sorted(map(str, versions))}")
    res["ok"] = not res["problems"] and res["days_ok"] == res["days_expected"] > 0
    return res


def promote(version: str | None = None) -> dict:
    """Atomically make a validated staged version current. The previous current stays on disk and
    is recorded as `previous` (see `rollback`)."""
    v = version or dataset_version()
    src = build_dir(v)
    if not src.exists():
        raise VersionError(f"no staged build {src}")
    res = validate(src)
    if not res["ok"]:
        raise VersionError(f"staged build failed validation: {res['problems'][:5]}")
    dst = version_dir(v)
    now = datetime.now(timezone.utc)
    if dst.exists():
        dst.rename(dst.with_name(f"{v}.replaced_{now:%Y%m%dT%H%M%S}"))
    src.rename(dst)
    ptr = read_pointer()
    cur = ptr.get("ohlcv_1m", {})
    ptr["ohlcv_1m"] = {"current": v, "previous": cur.get("current", "v1_audit:ohlcv_1m"),
                       "promoted_at": now.isoformat(), "validation": res,
                       "history": (cur.get("history") or []) + [{"version": v, "promoted_at": now.isoformat()}]}
    atomic_write_json(ptr, config.datasets_pointer())
    return ptr["ohlcv_1m"]


def rollback() -> dict:
    ptr = read_pointer()
    cur = ptr.get("ohlcv_1m") or {}
    if not cur.get("previous"):
        raise VersionError("nothing to roll back to")
    cur["current"], cur["previous"] = cur["previous"], cur["current"]
    cur["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(ptr, config.datasets_pointer())
    return cur


def current_root() -> Path:
    cur = read_pointer().get("ohlcv_1m", {}).get("current")
    if cur is None or cur.startswith("v1_audit:"):
        return config.ohlcv_v1_dir()
    return version_dir(cur)


def scan_bars(root: Path | None = None) -> pl.LazyFrame:
    """Lazy scan of a bar version (default: the promoted one). Day files written by the pandas
    implementation store an all-null `gap_kind` as the null type; the explicit market schema casts it.
    Roots with another layout (the v1 audit dataset, three historic schemas) are unified column-wise."""
    root = Path(root or current_root())
    files = sorted(str(p) for p in root.glob("date=*/part-0.parquet"))
    if not files:
        return pl.LazyFrame(schema=BAR_SCHEMA).select(COLUMNS)
    if list(pl.read_parquet_schema(files[0])) == COLUMNS:
        return pl.scan_parquet(files, schema=BAR_SCHEMA, hive_partitioning=False).select(COLUMNS)
    groups: dict[tuple, list[str]] = {}
    for f in files:   # one scan per distinct file schema, then a column-wise relaxed union
        groups.setdefault(tuple(pl.read_parquet_schema(f).items()), []).append(f)
    return pl.concat([pl.scan_parquet(g, hive_partitioning=False) for g in groups.values()], how="diagonal_relaxed")


def load_bars(start: str | None = None, end: str | None = None, root: Path | None = None,
              columns: list[str] | None = None) -> pl.DataFrame:
    """Bars of the promoted version (or `root`, e.g. config.ohlcv_v1_dir() for the v1 audit version),
    sorted by minute_start, optionally restricted to [start, end) and to `columns`."""
    lf = scan_bars(root)
    if start:
        lf = lf.filter(pl.col("minute_start") >= _utc(start))
    if end:
        lf = lf.filter(pl.col("minute_start") < _utc(end))
    if columns:
        lf = lf.select(columns if "minute_start" in columns else ["minute_start", *columns])
    return lf.sort("minute_start").collect()


def grid_view(bars: pl.DataFrame, fill_gaps: bool = False) -> pl.DataFrame:
    """Regular grid for backtests. Policy (explicit, flagged):
      - no_trades_confirmed minutes: OHLC = previous close, volume 0, `filled=True`
      - source_gap minutes: left NaN unless fill_gaps=True (then filled like above, `filled_gap=True`)
      - nothing before the first observed trade is ever filled."""
    st = pl.col("status")
    prev_close = pl.col("close").forward_fill()
    started = (st == "trades").cum_max()
    fill = ((st == "no_trades_confirmed") | (pl.lit(fill_gaps) & (st == "source_gap"))) & started \
        & prev_close.is_not_null()
    v = bars.with_columns(_fill=fill, _prev=prev_close)
    f = pl.col("_fill")
    return v.with_columns(
        *[pl.when(f).then(pl.col("_prev")).otherwise(pl.col(c)).alias(c) for c in O4],
        *[pl.when(f).then(0.0).otherwise(pl.col(c)).alias(c) for c in ("volume_btc", "volume_quote",
                                                                       "taker_buy_volume_btc")],
        trade_count=pl.when(f).then(0).otherwise(pl.col("trade_count")),
        filled=f, filled_gap=f & (st == "source_gap"),
    ).drop("_fill", "_prev")
