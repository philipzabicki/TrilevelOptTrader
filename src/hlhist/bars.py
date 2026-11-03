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
BTC/datasets.json). The v1 audit dataset (ohlcv_1m/, all trades incl. backstops) is kept unchanged."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, extract, parsers
from .io import atomic_write_json, atomic_write_parquet, sha256_file

log = logging.getLogger(__name__)

BAR_DEFINITION = "market-2"  # bump when the bar semantics change (forces a new version + promote)
MAIN_CLASSES = parsers.BOOK_CLASSES + (parsers.UNKNOWN,)


def dataset_version() -> str:
    return f"{BAR_DEFINITION}_parser{parsers.PARSER_VERSION}_cls{parsers.CLASSIFIER_VERSION}"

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


def _ohlc(df: pd.DataFrame, m: pd.Series, prefix: str, suffix: str = "") -> pd.DataFrame:
    g = df.px_e8.astype("int64").groupby(m, sort=True)
    return pd.DataFrame({f"open{suffix}_e8": g.first(), f"high{suffix}_e8": g.max(), f"low{suffix}_e8": g.min(),
                         f"close{suffix}_e8": g.last()})


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """df ordered by execution (all event classes); returns one row per minute with any event."""
    if df.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    if "event_class" not in df:
        df = df.assign(event_class=parsers.UNKNOWN)
    m_all = (df.time_ns // 60_000_000_000).rename("minute")
    cls = df.event_class
    main = df[cls.isin(MAIN_CLASSES)]
    m = m_all[main.index]
    px = main.px_e8.astype("int64")
    sz = main.sz_e8.astype("int64")
    g = pd.DataFrame({"minute": m, "px_e8": px, "sz_e8": sz, "quote": (px / 1e8) * (sz / 1e8),
                      "buy_sz_e8": np.where(main.side == "B", sz, 0), "time_ns": main.time_ns}).groupby("minute", sort=True)
    out = pd.DataFrame({
        "open_e8": g.px_e8.first(), "high_e8": g.px_e8.max(), "low_e8": g.px_e8.min(), "close_e8": g.px_e8.last(),
        "volume_btc_e8": g.sz_e8.sum(), "volume_quote": g.quote.sum(), "trade_count": g.size(),
        "taker_buy_volume_btc_e8": g.buy_sz_e8.sum(),
        "first_trade_ns": g.time_ns.min(), "last_trade_ns": g.time_ns.max(),
    })
    # open/close ambiguity: several trades share the first/last timestamp with different prices
    # and the source gives no verified intra-timestamp execution order
    t = pd.DataFrame({"minute": m, "time_ns": main.time_ns, "px_e8": px})
    first_t = t.groupby("minute").time_ns.transform("min")
    last_t = t.groupby("minute").time_ns.transform("max")
    out["open_tie_prices"] = t[t.time_ns == first_t].groupby("minute").px_e8.nunique()
    out["close_tie_prices"] = t[t.time_ns == last_t].groupby("minute").px_e8.nunique()
    ordn = df[cls == parsers.ORDINARY]
    out = out.join(_ohlc(ordn, m_all[ordn.index], "", "_nonliq"), how="outer")
    lq = df[cls == parsers.LIQ_BOOK]
    off = df[cls.isin(parsers.OFFBOOK_CLASSES)]
    unk = df[cls == parsers.UNKNOWN]
    for name, sub in [("liq_book", lq), ("offbook", off), ("unknown_class", unk)]:
        gm = sub.sz_e8.astype("int64").groupby(m_all[sub.index])
        out[f"n_{name}"] = gm.size()
        out[f"{name}_volume_btc_e8"] = gm.sum()
    for c in ("backstop_transfer", "adl", "vault_netting"):
        sub = df[cls == c]
        out[f"n_{c}"] = sub.groupby(m_all[sub.index]).size()
    # would including off-book transfers (v1 definition) change OHLC of this minute?
    allb = _ohlc(df[cls.isin(MAIN_CLASSES + parsers.OFFBOOK_CLASSES)], m_all[cls.isin(MAIN_CLASSES + parsers.OFFBOOK_CLASSES)], "", "_all")
    exunk = _ohlc(df[cls.isin(parsers.BOOK_CLASSES)], m_all[cls.isin(parsers.BOOK_CLASSES)], "", "_book")
    o4 = ["open", "high", "low", "close"]
    a1 = allb.reindex(out.index)
    out["offbook_changes_ohlc"] = np.any([(out[f"{k}_e8"] != a1[f"{k}_all_e8"]) & a1[f"{k}_all_e8"].notna()
                                          for k in o4], axis=0)
    e1 = exunk.reindex(out.index)
    out["unknown_changes_ohlc"] = (out["n_unknown_class"].fillna(0) > 0) & np.any(
        [(out[f"{k}_e8"] != e1[f"{k}_book_e8"]) for k in o4], axis=0)
    for c in COUNT_COLUMNS:
        out[c] = out[c].fillna(0).astype("int64")
    out["trade_count"] = out["trade_count"].fillna(0).astype("int64")
    return out


COUNT_COLUMNS = ["n_liq_book", "liq_book_volume_btc_e8", "n_offbook", "offbook_volume_btc_e8", "n_unknown_class",
                 "unknown_class_volume_btc_e8", "n_backstop_transfer", "n_adl", "n_vault_netting"]
AGG_COLUMNS = ["open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "volume_quote", "trade_count",
               "taker_buy_volume_btc_e8", "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
               "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"] + COUNT_COLUMNS + [
               "offbook_changes_ohlc", "unknown_changes_ohlc"]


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
        # every read input is recorded (also files that assign no minute) so validate() sees the same inputs
        meta["sources"][source] = {
            "input_files": [sc["key"] for sc in scs],
            "input_sha256": {sc["output"]: sc["output_sha256"] for sc in scs},
            "trades": int(len(trades)), "duplicates_dropped": ndup, "minutes_assigned": int(len(new)),
            "_sidecars": scs,
        }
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
              "trade_count", "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
              "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"]:
        grid[c] = grid[c].astype("Int64")
    for c in COUNT_COLUMNS:
        grid[c] = grid[c].fillna(0).astype("int64")
    for c in ["offbook_changes_ohlc", "unknown_changes_ohlc"]:
        grid[c] = grid[c].astype("boolean").fillna(False).astype(bool)
    grid["trade_count"] = grid["trade_count"].where(grid["status"] == "trades")
    grid["order_uncertain"] = ((grid["open_tie_prices"] > 1) | (grid["close_tie_prices"] > 1)).fillna(False) \
        & (grid["order_basis"] != "block_number+event_index")
    grid["classification_uncertain"] = grid["unknown_changes_ohlc"]
    grid["quality"] = quality_mask(grid)
    meta["status_counts"] = grid["status"].value_counts().to_dict()
    meta["quality_counts"] = grid["quality"].value_counts().to_dict()
    meta["event_counts"] = {c: int(grid[c].sum()) for c in COUNT_COLUMNS if c.startswith("n_")}
    meta["bar_definition"] = BAR_DEFINITION
    meta["parser_versions"] = sorted({sc.get("parser_version", "1.x") for src in meta["sources"].values()
                                      for sc in src.pop("_sidecars", [])})
    meta["dataset_version"] = dataset_version()
    return grid, meta


def quality_mask(grid: pd.DataFrame) -> np.ndarray:
    """One label per minute (strictest wins):
       valid                     market trades, classification certain
       classification_uncertain  minute has events of unknown class that change OHLC
       no_trades_confirmed       source was recording, no market trade
       source_gap                no / degraded source data (gap_kind says which)
       before_first_source / after_last_source"""
    q = np.where(grid["status"] == "trades", "valid", grid["status"])
    q = np.where((q == "valid") & grid["classification_uncertain"].values, "classification_uncertain", q)
    return q


COLUMNS = ["minute_start", "open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count",
           "taker_buy_volume_btc", "status", "quality", "gap_kind", "source", "order_basis", "order_uncertain",
           "classification_uncertain", "adjacent_to_gap", "thin_source_minute", "source_activity",
           "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8",
           "first_trade_ns", "last_trade_ns", "open_tie_prices", "close_tie_prices",
           "open_nonliq_e8", "high_nonliq_e8", "low_nonliq_e8", "close_nonliq_e8"] + COUNT_COLUMNS + [
           "offbook_changes_ohlc", "unknown_changes_ohlc"]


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
    if meta.get("dataset_version") != dataset_version():
        return True
    want = {}
    for s in config.TRADE_SOURCES:
        for sc in _sidecars(s, day, day + pd.Timedelta(days=1)):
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


def _build_one(day: pd.Timestamp, fsm, lsm, out_root: Path, data_root: Path) -> bool:
    config.DATA_ROOT = data_root  # worker processes (spawn) re-import config
    out_dir = out_root / f"date={day:%Y-%m-%d}"
    out_pq, out_meta = out_dir / "part-0.parquet", out_dir / "_meta.json"
    grid, meta = build_day(day, fsm, lsm)
    if (grid["status"] == "before_first_source").all():
        return False
    atomic_write_parquet(grid[COLUMNS], out_pq)
    meta.update(built_at=datetime.now(timezone.utc).isoformat(), sha256=sha256_file(out_pq), rows=len(grid))
    atomic_write_json(meta, out_meta)  # meta last: its presence marks the day complete
    return True


def run(start: str | None, end: str | None, force: bool = False, build: bool = False,
        out_root: Path | None = None, workers: int = 1) -> int:
    out_root = out_root or resolve_target(build)
    fsm = first_source_minute()
    lsm = last_source_minute()
    days = days_available()
    if start:
        days = [d for d in days if d >= pd.Timestamp(start, tz="UTC")]
    if end:
        days = [d for d in days if d < pd.Timestamp(end, tz="UTC")]
    todo = []
    for day in days:
        out_meta = out_root / f"date={day:%Y-%m-%d}" / "_meta.json"
        is_tail = lsm is not None and day + pd.Timedelta(days=1) > pd.Timestamp(lsm * 60, unit="s", tz="UTC")
        if force or is_tail or _needs_build(day, out_meta):
            todo.append(day)
    built = 0
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for ok in ex.map(_build_one, todo, [fsm] * len(todo), [lsm] * len(todo), [out_root] * len(todo),
                             [config.DATA_ROOT] * len(todo)):
                built += bool(ok)
                if built % 50 == 0:
                    log.info("bars: built %d/%d days", built, len(todo))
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
        if fsm is not None and day + pd.Timedelta(days=1) <= pd.Timestamp(fsm * 60, unit="s", tz="UTC"):
            continue
        res["days_expected"] += 1
        d = root / f"date={day:%Y-%m-%d}"
        pq, mj = d / "part-0.parquet", d / "_meta.json"
        if not (pq.exists() and mj.exists()):
            res["problems"].append(f"{day.date()}: missing")
            continue
        meta = json.loads(mj.read_text())
        versions.add(meta.get("dataset_version"))
        if sha256_file(pq) != meta.get("sha256"):
            res["problems"].append(f"{day.date()}: sha256 mismatch")
            continue
        if _needs_build(day, mj):
            res["problems"].append(f"{day.date()}: stale (inputs changed)")
            continue
        g = pd.read_parquet(pq, columns=["minute_start"])
        if len(g) != 1440 or g.minute_start.duplicated().any():
            res["problems"].append(f"{day.date()}: {len(g)} rows / duplicates")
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


def load_bars(start: str | None = None, end: str | None = None, root: Path | None = None) -> pd.DataFrame:
    """Bars of the promoted version (or `root`, e.g. config.ohlcv_v1_dir() for the v1 audit version)."""
    import pyarrow.dataset as ds
    d = ds.dataset(root or current_root(), format="parquet", partitioning="hive")
    flt = None
    if start:
        flt = ds.field("minute_start") >= pd.Timestamp(start, tz="UTC")
    if end:
        f2 = ds.field("minute_start") < pd.Timestamp(end, tz="UTC")
        flt = f2 if flt is None else flt & f2
    df = d.to_table(filter=flt).to_pandas()
    return df.drop(columns=[c for c in ["date"] if c in df]).sort_values("minute_start").reset_index(drop=True)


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
