"""Parse decompressed hourly node files into normalized BTC-perp trade rows.

One output row = one trade (both sides merged) with an `event_class` (see classify_fills). Prices/sizes are kept as the exact source
strings plus exact int64 fixed-point (1e-8) columns; float32 is never used.

Formats (verified on samples, see docs/sources.md):
  node_trades          JSONL, one trade per line, `time` ISO string with ns, both users in
                       `side_info`, no tid. `side` = aggressor side.
  node_fills           JSONL, `[user, fill]` per line, two fills (maker + taker) per trade sharing
                       `tid`; `time` ms; `crossed` true for the taker.
  node_fills_by_block  JSONL, one block per line: block_number, block_time, events=[[user, fill]...]
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal

import orjson

SCALE = 10 ** 8
COIN_TAG = b'"coin":"BTC"'
PARSER_VERSION = "2.0"
# Classification rules applied when trades are loaded (reclassify): raw markers are stored, so rule
# changes need no S3 re-read. 2.1: node_trades NetChildVaultPositions -> vault_netting.
CLASSIFIER_VERSION = "2.1"

# Event classes (see docs/sources.md "Event classification"). Only the first two are trades
# executed on the order book; the others move positions off-book and do not form a market price.
ORDINARY = "ordinary_trade"
LIQ_BOOK = "liquidation_on_book"
BACKSTOP = "backstop_transfer"
ADL = "adl"
VAULT_NETTING = "vault_netting"
UNKNOWN = "unknown"
BOOK_CLASSES = (ORDINARY, LIQ_BOOK)
OFFBOOK_CLASSES = (BACKSTOP, ADL, VAULT_NETTING)

KNOWN_BOOK_DIRS = {"Open Long", "Open Short", "Close Long", "Close Short", "Long > Short", "Short > Long"}
BACKSTOP_DIRS = {"Liquidated Cross Long", "Liquidated Cross Short", "Liquidated Isolated Long",
                 "Liquidated Isolated Short"}
# Liquidator vault: counterparty of every backstop fill seen in node_fills_by_block (pilot 2025-10-10,
# 2026-11-01); re-verified on the full history via sidecar stats `backstop_counterparties`.
SYSTEM_ADDRESSES = frozenset({"0xb0a55f13d22f66e6d495ac98113841b2326e9540"})

TRADE_COLUMNS = ["time_ns", "px", "sz", "px_e8", "sz_e8", "side", "tid", "oid0", "oid1",
                 "hash", "block_number", "seq", "n_fill_rows",
                 "block_time_ns", "event_class", "class_basis", "liq_method", "liq_mark_px", "liquidated_side",
                 "dir_taker", "dir_maker", "trade_dir_override", "involves_system_addr",
                 "fee_taker", "fee_maker", "builder_fee_taker", "builder_fee_maker", "fee_token"]

V2_DEFAULTS = {"block_time_ns": None, "event_class": UNKNOWN, "class_basis": None, "liq_method": None,
               "liq_mark_px": None, "liquidated_side": None, "dir_taker": None, "dir_maker": None,
               "trade_dir_override": None, "involves_system_addr": False, "fee_taker": None, "fee_maker": None,
               "builder_fee_taker": None, "builder_fee_maker": None, "fee_token": None}


def classify_fills(dirs: set, liq_methods: set) -> tuple[str, str]:
    """Classify one trade from the `dir` values and `liquidation.method` values of its fills."""
    if "Auto-Deleveraging" in dirs:
        return ADL, "dir"
    if "Net Child Vaults" in dirs:
        return VAULT_NETTING, "dir"
    unknown_liq = liq_methods - {"market", "backstop"}
    if unknown_liq:
        return UNKNOWN, "liquidation.method=" + ",".join(sorted(map(str, unknown_liq)))
    if "backstop" in liq_methods:
        return BACKSTOP, "liquidation.method"
    unknown_dirs = dirs - KNOWN_BOOK_DIRS
    if unknown_dirs:
        return UNKNOWN, "dir=" + ",".join(sorted(map(str, unknown_dirs)))
    if "market" in liq_methods:
        return LIQ_BOOK, "liquidation.method"
    return ORDINARY, "no_liquidation_field"


def classify_node_trade(tdo, involves_system: bool) -> tuple[str, str]:
    if tdo == "LiquidatedMarket":
        return LIQ_BOOK, "trade_dir_override"
    if tdo == "NetChildVaultPositions":  # node_trades counterpart of dir "Net Child Vaults" (HLP internal)
        return VAULT_NETTING, "trade_dir_override"
    if tdo == "Na":
        if involves_system:
            # no off-book marker, but the liquidator vault is a party: cannot be confirmed as a book trade
            return UNKNOWN, "system_address_without_override"
        return ORDINARY, "trade_dir_override"
    return UNKNOWN, f"trade_dir_override={tdo}"


def to_e8(s: str) -> int:
    d = Decimal(s)
    v = d * SCALE
    if v != v.to_integral_value():
        raise ValueError(f"value {s} has more than 8 decimals")
    return int(v)


def iso_ns(s: str) -> int:
    """'2025-03-22T12:00:00.035089698' (UTC, no zone) -> epoch ns, exact."""
    if s.endswith("Z"):
        s = s[:-1]
    base, _, frac = s.partition(".")
    dt = datetime.fromisoformat(base).replace(tzinfo=timezone.utc)  # 'YYYY-MM-DDTHH:MM:SS', fast C path
    frac = (frac + "000000000")[:9]
    return int(dt.timestamp()) * 1_000_000_000 + int(frac)


def _iso_minute(prefix: bytes) -> int:
    """b'2025-03-22T12:00' -> epoch minute."""
    dt = datetime.fromisoformat(prefix.decode()).replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) // 60


def _class_stats(rows: list[dict], stats: dict, markers: Counter) -> None:
    stats["event_class_counts"] = dict(Counter(r["event_class"] for r in rows))
    stats["class_basis_counts"] = dict(Counter(f'{r["event_class"]}:{r["class_basis"]}' for r in rows))
    stats["raw_marker_counts"] = dict(markers)


def reclassify(df):
    """Re-apply the current classifier to stored rows (Polars DataFrame): rows with a
    `trade_dir_override` (node_trades) get event_class/class_basis from the vectorised form of
    `classify_node_trade` (equivalence over every override value: tests/test_parsers.py)."""
    import polars as pl
    if df.is_empty() or "trade_dir_override" not in df.columns:
        return df
    tdo = pl.col("trade_dir_override")
    sys_ = pl.col("involves_system_addr").fill_null(False) if "involves_system_addr" in df.columns else pl.lit(False)
    cls = (pl.when(tdo == "LiquidatedMarket").then(pl.lit(LIQ_BOOK))
           .when(tdo == "NetChildVaultPositions").then(pl.lit(VAULT_NETTING))
           .when((tdo == "Na") & sys_).then(pl.lit(UNKNOWN))
           .when(tdo == "Na").then(pl.lit(ORDINARY))
           .otherwise(pl.lit(UNKNOWN)))
    basis = (pl.when(tdo.is_in(["LiquidatedMarket", "NetChildVaultPositions"])).then(pl.lit("trade_dir_override"))
             .when((tdo == "Na") & sys_).then(pl.lit("system_address_without_override"))
             .when(tdo == "Na").then(pl.lit("trade_dir_override"))
             .otherwise(pl.lit("trade_dir_override=") + tdo))
    out = [pl.when(tdo.is_not_null()).then(cls).otherwise(pl.col("event_class")).alias("event_class")]
    if "class_basis" in df.columns:
        out.append(pl.when(tdo.is_not_null()).then(basis).otherwise(pl.col("class_basis")).alias("class_basis"))
    return df.with_columns(out)


def parse_node_trades(data: bytes, coin: str = "BTC") -> tuple[list[dict], dict]:
    tag = b'"coin":"%s"' % coin.encode()
    rows, stats = [], {"lines": 0, "coin_lines": 0}
    minutes: Counter = Counter()  # all-coin trades per minute: proves the source was recording
    markers: Counter = Counter()
    for i, line in enumerate(data.splitlines()):
        stats["lines"] += 1
        k = line.find(b'"time":"')
        if k >= 0:
            minutes[line[k + 8:k + 24]] += 1
        if tag not in line:
            continue
        r = orjson.loads(line)
        if r["coin"] != coin:
            continue
        stats["coin_lines"] += 1
        si = r.get("side_info") or [{}, {}]
        tdo = r.get("trade_dir_override")
        sys_ = any(s.get("user") in SYSTEM_ADDRESSES for s in si)
        markers[f"trade_dir_override={tdo}"] += 1
        if sys_:
            markers[f"system_addr|trade_dir_override={tdo}"] += 1
        cls, basis = classify_node_trade(tdo, sys_)
        row = dict(V2_DEFAULTS)
        row.update({"time_ns": iso_ns(r["time"]), "px": r["px"], "sz": r["sz"],
                    "px_e8": to_e8(r["px"]), "sz_e8": to_e8(r["sz"]), "side": r["side"],
                    "tid": None, "oid0": si[0].get("oid"), "oid1": si[1].get("oid"),
                    "hash": r.get("hash"), "block_number": None, "seq": i, "n_fill_rows": None,
                    "event_class": cls, "class_basis": basis, "trade_dir_override": tdo,
                    "involves_system_addr": sys_,
                    "liq_method": "market" if tdo == "LiquidatedMarket" else None})
        rows.append(row)
    stats["minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in minutes.items()})
    _class_stats(rows, stats, markers)
    return rows, stats


def _minute_counts(d: dict[int, int]) -> dict[str, int]:
    return {str(k): int(d[k]) for k in sorted(d)}


def _merge_fills(fills: list[tuple[int, int | None, str | None, dict]], coin: str,
                 block_time_ns: dict | None = None) -> tuple[list[dict], dict]:
    """fills: (seq, block_number, user, fill). Collapse maker/taker pairs on (coin, tid).
    User addresses are only used to derive flags; they are not stored."""
    by_tid: dict[int, list] = {}
    order: list[int] = []
    for seq, blk, user, f in fills:
        tid = f["tid"]
        if tid not in by_tid:
            by_tid[tid] = []
            order.append(tid)
        by_tid[tid].append((seq, blk, user, f))
    rows, stats = [], {"fill_rows": len(fills), "trades": 0, "tid_not_2_rows": 0,
                       "tid_inconsistent": 0, "tid_no_taker": 0, "trades_with_builder_fee": 0}
    markers: Counter = Counter()
    backstop_cp: Counter = Counter()
    for tid in order:
        grp = by_tid[tid]
        if len(grp) != 2:
            stats["tid_not_2_rows"] += 1
        first = grp[0][3]
        if any(g[3]["px"] != first["px"] or g[3]["sz"] != first["sz"] or g[3]["time"] != first["time"]
               for g in grp):
            stats["tid_inconsistent"] += 1
        takers = [g for g in grp if g[3].get("crossed")]
        makers = [g for g in grp if not g[3].get("crossed")]
        if not takers:
            stats["tid_no_taker"] += 1
        t = (takers or grp)[0]
        m = (makers or grp)[-1]
        dirs = {g[3].get("dir") for g in grp}
        liqs = [g[3].get("liquidation") or {} for g in grp]
        methods = {lq.get("method") for lq in liqs if lq}
        for d in dirs:
            markers[f"dir={d}"] += 1
        for meth in methods:
            markers[f"liquidation.method={meth}"] += 1
        cls, basis = classify_fills(dirs, methods)
        liq = next((lq for lq in liqs if lq), {})
        liq_user = liq.get("liquidatedUser")
        liq_side = None
        if liq_user:
            liq_side = "taker" if liq_user == t[2] else "maker" if liq_user == m[2] else "neither"
        sys_ = any(g[2] in SYSTEM_ADDRESSES for g in grp)
        if cls == BACKSTOP:  # counterparty should be the liquidator vault (ADL counterparties are users: not kept)
            for g in grp:
                if g[2] and g[2] != liq_user:
                    backstop_cp[g[2]] += 1
        if t[3].get("builderFee") is not None or m[3].get("builderFee") is not None:
            stats["trades_with_builder_fee"] += 1
        row = dict(V2_DEFAULTS)
        row.update({"time_ns": int(first["time"]) * 1_000_000, "px": first["px"], "sz": first["sz"],
                    "px_e8": to_e8(first["px"]), "sz_e8": to_e8(first["sz"]),
                    "side": t[3]["side"], "tid": tid, "oid0": t[3].get("oid"), "oid1": m[3].get("oid"),
                    "hash": first.get("hash"), "block_number": t[1], "seq": min(g[0] for g in grp),
                    "n_fill_rows": len(grp),
                    "block_time_ns": block_time_ns.get(t[1]) if block_time_ns else None,
                    "event_class": cls, "class_basis": basis,
                    "liq_method": ",".join(sorted(map(str, methods))) or None,
                    "liq_mark_px": liq.get("markPx"), "liquidated_side": liq_side,
                    "dir_taker": t[3].get("dir"), "dir_maker": m[3].get("dir"),
                    "involves_system_addr": sys_,
                    "fee_taker": t[3].get("fee"), "fee_maker": m[3].get("fee"),
                    "builder_fee_taker": t[3].get("builderFee"), "builder_fee_maker": m[3].get("builderFee"),
                    "fee_token": t[3].get("feeToken")})
        rows.append(row)
    stats["trades"] = len(rows)
    _class_stats(rows, stats, markers)
    stats["backstop_counterparties"] = dict(backstop_cp.most_common(20))
    return rows, stats


def parse_node_fills(data: bytes, coin: str = "BTC") -> tuple[list[dict], dict]:
    tag = b'"coin":"%s"' % coin.encode()
    fills, lines = [], 0
    minutes: Counter = Counter()  # all-coin fill rows per minute
    for i, line in enumerate(data.splitlines()):
        lines += 1
        k = line.find(b'"time":')
        if k >= 0:
            e = k + 7
            while e < len(line) and 48 <= line[e] <= 57:
                e += 1
            minutes[int(line[k + 7:e]) // 60000] += 1
        if tag not in line:
            continue
        user, f = orjson.loads(line)
        if f["coin"] == coin:
            fills.append((i, None, user, f))
    rows, stats = _merge_fills(fills, coin)
    stats["lines"] = lines
    stats["minute_counts"] = _minute_counts(minutes)
    return rows, stats


def parse_node_fills_by_block(data: bytes, coin: str = "BTC") -> tuple[list[dict], dict]:
    tag = b'"coin":"%s"' % coin.encode()
    fills, lines, blocks = [], 0, []
    # Blocks with zero events in *every* coin occur in runs of 1-2 minutes while block numbers
    # stay continuous (seen 2025-07-27 10:05-10:06): a recording defect, not a quiet market.
    # Coverage is therefore proven by all-coin fill events, block lines are tracked separately.
    minutes: Counter = Counter()
    block_minutes: Counter = Counter()
    block_time_ns: dict[int, int] = {}
    bmin = bmax = prev = None
    jumps = []
    for i, line in enumerate(data.splitlines()):
        lines += 1
        k = line.find(b'"block_time":"')
        if k >= 0:
            mk = line[k + 14:k + 30]
            block_minutes[mk] += 1
            n_ev = line.count(b'"coin":')
            if n_ev:
                minutes[mk] += n_ev
        k = line.find(b'"block_number":')
        if k >= 0:
            e = line.find(b",", k)
            bn = int(line[k + 15:e])
            bmin = bn if bmin is None else min(bmin, bn)
            bmax = bn if bmax is None else max(bmax, bn)
            if prev is not None and bn != prev + 1 and len(jumps) < 100:
                jumps.append([prev, bn])
            prev = bn
        if tag not in line:
            continue
        b = orjson.loads(line)
        blk = b["block_number"]
        blocks.append(blk)
        if b.get("block_time"):
            block_time_ns[blk] = iso_ns(b["block_time"])
        for j, (user, f) in enumerate(b["events"]):
            if f.get("coin") == coin:
                fills.append((i * 100_000 + j, blk, user, f))
    rows, stats = _merge_fills(fills, coin, block_time_ns)
    stats["lines"] = lines
    stats["coin_blocks"] = len(blocks)
    stats["block_min"], stats["block_max"], stats["n_blocks"] = bmin, bmax, lines
    stats["block_number_jumps"] = jumps
    stats["minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in minutes.items()})
    stats["block_minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in block_minutes.items()})
    return rows, stats


PARSERS = {"node_trades": parse_node_trades, "node_fills": parse_node_fills,
           "node_fills_by_block": parse_node_fills_by_block}
