"""Parse decompressed hourly node files into normalized BTC-perp trade rows.

One output row = one market trade (both sides merged). Prices/sizes are kept as the exact source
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

TRADE_COLUMNS = ["time_ns", "px", "sz", "px_e8", "sz_e8", "side", "tid", "oid0", "oid1",
                 "hash", "block_number", "seq", "n_fill_rows"]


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
    dt = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    frac = (frac + "000000000")[:9]
    return int(dt.timestamp()) * 1_000_000_000 + int(frac)


def _iso_minute(prefix: bytes) -> int:
    """b'2025-03-22T12:00' -> epoch minute."""
    dt = datetime.strptime(prefix.decode(), "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) // 60


def parse_node_trades(data: bytes, coin: str = "BTC") -> tuple[list[dict], dict]:
    tag = b'"coin":"%s"' % coin.encode()
    rows, stats = [], {"lines": 0, "coin_lines": 0}
    minutes: Counter = Counter()  # all-coin trades per minute: proves the source was recording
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
        rows.append({"time_ns": iso_ns(r["time"]), "px": r["px"], "sz": r["sz"],
                     "px_e8": to_e8(r["px"]), "sz_e8": to_e8(r["sz"]), "side": r["side"],
                     "tid": None, "oid0": si[0].get("oid"), "oid1": si[1].get("oid"),
                     "hash": r.get("hash"), "block_number": None, "seq": i, "n_fill_rows": None})
    stats["minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in minutes.items()})
    return rows, stats


def _minute_counts(d: dict[int, int]) -> dict[str, int]:
    return {str(k): int(d[k]) for k in sorted(d)}


def _merge_fills(fills: list[tuple[int, int | None, dict]], coin: str) -> tuple[list[dict], dict]:
    """fills: (seq, block_number, fill). Collapse maker/taker pairs on (coin, tid)."""
    by_tid: dict[int, list] = {}
    order: list[int] = []
    for seq, blk, f in fills:
        tid = f["tid"]
        if tid not in by_tid:
            by_tid[tid] = []
            order.append(tid)
        by_tid[tid].append((seq, blk, f))
    rows, stats = [], {"fill_rows": len(fills), "trades": 0, "tid_not_2_rows": 0,
                       "tid_inconsistent": 0, "tid_no_taker": 0}
    for tid in order:
        grp = by_tid[tid]
        if len(grp) != 2:
            stats["tid_not_2_rows"] += 1
        first = grp[0][2]
        if any(g[2]["px"] != first["px"] or g[2]["sz"] != first["sz"] or g[2]["time"] != first["time"]
               for g in grp):
            stats["tid_inconsistent"] += 1
        takers = [g for g in grp if g[2].get("crossed")]
        makers = [g for g in grp if not g[2].get("crossed")]
        if not takers:
            stats["tid_no_taker"] += 1
        t = (takers or grp)[0]
        m = (makers or grp)[-1]
        rows.append({"time_ns": int(first["time"]) * 1_000_000, "px": first["px"], "sz": first["sz"],
                     "px_e8": to_e8(first["px"]), "sz_e8": to_e8(first["sz"]),
                     "side": t[2]["side"], "tid": tid, "oid0": t[2].get("oid"), "oid1": m[2].get("oid"),
                     "hash": first.get("hash"), "block_number": t[1], "seq": min(g[0] for g in grp),
                     "n_fill_rows": len(grp)})
    stats["trades"] = len(rows)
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
            fills.append((i, None, f))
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
        for j, (user, f) in enumerate(b["events"]):
            if f.get("coin") == coin:
                fills.append((i * 100_000 + j, blk, f))
    rows, stats = _merge_fills(fills, coin)
    stats["lines"] = lines
    stats["coin_blocks"] = len(blocks)
    stats["block_min"], stats["block_max"], stats["n_blocks"] = bmin, bmax, lines
    stats["block_number_jumps"] = jumps
    stats["minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in minutes.items()})
    stats["block_minute_counts"] = _minute_counts({_iso_minute(m): n for m, n in block_minutes.items()})
    return rows, stats


PARSERS = {"node_trades": parse_node_trades, "node_fills": parse_node_fills,
           "node_fills_by_block": parse_node_fills_by_block}
