"""Market-data preparation for the hlsim engine (Polars, no pandas in the pipeline).

Sources (all strictly before the holdout start 2026-08-01 00:00 UTC):
  * l2Book snapshots   s3://hyperliquid-archive/market_data/YYYYMMDD/H/l2Book/BTC.lz4 (requester pays),
                       JSONL, one snapshot per line, ~5.4 s cadence, 20 levels per side, `n` = order count.
  * trades             local node_fills_by_block parquet (trades_v2 layout): `side` = taker side,
                       oid0 = taker oid, oid1 = maker oid, block_number, time_ns.
  * mark/oracle        local asset_ctxs parquet (one snapshot per minute).
  * funding            local funding_events parquet; reference price = oracle snapshot <= settlement with
                       age <= 300 s (same rule as trilevel_v1.benchmark.funding_reference).
  * fees               hlhist fee schedule, tier 0, no discounts (same default as the project's replay).

Units used by the engine: price ticks of 0.1 USD (int64), size lots of 1e-5 BTC (int64, szDecimals = 5),
times in ns since epoch (int64), money in USD (float64).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import lz4.frame
import numpy as np
import polars as pl

HOLDOUT_START = dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc)
PX_SCALE = 10            # ticks per USD (MAX_DECIMALS 6 - szDecimals 5 = 1 decimal)
SZ_SCALE = 100_000       # lots per BTC (szDecimals = 5)
LEVELS = 20
NS = 1_000_000_000
ARCHIVE_BUCKET = "hyperliquid-archive"
SCHEMA = "rl-market-1.0"

WT_ROOT = Path(__file__).resolve().parents[3]
MARKET_ROOT = Path(os.environ.get("HLHIST_DATA", WT_ROOT / "data" / "hyperliquid"))
RL_ROOT = Path(os.environ.get("TRILEVEL_RL_DATA", WT_ROOT / "data" / "rl"))
# complete minute series of mark / oracle / ctx funding with modelled gaps (rl/ctx_model.py, 2026-12-07)
# TRILEVEL_CTX_TABLE="" restores the archive-only behaviour of the studies before 2026-12-07 (bit-identical replays)
_CTX_ENV = os.environ.get("TRILEVEL_CTX_TABLE")
CTX_MODEL_TABLE = (None if _CTX_ENV == "" else
                   Path(_CTX_ENV or WT_ROOT / "data" / "results" / "ctx_model" / "ctx_model_v2" / "ctx_minutes.parquet"))


def _utc(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


HOLDOUT_END = dt.datetime(2026, 11, 3, tzinfo=dt.timezone.utc)   # end of the frozen trade / ctx source range


# Holdout boundary of the redesigned pipeline (configs/pipeline_redesign_v1.json, user 2026-12-10: holdout = November
# 2026). Only the stage-3 PPO code passes it explicitly; every earlier study keeps HOLDOUT_START by default.
HOLDOUT_START_PIPELINE = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)


def _guard(start: dt.datetime, end: dt.datetime, allow_holdout: bool = False,
           boundary: dt.datetime | None = None) -> None:
    """allow_holdout: only the final test of frozen policies (rl_window_hpo_v1 `holdout`) builds holdout fragments.
    boundary: holdout start of the calling study (default HOLDOUT_START; the pipeline redesign passes 2026-11-01)."""
    if not start < end:
        raise ValueError("empty range")
    if boundary is not None:
        if boundary not in (HOLDOUT_START, HOLDOUT_START_PIPELINE):
            raise ValueError(f"unknown holdout boundary {boundary}")
        if allow_holdout or end > boundary:
            raise ValueError(f"range end {end} reaches into the holdout (starts {boundary}); refused")
        return
    if allow_holdout:
        if end > HOLDOUT_END:
            raise ValueError(f"range end {end} after the frozen source range ({HOLDOUT_END})")
        return
    if end > HOLDOUT_START:
        raise ValueError(f"range end {end} reaches into the holdout (starts {HOLDOUT_START}); refused")


def _hours(start: dt.datetime, end: dt.datetime):
    t = start.replace(minute=0, second=0, microsecond=0)
    while t < end:
        yield t
        t += dt.timedelta(hours=1)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------- download
def download_l2book(start: dt.datetime, end: dt.datetime, coin: str = "BTC") -> dict:
    """Fetch hourly l2Book files for [start, end). Existing files with matching size are kept."""
    import boto3
    _guard(start, end)
    profile = os.environ.get("HLHIST_AWS_PROFILE", "hyperliquid-agent")
    s3 = boto3.Session(profile_name=profile).client("s3")
    out = {"source": f"s3://{ARCHIVE_BUCKET}/market_data/<YYYYMMDD>/<H>/l2Book/{coin}.lz4", "files": [],
           "missing": []}
    for h in _hours(start, end):
        key = f"market_data/{h:%Y%m%d}/{h.hour}/l2Book/{coin}.lz4"
        dst = RL_ROOT / "raw" / "l2book" / f"{h:%Y%m%d}" / f"{h.hour:02d}_{coin}.lz4"
        try:
            head = s3.head_object(Bucket=ARCHIVE_BUCKET, Key=key, RequestPayer="requester")
        except s3.exceptions.ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                out["missing"].append(h.isoformat())
                continue
            raise
        if not (dst.exists() and dst.stat().st_size == head["ContentLength"]):
            body = s3.get_object(Bucket=ARCHIVE_BUCKET, Key=key, RequestPayer="requester")["Body"].read()
            _atomic_write(dst, body)
        out["files"].append({"key": key, "path": str(dst), "size": head["ContentLength"],
                             "etag": head["ETag"].strip('"'),
                             "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    return out


# ------------------------------------------------------------------------------------------- l2Book
def parse_l2book_file(path: Path) -> dict:
    lines = lz4.frame.decompress(path.read_bytes()).decode().splitlines()
    S = len(lines)
    t = np.zeros(S, np.int64)
    arr = {k: np.zeros((S, LEVELS), np.int64) for k in ("bid_px", "bid_sz", "ask_px", "ask_sz")}
    n = {k: np.zeros((S, LEVELS), np.int32) for k in ("bid_n", "ask_n")}
    for i, line in enumerate(lines):
        d = json.loads(line)["raw"]["data"]
        t[i] = int(d["time"]) * 1_000_000
        for side, lv in zip(("bid", "ask"), d["levels"]):
            for j, x in enumerate(lv[:LEVELS]):
                arr[f"{side}_px"][i, j] = round(float(x["px"]) * PX_SCALE)
                arr[f"{side}_sz"][i, j] = round(float(x["sz"]) * SZ_SCALE)
                n[f"{side}_n"][i, j] = int(x["n"])
    return {"snap_t": t, **arr, **n}


def load_l2book(start: dt.datetime, end: dt.datetime, coin: str = "BTC") -> dict:
    parts = []
    for h in _hours(start, end):
        p = RL_ROOT / "raw" / "l2book" / f"{h:%Y%m%d}" / f"{h.hour:02d}_{coin}.lz4"
        if p.exists():
            parts.append(parse_l2book_file(p))
    if not parts:
        raise FileNotFoundError("no l2Book files for range; run `download` first")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    lo, hi = int(start.timestamp() * NS), int(end.timestamp() * NS)
    m = (out["snap_t"] >= lo) & (out["snap_t"] < hi)
    out = {k: v[m] for k, v in out.items()}
    order = np.argsort(out["snap_t"], kind="stable")
    return {k: v[order] for k, v in out.items()}


# ------------------------------------------------------------------------------------------- trades
def order_trades(lf: pl.LazyFrame) -> pl.DataFrame:
    """Deduplicate and order trade rows read in file order (shared by load_trades and execmodel.load_trades_any).

    * rows with a real ``tid`` are deduplicated on it (first occurrence in file order kept);
    * rows without ``tid`` (older ``node_trades``: tid and block_number are empty) are all kept, in file order: a
      missing id is not a duplicate (before 2026-11-24 ``unique(tid)`` collapsed every such row of the range into one);
    * order: (block_number, seq, tid) for identified rows as before; rows without tid keep their file position; then a
      stable time sort (node_fills / node_trades: block order is not time order) keeps that order inside a timestamp.
    """
    df = lf.with_row_index("_ord").collect()
    df = df.filter(pl.col("tid").is_null() | pl.col("tid").is_first_distinct())
    no_tid = pl.col("tid").is_null()
    df = df.sort([pl.col("block_number"), no_tid, pl.when(no_tid).then(pl.col("_ord").cast(pl.Int64))
                  .otherwise(pl.col("seq")), pl.col("tid"), pl.col("_ord")], nulls_last=False, maintain_order=True)
    t = df["time_ns"].to_numpy()
    if len(t) and (np.diff(t) < 0).any():
        df = df[np.argsort(t, kind="stable")]
    return df.drop("_ord")


def load_trades(start: dt.datetime, end: dt.datetime, coin: str = "BTC") -> dict:
    # node_fills_by_block (from 2025-07-27), else node_fills, else node_trades: same layout, chosen per hour file
    root = MARKET_ROOT / coin / "trades_v2"
    files = []
    d = start.date()
    while d <= (end - dt.timedelta(microseconds=1)).date():
        have = {}
        for src in ("node_trades", "node_fills", "node_fills_by_block"):     # later wins
            for p in (root / src / f"date={d.isoformat()}").glob("*.parquet"):
                have[p.stem] = p
        files += [have[k] for k in sorted(have)]
        d += dt.timedelta(days=1)
    if not files:
        raise FileNotFoundError(f"no trade parquet under {root} for range")
    lo, hi = int(start.timestamp() * NS), int(end.timestamp() * NS)
    df = order_trades(pl.scan_parquet(files)
                      .select("time_ns", "block_number", "seq", "px_e8", "sz_e8", "side", "tid", "oid0", "oid1")
                      .filter((pl.col("time_ns") >= lo) & (pl.col("time_ns") < hi)))
    # px_e8 / 1e7 = ticks of 0.1 USD; sz_e8 / 1e3 = lots of 1e-5 BTC. Both must be exact.
    if (df["px_e8"] % 10_000_000 != 0).any() or (df["sz_e8"] % 1_000 != 0).any():
        raise ValueError("trade price/size not representable on the BTC-PERP tick/lot grid")
    if (~df["side"].is_in(["A", "B"])).any():
        raise ValueError("unexpected trade side value")
    return {"tr_t": df["time_ns"].to_numpy(), "tr_block": df["block_number"].to_numpy(),
            "tr_px": (df["px_e8"] // 10_000_000).to_numpy(), "tr_sz": (df["sz_e8"] // 1_000).to_numpy(),
            "tr_side": np.where(df["side"].to_numpy() == "B", 1, -1).astype(np.int8),
            "tr_tid": df["tid"].fill_null(-1).to_numpy(), "tr_taker_oid": df["oid0"].fill_null(-1).to_numpy(),
            "tr_maker_oid": df["oid1"].fill_null(-1).to_numpy()}


# ------------------------------------------------------------------------------ mark, oracle, funding
def load_ctx(start: dt.datetime, end: dt.datetime, coin: str = "BTC",
             fund_start: dt.datetime | None = None) -> tuple[dict, dict]:
    """fund_start: funding settlements only after this time (default: start). Continuous evaluation fragments start
    one hour before their segment for the book; settlements before the segment cannot touch its flat account."""
    files, d = [], (start - dt.timedelta(days=1)).date()
    while d <= end.date():
        p = MARKET_ROOT / coin / "oracle" / f"asset_ctxs_{d:%Y%m%d}.parquet"
        if p.exists():
            files.append(p)
        d += dt.timedelta(days=1)
    lo, hi = int(start.timestamp() * NS), int(end.timestamp() * NS)
    ctx = (pl.scan_parquet(files).select("time", "mark_px", "oracle_px", "funding")
           .with_columns(pl.col("time").dt.epoch("ns").alias("t"))
           .sort("t").collect())
    if CTX_MODEL_TABLE is not None and CTX_MODEL_TABLE.exists():
        # user rule 2026-12-06: gaps are modelled, never dropped. Archive snapshots stay bit-identical; every minute
        # without one gets the ctx_model_v2 prediction (rl/ctx_model.py) at hh:mm:00.
        mod = (pl.scan_parquet(CTX_MODEL_TABLE).filter(pl.col("modelled"))
               .select(pl.col("t").dt.epoch("ns").alias("t"), "mark_px", "oracle_px", "funding")
               .filter((pl.col("t") >= lo - 86400 * NS) & (pl.col("t") <= hi)).collect())
        ctx = (pl.concat([ctx.select("t", "mark_px", "oracle_px", "funding"), mod], how="vertical_relaxed")
               .unique("t", keep="first").sort("t"))
    # the last snapshot at or before the range start seeds the initial mark
    first = ctx.filter(pl.col("t") <= lo).tail(1)
    inside = ctx.filter((pl.col("t") > lo) & (pl.col("t") < hi))
    c = pl.concat([first, inside])
    if c.is_empty() or c["mark_px"].null_count() or c["oracle_px"].null_count():
        raise ValueError("missing mark/oracle snapshots for range")
    mk = {"mk_t": c["t"].to_numpy(), "mark_px": c["mark_px"].to_numpy(), "oracle_px": c["oracle_px"].to_numpy(),
          "ctx_funding": c["funding"].to_numpy()}
    flo = lo if fund_start is None else int(fund_start.timestamp() * NS)
    fe = (pl.read_parquet(MARKET_ROOT / coin / "funding_events" / "funding_events.parquet")
          .select((pl.col("time") * 1_000_000).alias("t"), pl.col("funding_rate_f64").alias("rate"))
          .filter((pl.col("t") > flo) & (pl.col("t") < hi)).sort("t"))
    ref = fe.join_asof(ctx.select("t", pl.col("oracle_px").alias("ref_px"), pl.col("t").alias("ref_t")),
                       on="t", strategy="backward")
    ref = ref.with_columns(((pl.col("t") - pl.col("ref_t")) / NS).alias("age_s"))
    if (ref["ref_px"].is_null() | (ref["age_s"] > 300.0)).any():
        raise ValueError("funding settlement without an oracle snapshot within 300 s")
    fund = {"fund_t": ref["t"].to_numpy(), "fund_rate": ref["rate"].to_numpy(),
            "fund_ref_px": ref["ref_px"].to_numpy()}
    return mk, fund


def fee_rates(start: dt.datetime, end: dt.datetime, on_uncertain: str = "raise") -> dict:
    """on_uncertain="max": inside an uncertain schedule boundary the higher of the two rates (adverse)."""
    from hlhist.fees import AccountState, FeeResolver
    fr = FeeResolver()
    rates = {}
    for role in ("taker", "maker"):
        a = fr.rate(start.isoformat(), role, AccountState(), on_uncertain=on_uncertain)
        b = fr.rate((end - dt.timedelta(seconds=1)).isoformat(), role, AccountState(), on_uncertain=on_uncertain)
        if a.version != b.version or a.rate != b.rate:
            raise ValueError("fee schedule changes inside the fragment; split the range")
        rates[role] = (a.rate, a.version)
    return {"taker_rate": rates["taker"][0], "maker_rate": rates["maker"][0], "fee_version": rates["taker"][1]}


# --------------------------------------------------------------------------------------------- build
def build_fragment(start: dt.datetime, end: dt.datetime, name: str, coin: str = "BTC", daily: bool = False,
                   allow_holdout: bool = False, fund_start: dt.datetime | None = None,
                   seed_book_days: int = 0, boundary: dt.datetime | None = None,
                   fee_uncertain: str = "raise") -> Path:
    """daily=True reads the parsed daily snapshot arrays of `trilevel_v1.rl.history` (same parser) instead of
    re-parsing the hourly files. seed_book_days > 0 (continuous evaluation fragments): when the range starts inside an
    S3 archive gap, the last snapshot of the up to `seed_book_days` previous days is prepended as the initial book (the
    execution model treats it by its age: trade-based estimate, no depth beyond the best level)."""
    _guard(start, end, allow_holdout, boundary)
    if daily:
        from . import history
        book = history.load_snapshots(start, end)
        if seed_book_days and (not book or book["snap_t"][0] > int(start.timestamp() * NS)):
            for k in range(1, seed_book_days + 1):
                prev = history.load_snapshots(start - dt.timedelta(days=k), start - dt.timedelta(days=k - 1))
                if prev and len(prev["snap_t"]):          # a day file without snapshots in the window: look further back
                    last = {kk: v[-1:] for kk, v in prev.items()}
                    book = last if not book else {kk: np.concatenate([last[kk], book[kk]]) for kk in book}
                    break
        if not book:
            raise FileNotFoundError("no parsed daily snapshots for range")
    else:
        book = load_l2book(start, end, coin)
    tr = load_trades(start, end, coin)
    seed_t = int(book["snap_t"][0])
    if seed_t < int(start.timestamp() * NS):
        # seeded book older than the range: the engine positions at that snapshot and needs a mark at or before it,
        # so mark / oracle start at the seeded snapshot; funding settlements still only from the range start
        mk, fund = load_ctx(dt.datetime.fromtimestamp(seed_t / NS, dt.timezone.utc), end, coin,
                            fund_start=fund_start or start)
    else:
        mk, fund = load_ctx(start, end, coin, fund_start=fund_start)
    fees = fee_rates(start, end, fee_uncertain)
    out = RL_ROOT / "fragments" / name
    out.mkdir(parents=True, exist_ok=True)
    arrays = {**book, **tr, **mk, **fund}
    from hlhist.array_cache import write_npz
    if not write_npz(out / "market.npz", arrays):
        raise OSError("market.npz not written")
    gaps = np.diff(book["snap_t"]) / NS
    meta = {"schema": SCHEMA, "coin": coin, "start": start.isoformat(), "end": end.isoformat(),
            "px_scale": PX_SCALE, "sz_scale": SZ_SCALE, "levels": LEVELS,
            "sz_decimals": 5, "max_leverage": 40, "maintenance_margin_rate": 1.0 / (2 * 40),
            "min_order_notional_usd": 10.0, **fees,
            "contract_source": "api.hyperliquid.xyz/info meta, fetched 2026-11-23 (BTC szDecimals 5, maxLeverage 40,"
                               " marginTableId 56: 40x below 150M USD); historical versions not verified",
            "counts": {"snapshots": int(len(book["snap_t"])), "trades": int(len(tr["tr_t"])),
                       "ctx": int(len(mk["mk_t"])), "funding": int(len(fund["fund_t"]))},
            "snapshot_gap_s": ({"median": float(np.median(gaps)), "max": float(gaps.max()),
                                "n_gt_30s": int((gaps > 30).sum())} if gaps.size else
                               {"median": None, "max": None, "n_gt_30s": 0, "note": "one snapshot (seeded book)"}),
            "sha256": hashlib.sha256((out / "market.npz").read_bytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


BOOK_KEYS = ("bid_px", "bid_sz", "ask_px", "ask_sz", "bid_n", "ask_n")


def load_fragment(name: str, book: bool = True) -> tuple[dict, dict]:
    """book=False (hlsim exec_model "curve", no order book): the level arrays are not decompressed; snap_t keeps
    only its first and last time (they bound the episode starts) with empty levels of the same width."""
    d = RL_ROOT / "fragments" / name
    with np.load(d / "market.npz") as z:
        arrays = {k: z[k] for k in z.files if book or k not in BOOK_KEYS}
    if not book:
        st = arrays["snap_t"]
        arrays["snap_t"] = np.ascontiguousarray(st[[0, -1]])
        lv = json.loads((d / "meta.json").read_text(encoding="utf-8"))["levels"]
        for k in BOOK_KEYS[:4]:
            arrays[k] = np.zeros((2, lv), np.int64)
    return arrays, json.loads((d / "meta.json").read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("download", "build"):
        p = sub.add_parser(c)
        p.add_argument("--start", required=True)
        p.add_argument("--end", required=True)
        p.add_argument("--name")
        p.add_argument("--daily", action="store_true")
    a = ap.parse_args(argv)
    s, e = _utc(a.start), _utc(a.end)
    if a.cmd == "download":
        res = download_l2book(s, e)
        man = RL_ROOT / "raw" / "l2book" / f"manifest_{s:%Y%m%dT%H}_{e:%Y%m%dT%H}.json"
        _atomic_write(man, json.dumps(res, indent=1).encode())
        print(f"files {len(res['files'])} missing {len(res['missing'])} -> {man}")
    else:
        print(build_fragment(s, e, a.name or f"{s:%Y%m%dT%H%M}_{e:%Y%m%dT%H%M}", daily=a.daily))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
