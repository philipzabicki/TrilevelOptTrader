"""Audit of the trade-deduplication fix (2026-11-24): before the fix ``unique(tid)`` collapsed every trade without an id
(older ``node_trades``) of a range into one row.

    python -m trilevel_v1.rl.dedup_audit fragments      # stored fragments vs the fixed loader (counts, empty minutes)
    python -m trilevel_v1.rl.dedup_audit calibration    # trades read by the execution-model calibration days, old vs new
    python -m trilevel_v1.rl.dedup_audit rebuild         # rebuild the fragments whose trades changed

Writes reports/rl_trades_dedup/{fragments,calibration,rebuild}.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata

OUT = Path("reports/rl_trades_dedup")
NS = rldata.NS
NS_MIN = 60 * NS


def _old_order(lf: pl.LazyFrame) -> pl.DataFrame:
    """The rule before the fix (kept here only to measure what changed)."""
    df = lf.unique(subset=["tid"], keep="first", maintain_order=True).sort(["block_number", "seq", "tid"]).collect()
    t = df["time_ns"].to_numpy()
    if len(t) and (np.diff(t) < 0).any():
        df = df[np.argsort(t, kind="stable")]
    return df


def _files(start: dt.datetime, end: dt.datetime) -> tuple[list[Path], dict]:
    root = rldata.MARKET_ROOT / "BTC" / "trades_v2"
    files, used = [], {"node_trades": 0, "node_fills": 0, "node_fills_by_block": 0}
    d = start.date()
    while d <= (end - dt.timedelta(microseconds=1)).date():
        have = {}
        for src in ("node_trades", "node_fills", "node_fills_by_block"):
            for p in (root / src / f"date={d.isoformat()}").glob("*.parquet"):
                have[p.stem] = (src, p)
        for k in sorted(have):
            used[have[k][0]] += 1
            files.append(have[k][1])
        d += dt.timedelta(days=1)
    return files, used


def _empty_minutes(t: np.ndarray, lo: int, hi: int) -> int:
    n = (hi - lo) // NS_MIN
    m = np.unique((t - lo) // NS_MIN)
    return int(n - m.size)


def fragments() -> dict:
    rows = []
    for d in sorted((rldata.RL_ROOT / "fragments").iterdir()):
        mp = d / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("schema") != rldata.SCHEMA or "tardis" in d.name:
            continue
        s, e = rldata._utc(meta["start"]), rldata._utc(meta["end"])
        lo, hi = int(s.timestamp() * NS), int(e.timestamp() * NS)
        with np.load(d / "market.npz") as z:
            old_t, old_px, old_sz = z["tr_t"], z["tr_px"], z["tr_sz"]
        new = rldata.load_trades(s, e)
        _, used = _files(s, e)
        same = (old_t.size == new["tr_t"].size and np.array_equal(old_t, new["tr_t"])
                and np.array_equal(old_px, new["tr_px"]) and np.array_equal(old_sz, new["tr_sz"]))
        rows.append({"fragment": d.name, "start": meta["start"], "end": meta["end"], "hour_files": used,
                     "trades_before": int(old_t.size), "trades_after": int(new["tr_t"].size),
                     "empty_minutes_before": _empty_minutes(old_t, lo, hi),
                     "empty_minutes_after": _empty_minutes(new["tr_t"], lo, hi),
                     "minutes": int((hi - lo) // NS_MIN), "identical": bool(same)})
        print(json.dumps(rows[-1]), flush=True)
    res = {"rows": rows, "changed": [r["fragment"] for r in rows if not r["identical"]]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fragments.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def calibration() -> dict:
    """Trades the execution-model study read per day (execmodel.day_inputs: the day plus a 1200 s pad)."""
    cfg = json.loads(Path("configs/rl_exec_model_v1.json").read_text(encoding="utf-8"))
    days = sorted(set(cfg["bbo_days"]["calibration"]) | set(cfg["bbo_days"]["control"]))
    rows = []
    for ds in days:
        day = dt.date.fromisoformat(ds)
        s = dt.datetime.combine(day, dt.time(), dt.timezone.utc) - dt.timedelta(seconds=1200)
        e = dt.datetime.combine(day, dt.time(), dt.timezone.utc) + dt.timedelta(days=1)
        files, used = _files(s, e)
        lo, hi = int(s.timestamp() * NS), int(e.timestamp() * NS)
        lf = (pl.scan_parquet(files).select("time_ns", "block_number", "seq", "tid", "px_e8", "sz_e8", "side")
              .filter((pl.col("time_ns") >= lo) & (pl.col("time_ns") < hi)))
        a, b = _old_order(lf), rldata.order_trades(lf)
        rows.append({"day": ds, "hour_files": used, "trades_old": a.height, "trades_new": b.height,
                     "identical": bool(a.height == b.height and a.equals(b))})
        print(json.dumps(rows[-1]), flush=True)
    res = {"rows": rows, "all_identical": all(r["identical"] for r in rows),
           "note": "calibration and control days of configs/rl_exec_model_v1.json read trades through "
                   "execmodel.load_trades_any; identical = same rows in the same order before and after the fix"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def rebuild() -> dict:
    fr = json.loads((OUT / "fragments.json").read_text(encoding="utf-8"))
    out = []
    for r in fr["rows"]:
        if r["identical"]:
            continue
        d = rldata.RL_ROOT / "fragments" / r["fragment"]
        old = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        p = rldata.build_fragment(rldata._utc(r["start"]), rldata._utc(r["end"]), r["fragment"], daily=True)
        new = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        out.append({"fragment": r["fragment"], "sha256_before": old["sha256"], "sha256_after": new["sha256"],
                    "counts_before": old["counts"], "counts_after": new["counts"]})
        print(json.dumps(out[-1]), flush=True)
    (OUT / "rebuild.json").write_text(json.dumps({"rebuilt": out}, indent=1), encoding="utf-8")
    return {"rebuilt": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.dedup_audit")
    ap.add_argument("cmd", choices=["fragments", "calibration", "rebuild"])
    a = ap.parse_args(argv)
    {"fragments": fragments, "calibration": calibration, "rebuild": rebuild}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
