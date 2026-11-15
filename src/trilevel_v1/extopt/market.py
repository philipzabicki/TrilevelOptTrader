"""Development-only market reader for the external optimiser (Polars/NumPy).

The historical DevGrid reads the whole frozen market before slicing. This adapter keeps its
calendar/sub-grid API, but filters bars, funding and snapshots before materialisation. The
result must match the existing calibration data hash, including funding reference prices.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from . import common as C


def load_development(cfg):
    from hlhist import bars as barsmod
    from .. import base_features as bf, base_pipeline as bp
    from ..market import Market
    p = cfg["periods"]
    start = datetime.fromisoformat(p["history_start"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(p["holdout_start"].replace("Z", "+00:00"))
    bc = bf.load_config()
    root = bp.bar_root(bc)
    # Name only the day partitions intersecting development (no holdout partition).
    days = []
    d = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while d < end:
        days.append(d)
        d += timedelta(days=1)
    columns = ["minute_start", "status", "quality", "open", "high", "low", "close",
               "volume_btc", "taker_buy_volume_btc", "trade_count"]
    files = [str(root / f"date={d:%Y-%m-%d}" / "part-0.parquet") for d in days]
    b = (pl.scan_parquet(files, schema=barsmod.BAR_SCHEMA, hive_partitioning=False)
         .select(columns).filter((pl.col("minute_start") >= start) & (pl.col("minute_start") < end))
         .sort("minute_start").collect())
    lo, hi = int(start.timestamp() * 1e9), int(end.timestamp() * 1e9)
    f = (pl.scan_parquet(C.ROOT / bc["input"]["funding_file"])
         .select("time", "funding_rate_f64")
         .filter((pl.col("time") >= lo // 1_000_000) & (pl.col("time") < hi // 1_000_000))
         .sort("time").collect())
    od = C.ROOT / bc["input"]["oracle_dir"]
    of = [od / f"asset_ctxs_{d:%Y%m%d}.parquet" for d in [days[0] - timedelta(days=1), *days]]
    of = [str(v) for v in of if v.exists()]
    if of:
        o = (pl.scan_parquet(of).select("time", "oracle_px")
             .filter((pl.col("time") >= start - timedelta(seconds=300)) & (pl.col("time") < end))
             .drop_nulls().sort("time", maintain_order=True).collect())
        ot = o["time"].dt.epoch("ns").to_numpy()
        op = o["oracle_px"].cast(pl.Float64).to_numpy()
        # Sorting ties cannot change the reference if repeated snapshots agree.
        if np.any((np.diff(ot) == 0) & (np.diff(op) != 0)):
            raise RuntimeError("conflicting oracle snapshots at the same timestamp")
    else:
        ot, op = np.empty(0, np.int64), np.empty(0)
    ts = b["minute_start"].dt.epoch("ns").to_numpy()
    valid = b.select(((pl.col("status") == "trades") & (pl.col("quality") == "valid"))
                     .fill_null(False)).to_series().to_numpy()
    arr = {n: b[n].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
           for n in columns[3:]}
    st = f["time"].to_numpy().astype(np.int64) * 1_000_000
    j = np.searchsorted(ot, st, side="right") - 1
    snap_t, snap_px = np.r_[ot, 0][np.where(j >= 0, j, len(ot))], np.r_[op, np.nan][np.where(j >= 0, j, len(op))]
    use_o = (j >= 0) & (st - snap_t <= 300_000_000_000)
    ends, closes = ts[valid] + C.NS_MIN, arr["close"][valid]
    k = np.searchsorted(ends, st, side="right") - 1
    ix = np.where(k >= 0, k, len(ends))
    proxy, age = np.r_[closes, np.nan][ix], (st - np.r_[ends, 0][ix]) / 1e9
    return Market(t_ns=ts, valid=valid, **arr, settle_ns=st,
                  rate=f["funding_rate_f64"].to_numpy().astype(np.float64),
                  ref_px=np.where(use_o, snap_px, proxy),
                  ref_src=np.where(use_o, 0, np.where(k >= 0, 1, 2)).astype(np.int8),
                  ref_after_gap=(~use_o) & (k >= 0) & (age > 60.0),
                  meta={"bar_version": root.name, "range": [start.isoformat(), end.isoformat()],
                        "loader": "extopt.market Polars selective development", "oracle_max_age_s": 300.0})


class DevGrid:
    def __init__(self, cfg):
        from .. import oracle_common as oc, oracle_budget as ob
        from ..market import horizon
        from ..students.teacher import CAL_DATA_HASH
        t0 = time.perf_counter()
        self.m = load_development(cfg)
        if oc.data_hash(self.m) != CAL_DATA_HASH:
            raise RuntimeError("selective market differs from the existing calibration hash")
        self.hz = horizon(self.m)
        self.g = ob.prepare(self.hz, terminal="mtm_v2")
        self.t_ns = self.m.t_ns
        self.minutes = (self.t_ns // C.NS_MIN).astype(np.int64)
        self.n = len(self.m)
        self.history_ns = int(self.t_ns[0])
        self.holdout_ns = int(self.t_ns[-1]) + C.NS_MIN
        self.warm = int(cfg["periods"]["warmup_minutes"])
        self.dev_ns = self.history_ns + self.warm * C.NS_MIN
        expected = int(np.datetime64(cfg["periods"]["holdout_start"].replace("Z", ""), "ns").astype(np.int64))
        if self.holdout_ns != expected:
            raise RuntimeError("development market end differs from the calendar")
        self.seconds = time.perf_counter() - t0

    def row(self, ns):
        r, remainder = divmod(int(ns) - self.history_ns, C.NS_MIN)
        if remainder or not 0 <= r <= self.n:
            raise ValueError("timestamp outside the development minute grid")
        return int(r)

    def sub(self, a, b):
        from ..market import horizon
        from ..oracle_budget import prepare
        hz = horizon(self.m.slice(a, b))
        return hz, prepare(hz, terminal="mtm_v2")
