"""Oracle market of the redesigned pipeline (configs/pipeline_redesign_v1.json, user decisions 2026-12-06/07).

The Oracle runs after the gap stage: candles = the repaired 1m view (MC repair v2, range 2026-12-01), every minute
valid (repaired minutes are normal candles); funding settlements from the funding events, each with the oracle price
of the completed ctx series (archive snapshot or ctx_model_v2 prediction) at or before the settlement (age <= 60 s by
construction). The range is [data start, holdout start): the Oracle never sees the holdout.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import polars as pl

from . import common as C

UTC = timezone.utc
PIPELINE = C.ROOT / "configs" / "pipeline_redesign_v1.json"
COLUMNS = ("open", "high", "low", "close", "volume_btc", "taker_buy_volume_btc", "trade_count")


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def pipeline() -> dict:
    return C.jread(PIPELINE)


def load(end: str | None = None):
    """Market of [data start, end) (default: the holdout start)."""
    from .. import repair_mc2r
    from ..base_features import load_config as base_cfg
    from ..market import Market
    from ..rl import ctx_model
    pc = pipeline()
    start = _utc(pc["data"]["range"][0])
    end_dt = _utc(end or pc["calendar"]["holdout"]["start"])
    if end_dt > _utc(pc["calendar"]["holdout"]["start"]):
        raise RuntimeError("the Oracle market never reaches into the holdout")
    rcfg = repair_mc2r.load_config(C.ROOT / pc["data"]["candle_repair"]["config"])
    view, rman = repair_mc2r.load_view(rcfg, end=end_dt.isoformat())
    view = view.filter(pl.col("minute_start") >= start)
    ts = view["minute_start"].dt.epoch("ns").to_numpy()
    arr = {n: view[n].cast(pl.Float64).to_numpy().copy() for n in COLUMNS}
    if any(np.isnan(a).any() for a in arr.values()):
        raise RuntimeError("NaN in the repaired candles")
    bc = base_cfg()
    lo, hi = int(start.timestamp() * 1e9), int(end_dt.timestamp() * 1e9)
    f = (pl.scan_parquet(C.ROOT / bc["input"]["funding_file"]).select("time", "funding_rate_f64")
         .filter((pl.col("time") >= lo // 1_000_000) & (pl.col("time") < hi // 1_000_000)).sort("time").collect())
    st = f["time"].to_numpy().astype(np.int64) * 1_000_000
    ctx = (pl.scan_parquet(ctx_model.OUT / "ctx_minutes.parquet")
           .select(pl.col("t").dt.epoch("ns").alias("t"), "oracle_px", "modelled")
           .filter((pl.col("t") >= lo - 3600 * 10**9) & (pl.col("t") < hi)).sort("t").collect())
    ct, cp, cm = ctx["t"].to_numpy(), ctx["oracle_px"].to_numpy(), ctx["modelled"].to_numpy()
    j = np.searchsorted(ct, st, side="right") - 1
    if (j < 0).any() or ((st - ct[np.maximum(j, 0)]) > 60 * 10**9).any():
        raise RuntimeError("funding settlement without a ctx oracle price within 60 s")
    ref_px = cp[j]
    meta = {"loader": "extopt.market5 (repaired candles + completed ctx oracle)", "range": [start.isoformat(),
            end_dt.isoformat()], "repair_version": rman["version"], "repair_view_sha256": rman["view_sha256"],
            "ctx_model": ctx_model.VERSION, "settlements": int(len(st)),
            "settlements_with_modelled_oracle": int(cm[j].sum()),
            "ref_src_note": "ref_src 0 = oracle price of the completed ctx series (archive snapshot or ctx_model_v2)"}
    return Market(t_ns=ts, valid=np.ones(len(ts), bool), **arr, settle_ns=st,
                  rate=f["funding_rate_f64"].to_numpy().astype(np.float64), ref_px=ref_px,
                  ref_src=np.zeros(len(st), np.int8), ref_after_gap=np.zeros(len(st), bool), meta=meta)


class Grid:
    """The DevGrid interface of the v4 study on the redesigned market (no frozen calibration hash)."""

    def __init__(self, end: str | None = None):
        from .. import oracle_budget as ob, oracle_common as oc
        from ..market import horizon
        t0 = time.perf_counter()
        pc = pipeline()
        self.m = load(end)
        self.data_hash = oc.data_hash(self.m)
        self.hz = horizon(self.m)
        self.g = ob.prepare(self.hz, terminal="mtm_v2")
        self.t_ns = self.m.t_ns
        self.minutes = (self.t_ns // C.NS_MIN).astype(np.int64)
        self.n = len(self.m)
        self.history_ns = int(self.t_ns[0])
        self.holdout_ns = int(self.t_ns[-1]) + C.NS_MIN
        self.warm = int(pc["calendar"]["warmup"]["minutes"])
        self.dev_ns = self.history_ns + self.warm * C.NS_MIN
        if self.dev_ns != int(_utc(pc["calendar"]["warmup"]["usable_from"]).timestamp()) * 10**9:
            raise RuntimeError("warm-up end differs from the pipeline calendar")
        self.seconds = time.perf_counter() - t0

    def row(self, ns):
        r, remainder = divmod(int(ns) - self.history_ns, C.NS_MIN)
        if remainder or not 0 <= r <= self.n:
            raise ValueError("timestamp outside the minute grid")
        return int(r)

    def sub(self, a, b):
        from ..market import horizon
        from ..oracle_budget import prepare
        hz = horizon(self.m.slice(a, b))
        return hz, prepare(hz, terminal="mtm_v2")
