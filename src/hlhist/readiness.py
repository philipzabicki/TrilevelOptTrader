"""Data/cost checks behind reports/hyperliquid_v1_1x_readiness.md (manifests/readiness_checks.json).

  funding_units     fundingHistory records vs the documented formula per era (8h vs hourly units)
  oracle            asset_ctxs coverage at funding settlements in the V1 range: snapshot age,
                    missing prices beyond tolerance, 1-minute oracle move as a sensitivity bound
  fees              schedule versions and uncertainty windows overlapping the V1 range and the cost
                    range of the May 2025 boundary
  features          warm-up / exclusions for example feature windows on the promoted bars"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config
from .fees import FeeResolver
from .io import atomic_write_json

log = logging.getLogger(__name__)

V1_START = pd.Timestamp("2025-03-22T10:48Z")


def funding_units() -> dict:
    f = pd.read_parquet(config.btc_dir() / "funding_events" / "funding_events.parquet").sort_values("time")
    p, r = f.premium_f64, f.funding_rate_f64
    eight = f.time_utc < pd.Timestamp("2023-06-08T00:30Z", tz="UTC")
    full_03 = p + np.clip(0.0001 - p, -0.0003, 0.0003)
    full_05 = p + np.clip(0.0001 - p, -0.0005, 0.0005)
    v1 = f.time_utc >= V1_START
    out = {
        "8h_era_records": int(eight.sum()),
        "8h_era_match_full_8h_formula_clamp_0.03pct": float(((r - full_03).abs() < 1e-9)[eight].mean()),
        "8h_era_match_formula_divided_by_8": float(((r - full_03 / 8).abs() < 1e-9)[eight].mean()),
        "hourly_era_records": int((~eight).sum()),
        "hourly_era_match_formula_div8_clamp_0.05pct": float(((r - full_05 / 8).abs() < 1e-9)[~eight].mean()),
        "v1_records": int(v1.sum()),
        "v1_match_formula_div8_clamp_0.05pct": float(((r - full_05 / 8).abs() < 1e-9)[v1].mean()),
        "v1_interval_hours_counts": (f[v1].time.diff() / 3.6e6).round(3).value_counts().head(8).to_dict(),
        "interpretation": "8h-era records equal the full 8h formula (premium + clamp(0.01% - premium, +-0.03%)) and are "
                          "not divided by 8 -> each is the rate of one 8h settlement; hourly-era records equal the 8h "
                          "formula / 8. Units confirmed by formula match on the records themselves; no user payment "
                          "record was available to confirm the paid amount.",
    }
    mism = f[~eight & ((r - full_05 / 8).abs() >= 1e-9)]
    out["hourly_era_formula_mismatch_range"] = [str(mism.time_utc.min()), str(mism.time_utc.max())] if len(mism) else None
    return out


def _oracle_frame(start: pd.Timestamp) -> pd.DataFrame:
    files = sorted((config.btc_dir() / "oracle").glob("asset_ctxs_*.parquet"))
    files = [p for p in files if pd.Timestamp(p.stem.split("_")[-1], tz="UTC") >= start.floor("D") - pd.Timedelta(days=1)]
    return pd.concat([pd.read_parquet(p, columns=["time", "oracle_px", "mark_px"]) for p in files], ignore_index=True)


def oracle_checks(tolerance=pd.Timedelta(minutes=5)) -> dict:
    from trilevel_v1.costs import oracle_at
    o = _oracle_frame(V1_START).sort_values("time")
    f = pd.read_parquet(config.btc_dir() / "funding_events" / "funding_events.parquet")
    f = f[f.time_utc >= V1_START].sort_values("time")
    st = f["time"].values.astype("int64") * 1_000_000
    px = oracle_at(o, st, tolerance)
    days = pd.date_range(V1_START.floor("D"), pd.Timestamp(o.time.max()).floor("D"), freq="D")
    have = set(pd.to_datetime(o.time).dt.floor("D"))
    missing_days = [str(d.date()) for d in days if d not in have]
    # sensitivity: oracle move between consecutive snapshots around settlements (not a measured error)
    ot = pd.DatetimeIndex(o.time).as_unit("ns").asi8
    i = np.searchsorted(ot, st, side="right") - 1
    ok = (i >= 0) & (i + 1 < len(ot))
    ok &= (ot[np.clip(i + 1, 0, len(ot) - 1)] - ot[np.clip(i, 0, None)]) <= 61_000_000_000  # adjacent snapshots only
    rel =np.abs(o.oracle_px.values[np.clip(i + 1, 0, len(ot) - 1)] / o.oracle_px.values[np.clip(i, 0, None)] - 1)[ok]
    no_price = px.price_status.eq("no_price")
    return {
        "range": [str(V1_START), str(o.time.max())],
        "snapshots": int(len(o)),
        "snapshot_spacing_s_counts": (pd.Series(ot).diff() / 1e9).round(0).value_counts().head(5).to_dict(),
        "missing_days": missing_days,
        "settlements": int(len(f)),
        "settlements_no_price_at_tolerance": int(no_price.sum()),
        "no_price_settlements": [str(pd.Timestamp(x, tz="UTC")) for x in st[no_price.values][:50]],
        "tolerance_s": tolerance.total_seconds(),
        "snapshot_age_s_quantiles": {q: float(px.oracle_age_s[~no_price].quantile(q)) for q in (0.5, 0.99, 1.0)},
        "next_snapshot_rel_move_quantiles": {q: float(np.quantile(rel, q)) for q in (0.5, 0.99, 0.999, 1.0)},
        "note": "payment uses the newest snapshot <= settlement; the next-snapshot move bounds how much the price "
                "could differ within one snapshot interval (sensitivity, not an empirically measured error)",
    }


def fee_checks() -> dict:
    fr = FeeResolver()
    out = {"versions_in_v1_range": [], "uncertain_windows_in_v1_range": []}
    for v in fr.versions:
        hi = pd.Timestamp(v["effective_to"]) if v["effective_to"] else None
        if hi is None or hi > V1_START:
            out["versions_in_v1_range"].append({k: v.get(k) for k in ("id", "effective_from", "effective_to",
                                                                         "date_confirmation")})
            for key in ("effective_from_uncertainty", "effective_to_uncertainty"):
                w = v.get(key)
                if w and pd.Timestamp(w[1]) > V1_START and w not in out["uncertain_windows_in_v1_range"]:
                    out["uncertain_windows_in_v1_range"].append(w)
    ts = "2025-05-05T03:30Z"
    out["may_2025_base_taker_candidates"] = {s: fr.rate(ts, "taker", on_uncertain=s).rate for s in ("earlier", "later")}
    out["may_2025_base_maker_candidates"] = {s: fr.rate(ts, "maker", on_uncertain=s).rate for s in ("earlier", "later")}
    out["round_trip_taker_cost_per_1_notional"] = {s: 2 * r for s, r in out["may_2025_base_taker_candidates"].items()}
    return out


def feature_checks() -> dict:
    from trilevel_v1 import features
    from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
    b = load_bars_pandas(start=str(V1_START))
    if "quality" not in b:
        return {"error": "promoted bars have no quality column (v2 not promoted)"}
    rep = features.warmup_report(b, {"ret_1m": 2, "ret_15m": 16, "ret_60m": 61, "vol_240m": 241, "ret_1d": 1441})
    gs = features.gap_segments(b)
    rep["gap_segments"] = int(len(gs))
    rep["gap_segment_minutes_quantiles"] = gs.minutes.quantile([0.5, 0.9, 1.0]).to_dict() if len(gs) else {}
    rep["largest_gap_segments"] = gs.sort_values("minutes", ascending=False).head(10).astype(str).to_dict("records")
    return rep


def real_data_smoke(start: str = "2025-10-06", end: str = "2025-10-13") -> dict:
    """Integration run of the V1 harness on real promoted bars, funding and oracle for one week with a
    fixed, meaningless target (+1x / -1x alternating every 6h). Checks plumbing only: not a result."""
    from trilevel_v1 import sim
    from trilevel_v1.config import V1Config
    from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
    b = load_bars_pandas(start, end)
    tgt = pd.Series(np.where((np.arange(len(b)) // 360) % 2 == 0, 1.0, -1.0), index=b.index)
    f = pd.read_parquet(config.btc_dir() / "funding_events" / "funding_events.parquet")
    f = f[(f.time_utc >= pd.Timestamp(start, tz="UTC")) & (f.time_utc < pd.Timestamp(end, tz="UTC"))]
    o = _oracle_frame(pd.Timestamp(start, tz="UTC"))
    r = sim.simulate(b, tgt, V1Config(), f, o, equity0=10_000.0, slippage_bps=2.0)
    s = {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in r.summary.items()}
    s.update(range=[start, end], minutes=int(len(b)), fee_status_counts=r.fills.fee_status.value_counts().to_dict()
             if len(r.fills) else {}, funding_status_counts=r.funding.status.value_counts().to_dict() if len(r.funding) else {},
             bars_quality_counts=b.quality.value_counts().to_dict(),
             note="fixed alternating target, integration check only; not an investment result")
    return s


def run() -> int:
    res = {"funding_units": funding_units(), "oracle": oracle_checks(), "fees": fee_checks()}
    for name, fn in (("features", feature_checks), ("real_data_smoke", real_data_smoke)):
        try:
            res[name] = fn()
        except Exception as e:
            res[name] = {"error": repr(e)[:300]}
    atomic_write_json(res, config.manifests_dir() / "readiness_checks.json")
    log.info("readiness checks: %s", json.dumps({k: list(v)[:5] for k, v in res.items()}))
    return 0
