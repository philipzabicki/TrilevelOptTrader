"""L2 depth walk for BTC-PERP taker orders and the depth curve that fills missing depth in the simulator.

    python -m trilevel_v1.rl.execdepth measure            # walks on calibration + validation days (20-level S3 L2)
    python -m trilevel_v1.rl.execdepth fit                # depth curve (central = median, worse = p90) from calibration
    python -m trilevel_v1.rl.execdepth validate           # old vs new engine on validation days with hidden snapshots
    python -m trilevel_v1.rl.execdepth report

Fuller L2: the S3 l2Book snapshots (20 levels per side) while their cadence is ~0.54 s (development until mid-June
2026); a probe uses the last snapshot at most FRESH_S old at the order's arrival (decision hh:mm:00 + 300 ms, every
PROBE_MIN minutes). The holdout (>= 2026-08-01) is never read. Calibration and validation days are split
chronologically before any fit (CAL_DAYS / VAL_DAYS).

Per probe, side and order size (USD notional at the mark -> lots): VWAP of the walk (bp vs the best level and vs the
mid, adverse positive), lots filled within the IOC limit (mark +/- 1 % for ordinary orders and closes, +/- 10 % for
SL / TP) and whether the walk ended on the last recorded level (`truncated`: the 20 levels hold less than the order).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata
from . import history as H

NS = rldata.NS
OUT = Path("reports/rl_exec_depth")
RUN = rldata.RL_ROOT / "runs" / "exec_depth_v1"
CURVE = Path("configs/rl_exec_depth_curve_v1.json")
FRESH_S = 1.0
PROBE_MIN = 5
ARRIVAL_MS = 300
# order sizes (USD notional): dense where the agent trades (100 USDC x up to 40x = 4 000 USD per order; closes, SL / TP
# up to the position, reversals up to ~2x), sparse beyond to estimate the curve and show the data coverage
GRID = [10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1250, 1500, 2000, 2500, 3000,
        3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000, 12500, 15000, 20000, 30000, 50000, 75000, 100000,
        150000, 200000, 300000, 500000, 750000, 1000000, 2000000, 5000000]
CAL_RANGE = ("2025-06-01", "2026-03-01")       # every CAL_STEP-th day
VAL_RANGE = ("2026-03-01", "2026-06-15")       # later development days (not used to fit), every VAL_STEP-th day
CAL_STEP, VAL_STEP = 9, 5
LIMITS = {"ioc": 0.01, "tpsl": 0.10}


def _days(rng, step):
    """Every step-th day with S3 snapshots, without the days that miss mark / oracle for more than 1 h (the
    project's rl.taker.mark_gap_days rule)."""
    from . import taker
    a, b = dt.date.fromisoformat(rng[0]), dt.date.fromisoformat(rng[1])
    gaps = set(taker.mark_gap_days(rng[0], rng[1]))
    out, d = [], a
    while d < b:
        if (H.SNAP_DIR / f"{d:%Y%m%d}.npz").exists() and d.isoformat() not in gaps:
            out.append(d)
        d += dt.timedelta(days=step)
    return out


def cal_days():
    return _days(CAL_RANGE, CAL_STEP)


def val_days():
    return _days(VAL_RANGE, VAL_STEP)


def marks(day: dt.date) -> tuple[np.ndarray, np.ndarray]:
    p = rldata.MARKET_ROOT / "BTC" / "oracle" / f"asset_ctxs_{day:%Y%m%d}.parquet"
    m = pl.read_parquet(p, columns=["time", "mark_px"]).sort("time")
    return m["time"].dt.epoch("ns").to_numpy(), m["mark_px"].to_numpy()


def walk(px: np.ndarray, sz: np.ndarray, lots: np.ndarray, lim: np.ndarray, sign: int):
    """px / sz [N, L] (ticks / lots, 0 = no level), one order of `lots` per row, limit `lim` ticks.
    Returns filled lots within the limit, cost (ticks x lots), truncated (ran out of recorded levels before the limit
    with lots left), lots available on the 20 levels."""
    ok = (px > 0) & (sz > 0)
    inlim = ok & (sign * (px - lim[:, None]) <= 0)
    s = np.where(inlim, sz, 0)
    cum = np.cumsum(s, 1)
    prev = cum - s
    take = np.clip(lots[:, None] - prev, 0, s)
    fill = take.sum(1)
    cost = (take * px).sum(1).astype(np.float64)
    beyond_visible = (ok & ~inlim).any(1)
    total = np.where(ok, sz, 0).sum(1)
    truncated = (fill < lots) & ~beyond_visible
    return fill, cost, truncated, total


def measure_day(day: dt.date) -> pl.DataFrame:
    s0 = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp()) * NS
    snaps = H.load_snapshots(dt.datetime.combine(day, dt.time(), dt.timezone.utc) - dt.timedelta(minutes=5),
                             dt.datetime.combine(day, dt.time(), dt.timezone.utc) + dt.timedelta(days=1))
    if not snaps:
        return pl.DataFrame()
    mt, mp = marks(day)
    t = s0 + np.arange(0, 86400, PROBE_MIN * 60, dtype=np.int64) * NS + ARRIVAL_MS * 1_000_000
    k = np.searchsorted(snaps["snap_t"], t, side="right") - 1
    km = np.searchsorted(mt, t, side="right") - 1
    ok = (k >= 0) & (km >= 0)
    age = np.where(ok, (t - snaps["snap_t"][np.clip(k, 0, None)]) / NS, np.inf)
    ok &= age <= FRESH_S
    t, k, km, age = t[ok], k[ok], km[ok], age[ok]
    mark = mp[km]
    rows = []
    bpx, bsz, apx, asz = (snaps[x][k] for x in ("bid_px", "bid_sz", "ask_px", "ask_sz"))
    mid = (bpx[:, 0] + apx[:, 0]) / 2.0
    for side, sign, px, sz in (("buy", 1, apx, asz), ("sell", -1, bpx, bsz)):
        best = px[:, 0].astype(np.float64)
        for q in GRID:
            lots = np.floor(q / mark * rldata.SZ_SCALE).astype(np.int64)
            for lname, lv in LIMITS.items():
                raw = mark * (1 + sign * lv) * rldata.PX_SCALE
                lim = (np.floor(raw) if sign > 0 else np.ceil(raw)).astype(np.int64)
                fill, cost, trunc, total = walk(px, sz, lots, lim, sign)
                vwap = np.where(fill > 0, cost / np.maximum(fill, 1), np.nan)
                rows.append(pl.DataFrame({
                    "day": [day.isoformat()] * len(t), "t": t, "snapshot_age_s": age, "side": [side] * len(t),
                    "notional_usd": np.full(len(t), float(q)), "limit": [lname] * len(t), "lots": lots,
                    "filled_lots": fill, "filled_frac": fill / np.maximum(lots, 1),
                    "vwap_bp_vs_best": sign * (vwap - best) / best * 1e4,
                    "vwap_bp_vs_mid": sign * (vwap - mid) / mid * 1e4,
                    "spread_bp": (apx[:, 0] - bpx[:, 0]) / mid * 1e4, "truncated": trunc,
                    "book_lots_20": total, "mark": mark}))
    return pl.concat(rows)


def cmd_measure() -> None:
    from hlhist.io import atomic_write_parquet
    RUN.mkdir(parents=True, exist_ok=True)
    for split, days in (("calibration", cal_days()), ("validation", val_days())):
        parts = []
        for d in days:
            df = measure_day(d)
            if df.height:
                parts.append(df.with_columns(pl.lit(split).alias("split")))
            print(split, d, df.height, flush=True)
        atomic_write_parquet(pl.concat(parts), RUN / f"walks_{split}.parquet")


# ---------------------------------------------------------------------------------------------- curve
def marginal_points(px, sz, sign, q_grid):
    """Per probe: marginal distance (bp from the best) of the level holding the q-th USD of cumulative notional;
    NaN where the 20 levels hold less than q."""
    ok = (px > 0) & (sz > 0)
    usd = np.where(ok, px / rldata.PX_SCALE * sz / rldata.SZ_SCALE, 0.0)
    cum = np.cumsum(usd, 1)
    best = px[:, :1].astype(np.float64)
    dist = np.where(ok, sign * (px - best) / best * 1e4, np.nan)
    out = np.full((px.shape[0], len(q_grid)), np.nan)
    for j, q in enumerate(q_grid):
        idx = (cum < q).sum(1)
        has = idx < px.shape[1]
        out[has, j] = dist[np.flatnonzero(has), idx[has]]
    return out, cum[:, -1]


def cmd_fit() -> None:
    q_grid = np.array(GRID, float)
    res = {"schema": "rl-exec-depth-curve-1.0", "source": "S3 l2Book 20 levels, snapshot <= 1 s old at the arrival",
           "calibration_days": [d.isoformat() for d in cal_days()], "probe_min": PROBE_MIN, "curves": {},
           "coverage": {}}
    for side, sign, kp, ks in (("buy", 1, "ask_px", "ask_sz"), ("sell", -1, "bid_px", "bid_sz")):
        allm, allc = [], []
        for d in cal_days():
            s0 = int(dt.datetime.combine(d, dt.time(), dt.timezone.utc).timestamp()) * NS
            snaps = H.load_snapshots(dt.datetime.combine(d, dt.time(), dt.timezone.utc),
                                     dt.datetime.combine(d, dt.time(), dt.timezone.utc) + dt.timedelta(days=1))
            if not snaps:
                continue
            t = s0 + np.arange(0, 86400, PROBE_MIN * 60, dtype=np.int64) * NS + ARRIVAL_MS * 1_000_000
            k = np.searchsorted(snaps["snap_t"], t, side="right") - 1
            ok = (k >= 0) & ((t - snaps["snap_t"][np.clip(k, 0, None)]) <= FRESH_S * NS)
            m, c = marginal_points(snaps[kp][k[ok]], snaps[ks][k[ok]], sign, q_grid)
            allm.append(m)
            allc.append(c)
        M, C = np.concatenate(allm), np.concatenate(allc)
        cov = np.isfinite(M).mean(0)
        curves = {}
        Mi = np.where(np.isfinite(M), M, np.inf)
        meas = cov >= 0.95
        q90 = np.quantile(Mi, 0.9, axis=0)
        g = meas & np.isfinite(q90) & (q90 > 0)
        b_w = float(np.polyfit(np.log(q_grid[g]), np.log(q90[g]), 1)[0])   # tail exponent from the worse curve
        for name, qq in (("central", 0.5), ("worse", 0.9)):
            # quantile over all probes; a probe without the q-th dollar on its 20 levels counts as deeper (+inf)
            v = np.quantile(Mi, qq, axis=0)
            last = int(np.flatnonzero(meas)[-1])
            anchor = max(v[last], 1e-3)
            tail = anchor * (q_grid / q_grid[last]) ** b_w
            est = np.where(np.arange(len(q_grid)) <= last, v, tail)
            est = np.maximum.accumulate(np.maximum(est, 0.0))
            curves[name] = {"q_usd": q_grid.tolist(), "bp": est.tolist(),
                            "measured": (np.arange(len(q_grid)) <= last).tolist(),
                            "tail": {"from_q_usd": float(q_grid[last]), "anchor_bp": float(anchor), "exponent": b_w,
                                     "exponent_fit_q_usd": q_grid[g].tolist()}}
        res["curves"][side] = curves
        res["coverage"][side] = {"q_usd": q_grid.tolist(), "share_probes_holding_q_on_20_levels": cov.tolist(),
                                 "probes": int(M.shape[0]),
                                 "book_usd_20_levels": {"p10": float(np.quantile(C, 0.1)), "median": float(np.median(C)),
                                                        "p90": float(np.quantile(C, 0.9))}}
    res["rule"] = ("central = median marginal distance (bp from the best level) of the level holding the q-th USD; "
                   "worse = 90th percentile; measured while at least 95 % of the calibration probes hold q on their "
                   "20 levels; beyond, each curve continues from its last measured point as anchor * (q / q_last)^b, "
                   "b = power-law exponent of the worse curve on its measured positive range; monotone in q")
    CURVE.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({s: {n: [round(x, 3) for x in c["bp"][::6]] for n, c in v.items()} for s, v in res["curves"].items()}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.execdepth")
    ap.add_argument("cmd", choices=["measure", "fit", "validate", "report"])
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        cmd_measure()
    elif a.cmd == "fit":
        cmd_fit()
    elif a.cmd == "validate":
        from . import execdepth_val
        execdepth_val.main()
    else:
        from . import execdepth_report
        execdepth_report.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
