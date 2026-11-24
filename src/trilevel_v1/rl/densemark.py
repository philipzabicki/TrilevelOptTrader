"""Denser mark price from Tardis `derivative_ticker` (Hyperliquid channel activeAssetCtx) and its effect on SL / TP.

    python -m trilevel_v1.rl.densemark verify  [--out reports/rl_window_hpo_v1/densemark]
    python -m trilevel_v1.rl.densemark compare [--out ...] [--threads 14]

Free days only (first day of a month). Development days verify the series and measure the SL / TP difference; the
holdout days are downloaded for the final test of frozen policies only and are not read here.

verify   per day: rows, span, gaps, share of seconds with a row, mark_price validity, `timestamp` vs `local_timestamp`,
         how often the mark actually changes, and agreement with the archive's minute mark (asset_ctxs at hh:mm:00).
compare  the same scripted positions and SL / TP thresholds, the same execution model (central calibration,
         replay depth), the same book and trades; only the mark series differs:
           dense   = every Tardis row of the day (oracle / funding of the minute archive carried forward);
           minute  = the same Tardis series read once per minute (last value at or before hh:mm:00);
           archive = the archive minute mark the environment uses elsewhere (reference).
         Per episode: first exit (SL / TP / none), its time, fill price and the PnL at the episode end; reported for
         SL / TP and long / short separately. The scripted grid (starts, length, leverage, size) is a measurement
         design fixed here before any result, not a trading rule.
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

DS = "derivative_ticker"
NS = rldata.NS
NS_MIN = 60 * NS
OUT = Path("reports/rl_window_hpo_v1/densemark")
CFG = Path("configs/rl_env_taker_tpsl_v1.json")
# measurement design (technical, fixed before running): one fee schedule (after 2025-05-05), development only
DEV_DAYS = [dt.date(2025, m, 1) for m in range(6, 13)] + [dt.date(2026, m, 1) for m in range(1, 8)]
HOLDOUT_DAYS = [dt.date(2026, m, 1) for m in range(8, 12)]
STARTS_MIN = list(range(5, 18 * 60, 30))       # 00:05, 00:35, ..., 17:35 UTC
EPISODE_MIN = 360
LEVERAGE = 5
SIZE_FRAC = 1.0


def load_day(day: dt.date) -> pl.DataFrame:
    p = H.tardis_path(DS, day)
    df = pl.read_csv(p, infer_schema_length=10000)
    if set(df["exchange"].unique()) != {"hyperliquid"} or set(df["symbol"].unique()) != {"BTC"}:
        raise ValueError(f"{p}: unexpected exchange / symbol")
    return df.with_columns((pl.col("timestamp") * 1000).alias("t"), (pl.col("local_timestamp") * 1000).alias("lt"))


def archive_minutes(day: dt.date) -> pl.DataFrame:
    s = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    p = rldata.MARKET_ROOT / "BTC" / "oracle" / f"asset_ctxs_{day:%Y%m%d}.parquet"
    return (pl.read_parquet(p).select(pl.col("time").dt.epoch("ns").alias("t"), "mark_px", "oracle_px", "funding")
            .filter((pl.col("t") >= int(s.timestamp()) * NS) & (pl.col("t") < int(s.timestamp() + 86400) * NS))
            .sort("t"))


def verify_day(day: dt.date) -> dict:
    df = load_day(day)
    s0 = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp()) * NS
    t = df["t"].to_numpy()
    lt = df["lt"].to_numpy()
    mk = df["mark_price"].cast(pl.Float64).to_numpy()
    ok = np.isfinite(mk) & (mk > 0)
    gaps = np.diff(t) / NS
    chg = np.flatnonzero(np.diff(mk) != 0) + 1
    chg_dt = np.diff(t[chg]) / NS if chg.size > 1 else np.zeros(0)
    secs = np.unique((t - s0) // NS)
    arc = archive_minutes(day)
    at = arc["t"].to_numpy()
    i = np.searchsorted(t, at, side="right") - 1
    j = np.searchsorted(t, at, side="left")
    valid = i >= 0
    rel_prev = np.abs(mk[np.clip(i, 0, None)] / arc["mark_px"].to_numpy() - 1)[valid]
    jj = np.clip(j, 0, len(t) - 1)
    rel_next = np.abs(mk[jj] / arc["mark_px"].to_numpy() - 1)
    q = lambda a, p: float(np.quantile(a, p)) if a.size else None  # noqa: E731
    return {"day": day.isoformat(), "rows": int(len(df)), "first_utc": str(dt.datetime.fromtimestamp(t[0] / NS, dt.timezone.utc)),
            "last_utc": str(dt.datetime.fromtimestamp(t[-1] / NS, dt.timezone.utc)),
            "mark_valid_share": float(ok.mean()), "mark_null": int(df["mark_price"].null_count()),
            "seconds_with_row_share": float(secs.size / 86400),
            "gap_s": {"median": q(gaps, 0.5), "p99": q(gaps, 0.99), "max": float(gaps.max()), "n_gt_10s": int((gaps > 10).sum()),
                      "n_gt_60s": int((gaps > 60).sum())},
            "timestamp_minus_local_ms": {"median": q((t - lt) / 1e6, 0.5), "min": float(((t - lt) / 1e6).min()),
                                         "max": float(((t - lt) / 1e6).max()), "share_equal": float((t == lt).mean())},
            "mark_changes": int(chg.size), "mark_change_interval_s": {"median": q(chg_dt, 0.5), "p90": q(chg_dt, 0.9),
                                                                      "mean": float(chg_dt.mean()) if chg_dt.size else None},
            "rows_per_change": float(len(df) / max(chg.size, 1)),
            "archive_minutes": int(at.size),
            "archive_vs_last_tardis_at_or_before": {"share_equal": float((rel_prev == 0).mean()) if rel_prev.size else None,
                                                    "rel_median": q(rel_prev, 0.5), "rel_p99": q(rel_prev, 0.99),
                                                    "rel_max": float(rel_prev.max()) if rel_prev.size else None},
            "archive_vs_first_tardis_at_or_after": {"share_equal": float((rel_next == 0).mean()), "rel_median": q(rel_next, 0.5),
                                                    "rel_max": float(rel_next.max())}}


# -------------------------------------------------------------------------------------------- compare
def splice_dense(arrays: dict, day: dt.date) -> dict:
    """Replace the mark updates of `day` inside a fragment by the dense Tardis series (archive oracle / funding of the
    minute carried forward); other days keep the archive minute mark."""
    s_ns = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp()) * NS
    e_ns = s_ns + 86400 * NS
    df = load_day(day)
    tt, tm = df["t"].to_numpy(), df["mark_price"].cast(pl.Float64).to_numpy()
    keep = np.isfinite(tm) & (tm > 0) & (tt >= s_ns) & (tt < e_ns)
    tt, tm = tt[keep], tm[keep]
    mt = arrays["mk_t"]
    out_day = (mt < s_ns) | (mt >= e_ns)
    k = np.searchsorted(mt, tt, side="right") - 1
    if (k < 0).any():
        raise ValueError("dense mark before the first archive context of the fragment")
    t_new = np.concatenate([mt[out_day], tt])
    o = np.argsort(t_new, kind="stable")
    res = dict(arrays)
    res["mk_t"] = t_new[o]
    res["mark_px"] = np.concatenate([arrays["mark_px"][out_day], tm])[o]
    res["oracle_px"] = np.concatenate([arrays["oracle_px"][out_day], arrays["oracle_px"][k]])[o]
    res["ctx_funding"] = np.concatenate([arrays["ctx_funding"][out_day], arrays["ctx_funding"][k]])[o]
    return res


def day_market(day: dt.date, variant: str, end_ns: bool = False):
    """Arrays of the day [00:00 - 1 h, 24:00) with the mark series of `variant` (dense | minute | archive)."""
    import hlsim
    s = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    lo, e = s - dt.timedelta(hours=1), s + dt.timedelta(days=1)
    book = H.load_snapshots(lo, e)
    tr = rldata.load_trades(lo, e)
    mk, fund = rldata.load_ctx(lo, e)
    fees = rldata.fee_rates(lo, e)
    s_ns, e_ns = int(s.timestamp()) * NS, int(e.timestamp()) * NS
    if variant != "archive":
        df = load_day(day)
        tt, tm = df["t"].to_numpy(), df["mark_price"].cast(pl.Float64).to_numpy()
        keep = np.isfinite(tm) & (tm > 0) & (tt >= s_ns) & (tt < e_ns)
        tt, tm = tt[keep], tm[keep]
        if variant == "minute":
            grid = np.arange(s_ns, e_ns, NS_MIN, dtype=np.int64)
            k = np.searchsorted(tt, grid, side="right") - 1
            ok = k >= 0
            tt, tm = grid[ok], tm[k[ok]]
        # carry the archive oracle / funding of the minute (as of each new mark time); before the day: archive only
        before = mk["mk_t"] < s_ns
        k = np.searchsorted(mk["mk_t"], tt, side="right") - 1
        mk = {"mk_t": np.concatenate([mk["mk_t"][before], tt]),
              "mark_px": np.concatenate([mk["mark_px"][before], tm]),
              "oracle_px": np.concatenate([mk["oracle_px"][before], mk["oracle_px"][k]]),
              "ctx_funding": np.concatenate([mk["ctx_funding"][before], mk["ctx_funding"][k]])}
    arrays = {**book, **tr, **mk, **fund}
    meta = {"levels": rldata.LEVELS, "max_leverage": 40, "maintenance_margin_rate": 1.0 / 80,
            "min_order_notional_usd": 10.0, **fees}
    if end_ns:
        meta["t_end_ns"] = e_ns
    return hlsim.HlMarket(arrays, meta), {"marks_in_day": int(((mk["mk_t"] >= s_ns) & (mk["mk_t"] < e_ns)).sum())}


def run_day(day: dt.date, variant: str, threads: int) -> pl.DataFrame:
    import hlsim
    from . import env as E
    cfg = E.load_config(CFG)
    env_cfg = dict(cfg["env"], episode_len_ms=EPISODE_MIN * 60_000)
    market, info = day_market(day, variant)
    s_ns = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp()) * NS
    sl, tp = env_cfg["sl_bps"], env_cfg["tp_bps"]
    rows = [(st, side, a, b) for st in STARTS_MIN for side in (1, -1) for a in range(len(sl)) for b in range(len(tp))]
    B = len(rows)
    core = hlsim.HlEnv(market, env_cfg, B, threads)
    nf = len(env_cfg["size_fracs"])
    k_size = env_cfg["size_fracs"].index(SIZE_FRAC)
    lev_idx = env_cfg["leverages"].index(LEVERAGE)
    core.reset_at([s_ns + st * NS_MIN for st, *_ in rows])
    open_act = np.array([[2 + (0 if side > 0 else nf) + k_size, lev_idx, 2 + a, 2 + b] for _, side, a, b in rows], np.int64)
    hold = np.array([[0, lev_idx, 0, 0]] * B, np.int64)
    res = {k: np.zeros(B) for k in ("exit_kind", "exit_t", "exit_px", "exit_trig_mark", "fill_lots", "n_trig")}
    res["exit_kind"][:] = 0
    eq_end = np.zeros(B)
    open_lots = np.zeros(B)
    done = np.zeros(B, bool)
    for k in range(EPISODE_MIN):
        out = core.step(open_act if k == 0 else hold)
        if k == 0:
            open_lots = np.asarray(out["act_fill_lots"], float)
        for kind, pre in ((1, "sl_"), (2, "tp_")):
            n = np.asarray(out[pre + "n"])
            new = (n > 0) & (res["exit_kind"] == 0)
            res["exit_kind"][new] = kind
            res["exit_t"][new] = np.asarray(out[pre + "trig_t"])[new]
            fl = np.asarray(out[pre + "fill_lots"], float)
            fnot = np.asarray(out[pre + "fill_notional"], float)
            res["exit_px"][new] = np.where(fl[new] > 0, fnot[new] / np.maximum(fl[new], 1) * rldata.SZ_SCALE, np.nan)
            res["exit_trig_mark"][new] = np.asarray(out[pre + "trig_mark"])[new]
            res["fill_lots"][new] = fl[new]
            res["n_trig"] += n
        live = ~done
        eq_end[live] = np.asarray(out["equity_after"])[live]
        done |= np.asarray(out["terminated"]) | np.asarray(out["truncated"])
    return pl.DataFrame({"day": [day.isoformat()] * B, "variant": [variant] * B,
                         "start_min": [r[0] for r in rows], "side": [r[1] for r in rows],
                         "sl_bps": [sl[r[2]] for r in rows], "tp_bps": [tp[r[3]] for r in rows],
                         "open_lots": open_lots, **res, "equity_end": eq_end, "marks_in_day": [info["marks_in_day"]] * B})


def summarise(df: pl.DataFrame) -> dict:
    """dense vs minute (and archive vs minute) on the same episodes."""
    key = ["day", "start_min", "side", "sl_bps", "tp_bps"]
    d = df.filter(pl.col("variant") == "dense").drop("variant")
    m = df.filter(pl.col("variant") == "minute").drop("variant")
    j = d.join(m, on=key, suffix="_m")
    j = j.filter(pl.col("open_lots") > 0)
    out = {"episodes": j.height}
    kinds = {0: "none", 1: "SL", 2: "TP"}
    groups = {}
    for side_name, side in (("long", 1), ("short", -1)):
        for kd in (1, 2):
            g = j.filter((pl.col("side") == side) & (pl.col("exit_kind") == kd))
            same = g.filter(pl.col("exit_kind_m") == kd)
            missed = g.filter(pl.col("exit_kind_m") == 0)
            other = g.filter((pl.col("exit_kind_m") != kd) & (pl.col("exit_kind_m") != 0))
            dt_s = ((same["exit_t_m"] - same["exit_t"]) / NS).to_numpy()
            # exit price difference in bp, positive = the minute variant exits at a better price for the position
            dpx = (side * (same["exit_px_m"] - same["exit_px"]) / same["exit_px"] * 1e4).to_numpy()
            dpnl = (g["equity_end_m"] - g["equity_end"]).to_numpy()
            q = lambda a, p: float(np.nanquantile(a, p)) if a.size else None  # noqa: E731
            groups[f"{kinds[kd]}_{side_name}"] = {
                "dense_exits": g.height, "minute_same_leg": same.height, "minute_missed": missed.height,
                "minute_other_leg": other.height,
                "delay_s": {"mean": float(dt_s.mean()) if dt_s.size else None, "median": q(dt_s, 0.5),
                            "p90": q(dt_s, 0.9), "max": float(dt_s.max()) if dt_s.size else None},
                "exit_px_diff_bp": {"mean": float(np.nanmean(dpx)) if dpx.size else None, "median": q(dpx, 0.5),
                                    "p10": q(dpx, 0.1), "p90": q(dpx, 0.9)},
                "pnl_diff_usd_per_episode": {"mean": float(dpnl.mean()) if dpnl.size else None,
                                             "sum": float(dpnl.sum())}}
    # minute exits that dense did not have (dense kept the position, minute fired) — should not happen for a
    # subsample of the same series except through the order of SL / TP inside a minute
    extra = j.filter((pl.col("exit_kind") == 0) & (pl.col("exit_kind_m") != 0)).height
    dpnl_all = (j["equity_end_m"] - j["equity_end"]).to_numpy()
    out.update({"groups": groups, "minute_exit_without_dense_exit": extra,
                "pnl_diff_usd_per_episode_all": {"mean": float(dpnl_all.mean()), "sum": float(dpnl_all.sum())},
                "dense_exit_share": float((j["exit_kind"] > 0).mean()),
                "minute_exit_share": float((j["exit_kind_m"] > 0).mean())})
    a = df.filter(pl.col("variant") == "archive").drop("variant").join(m, on=key, suffix="_m")
    a = a.filter(pl.col("open_lots") > 0)
    out["archive_vs_tardis_minute"] = {"same_exit_kind_share": float((a["exit_kind"] == a["exit_kind_m"]).mean()),
                                       "same_exit_time_share": float(((a["exit_kind"] == a["exit_kind_m"])
                                                                      & (a["exit_t"] == a["exit_t_m"])).mean()),
                                       "pnl_diff_usd_mean": float((a["equity_end"] - a["equity_end_m"]).mean())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.densemark")
    ap.add_argument("cmd", choices=["verify", "compare"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "verify":
        rows = []
        for d in DEV_DAYS:
            if H.tardis_path(DS, d).exists():
                rows.append(verify_day(d))
                print(json.dumps(rows[-1]), flush=True)
        (out / "verify.json").write_text(json.dumps({"days": rows}, indent=1), encoding="utf-8")
    else:
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        parts = []
        for d in DEV_DAYS:
            for v in ("dense", "minute", "archive"):
                parts.append(run_day(d, v, a.threads))
                print(d, v, parts[-1].height, flush=True)
        df = pl.concat(parts)
        from hlhist.io import atomic_write_parquet
        atomic_write_parquet(df, rldata.RL_ROOT / "runs" / "densemark_compare" / "episodes.parquet")
        res = {"design": {"days": [d.isoformat() for d in DEV_DAYS], "starts_min": STARTS_MIN, "episode_min": EPISODE_MIN,
                          "leverage": LEVERAGE, "size_frac": SIZE_FRAC, "config": str(CFG),
                          "exec": "central calibration, replay_depth (config)"},
               "all_days": summarise(df),
               "per_day": {d.isoformat(): summarise(df.filter(pl.col("day") == d.isoformat())) for d in DEV_DAYS}}
        (out / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res["all_days"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
