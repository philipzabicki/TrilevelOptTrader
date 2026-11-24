"""RL variant 'market taker + Market SL / TP' (configs/rl_env_taker_tpsl_v1.json): data, measurement, training,
frozen-policy evaluation and report.

    python -m trilevel_v1.rl.taker plan                      # fragments of the chronological split (no I/O)
    python -m trilevel_v1.rl.taker fragments [--workers 4]   # build weekly S3 fragments + t221 features
    python -m trilevel_v1.rl.taker measure  --out <dir>      # taker cost on Tardis fastBook days (cal. / control)
    python -m trilevel_v1.rl.taker train    --out <dir>      # PPO over the training weeks (budget of the config)
    python -m trilevel_v1.rl.taker eval     --policy <policy.pt> --out <dir>
    python -m trilevel_v1.rl.taker report   --out <dir> [--measure <dir>]

Every period end is exclusive; nothing at or after 2026-08-01 (holdout) is built or read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data as rldata

CFG = Path("configs/rl_env_taker_tpsl_v1.json")
NS = rldata.NS
MARGIN = 4


def _cfg(path=CFG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


MARK_GAP_MIN_S = 3600   # a UTC day with a longer stretch without mark / oracle snapshots is excluded


def mark_gap_days(start: str, end: str, min_gap_s: float = MARK_GAP_MIN_S) -> list[str]:
    """UTC days in [start, end) that overlap a gap of more than `min_gap_s` between asset_ctxs snapshots by more than
    `min_gap_s` (mark price and funding reference missing: triggers, PnL at the mark and funding cannot be replayed)."""
    files = sorted((rldata.MARKET_ROOT / "BTC" / "oracle").glob("asset_ctxs_*.parquet"))
    lo, hi = int(rldata._utc(start).timestamp() * NS), int(rldata._utc(end).timestamp() * NS)
    t = (pl.scan_parquet(files).select(pl.col("time").dt.epoch("ns").alias("t"))
         .filter((pl.col("t") >= lo - 86400 * NS) & (pl.col("t") <= hi + 86400 * NS)).collect().sort("t")["t"].to_numpy())
    out = set()
    D = 86400 * NS
    for i in np.flatnonzero(np.diff(t) > min_gap_s * NS):
        a, b = int(t[i]), int(t[i + 1])
        for day in range(a // D, (b - 1) // D + 1):
            ov = min(b, (day + 1) * D) - max(a, day * D)
            if ov > min_gap_s * NS and lo <= day * D < hi:
                out.add(str(dt.date(1970, 1, 1) + dt.timedelta(days=day)))
    return sorted(out)


def blocks(start: str, end: str, days: int, skip: set[str] = frozenset()) -> list[dict]:
    """Runs of consecutive UTC days in [start, end) without the `skip` days, cut into blocks of at most `days` days;
    name btc_<start>_<n>d."""
    s, e = rldata._utc(start), rldata._utc(end)
    out, cur = [], None
    t = s
    while t <= e:
        ok = t < e and t.date().isoformat() not in skip
        if ok and cur is None:
            cur = t
        if cur is not None and (not ok or (t - cur).days == days):
            n = (t - cur).days
            out.append({"name": f"btc_{cur:%Y%m%d}_{n}d", "start": cur.isoformat(), "end": t.isoformat()})
            cur = t if ok else None
        t += dt.timedelta(days=1)
    return out


def _has_snapshots(b: dict) -> bool:
    from . import history
    s, e = rldata._utc(b["start"]).date(), rldata._utc(b["end"]).date()
    days = [s + dt.timedelta(days=k) for k in range((e - s).days)]
    return any((history.SNAP_DIR / f"{x:%Y%m%d}.npz").exists() for x in days)


def plan(cfg: dict, with_excluded: bool = False) -> dict:
    """Blocks per split. Days with more than an hour without mark snapshots are left out (blocks split around them);
    a block without any S3 l2Book day (archive gap 2025-11-18..25) is excluded (both listed under `excluded` when
    with_excluded); partly covered blocks stay (the execution model handles old snapshots)."""
    st = cfg["study"]
    d = st["block_days"]
    gaps = set(mark_gap_days(st["train"]["start"], st["eval_periods"][-1]["end"]))
    p = {"train": blocks(st["train"]["start"], st["train"]["end"], d, gaps)}
    for ep in st["eval_periods"]:
        p[ep["name"]] = blocks(ep["start"], ep["end"], d, gaps)
    excl = [{"day": g, "reason": f"mark / oracle snapshots missing for more than {MARK_GAP_MIN_S} s"} for g in sorted(gaps)]
    for k, v in p.items():
        for b in v:
            rldata._guard(rldata._utc(b["start"]), rldata._utc(b["end"]))
        excl += [{**b, "split": k} for b in v if not _has_snapshots(b)]
        p[k] = [b for b in v if _has_snapshots(b)]
    if with_excluded:
        p["excluded"] = excl
    return p


def _build_one(b: dict) -> dict:
    from . import features
    t0 = time.perf_counter()
    d = rldata.RL_ROOT / "fragments" / b["name"]
    if not (d / "meta.json").exists():
        rldata.build_fragment(rldata._utc(b["start"]), rldata._utc(b["end"]), b["name"], daily=True)
    if not (features.out_dir("t221", b["name"]) / "meta.json").exists():
        tab = features.build("t221", rldata._utc(b["start"]), rldata._utc(b["end"]))
        features.save(tab, "t221", b["name"])
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return {"name": b["name"], "s": round(time.perf_counter() - t0, 1), "snapshots": meta["counts"]["snapshots"],
            "trades": meta["counts"]["trades"], "snapshot_gap_median_s": meta["snapshot_gap_s"]["median"],
            "snapshot_gaps_gt_30s": meta["snapshot_gap_s"]["n_gt_30s"]}


def cmd_fragments(a) -> int:
    p = plan(_cfg(a.config))
    todo = [b for v in p.values() for b in v]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_build_one, b): b for b in todo}
        for f, b in futs.items():
            try:
                r = f.result()
            except Exception as e:      # reported, the other blocks continue
                r = {"name": b["name"], "error": f"{type(e).__name__}: {e}"}
            print(json.dumps(r), flush=True)
            res.append(r)
    p = plan(_cfg(a.config), with_excluded=True)
    atomic_write_json({"plan": p, "built": res}, rldata.RL_ROOT / "runs" / "taker_tpsl_v1" / "fragments.json")
    return 0


# ------------------------------------------------------------------------------------------ measurement
def _measure_day(day: dt.date, fits: dict, mcfg: dict) -> pl.DataFrame:
    from . import execmodel as X
    p = X.probe_day(day, fits, mcfg, depth=True, depth_levels=rldata.LEVELS)
    bbo = X.load_bbo(day)
    d0 = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp() * NS)
    minutes = d0 + np.arange(1440, dtype=np.int64) * 60 * NS
    arr = X.bbo_at(bbo, minutes + mcfg["timing"]["arrival_after_minute_ms"][0] * 1_000_000)
    dec = X.bbo_at(bbo, minutes)
    mid_a = (arr["ap"] + arr["bp"]) / 2.0
    mid_d = (dec["ap"] + dec["bp"]) / 2.0
    ok = arr["ok"] & dec["ok"] & (arr["ap"] > 0) & (arr["bp"] > 0) & (dec["ap"] > 0) & (dec["bp"] > 0)
    mi = p["minute"].to_numpy()
    return p.with_columns(pl.Series("mid_arrival", mid_a[mi]), pl.Series("mid_decision", mid_d[mi]),
                          pl.Series("mids_ok", ok[mi]))


def cmd_measure(a) -> int:
    from . import execstudy, tardis
    cfg = _cfg(a.config)
    ecfg = json.loads(Path("configs/rl_exec_model_v1.json").read_text(encoding="utf-8"))
    m = cfg["study"]["measure"]
    mcfg = {"probes": {"limit_offsets_bp": m["limit_offsets_bp"], "notional_usd": m["notional_usd"]},
            "timing": {"reference": {"obs_delay_ms": cfg["env"]["obs_delay_ms"]},
                       "arrival_after_minute_ms": m["arrival_after_minute_ms"]}}
    fits = execstudy.load_fits(rldata.RL_ROOT / "runs" / "exec_model_v1" / "fits")
    out = Path(a.out)
    days = [(d, "calibration") for d in ecfg["bbo_days"]["calibration"]] + \
           [(d, "control") for d in ecfg["bbo_days"]["control"]]
    for d, role in days:
        day = dt.date.fromisoformat(d)
        f = out / "probes" / f"{d}.parquet"
        if f.exists():
            continue
        if not tardis.raw_path("incremental_book_L2", day).exists():
            tardis.download(day, ("incremental_book_L2",))
        t0 = time.perf_counter()
        p = _measure_day(day, fits, mcfg).with_columns(pl.lit(role).alias("role"))
        atomic_write_parquet(p, f)
        print(d, role, p.height, round(time.perf_counter() - t0, 1), flush=True)
    res = measure_summary(out)
    atomic_write_json(res, out / "measure_summary.json")
    print(json.dumps(res["pooled_filled"], indent=1))
    return 0


FULL, PART_LIMIT, PART_UNKNOWN, NO_FILL, UNKNOWN = 1, 2, 3, 4, 5


def measure_frame(out: Path) -> pl.DataFrame:
    p = pl.concat([pl.read_parquet(f) for f in sorted((out / "probes").glob("*.parquet"))], how="vertical_relaxed")
    sgn = pl.col("sign").cast(pl.Float64)
    px_usd = pl.col("anchor") / 10.0
    p = p.with_columns((pl.col("lots") / 1e5 * px_usd).alias("order_usd"))
    fresh = pl.col("fastbook_age_s") <= 5.0
    cat = (pl.when(pl.col("order_usd") < 10.0).then(pl.lit("exchange_reject_min_notional"))
           .when(~pl.col("covered") | ~pl.col("mids_ok") | ~fresh).then(pl.lit("data_missing_book"))
           .when(pl.col("ref_status") == FULL).then(pl.lit("full"))
           .when(pl.col("ref_status").is_in([PART_LIMIT, NO_FILL])).then(pl.lit("no_liquidity_within_limit"))
           .otherwise(pl.lit("data_missing_deeper_levels")))
    vwap = pl.col("ref_cost") / pl.col("ref_fill") / 10.0
    p = p.with_columns(cat.alias("outcome"),
                       (sgn * (vwap - pl.col("mid_arrival") / 10.0) / (pl.col("mid_arrival") / 10.0) * 1e4)
                       .alias("cost_vs_mid_arrival_bps"),
                       (sgn * (pl.col("mid_arrival") - pl.col("mid_decision")) / pl.col("mid_decision") * 1e4)
                       .alias("move_decision_to_arrival_bps"),
                       (pl.col("ref_fill") == 0).alias("zero_fill"),
                       ((pl.col("ref_fill") > 0) & (pl.col("ref_fill") < pl.col("lots"))).alias("partial_fill"))
    for mname in ("hyb_c_deep", "hyb_a_deep"):
        mv = pl.col(f"{mname}_cost") / pl.col(f"{mname}_fill") / 10.0
        p = p.with_columns((sgn * (mv - pl.col("mid_arrival") / 10.0) / (pl.col("mid_arrival") / 10.0) * 1e4)
                           .alias(f"{mname}_cost_vs_mid_bps"))
    return p


def measure_summary(out: Path) -> dict:
    p = measure_frame(out)
    q = lambda c, x: pl.col(c).quantile(x, "nearest")
    usable = pl.col("outcome") != "exchange_reject_min_notional"
    filled = usable & (pl.col("ref_fill") > 0) & pl.col("mids_ok")
    g = (p.filter(usable).group_by("role", "sign", "notional").agg(
        pl.len().alias("orders"),
        (pl.col("outcome") == "full").mean().alias("share_full"),
        pl.col("partial_fill").mean().alias("share_partial"),
        pl.col("zero_fill").mean().alias("share_zero"),
        (pl.col("outcome") == "data_missing_deeper_levels").mean().alias("share_beyond_known_depth"),
        (pl.col("outcome") == "data_missing_book").mean().alias("share_book_missing"),
        (pl.col("outcome") == "no_liquidity_within_limit").mean().alias("share_no_liquidity_within_limit"),
        pl.col("cost_vs_mid_arrival_bps").filter(pl.col("ref_fill") > 0).median().alias("cost_median_bps"),
        pl.col("cost_vs_mid_arrival_bps").filter(pl.col("ref_fill") > 0).quantile(0.95, "nearest").alias("cost_p95_bps"),
        pl.col("move_decision_to_arrival_bps").median().alias("move_median_bps"),
        pl.col("move_decision_to_arrival_bps").quantile(0.95, "nearest").alias("move_p95_bps"),
        pl.col("hyb_c_deep_cost_vs_mid_bps").filter(pl.col("hyb_c_deep_fill") > 0).median().alias("model_central_cost_median_bps"),
        pl.col("hyb_c_deep_cost_vs_mid_bps").filter(pl.col("hyb_c_deep_fill") > 0).quantile(0.95, "nearest").alias("model_central_cost_p95_bps"),
        pl.col("hyb_a_deep_cost_vs_mid_bps").filter(pl.col("hyb_a_deep_fill") > 0).median().alias("model_adverse_cost_median_bps"),
        pl.col("hyb_a_deep_cost_vs_mid_bps").filter(pl.col("hyb_a_deep_fill") > 0).quantile(0.95, "nearest").alias("model_adverse_cost_p95_bps"),
        (pl.col("hyb_c_deep_status") == FULL).mean().alias("model_central_share_full"),
    ).sort("role", "sign", "notional"))
    over = p.group_by("role", "outcome").len().sort("role", "outcome")
    rej = p.filter(~usable).group_by("notional").len()
    lv = p.group_by("day").agg(pl.col("fastbook_levels").max()).sort("day")
    depth_note = {"levels_known_per_day": dict(zip(lv["day"].to_list(), lv["fastbook_levels"].to_list())),
                  "source": "Tardis incremental_book_L2: every row a full book of the levels the feed carried that "
                  "day, ~0.54 s; BBO from book_ticker; a part needing liquidity beyond the last known level with room "
                  "inside the limit is data_missing_deeper_levels, not a missing liquidity"}
    allf = p.filter(filled)
    pooled = allf.group_by("role").agg(pl.len().alias("filled_orders"),
                                        pl.col("cost_vs_mid_arrival_bps").median().alias("cost_median_bps"),
                                        q("cost_vs_mid_arrival_bps", 0.95).alias("cost_p95_bps"),
                                        q("cost_vs_mid_arrival_bps", 0.999).alias("cost_p999_bps"),
                                        pl.col("cost_vs_mid_arrival_bps").max().alias("cost_max_bps"),
                                        q("move_decision_to_arrival_bps", 0.999).alias("move_p999_bps"),
                                        pl.col("move_decision_to_arrival_bps").abs().max().alias("move_abs_max_bps"))
    return {"days": sorted(p["day"].unique().to_list()), "by_role_side_size": g.to_dict(as_series=False),
            "outcomes": over.to_dict(as_series=False), "exchange_rejects_by_size": rej.to_dict(as_series=False), "pooled_filled": pooled.to_dict(as_series=False),
            "depth": depth_note,
            "definitions": {"cost_vs_mid_arrival_bps": "side * (VWAP of the walked known levels - mid at arrival) / mid",
                            "move_decision_to_arrival_bps": "side * (mid at arrival - mid at the decision) / mid",
                            "limit": "anchor (last trade before decision - 200 ms) +/- 1 %"}}


# ------------------------------------------------------------------------------------------ training / eval
def cmd_train(a) -> int:
    from . import train
    cfg = _cfg(a.config)
    p = plan(cfg)
    h = cfg["study"]["train_hyper"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lst = out / "train_fragments.txt"
    lst.write_text("\n".join(b["name"] for b in p["train"]) + "\n", encoding="utf-8")
    argv = ["--config", a.config, "--fragments", f"@{lst}", "--passes", str(h["passes"]),
            "--iters-per-fragment", str(h["iters_per_fragment"]), "--batch", str(h["batch"]),
            "--threads", str(h["threads"]), "--seed", str(h["seed"]), "--horizon", str(h["horizon"]),
            "--hidden", str(h["hidden"]), "--lr", str(h["lr"]), "--epochs", str(h["epochs"]),
            "--minibatch", str(h["minibatch"]), "--out", str(out)]
    return train.main(argv)


def cmd_eval(a) -> int:
    from . import rollout
    from .train import load_policy
    cfg = _cfg(a.config)
    ev = cfg["study"]["eval"]
    pol = load_policy(a.policy)
    out = Path(a.out)
    p = plan(cfg)
    for per in cfg["study"]["eval_periods"]:
        for b in p[per["name"]]:
            for v in ev["variants"]:
                d = out / per["name"] / f"{b['name']}__{v}"
                if (d / "run.json").exists() and not a.force:
                    continue
                t0 = time.perf_counter()
                info = rollout.run(a.config, b["name"], ev["batch"], ev["threads"], ev["seed"], ev["episodes_per_env"],
                                   list(range(ev["batch"])), pol, d, " ".join(sys.argv), None, v, [])
                print(d, info["n_transitions"], round(time.perf_counter() - t0, 1), flush=True)
    return 0


# ------------------------------------------------------------------------------------------ report
def episode_table(run: Path) -> pl.DataFrame:
    t = pl.read_parquet(run / "transitions.parquet")
    return t.group_by("env", "episode").agg(
        pl.len().alias("steps"), pl.col("t_before").min().alias("t0"),
        pl.col("equity_before").sort_by("step").first().alias("equity0"),
        pl.col("equity_after").sort_by("step").last().alias("equity_end"),
        pl.col("pnl_move").sum().alias("move"), pl.col("exec_vs_mark").sum().alias("exec"),
        pl.col("fees").sum().alias("fees"), pl.col("funding").sum().alias("funding"),
        pl.col("bad_debt").sum().alias("bad_debt"), pl.col("turnover").sum().alias("turnover"),
        pl.col("sl_n").sum().alias("sl_exits"), pl.col("tp_n").sum().alias("tp_exits"),
        pl.col("liquidated").sum().alias("liquidations"), pl.col("terminated").any().alias("terminated"),
        pl.col("data_limited").any().alias("data_limited"),
    ).with_columns((pl.col("equity_end") - pl.col("equity0")).alias("pnl")).with_columns(
        (pl.col("pnl") - (pl.col("move") + pl.col("exec") - pl.col("fees") + pl.col("funding")
                          + pl.col("bad_debt"))).alias("residual")).sort("env", "episode")


def trigger_table(t: pl.DataFrame) -> pl.DataFrame:
    """One row per step with a fired SL / TP: threshold vs observed mark vs fill (bps, against the position > 0)."""
    rows = []
    for k in ("sl", "tp"):
        f = t.filter(pl.col(f"{k}_n") > 0)
        side = -pl.col(f"{k}_pos_side").cast(pl.Float64)           # side of the closing order
        thr = pl.col(f"{k}_trig_px") / 10.0
        vwap = pl.col(f"{k}_fill_notional") / (pl.col(f"{k}_fill_lots") / 1e5)
        rows.append(f.select(
            pl.lit(k.upper()).alias("kind"), "env", "episode", "step", pl.col(f"{k}_n").alias("n"),
            pl.col(f"{k}_req_lots").alias("req_lots"), pl.col(f"{k}_fill_lots").alias("fill_lots"),
            pl.col(f"{k}_status").alias("status"), thr.alias("threshold"), pl.col(f"{k}_trig_mark").alias("mark"),
            pl.when(pl.col(f"{k}_fill_lots") > 0).then(vwap).otherwise(None).alias("vwap"),
            # positive = worse for the trader than the threshold (sell below / buy above it)
            (side * (pl.col(f"{k}_trig_mark") - thr) / thr * 1e4).alias("mark_vs_threshold_bps"),
            pl.when(pl.col(f"{k}_fill_lots") > 0).then(side * (vwap - thr) / thr * 1e4).otherwise(None)
            .alias("fill_vs_threshold_bps"),
            pl.when(pl.col(f"{k}_fill_lots") > 0).then(side * (vwap - pl.col(f"{k}_trig_mark"))
                                                      / pl.col(f"{k}_trig_mark") * 1e4).otherwise(None)
            .alias("fill_vs_mark_bps")))
    return pl.concat(rows)


def _dist(s: pl.Series) -> dict:
    s = s.drop_nulls()
    if s.len() == 0:
        return {"n": 0}
    v = s.to_numpy()
    return {"n": int(v.size), "mean": float(v.mean()), "p5": float(np.percentile(v, 5)), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "min": float(v.min())}


def run_summary(runs: list[Path]) -> dict:
    t = pl.concat([pl.read_parquet(r / "transitions.parquet").with_columns(pl.lit(r.name).alias("frag"))
                   for r in runs], how="vertical_relaxed")
    ep = pl.concat([episode_table(r) for r in runs])
    n = ep.height
    split = {k: float(ep[k].sum()) for k in ("pnl", "move", "exec", "fees", "funding", "bad_debt", "residual",
                                              "turnover")}
    trig = trigger_table(t)
    order = pl.col("act_req_lots") > 0
    o = t.filter(order)
    pnl = ep["pnl"].to_numpy()
    lev = t["lev_action"].to_numpy()
    return {
        "fragments": [r.name for r in runs], "episodes": n, "decisions": t.height,
        "mean_pnl": float(pnl.mean()), "median_pnl": float(np.median(pnl)), "share_positive": float((pnl > 0).mean()),
        "pnl_split_total": split, "pnl_split_per_episode": {k: v / n for k, v in split.items()},
        "max_abs_residual_episode": float(ep["residual"].abs().max()),
        "fills": {"taker": int(t["n_taker_fills"].sum()), "maker": int(t["n_maker_fills"].sum())},
        "exits": {"sl": int(t["sl_n"].sum()), "tp": int(t["tp_n"].sum()),
                  "sl_partial": int(trig.filter((pl.col("kind") == "SL") & (pl.col("fill_lots") < pl.col("req_lots"))).height),
                  "tp_partial": int(trig.filter((pl.col("kind") == "TP") & (pl.col("fill_lots") < pl.col("req_lots"))).height),
                  "auto_cancel": int(t["tpsl_auto_cancel"].sum())},
        "trigger_vs_fill_bps": {k: {"mark_vs_threshold": _dist(trig.filter(pl.col("kind") == k)["mark_vs_threshold_bps"]),
                                    "fill_vs_threshold": _dist(trig.filter(pl.col("kind") == k)["fill_vs_threshold_bps"]),
                                    "fill_vs_mark": _dist(trig.filter(pl.col("kind") == k)["fill_vs_mark_bps"])}
                                for k in ("SL", "TP")},
        "orders": {"steps": o.height, "filled_steps": int((o["act_fill_lots"] > 0).sum()),
                   "req_notional_usd": _dist(o["act_req_notional"]),
                   "reversals": int(o["act_reversal"].sum()),
                   "reversals_filled": int(o.filter(pl.col("act_reversal") & (pl.col("act_fill_lots") > 0)).height),
                   "margin_rejects": int((o["last_reject"] == MARGIN).sum()),
                   "gt_4000_usd": int((o["act_req_notional"] > 4000).sum())},
        "depth": {"unverified_depth_btc": float(t["unverified_lots"].sum() / 1e5),
                  "fill_btc": float((t["act_fill_lots"].sum() + t["sl_fill_lots"].sum() + t["tp_fill_lots"].sum()) / 1e5),
                  "depth_missing_btc": float(t["depth_missing_lots"].sum() / 1e5),
                  "data_limited_steps": int(t["data_limited"].sum()), "depth_stale_steps": int(t["depth_stale"].sum())},
        "action_mix": {
            "order": {str(k): float((t["action"] == k).mean()) for k in sorted(t["action"].unique().to_list())},
            "leverage_idx": {str(k): float((lev == k).mean()) for k in sorted(set(lev.tolist()))},
            "sl": {str(k): float((t["sl_action"] == k).mean()) for k in sorted(t["sl_action"].unique().to_list())},
            "tp": {str(k): float((t["tp_action"] == k).mean()) for k in sorted(t["tp_action"].unique().to_list())},
            "share_steps_in_position": float((t["pos_before"] != 0).mean()),
            "share_steps_sl_active": float(t["sl_active"].mean()), "share_steps_tp_active": float(t["tp_active"].mean())},
        "liquidations": int(ep["liquidations"].sum()), "terminated": int(ep["terminated"].sum()),
    }, ep, trig


def boot_ci(d: np.ndarray, n: int = 2000, seed: int = 37) -> list[float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cmd_report(a) -> int:
    cfg = _cfg(a.config)
    out = Path(a.out)
    p = plan(cfg)
    res = {"config": a.config, "periods": {}}
    eps_all, trig_all = [], []
    for per in cfg["study"]["eval_periods"]:
        pr = {"range": [per["start"], per["end"]], "used_before": per["used_before"], "variants": {}}
        tabs = {}
        for v in cfg["study"]["eval"]["variants"]:
            runs = [out / per["name"] / f"{b['name']}__{v}" for b in p[per["name"]]]
            s, ep, trig = run_summary(runs)
            pr["variants"][v] = s
            tabs[v] = ep.with_columns(pl.lit(per["name"]).alias("period"), pl.lit(v).alias("variant"))
            eps_all.append(tabs[v])
            trig_all.append(trig.with_columns(pl.lit(per["name"]).alias("period"), pl.lit(v).alias("variant")))
        if "adverse" in tabs:
            # episodes are paired by (fragment order, env, episode): same seeds, same starts
            j = tabs["central"].with_row_index("k").join(tabs["adverse"].with_row_index("k"), on="k", suffix="_a")
            if not (j["t0"] == j["t0_a"]).all():
                raise ValueError("central / adverse episodes not paired")
            d = (j["pnl_a"] - j["pnl"]).to_numpy()
            pr["adverse_minus_central"] = {"mean_pnl_diff": float(d.mean()), "ci95": boot_ci(d),
                                           "parts": {k: float((j[f"{k}_a"] - j[k]).mean())
                                                     for k in ("move", "exec", "fees", "funding")}}
        res["periods"][per["name"]] = pr
    atomic_write_parquet(pl.concat(eps_all), out / "episodes.parquet")
    atomic_write_parquet(pl.concat(trig_all), out / "triggers.parquet")
    if a.measure:
        res["measure"] = json.loads((Path(a.measure) / "measure_summary.json").read_text(encoding="utf-8"))
    res["mark_resolution"] = mark_resolution(p)
    atomic_write_json(res, out / "report.json")
    (out / "tables.md").write_text(tables(res), encoding="utf-8")
    print(json.dumps({k: {v: {"mean_pnl": s["mean_pnl"], "split": s["pnl_split_per_episode"], "exits": s["exits"]}
                          for v, s in pr["variants"].items()} for k, pr in res["periods"].items()}, indent=1))
    return 0


def md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    cols = cols or list(rows[0])

    def f(x):
        if isinstance(x, float):
            return f"{x:,.4f}" if abs(x) < 10 else f"{x:,.1f}"
        return str(x)
    head = "| " + " | ".join(cols) + " |\n| " + " | ".join("---" if i == 0 else "---:" for i in range(len(cols))) + " |\n"
    return head + "".join("| " + " | ".join(f(r.get(c, "")) for c in cols) + " |\n" for r in rows)


def tables(res: dict) -> str:
    """Markdown tables of report.json (per period x variant)."""
    pnl, ex, trg, ordr, dep, mix = [], [], [], [], [], []
    for k, pr in res["periods"].items():
        for v, s in pr["variants"].items():
            p = s["pnl_split_per_episode"]
            pnl.append({"period": k, "variant": v, "episodes": s["episodes"], "PnL net": p["pnl"],
                        "BTC move": p["move"], "exec vs mark": p["exec"], "fees": -p["fees"], "funding": p["funding"],
                        "bad debt": p["bad_debt"], "turnover USD": p["turnover"], "share > 0": s["share_positive"],
                        "residual max": s["max_abs_residual_episode"]})
            e = s["exits"]
            ex.append({"period": k, "variant": v, "SL exits": e["sl"], "SL partial": e["sl_partial"], "TP exits": e["tp"],
                       "TP partial": e["tp_partial"], "auto-cancelled": e["auto_cancel"], "taker fills": s["fills"]["taker"],
                       "maker fills": s["fills"]["maker"], "liquidations": s["liquidations"]})
            for kind in ("SL", "TP"):
                d = s["trigger_vs_fill_bps"][kind]
                for what in ("mark_vs_threshold", "fill_vs_threshold", "fill_vs_mark"):
                    q = d[what]
                    if q.get("n"):
                        trg.append({"period": k, "variant": v, "kind": kind, "measure": what, "n": q["n"],
                                    "p5": q["p5"], "median": q["median"], "mean": q["mean"], "p95": q["p95"],
                                    "max": q["max"]})
            o = s["orders"]
            r = o["req_notional_usd"]
            ordr.append({"period": k, "variant": v, "orders": o["steps"], "filled": o["filled_steps"],
                         "median USD": r.get("median", 0.0), "p95 USD": r.get("p95", 0.0), "max USD": r.get("max", 0.0),
                         "> 4000 USD": o["gt_4000_usd"], "reversals": o["reversals"],
                         "reversals filled": o["reversals_filled"], "MARGIN rejects": o["margin_rejects"]})
            dp = s["depth"]
            dep.append({"period": k, "variant": v, "filled BTC": dp["fill_btc"], "unverified depth BTC": dp["unverified_depth_btc"],
                        "missing depth BTC": dp["depth_missing_btc"], "data-limited steps": dp["data_limited_steps"],
                        "stale-depth steps": dp["depth_stale_steps"]})
            am = s["action_mix"]
            mix.append({"period": k, "variant": v, **{f"o{a}": x for a, x in am["order"].items()},
                        "in position": am["share_steps_in_position"], "SL active": am["share_steps_sl_active"],
                        "TP active": am["share_steps_tp_active"]})
    pair = [{"period": k, "adverse - central PnL": pr["adverse_minus_central"]["mean_pnl_diff"],
             "ci95 lo": pr["adverse_minus_central"]["ci95"][0], "ci95 hi": pr["adverse_minus_central"]["ci95"][1],
             **{f"d {x}": y for x, y in pr["adverse_minus_central"]["parts"].items()}}
            for k, pr in res["periods"].items() if "adverse_minus_central" in pr]
    out = ["## PnL per episode (USD, start 100 USDC)", md_table(pnl), "## Exits and fills", md_table(ex),
           "## Trigger vs fill (bps; positive = worse for the trader)", md_table(trg) if trg else "(no triggers)",
           "## Orders (order element)", md_table(ordr), "## Depth and data limits", md_table(dep),
           "## Action mix (order element index; 0 noop, 1 close, 2-5 buy 0.1/0.25/0.5/1, 6-9 sell)", md_table(mix),
           "## Paired adverse - central", md_table(pair) if pair else ""]
    return "\n\n".join(out) + "\n"


def mark_resolution(p: dict) -> dict:
    """Spacing of the mark updates in every built fragment (the only times a trigger can fire)."""
    gaps = []
    for v in p.values():
        for b in v:
            with np.load(rldata.RL_ROOT / "fragments" / b["name"] / "market.npz") as z:
                gaps.append(np.diff(z["mk_t"]) / NS)
    g = np.concatenate(gaps)
    return {"n_updates": int(g.size + len(gaps)), "median_s": float(np.median(g)), "p1_s": float(np.percentile(g, 1)),
            "p99_s": float(np.percentile(g, 99)), "max_s": float(g.max()), "share_gt_61s": float((g > 61).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.taker")
    ap.add_argument("--config", default=str(CFG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    f = sub.add_parser("fragments")
    f.add_argument("--workers", type=int, default=4)
    for c in ("measure", "train"):
        s = sub.add_parser(c)
        s.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--policy", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--measure", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        p = plan(_cfg(a.config))
        print(json.dumps({k: [b["name"] for b in v] for k, v in p.items()}, indent=1))
        return 0
    return {"fragments": cmd_fragments, "measure": cmd_measure, "train": cmd_train, "eval": cmd_eval,
            "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
