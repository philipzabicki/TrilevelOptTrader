"""Longer replays on identical actions: current S3 replay vs the calibrated execution model (central / adverse).

    python -m trilevel_v1.rl.execreplay --config configs/rl_exec_replay_v1.json --out <dir>

Per fragment and execution variant one 100 USDC account runs (1) the scripted cycle of
`compare_l2.CYCLE` (open, leverage up / down with the position open, increase, reduce, close, open short, leverage
down, reverse, non-crossing IOC, close, leverage change while flat) over every decision of the fragment and
(2) a fixed pseudo-random action stream (seeded, generated once, identical for every variant). Order-element
outcomes are split into exchange-rule rejects (minimum value, size rounding to zero lots, margin, price tick,
no position, leverage-decrease margin = ASSUMED rule), market outcomes (book limit, replay no-data) and data
limitations of the calibrated model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

import hlsim
from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data as rldata
from . import env as E
from .compare_l2 import CYCLE, OP, STATUS, action_index, classify

REJECT = {0: "", 1: "PRICE_TICK", 2: "SIZE_ZERO", 3: "MIN_NOTIONAL", 4: "MARGIN", 5: "ALO_CROSS", 6: "NO_BOOK",
          7: "MAX_ORDERS", 9: "NO_POSITION", 10: "IOC_NO_FILL", 11: "LEVERAGE_MARGIN_assumed"}
RULE = {"PRICE_TICK", "SIZE_ZERO", "MIN_NOTIONAL", "MARGIN", "MAX_ORDERS", "NO_POSITION", "ALO_CROSS"}
REASON = {0: "", 1: "BOOK_LIMIT", 2: "NO_DATA", 3: "DATA_LIMIT"}
DLIM = {0: "", 1: "S3_GAP", 2: "UNCALIBRATED", 3: "BEYOND_BEST", 4: "NO_TRADE"}


VARIANTS = ("s3", "hyb_c", "hyb_a", "hyb_c_deep", "hyb_a_deep")


def variant_env(env: dict, variant: str, table: str) -> dict:
    if variant == "s3":
        return {**env, "exec_model": "s3"}
    return E.resolve_exec({**env, "exec_model": "cal", "exec_cal": table,
                           "exec_variant": "central" if variant.startswith("hyb_c") else "adverse",
                           "exec_beyond_best": "replay_depth" if variant.endswith("_deep") else "truncate"})


def random_stream(cat: dict, n_lev: int, n: int, seed: int) -> np.ndarray:
    """Mostly NOOP, otherwise IOC (any side / step / size), CLOSE, or a leverage change: fixed for all variants."""
    rng = np.random.default_rng(seed)
    ioc = np.flatnonzero(cat["op"] == OP["IOC"])
    noop, close = action_index(cat, "NOOP"), action_index(cat, "CLOSE")
    u = rng.random(n)
    a = np.where(u < 0.70, noop, np.where(u < 0.92, rng.choice(ioc, n), close))
    lev = rng.integers(0, n_lev, n)
    keep = rng.random(n) < 0.85          # keep the current leverage most of the time (index -1 = keep)
    return np.stack([a, np.where(keep, -1, lev)], 1).astype(np.int64)


# reversals at 40x from 100 USDC: each reversal IOC is ~2x the 4 000 USD position (user 2026-11-24: report IOC above
# 4 000 USD separately, a reversal can reach that size)
CYCLE_REV40 = [
    ("open long 40x, full size", "IOC", 1, 1, 1.0, 40),
    ("reverse to short, full size", "IOC", -1, 1, 1.0, None),
    ("reverse to long, full size", "IOC", 1, 1, 1.0, None),
    ("close", "CLOSE", 0, 0, 0.0, None),
    ("wait", "NOOP", 0, 0, 0.0, None),
]
KINDS = {"cycle": CYCLE, "rev40": CYCLE_REV40}


def run(market, env: dict, t0: int, n: int, actions=None, cycle=CYCLE) -> pl.DataFrame:
    cfg = dict(env, episode_len_ms=n * env["decision_interval_ms"])
    core = hlsim.HlEnv(market, cfg, 1, 1, [])
    cat = core.catalog()
    levs = list(core.leverages)
    o = core.reset_at([t0])
    rows = []
    for i in range(n):
        lev_before = int(o["lev"][0])
        if actions is None:
            label, op, side, step, frac, lev = cycle[i % len(cycle)]
            a = action_index(cat, op, side, step, frac)
            li = levs.index(lev) if lev is not None else levs.index(lev_before)
        else:
            label = "random"
            a = int(actions[i, 0])
            li = int(actions[i, 1]) if actions[i, 1] >= 0 else levs.index(lev_before)
        o = core.step(np.array([[a, li]], np.int64))
        g = {k: v[0] for k, v in o.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == 1}
        st = int(g["act_status"])
        rej = int(g["last_reject"]) if st == 4 else 0
        rows.append({"decision": i, "t_decision": int(g["t_before"]), "label": label, "op": int(cat["op"][a]),
                     "target_lev": levs[li], "lev_before": lev_before, "lev_after": int(o["lev"][0]),
                     "lev_reject": REJECT.get(int(g["lev_reject"]), str(int(g["lev_reject"]))),
                     "pos_before": int(g["pos_before"]), "pos_after": int(g["pos_after"]),
                     "effect": classify(int(g["pos_before"]), int(g["pos_after"])),
                     "status": STATUS[st], "reason": REASON.get(int(g["act_reason"]), "?"),
                     "reject": REJECT.get(rej, str(rej)),
                     "data_limit": DLIM.get(int(g["data_limit_reason"]), "?") if bool(g["data_limited"]) else "",
                     "req_lots": int(g["act_req_lots"]), "fill_lots": int(g["act_fill_lots"]),
                     "fill_notional": float(g["act_fill_notional"]), "mark_before": float(g["mark_before"]),
                     "est_px": int(g["est_px"]), "est_wide": bool(g["est_wide"]),
                     "unverified_lots": int(g["unverified_lots"]),
                     "depth_missing_lots": int(g["depth_missing_lots"]), "est_source": int(g["est_source"]),
                     "arrival_snapshot_age_s": float(g["arrival_snapshot_age_s"]),
                     "equity_before": float(g["equity_before"]), "equity_after": float(g["equity_after"]),
                     "fees": float(g["fees"]), "funding": float(g["funding"]), "realized": float(g["realized"]),
                     "upnl_before": float(g["upnl_before"]), "upnl_after": float(g["upnl_after"]),
                     "bad_debt": float(g["bad_debt"]), "liquidated": bool(g["liquidated"]),
                     "snapshot_age_s": float(g["snapshot_age_s"]),
                     "terminated": bool(g["terminated"]), "truncated": bool(g["truncated"])})
        if g["terminated"] or g["truncated"]:
            break
    df = pl.DataFrame(rows)
    side = pl.when(pl.col("pos_after") > pl.col("pos_before")).then(1).otherwise(-1)
    return df.with_columns(
        (pl.col("fill_notional") / (pl.col("fill_lots") / 1e5)).alias("avg_px"),
        # execution cost against the mark at the decision (USD, + = paid): price effect of the execution model
        (side * (pl.col("fill_notional") - pl.col("fill_lots") / 1e5 * pl.col("mark_before"))).alias("exec_vs_mark_usd"),
        pl.when(pl.col("reject").is_in(list(RULE))).then(pl.lit("rule:") + pl.col("reject"))
        .when(pl.col("reject") != "").then(pl.lit("other:") + pl.col("reject"))
        .when(pl.col("data_limit") != "").then(pl.lit("data_limit:") + pl.col("data_limit"))
        .when(pl.col("reason") != "").then(pl.lit("market:") + pl.col("status") + "/" + pl.col("reason"))
        .otherwise(pl.col("status")).alias("outcome"),
        (pl.col("req_lots") / 1e5 * pl.col("mark_before")).alias("req_notional_usd"),
        pl.col("op").is_in([OP["IOC"], OP["CLOSE"]]).alias("is_ioc"))


def summary(runs: dict[str, pl.DataFrame]) -> dict:
    base = runs["s3"]
    out = {}
    for v, df in runs.items():
        n = min(df.height, base.height)
        a, b = df.head(n), base.head(n)
        eq = df["equity_after"]
        out[v] = {"decisions": df.height, "truncated_at": int(df["decision"][-1]) if df["truncated"][-1] else None,
                  "final_equity": float(eq[-1]), "min_equity": float(eq.min()),
                  "fees": float(df["fees"].sum()), "funding": float(df["funding"].sum()),
                  "exec_vs_mark_usd": float(df["exec_vs_mark_usd"].sum()),
                  "fills": int((df["fill_lots"] > 0).sum()), "liquidations": int(df["liquidated"].sum()),
                  "outcomes": dict(zip(*[x.to_list() for x in df.group_by("outcome").len().sort("outcome")
                                         .select("outcome", "len").get_columns()])),
                  "lev_rejects": dict(zip(*[x.to_list() for x in df.filter(pl.col("lev_reject") != "")
                                            .group_by("lev_reject").len().select("lev_reject", "len").get_columns()])),
                  "est_wide_steps": int(df["est_wide"].sum()),
                  "unverified_lots": int(df["unverified_lots"].sum()),
                  "unverified_fill_share": float(df["unverified_lots"].sum() / max(int(df["fill_lots"].sum()), 1)),
                  "depth": depth_report(df),
                  "same_effect_as_s3": float((a["effect"] == b["effect"]).mean()),
                  "same_position_path_as_s3": float((a["pos_after"] == b["pos_after"]).mean()),
                  "max_abs_pos_diff_lots_vs_s3": int((a["pos_after"] - b["pos_after"]).abs().max())}
    return out


AGE_BUCKETS = [(0.0, 1.0, "<1s"), (1.0, 30.0, "1-30s"), (30.0, float("inf"), ">=30s (archive gap)")]


def depth_report(df: pl.DataFrame) -> dict:
    """Fills on levels beyond the calibrated best (unverified depth), IOC parts cancelled for missing depth data, and
    IOC (incl. CLOSE) above 4 000 USD, which a reversal at high leverage can reach from 100 USDC."""
    if "unverified_lots" not in df.columns:
        return {}
    age = pl.col("arrival_snapshot_age_s")
    out = {"fill_lots_total": int(df["fill_lots"].sum())}
    for name, col in (("deeper_level_fills", "unverified_lots"), ("depth_missing_cancels", "depth_missing_lots")):
        sub = df.filter(pl.col(col) > 0)
        out[name] = {"steps": sub.height, "lots": int(sub[col].sum()),
                     "by_arrival_snapshot_age": {lab: {"steps": int(sub.filter((age >= lo) & (age < hi)).height),
                                                       "lots": int(sub.filter((age >= lo) & (age < hi))[col].sum())}
                                                 for lo, hi, lab in AGE_BUCKETS},
                     "by_label": dict(zip(*[x.to_list() for x in sub.group_by("label").len().sort("label")
                                            .get_columns()]))}
    big = df.filter(pl.col("is_ioc") & (pl.col("req_notional_usd") > 4000))
    out["ioc_above_4000_usd"] = {
        "orders": big.height, "req_notional_usd_max": float(big["req_notional_usd"].max()) if big.height else None,
        "effects": dict(zip(*[x.to_list() for x in big.group_by("effect").len().sort("effect").get_columns()])),
        "outcomes": dict(zip(*[x.to_list() for x in big.group_by("outcome").len().sort("outcome").get_columns()])),
        "filled_share_of_requested": float(big["fill_lots"].sum() / max(int(big["req_lots"].sum()), 1)),
        "with_deeper_level_fills": int((big["unverified_lots"] > 0).sum()),
        "deeper_level_lots": int(big["unverified_lots"].sum()),
        "with_depth_missing": int((big["depth_missing_lots"] > 0).sum()),
        "depth_missing_lots": int(big["depth_missing_lots"].sum())}
    return out


def by_label(runs: dict[str, pl.DataFrame], ref: str = "hyb_c_deep", alt: str = "hyb_a_deep") -> pl.DataFrame:
    """Where central and adverse diverge: per action label, execution cost vs mark, fees, fills and effects."""
    parts = []
    for v in ("s3", ref, alt):
        df = runs[v]
        parts.append(df.group_by("label").agg(
            pl.len().alias("n"), (pl.col("fill_lots") > 0).sum().alias("fills"),
            pl.col("exec_vs_mark_usd").sum().alias("exec_vs_mark_usd"), pl.col("fees").sum().alias("fees"),
            (pl.col("equity_after") - pl.col("equity_before")).sum().alias("equity_delta"))
            .with_columns(pl.lit(v).alias("variant")))
    return pl.concat(parts).sort("label", "variant")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.execreplay")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"config": a.config, "status": cfg["status"], "command": " ".join(sys.argv), "fragments": {}}
    for frag in cfg["fragments"]:
        arrays, meta = rldata.load_fragment(frag)
        market = hlsim.HlMarket(arrays, meta)
        iv = int(cfg["env"]["decision_interval_ms"] * 1e6)
        t0 = (int(rldata._utc(meta["start"]).timestamp() * 1e9) + int(cfg["env"]["warmup_ms"] * 1e6) + iv - 1) // iv * iv
        n = int((int(rldata._utc(meta["end"]).timestamp() * 1e9) - t0) // iv) - 2
        fr = {"meta": {k: meta[k] for k in ("start", "end", "counts", "snapshot_gap_s", "sha256")}, "decisions": n}
        for kind in ("cycle", "rev40", "random"):
            runs = {}
            acts = None
            for v in VARIANTS:
                env = variant_env(cfg["env"], v, cfg["exec_table"])
                if kind == "random" and acts is None:
                    probe = hlsim.HlEnv(market, dict(env, episode_len_ms=n * cfg["env"]["decision_interval_ms"]), 1, 1, [])
                    acts = random_stream(probe.catalog(), len(probe.leverages), n, cfg["seed"])
                runs[v] = run(market, env, t0, n, acts if kind == "random" else None, KINDS.get(kind, CYCLE))
                atomic_write_parquet(runs[v], out / f"{frag}_{kind}_{v}.parquet")
            fr[kind] = summary(runs)
            bl = by_label(runs)
            atomic_write_parquet(bl, out / f"{frag}_{kind}_by_label.parquet")
            fr[kind + "_by_label"] = bl.to_dict(as_series=False)
            print(frag, kind, json.dumps({v: {k: s[k] for k in ("final_equity", "fees", "exec_vs_mark_usd",
                                                               "same_position_path_as_s3", "truncated_at")}
                                          for v, s in fr[kind].items()}), flush=True)
        res["fragments"][frag] = fr
    atomic_write_json(res, out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
