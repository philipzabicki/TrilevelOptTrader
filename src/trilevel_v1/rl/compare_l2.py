"""Same decisions, two book sources: S3 l2Book (~5.4 s, 20 levels) + fills vs Tardis L2 (~0.5 s, 5 levels) + fills.

    python -m trilevel_v1.rl.compare_l2 --config configs/rl_compare_l2_tardis_v1.json --out <dir>

Both replays share trades, mark / oracle, funding, fees, the decision grid (every minute from
`compare.first_decision_utc`), observation delay and action latency; only the book snapshots differ.

1. IOC probes (instant execution): at every decision time and for every probe variant (side x price step x size
   fraction x target leverage) a fresh 100 USDC account sends one IOC; per pair the filled quantity and average
   price are compared and every outcome is classified FULL / PARTIAL / NO_FILL / REJECT, with the reason for a
   shortfall: BOOK_LIMIT (a visible level beyond the limit price exists: the book does not allow more) or NO_DATA
   (the visible levels ran out before the limit, or the side was empty: liquidity there is unknown to the replay).
2. Scenario: one 100 USDC account per replay runs the same scripted (order, leverage) actions through the day:
   open, leverage up / down with the position open, increase, reduce, close, open short, reverse, a non-crossing
   IOC, close, leverage change while flat. Each decision's actual effect is classified from the engine state.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

import hlsim
from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data as rldata
from . import env as E

STATUS = {0: "NONE", 1: "FULL", 2: "PARTIAL", 3: "NO_FILL", 4: "REJECT", 5: "RESTED"}
REASON = {0: "", 1: "BOOK_LIMIT", 2: "NO_DATA"}
OP = {"NOOP": 0, "CANCEL_ALL": 1, "CLOSE": 2, "GTC": 3, "ALO": 4, "IOC": 5}

# scripted cycle: (label, op, side, step, size_frac, target leverage or None = keep the current one)
CYCLE = [
    ("open long", "IOC", 1, 1, 0.5, 3),
    ("leverage up, position open", "NOOP", 0, 0, 0.0, 10),
    ("leverage down, position open", "NOOP", 0, 0, 0.0, 2),
    ("increase long", "IOC", 1, 1, 0.25, None),
    ("reduce long", "IOC", -1, 1, 0.1, None),
    ("close", "CLOSE", 0, 0, 0.0, None),
    ("open short", "IOC", -1, 1, 0.5, 5),
    ("leverage down to 1x, short open", "NOOP", 0, 0, 0.0, 1),
    ("reverse to long", "IOC", 1, 1, 1.0, None),
    ("IOC sell above the bid (cannot cross)", "IOC", -1, -1, 0.25, None),
    ("close", "CLOSE", 0, 0, 0.0, None),
    ("leverage change while flat", "NOOP", 0, 0, 0.0, 1),
]
PROBE_STEPS = (-1, 0, 1, 5, 20)
PROBE_FRACS = (0.25, 1.0)
PROBE_LEVS = (1, 40)


def counts(df: pl.DataFrame, col: str) -> dict:
    g = df.group_by(col).len().sort(col)
    return dict(zip(g[col].to_list(), map(int, g["len"].to_list())))


def action_index(cat: dict, op: str, side: int = 0, step: int = 0, frac: float = 0.0) -> int:
    o = OP[op]
    if o < 3:
        return int(np.flatnonzero(cat["op"] == o)[0])
    m = (cat["op"] == o) & (cat["side"] == side) & (cat["step"] == step) & np.isclose(cat["size_frac"], frac)
    idx = np.flatnonzero(m)
    if len(idx) != 1:
        raise ValueError(f"action {op} {side} {step} {frac} not in the catalogue")
    return int(idx[0])


def snapshot_age_ms(snap_t: np.ndarray, t: np.ndarray) -> np.ndarray:
    k = np.searchsorted(snap_t, t, side="right") - 1
    return (t - snap_t[np.maximum(k, 0)]) / 1e6


# ------------------------------------------------------------------------------------------------ probes
def run_probes(market, arrays, env_cfg: dict, t_dec: np.ndarray) -> pl.DataFrame:
    cfg1 = dict(env_cfg, episode_len_ms=env_cfg["decision_interval_ms"])
    variants = [(s, st, f, lv) for s in (1, -1) for st in PROBE_STEPS for f in PROBE_FRACS for lv in PROBE_LEVS]
    B = len(variants)
    core = hlsim.HlEnv(market, cfg1, B, 8, [])
    cat = core.catalog()
    levs = list(core.leverages)
    act = np.array([[action_index(cat, "IOC", s, st, f), levs.index(lv)] for s, st, f, lv in variants], np.int64)
    cols = {k: [] for k in ("t_decision", "variant", "side", "step", "size_frac", "lev", "req_lots", "fill_lots",
                            "fill_notional", "status", "reason", "reject", "lev_reject", "mark")}
    for t in t_dec:
        core.reset_at([int(t)] * B)
        o = core.step(act)
        cols["t_decision"].append(np.full(B, t, np.int64))
        cols["variant"].append(np.arange(B))
        for k, j in (("side", 0), ("step", 1), ("size_frac", 2), ("lev", 3)):
            cols[k].append(np.array([v[j] for v in variants]))
        cols["req_lots"].append(o["act_req_lots"])
        cols["fill_lots"].append(o["act_fill_lots"])
        cols["fill_notional"].append(o["act_fill_notional"])
        cols["status"].append(o["act_status"])
        cols["reason"].append(o["act_reason"])
        cols["reject"].append(np.where(o["act_status"] == 4, o["last_reject"], 0))
        cols["lev_reject"].append(o["lev_reject"])
        cols["mark"].append(o["mark_before"])
    df = pl.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    t_arr = df["t_decision"].to_numpy() + int(round(env_cfg["action_latency_ms"] * 1e6))
    return df.with_columns(pl.Series("snapshot_age_ms_at_arrival", snapshot_age_ms(arrays["snap_t"], t_arr)),
                           (pl.col("fill_notional") / (pl.col("fill_lots") / 1e5)).alias("avg_px"))


def compare_probes(a: pl.DataFrame, b: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    key = ["t_decision", "variant"]
    j = a.join(b, on=key, suffix="_tz", how="inner", validate="1:1")
    if j.height != a.height or j.height != b.height:
        raise RuntimeError("probe grids differ between the replays")
    j = j.with_columns(
        (pl.col("side") * (pl.col("avg_px_tz") - pl.col("avg_px")) / pl.col("avg_px") * 1e4).alias("px_diff_bps"),
        (pl.col("fill_lots_tz") - pl.col("fill_lots")).alias("fill_diff_lots"),
        (pl.col("req_lots_tz") - pl.col("req_lots")).alias("req_diff_lots"),
        pl.col("status").replace_strict(STATUS, return_dtype=pl.Utf8).alias("status_s3"),
        pl.col("status_tz").replace_strict(STATUS, return_dtype=pl.Utf8).alias("status_tardis"),
        pl.col("reason").replace_strict(REASON, return_dtype=pl.Utf8).alias("reason_s3"),
        pl.col("reason_tz").replace_strict(REASON, return_dtype=pl.Utf8).alias("reason_tardis"))

    def outcome_counts(df, st, rs):
        lab = pl.when(pl.col(rs) != "").then(pl.col(st) + "/" + pl.col(rs)).otherwise(pl.col(st)).alias("outcome")
        return counts(df.with_columns(lab), "outcome")

    both = j.filter((pl.col("fill_lots") > 0) & (pl.col("fill_lots_tz") > 0))
    q = lambda s: {k: float(v) for k, v in zip(("p01", "p10", "p50", "p90", "p99"),  # noqa: E731
                                                np.percentile(s.to_numpy(), [1, 10, 50, 90, 99]))} if len(s) else {}
    summ = {
        "probes_per_replay": j.height,
        "outcomes": {"s3": outcome_counts(j, "status_s3", "reason_s3"),
                     "tardis": outcome_counts(j, "status_tardis", "reason_tardis")},
        "status_crosstab_s3_rows_tardis_cols": {
            s3: counts(j.filter(pl.col("status_s3") == s3), "status_tardis") for s3 in j["status_s3"].unique().sort()},
        "same_status_share": float((j["status"] == j["status_tz"]).mean()),
        "both_filled": {"n": both.height,
                        "same_fill_qty_share": float((both["fill_diff_lots"] == 0).mean()) if both.height else None,
                        "same_avg_px_share": float((both["px_diff_bps"].abs() < 1e-9).mean()) if both.height else None,
                        "px_diff_bps_quantiles": q(both["px_diff_bps"]),
                        "px_diff_bps_mean": float(both["px_diff_bps"].mean()) if both.height else None,
                        "fill_diff_btc_quantiles": q(both["fill_diff_lots"] / 1e5)},
        "requested_qty_differs_share": float((j["req_diff_lots"] != 0).mean()),
        "by_step": {},
    }
    for st in PROBE_STEPS:
        s = j.filter(pl.col("step") == st)
        sb = s.filter((pl.col("fill_lots") > 0) & (pl.col("fill_lots_tz") > 0))
        summ["by_step"][str(st)] = {
            "n": s.height, "s3": outcome_counts(s, "status_s3", "reason_s3"),
            "tardis": outcome_counts(s, "status_tardis", "reason_tardis"),
            "same_status_share": float((s["status"] == s["status_tz"]).mean()),
            "px_diff_bps_mean": float(sb["px_diff_bps"].mean()) if sb.height else None,
            "px_diff_abs_bps_mean": float(sb["px_diff_bps"].abs().mean()) if sb.height else None,
            "fill_ratio_mean_s3": float((s["fill_lots"] / s["req_lots"]).filter(s["req_lots"] > 0).mean()),
            "fill_ratio_mean_tardis": float((s["fill_lots_tz"] / s["req_lots_tz"]).filter(s["req_lots_tz"] > 0).mean())}
    return j, summ


# ------------------------------------------------------------------------------------------------ scenario
def classify(pos0: int, pos1: int) -> str:
    if pos0 == pos1:
        return "unchanged"
    if pos0 == 0:
        return "open"
    if pos1 == 0:
        return "close"
    if np.sign(pos0) != np.sign(pos1):
        return "reverse"
    return "increase" if abs(pos1) > abs(pos0) else "reduce"


def run_scenario(market, env_cfg: dict, t0: int, n: int) -> tuple[pl.DataFrame, dict]:
    cfg = dict(env_cfg, episode_len_ms=n * env_cfg["decision_interval_ms"])
    core = hlsim.HlEnv(market, cfg, 1, 1, [0])
    cat = core.catalog()
    levs = list(core.leverages)
    o = core.reset_at([t0])
    rows = []
    for i in range(n):
        label, op, side, step, frac, lev = CYCLE[i % len(CYCLE)]
        a = action_index(cat, op, side, step, frac)
        lev_before = int(o["lev"][0])
        li = levs.index(lev) if lev is not None else levs.index(lev_before)
        o = core.step(np.array([[a, li]], np.int64))
        rows.append({"decision": i, "t_decision": int(o["t_before"][0]), "label": label, "op": op,
                     "target_lev": levs[li], "lev_before": lev_before, "lev_after": int(o["lev"][0]),
                     "lev_changed": bool(o["lev_changed"][0]), "lev_reject": int(o["lev_reject"][0]),
                     "pos_before": int(o["pos_before"][0]), "pos_after_action_window": int(o["pos_after"][0]),
                     "effect": classify(int(o["pos_before"][0]), int(o["pos_after"][0])),
                     "status": STATUS[int(o["act_status"][0])], "reason": REASON[int(o["act_reason"][0])],
                     "reject": int(o["last_reject"][0]) if o["act_status"][0] == 4 else 0,
                     "req_lots": int(o["act_req_lots"][0]), "fill_lots": int(o["act_fill_lots"][0]),
                     "fill_notional": float(o["act_fill_notional"][0]),
                     "equity_before": float(o["equity_before"][0]), "equity_after": float(o["equity_after"][0]),
                     "margin_after": float(o["margin_after"][0]), "fees": float(o["fees"][0]),
                     "funding": float(o["funding"][0]), "realized": float(o["realized"][0]),
                     "upnl_before": float(o["upnl_before"][0]), "upnl_after": float(o["upnl_after"][0]),
                     "bad_debt": float(o["bad_debt"][0]), "liquidated": bool(o["liquidated"][0]),
                     "terminated": bool(o["terminated"][0])})
        if o["terminated"][0] or o["truncated"][0]:
            break
    df = pl.DataFrame(rows).with_columns(
        (pl.col("fill_notional") / (pl.col("fill_lots") / 1e5)).alias("avg_px"))
    d_eq = df["equity_after"] - df["equity_before"]
    rhs = (df["upnl_after"] - df["upnl_before"]) + df["realized"] + df["funding"] - df["fees"] + df["bad_debt"]
    tr = core.trace(0)
    return df, {"identity_max_abs_err": float((d_eq - rhs).abs().max()),
                "trace_events": int(len(tr["e_t"]))}


def compare_scenario(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    n = min(a.height, b.height)
    a, b = a.head(n), b.head(n)
    out = {"decisions": n, "final_equity": {"s3": float(a["equity_after"][-1]), "tardis": float(b["equity_after"][-1])},
           "fees": {"s3": float(a["fees"].sum()), "tardis": float(b["fees"].sum())},
           "same_effect_share": float((a["effect"] == b["effect"]).mean()),
           "same_status_share": float((a["status"] == b["status"]).mean()),
           "by_label": {}}
    for lab in dict.fromkeys(r[0] for r in CYCLE):
        ma = a["label"] == lab
        sa, sb = a.filter(ma), b.filter(ma)
        both = (sa["fill_lots"] > 0) & (sb["fill_lots"] > 0)
        pd = (sa["avg_px"] - sb["avg_px"]).filter(both).abs() / sa["avg_px"].filter(both) * 1e4
        out["by_label"][lab] = {
            "n": sa.height,
            "effect_s3": counts(sa, "effect"), "effect_tardis": counts(sb, "effect"),
            "status_s3": counts(sa, "status"), "status_tardis": counts(sb, "status"),
            "lev_refused_s3": int((sa["lev_reject"] != 0).sum()), "lev_refused_tardis": int((sb["lev_reject"] != 0).sum()),
            "same_effect_share": float((sa["effect"] == sb["effect"]).mean()),
            "both_filled": int(both.sum()),
            "abs_px_diff_bps_mean": float(pd.mean()) if len(pd) else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.compare_l2")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = E.load_config(a.config)
    cc = cfg["compare"]
    t0 = int(rldata._utc(cc["first_decision_utc"]).timestamp() * rldata.NS)
    n = int(cc["decisions"])
    iv = int(cfg["env"]["decision_interval_ms"] * 1e6)
    t_dec = t0 + np.arange(n, dtype=np.int64) * iv
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probes, scen, scen_info, metas = {}, {}, {}, {}
    for name, frag in cc["fragments"].items():
        arrays, meta = rldata.load_fragment(frag)
        market = hlsim.HlMarket(arrays, meta)
        metas[name] = {"fragment": frag, "sha256": meta["sha256"], "snapshots": meta["counts"]["snapshots"],
                       "levels_present": meta.get("levels_present", meta["levels"])}
        probes[name] = run_probes(market, arrays, cfg["env"], t_dec)
        scen[name], scen_info[name] = run_scenario(market, cfg["env"], t0, n)
        atomic_write_parquet(probes[name], out / f"probes_{name}.parquet")
        atomic_write_parquet(scen[name], out / f"scenario_{name}.parquet")
    joined, psum = compare_probes(probes["s3"], probes["tardis"])
    atomic_write_parquet(joined, out / "probes_paired.parquet")
    age = {k: {q: float(np.percentile(v["snapshot_age_ms_at_arrival"].to_numpy(), p))
               for q, p in (("p50", 50), ("p90", 90), ("max", 100))} for k, v in probes.items()}
    summary = {"config": a.config, "config_status": cfg["status"], "fragments": metas,
               "decision_grid_utc": [dt.datetime.fromtimestamp(t_dec[0] / 1e9, dt.timezone.utc).isoformat(),
                                     dt.datetime.fromtimestamp(t_dec[-1] / 1e9, dt.timezone.utc).isoformat()],
               "obs_delay_ms": cfg["env"]["obs_delay_ms"], "action_latency_ms": cfg["env"]["action_latency_ms"],
               "equity0_usd": cfg["env"]["equity0_usd"],
               "probe_variants": {"side": [1, -1], "step": list(PROBE_STEPS), "size_frac": list(PROBE_FRACS),
                                  "lev": list(PROBE_LEVS)},
               "snapshot_age_ms_at_arrival": age, "probes": psum,
               "scenario": {"cycle": [r[0] for r in CYCLE], "engine_checks": scen_info,
                            **compare_scenario(scen["s3"], scen["tardis"])},
               "command": " ".join(sys.argv)}
    atomic_write_json(summary, out / "summary.json")
    print(json.dumps({k: summary[k] for k in ("snapshot_age_ms_at_arrival",)}, indent=1))
    print(json.dumps(psum["outcomes"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
