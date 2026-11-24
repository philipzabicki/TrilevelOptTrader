"""Old vs new taker execution on later development days with hidden snapshots (trilevel_v1.rl.execdepth validate).

Days: execdepth.val_days() (2026-03-01 .. 2026-06-14, every 5th day with snapshots; not used by the depth curve fit,
not calibration days of the hyb model). Reference: the order walked on the fresh 20-level S3 snapshot at its arrival
(age <= 1 s; the same requested lots and the same IOC limit). Then every snapshot in (t - A, t + 2 s] around the
order is removed (A = hidden age, `fresh` = none removed) and identical scripted orders run through the engine:

  old        cal central + replay_depth (rest beyond the estimated best cancelled as DEPTH_NO_DATA when the replay
             levels are older than 6 s)
  new        cal central + depth curve (central = median), missing depth filled, anchored at the hyb best estimate
  new_worse  the same with the worse (90th percentile) curve

Scenarios (one order each, decision every PROBE_MIN minutes):
  open      flat -> buy / sell, notional Q (size 1.0 of the buying power, equity = Q / LEV)
  reverse   position of ~Q/2 opened 7 min earlier (fresh data) -> opposite order of size 1.0 (close + new side)
  sltp      position of Q opened with SL and TP at the closest grid distance; the order is the trigger's reduce-only
            IOC (limit 10 % from the mark), hidden around the trigger minute (taken from the archive mark path)
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

import hlsim

from . import data as rldata
from . import env as E
from . import execdepth as X
from . import history as H

NS = rldata.NS
PROBE_MIN = 20
AGES = {"fresh": None, "10s": 10, "60s": 60, "300s": 300}
LEV = 10
Q_OPEN = [10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 20000, 50000,
          100000, 500000, 1000000, 2000000]
Q_POS = [100, 500, 1000, 2000, 4000, 8000, 50000, 500000]
ENGINES = ("old", "new", "new_worse")
CFG = Path("configs/rl_env_taker_tpsl_v1.json")


def engine_env(engine: str, equity: float, episode_min: int) -> dict:
    cfg = E.load_config(CFG) if engine == "old" else None
    if engine != "old":
        raw = json.loads(CFG.read_text(encoding="utf-8"))
        raw["env"]["exec_beyond_best"] = "curve"
        raw["env"]["exec_depth_variant"] = "central" if engine == "new" else "worse"
        tmp = rldata.RL_ROOT / "tmp" / f"cfg_{engine}.json"
        tmp.write_text(json.dumps(raw), encoding="utf-8")
        cfg = E.load_config(tmp)
    env = dict(cfg["env"])
    env.update(equity0_usd=float(equity), episode_len_ms=episode_min * 60_000, data_limit_continue=True)
    return env


def day_arrays(day: dt.date) -> tuple[dict, dict]:
    s = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    lo, e = s - dt.timedelta(hours=1), s + dt.timedelta(days=1)
    book = H.load_snapshots(lo, e)
    tr = rldata.load_trades(lo, e)
    mk, fund = rldata.load_ctx(lo, e)
    fees = rldata.fee_rates(lo, e)
    meta = {"levels": rldata.LEVELS, "max_leverage": 40, "maintenance_margin_rate": 1.0 / 80,
            "min_order_notional_usd": 10.0, **fees, "t_end_ns": int(e.timestamp()) * NS}
    return {**book, **tr, **mk, **fund}, meta


def hidden_market(arr: dict, meta: dict, t_hide: np.ndarray, age_s):
    if age_s is None:
        return hlsim.HlMarket(arr, meta)
    st = arr["snap_t"]
    keep = np.ones(st.size, bool)
    for t in t_hide:
        keep[(st > t - age_s * NS) & (st <= t + 2 * NS)] = False
    a2 = dict(arr)
    for k in ("snap_t", "bid_px", "bid_sz", "ask_px", "ask_sz", "bid_n", "ask_n"):
        if k in a2:
            a2[k] = arr[k][keep]
    return hlsim.HlMarket(a2, meta)


def ref_walk(arr: dict, t_arr: np.ndarray, side: np.ndarray, lots: np.ndarray, lim: np.ndarray) -> dict:
    """Reference: the order on the fresh snapshot at its arrival (all 20 levels, no trade adjustment)."""
    k = np.searchsorted(arr["snap_t"], t_arr, side="right") - 1
    age = (t_arr - arr["snap_t"][np.clip(k, 0, None)]) / NS
    out = {"ref_age_s": age, "ref_fill": np.zeros(len(t_arr), np.int64), "ref_cost": np.zeros(len(t_arr)),
           "ref_trunc": np.zeros(len(t_arr), bool), "ref_book_usd": np.zeros(len(t_arr))}
    for sg, kp, ks in ((1, "ask_px", "ask_sz"), (-1, "bid_px", "bid_sz")):
        m = side == sg
        if not m.any():
            continue
        px, sz = arr[kp][k[m]], arr[ks][k[m]]
        f, c, tr, _ = X.walk(px, sz, lots[m], lim[m], sg)
        out["ref_fill"][m], out["ref_cost"][m], out["ref_trunc"][m] = f, c, tr
        ok = (px > 0) & (sz > 0)
        out["ref_book_usd"][m] = (np.where(ok, px / rldata.PX_SCALE * sz / rldata.SZ_SCALE, 0)).sum(1)
    return out


def limit_ticks(mark: np.ndarray, side: np.ndarray, prot: float) -> np.ndarray:
    raw = mark * (1 + side * prot) * rldata.PX_SCALE
    return np.where(side > 0, np.floor(raw), np.ceil(raw)).astype(np.int64)


def mark_at(arr, t):
    i = np.searchsorted(arr["mk_t"], t, side="right") - 1
    return arr["mark_px"][i]


def run_orders(market, env: dict, t0: list[int], steps: int, act_seq) -> list[dict]:
    core = hlsim.HlEnv(market, env, len(t0), 14)
    core.reset_at(t0)
    outs = []
    for k in range(steps):
        outs.append(core.step(np.ascontiguousarray(act_seq(k), np.int64)))
    return outs


def scen_open(day, arr, meta, s0):
    t_dec = s0 + (np.arange(10, 1440 - 30, PROBE_MIN) * 60 * NS)
    rows = []
    for age_name, age in AGES.items():
        mk = hidden_market(arr, meta, t_dec, age)
        for q in Q_OPEN:
            for eng in ENGINES:
                env = engine_env(eng, q / LEV, 5)
                nf = len(env["size_fracs"])
                lev = env["leverages"].index(LEV)
                t0 = [int(t) for t in t_dec for _ in (0, 1)]
                sides = np.array([1, -1] * len(t_dec))
                acts = np.array([[2 + (0 if s > 0 else nf) + nf - 1, lev, 0, 0] for s in sides])
                o = run_orders(mk, env, t0, 1, lambda k: acts)[0]
                rows.append(pl.DataFrame({"day": day.isoformat(), "scenario": "open", "age": age_name, "engine": eng,
                                          "q_usd": float(q), "t_arr": np.array(t0) + 300_000_000, "side": sides,
                                          "req": np.asarray(o["act_req_lots"]), "fill": np.asarray(o["act_fill_lots"]),
                                          "notional": np.asarray(o["act_fill_notional"]),
                                          "pos_before": np.zeros(len(t0), np.int64), "pos_after": np.asarray(o["pos_after"]),
                                          "reason": np.asarray(o["act_reason"]), "status": np.asarray(o["act_status"]), "curve_lots": np.asarray(o["curve_lots"]),
                                          "depth_missing": np.asarray(o["depth_missing_lots"]), "prot": 0.01}))
    return rows


def scen_reverse(day, arr, meta, s0):
    t_dec = s0 + (np.arange(10, 1440 - 30, PROBE_MIN) * 60 * NS)
    rows = []
    for age_name, age in AGES.items():
        mk = hidden_market(arr, meta, t_dec, age)
        for q in Q_POS:
            for eng in ENGINES:
                env = engine_env(eng, q / LEV, 10)
                nf = len(env["size_fracs"])
                half = env["size_fracs"].index(0.5)
                lev = env["leverages"].index(LEV)
                t0 = [int(t - 7 * 60 * NS) for t in t_dec for _ in (0, 1)]
                sides = np.array([1, -1] * len(t_dec))           # side of the reversing order
                opens = np.array([[2 + (nf if s > 0 else 0) + half, lev, 0, 0] for s in sides])
                rev = np.array([[2 + (0 if s > 0 else nf) + nf - 1, lev, 0, 0] for s in sides])
                hold = np.array([[0, lev, 0, 0]] * len(sides))
                outs = run_orders(mk, env, t0, 8, lambda k: opens if k == 0 else rev if k == 7 else hold)
                o = outs[7]
                rows.append(pl.DataFrame({"day": day.isoformat(), "scenario": "reverse", "age": age_name, "engine": eng,
                                          "q_usd": float(q), "t_arr": np.array(t0) + 7 * 60 * NS + 300_000_000,
                                          "side": sides, "req": np.asarray(o["act_req_lots"]),
                                          "fill": np.asarray(o["act_fill_lots"]), "notional": np.asarray(o["act_fill_notional"]),
                                          "pos_before": np.asarray(o["pos_before"]), "pos_after": np.asarray(o["pos_after"]),
                                          "reason": np.asarray(o["act_reason"]), "status": np.asarray(o["act_status"]), "curve_lots": np.asarray(o["curve_lots"]),
                                          "depth_missing": np.asarray(o["depth_missing_lots"]), "prot": 0.01}))
    return rows


def scen_sltp(day, arr, meta, s0):
    """Positions opened every PROBE_MIN minutes with SL and TP at the closest distance; the trigger minute comes from
    the archive mark path (first minute mark crossing +/- d from the mark at arrival), kept when it falls within 15
    minutes and the hidden windows do not overlap."""
    env0 = engine_env("old", 1000.0, 20)
    d_bp = env0["sl_bps"][0]
    t_open = s0 + (np.arange(10, 1440 - 30, PROBE_MIN) * 60 * NS)
    mt, mp = arr["mk_t"], arr["mark_px"]
    keep, t_trig, sides = [], [], []
    for side in (1, -1):
        for t in t_open:
            m0 = mark_at(arr, t + 300_000_000)
            w = (mt > t + 300_000_000) & (mt <= t + 15 * 60 * NS)
            hit = np.flatnonzero(w & ((mp >= m0 * (1 + d_bp * 1e-4)) | (mp <= m0 * (1 - d_bp * 1e-4))))
            if hit.size:
                keep.append(int(t))
                t_trig.append(int(mt[hit[0]]))
                sides.append(side)
    if not keep:
        return []
    keep, t_trig, sides = np.array(keep), np.array(t_trig), np.array(sides)
    rows = []
    for age_name, age in AGES.items():
        # one hidden window per trigger time (windows of long and short positions on the same probe coincide)
        mk = hidden_market(arr, meta, np.unique(t_trig), age)
        for q in Q_POS:
            for eng in ENGINES:
                env = engine_env(eng, q / LEV, 20)
                nf = len(env["size_fracs"])
                lev = env["leverages"].index(LEV)
                opens = np.array([[2 + (0 if s > 0 else nf) + nf - 1, lev, 2, 2] for s in sides])
                hold = np.array([[0, lev, 0, 0]] * len(sides))
                outs = run_orders(mk, env, [int(x) for x in keep], 20, lambda k: opens if k == 0 else hold)
                rec = {k: np.zeros(len(keep)) for k in ("req", "fill", "notional", "pos_before", "pos_after", "t_arr",
                                                        "curve_lots", "kind")}
                seen = np.zeros(len(keep), bool)
                pos_prev = np.asarray(outs[0]["pos_after"], float)
                for o in outs[1:]:
                    for kind, pre in ((1, "sl_"), (2, "tp_")):
                        n = np.asarray(o[pre + "n"]) > 0
                        new = n & ~seen
                        rec["req"][new] = np.asarray(o[pre + "req_lots"])[new]
                        rec["fill"][new] = np.asarray(o[pre + "fill_lots"])[new]
                        rec["notional"][new] = np.asarray(o[pre + "fill_notional"])[new]
                        rec["t_arr"][new] = np.asarray(o[pre + "trig_t"])[new]
                        rec["pos_before"][new] = pos_prev[new]
                        rec["pos_after"][new] = np.asarray(o["pos_after"])[new]
                        rec["curve_lots"][new] = np.asarray(o["curve_lots"])[new]
                        rec["kind"][new] = kind
                        seen |= new
                    pos_prev = np.asarray(o["pos_after"], float)
                ok = seen
                rows.append(pl.DataFrame({"day": day.isoformat(), "scenario": "sltp", "age": age_name, "engine": eng,
                                          "q_usd": float(q), "t_arr": rec["t_arr"][ok].astype(np.int64),
                                          "side": -sides[ok], "req": rec["req"][ok].astype(np.int64),
                                          "fill": rec["fill"][ok].astype(np.int64), "notional": rec["notional"][ok],
                                          "pos_before": rec["pos_before"][ok].astype(np.int64),
                                          "pos_after": rec["pos_after"][ok].astype(np.int64),
                                          "reason": np.zeros(int(ok.sum()), np.int64),
                                          "curve_lots": rec["curve_lots"][ok].astype(np.int64),
                                          "depth_missing": np.zeros(int(ok.sum()), np.int64), "prot": 0.10,
                                          "trigger": rec["kind"][ok].astype(np.int64)}))
    return rows


def add_reference(df: pl.DataFrame, arr: dict) -> pl.DataFrame:
    t = df["t_arr"].to_numpy()
    side = df["side"].to_numpy()
    lots = df["req"].to_numpy()
    mark = mark_at(arr, t)
    lim = np.where(df["prot"].to_numpy() > 0.05, limit_ticks(mark, side, 0.10), limit_ticks(mark, side, 0.01))
    r = ref_walk(arr, t, side, lots, lim)
    return df.with_columns(**{k: pl.Series(v) for k, v in r.items()}, mark=pl.Series(mark))


def run_day(day: dt.date) -> pl.DataFrame:
    arr, meta = day_arrays(day)
    s0 = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp()) * NS
    parts = scen_open(day, arr, meta, s0) + scen_reverse(day, arr, meta, s0) + scen_sltp(day, arr, meta, s0)
    df = pl.concat(parts, how="diagonal_relaxed")
    return add_reference(df, arr)


def main() -> None:
    from hlhist.io import atomic_write_parquet
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    X.RUN.mkdir(parents=True, exist_ok=True)
    parts = []
    for d in X.val_days():
        p = X.RUN / f"val_{d:%Y%m%d}.parquet"
        if not p.exists():
            atomic_write_parquet(run_day(d), p)
        parts.append(pl.read_parquet(p))
        print(d, parts[-1].height, flush=True)
    atomic_write_parquet(pl.concat(parts, how="diagonal_relaxed"), X.RUN / "validation.parquet")
