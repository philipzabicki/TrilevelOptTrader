"""Execution model for BTC-PERP IOC orders: estimate the top of the book at the order's arrival.

Three estimators, all strictly causal (only events with exchange time <= the query time are used):

  * ``s3``     the current replay: last S3 l2Book snapshot, minus the volume of every historical trade since it
               (engine rule: an aggressor buy at p removes every ask below p and its size at p). 20 levels.
  * ``trade``  simple reference: last trade price and side, plus a calibrated spread offset and a calibrated
               best size (empirical conditional medians), no snapshot at all.
  * ``cal``    the ``s3`` state corrected by empirical conditional distributions of (price error, true size)
               measured against the Tardis BBO on calibration days, by snapshot age x price move since the
               snapshot x trade activity since the snapshot. Price and size are calibrated jointly: the size is
               the conditional quantile *given the chosen price error*, so a cheap price never carries the size
               of the dearer case. Two variants: ``central`` (median price error, median size) and ``adverse``
               (75th percentile price error against the taker, 25th percentile size).

Only the best level is calibrated. A part of an order that needs deeper levels is ``UNKNOWN`` for ``trade``
and ``cal`` (the five-level check exists for one day only, 2026-07-01).

Reference: Tardis ``book_ticker`` (= Hyperliquid websocket channel ``bbo``: best bid / ask price and size,
sent when the BBO changes on a block). A query is covered when the BBO update gap around it is <= 5 s.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

from . import data as rldata
from . import history as H

NS = rldata.NS
STEP = 10                     # engine ticks per price step (1 USD; BTC is above 10 000 USD on every dev day)
BBO_MAX_GAP_NS = 5 * NS
AGE_EDGES_S = np.array([1, 2, 3, 4, 5, 6, 10, 30, 60, 120, 300, 900], float)
D_EDGES = np.array([0, 1, 2, 3, 6, 21], np.int64)        # side distance M0 best vs last trade, in steps (bins <0, 0..)
ACT_EDGES = np.array([1, 10, 100], np.int64)              # trades since the snapshot
LT_AGE_EDGES_S = np.array([1, 5, 30], float)              # age of the last trade (trade baseline)


# ----------------------------------------------------------------------------------------------- inputs
def load_trades_any(start: dt.datetime, end: dt.datetime, coin: str = "BTC") -> dict:
    """node_fills_by_block, else node_fills, else node_trades (same parquet layout), chosen per hour file."""
    root = rldata.MARKET_ROOT / coin / "trades_v2"
    files = []
    d = start.date()
    while d <= (end - dt.timedelta(microseconds=1)).date():
        have = {}
        for src in ("node_trades", "node_fills", "node_fills_by_block"):     # later wins
            for p in (root / src / f"date={d.isoformat()}").glob("*.parquet"):
                have[p.stem] = p
        files += [have[k] for k in sorted(have)]
        d += dt.timedelta(days=1)
    if not files:
        return {"tr_t": np.zeros(0, np.int64), "tr_px": np.zeros(0, np.int64), "tr_sz": np.zeros(0, np.int64),
                "tr_side": np.zeros(0, np.int8)}
    lo, hi = int(start.timestamp() * NS), int(end.timestamp() * NS)
    df = (pl.scan_parquet(files).select("time_ns", "block_number", "seq", "tid", "px_e8", "sz_e8", "side")
          .filter((pl.col("time_ns") >= lo) & (pl.col("time_ns") < hi))
          .unique(subset=["tid"], keep="first", maintain_order=True)
          .sort(["block_number", "seq", "tid"]).collect())
    t = df["time_ns"].to_numpy()
    if len(t) and (np.diff(t) < 0).any():
        o = np.argsort(t, kind="stable")
        df = df[o]
        t = df["time_ns"].to_numpy()
    if (df["px_e8"] % 10_000_000 != 0).any() or (df["sz_e8"] % 1_000 != 0).any():
        raise ValueError("trade off the tick/lot grid")
    return {"tr_t": t, "tr_px": (df["px_e8"] // 10_000_000).to_numpy(), "tr_sz": (df["sz_e8"] // 1_000).to_numpy(),
            "tr_side": np.where(df["side"].to_numpy() == "B", 1, -1).astype(np.int8)}


def load_bbo(day: dt.date) -> dict:
    df = pl.read_csv(H.tardis_path(H.BBO_DATASET, day),
                     schema_overrides={"ask_price": pl.Utf8, "bid_price": pl.Utf8, "ask_amount": pl.Utf8,
                                       "bid_amount": pl.Utf8})
    if set(df["exchange"].unique()) != {"hyperliquid"} or set(df["symbol"].unique()) != {"BTC"}:
        raise ValueError("unexpected exchange / symbol in the BBO file")

    def tick(c, scale, mult):
        return (pl.col(c).str.to_decimal(scale=scale) * mult).cast(pl.Int64)
    df = df.with_columns(tick("bid_price", 1, 10).alias("bp"), tick("ask_price", 1, 10).alias("ap"),
                         tick("bid_amount", 5, 100_000).alias("bs"), tick("ask_amount", 5, 100_000).alias("as_"),
                         (pl.col("timestamp") * 1000).alias("t"))
    t = df["t"].to_numpy()
    if (np.diff(t) < 0).any():
        raise ValueError("BBO not sorted by exchange time")
    return {"bbo_t": t, "bbo_bp": df["bp"].fill_null(0).to_numpy(), "bbo_bs": df["bs"].fill_null(0).to_numpy(),
            "bbo_ap": df["ap"].fill_null(0).to_numpy(), "bbo_as": df["as_"].fill_null(0).to_numpy(),
            "bbo_local_t": df["local_timestamp"].to_numpy() * 1000}


def day_inputs(day: dt.date, pad_s: int = 1200) -> dict:
    s = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    e = s + dt.timedelta(days=1)
    snaps = H.load_snapshots(s - dt.timedelta(seconds=pad_s), e)
    tr = load_trades_any(s - dt.timedelta(seconds=pad_s), e)
    return {"day": day, "start_ns": int(s.timestamp() * NS), "end_ns": int(e.timestamp() * NS), **snaps, **tr}


def bbo_at(bbo: dict, q: np.ndarray) -> dict:
    t = bbo["bbo_t"]
    i = np.searchsorted(t, q, side="right") - 1
    ok = (i >= 0) & (i + 1 < len(t))
    ic = np.clip(i, 0, len(t) - 1)
    gap = np.where(ok, t[np.clip(i + 1, 0, len(t) - 1)] - t[ic], np.iinfo(np.int64).max)
    ok &= gap <= BBO_MAX_GAP_NS
    return {"ok": ok, "bp": bbo["bbo_bp"][ic], "bs": bbo["bbo_bs"][ic], "ap": bbo["bbo_ap"][ic],
            "as": bbo["bbo_as"][ic], "age_ns": q - t[ic]}


# ---------------------------------------------------------------------------------------------- kernels
@nb.njit(cache=True, nogil=True)
def _state_one(k, qt, snap_t, bpx, bsz, apx, asz, tr_t, tr_px, tr_sz, tr_side, j0, L, out_b, out_bs, out_a,
               out_as):
    """Book after snapshot k and every trade with snap_t[k] <= t <= qt (engine order: snapshot, then trades)."""
    nl = bpx.shape[1]
    bp = np.zeros(nl, np.int64)
    bs = np.zeros(nl, np.int64)
    ap = np.zeros(nl, np.int64)
    as_ = np.zeros(nl, np.int64)
    nb_ = 0
    na = 0
    for j in range(nl):
        if bpx[k, j] > 0 and bsz[k, j] > 0:
            bp[nb_] = bpx[k, j]
            bs[nb_] = bsz[k, j]
            nb_ += 1
        if apx[k, j] > 0 and asz[k, j] > 0:
            ap[na] = apx[k, j]
            as_[na] = asz[k, j]
            na += 1
    j = j0
    ntr = 0
    while j < tr_t.shape[0] and tr_t[j] <= qt:
        p = tr_px[j]
        v = tr_sz[j]
        ntr += 1
        if tr_side[j] > 0:
            # drop asks below p, reduce the level at p
            c = 0
            while c < na and ap[c] < p:
                c += 1
            if c > 0:
                for r in range(na - c):
                    ap[r] = ap[r + c]
                    as_[r] = as_[r + c]
                na -= c
            if na > 0 and ap[0] == p:
                as_[0] -= v
                if as_[0] <= 0:
                    for r in range(na - 1):
                        ap[r] = ap[r + 1]
                        as_[r] = as_[r + 1]
                    na -= 1
        else:
            c = 0
            while c < nb_ and bp[c] > p:
                c += 1
            if c > 0:
                for r in range(nb_ - c):
                    bp[r] = bp[r + c]
                    bs[r] = bs[r + c]
                nb_ -= c
            if nb_ > 0 and bp[0] == p:
                bs[0] -= v
                if bs[0] <= 0:
                    for r in range(nb_ - 1):
                        bp[r] = bp[r + 1]
                        bs[r] = bs[r + 1]
                    nb_ -= 1
        j += 1
    for r in range(L):
        out_b[r] = bp[r] if r < nb_ else 0
        out_bs[r] = bs[r] if r < nb_ else 0
        out_a[r] = ap[r] if r < na else 0
        out_as[r] = as_[r] if r < na else 0
    return ntr


@nb.njit(cache=True, parallel=True)
def book_states(q_t, q_k, snap_t, bpx, bsz, apx, asz, tr_t, tr_px, tr_sz, tr_side, L):
    Q = q_t.shape[0]
    ob = np.zeros((Q, L), np.int64)
    obs = np.zeros((Q, L), np.int64)
    oa = np.zeros((Q, L), np.int64)
    oas = np.zeros((Q, L), np.int64)
    ntr = np.zeros(Q, np.int64)
    for i in nb.prange(Q):
        k = q_k[i]
        if k < 0:
            ntr[i] = -1
            continue
        j0 = np.searchsorted(tr_t, snap_t[k], side="left")
        ntr[i] = _state_one(k, q_t[i], snap_t, bpx, bsz, apx, asz, tr_t, tr_px, tr_sz, tr_side, j0, L,
                            ob[i], obs[i], oa[i], oas[i])
    return ob, obs, oa, oas, ntr


def s3_state(inp: dict, q: np.ndarray, min_age_ns: np.ndarray | int = 0, L: int = 20) -> dict:
    """State of the current replay at q, optionally from a snapshot at least `min_age_ns` old (synthetic gaps)."""
    st = inp["snap_t"]
    k = np.searchsorted(st, q - min_age_ns, side="right") - 1
    ob, obs, oa, oas, ntr = book_states(q, k.astype(np.int64), st, inp["bid_px"], inp["bid_sz"], inp["ask_px"],
                                        inp["ask_sz"], inp["tr_t"], inp["tr_px"], inp["tr_sz"], inp["tr_side"], L)
    age = np.where(k >= 0, q - st[np.maximum(k, 0)], -1)
    # trades: last one known at q (any time), and the snapshot's own mid
    it = np.searchsorted(inp["tr_t"], q, side="right") - 1
    itc = np.maximum(it, 0)
    kk = np.maximum(k, 0)
    sb, sa = inp["bid_px"][kk, 0], inp["ask_px"][kk, 0]
    return {"k": k, "age_ns": age, "ntr": ntr, "bp": ob, "bs": obs, "ap": oa, "as": oas,
            "lt_px": np.where(it >= 0, inp["tr_px"][itc], 0), "lt_side": np.where(it >= 0, inp["tr_side"][itc], 0),
            "lt_age_ns": np.where(it >= 0, q - inp["tr_t"][itc], -1), "snap_bid": sb, "snap_ask": sa}


# ---------------------------------------------------------------------------------------------- features
def side_features(st: dict, side: str) -> dict:
    """side 'ask' (what a buyer takes) or 'bid' (what a seller takes). Distances in steps, + = adverse."""
    lt = st["lt_px"]
    if side == "ask":
        p0, s0 = st["ap"][:, 0], st["as"][:, 0]
        d = (p0 - lt) // STEP
    else:
        p0, s0 = st["bp"][:, 0], st["bs"][:, 0]
        d = (lt - p0) // STEP
    empty = p0 <= 0
    age_s = st["age_ns"] / NS
    age_b = np.searchsorted(AGE_EDGES_S, age_s, side="right")
    d_b = np.where(empty, len(D_EDGES) + 1, np.where(d < 0, 0, 1 + np.searchsorted(D_EDGES, d, side="right") - 1))
    act_b = np.searchsorted(ACT_EDGES, np.maximum(st["ntr"], 0), side="right")
    return {"p0": np.where(empty, lt, p0), "s0": np.where(empty, 0, s0), "empty": empty, "age_b": age_b,
            "d_b": d_b, "act_b": act_b, "d": np.where(empty, 0, d)}


def trade_features(st: dict, side: str) -> dict:
    lt_age = st["lt_age_ns"] / NS
    return {"base": st["lt_px"], "lts": st["lt_side"], "lta_b": np.searchsorted(LT_AGE_EDGES_S, lt_age, "right")}


def truth(ref: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    return (ref["ap"], ref["as"]) if side == "ask" else (ref["bp"], ref["bs"])


def adverse_steps(true_px, base_px, side):
    """(true - base) in steps, + = worse for the taker on that side."""
    diff = (true_px - base_px) if side == "ask" else (base_px - true_px)
    return np.floor_divide(diff, STEP)


# ------------------------------------------------------------------------------------------ observations
def query_grid(day: dt.date, step_ms: int, offset_ms: int) -> np.ndarray:
    s = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp() * NS)
    return s + offset_ms * 1_000_000 + np.arange(0, 86_400_000 // step_ms, dtype=np.int64) * step_ms * 1_000_000


def observations(inp: dict, bbo: dict, q: np.ndarray, min_age_ns: int = 0, tag: str = "natural") -> pl.DataFrame:
    """One row per (query, side): estimator inputs and the BBO truth. Rows without coverage are kept, flagged."""
    st = s3_state(inp, q, min_age_ns, L=1)
    ref = bbo_at(bbo, q)
    rows = []
    for side in ("ask", "bid"):
        f = side_features(st, side)
        tp, tq = truth(ref, side)
        lts = st["lt_side"] if side == "ask" else -st["lt_side"]          # +1: last trade took this side
        rows.append(pl.DataFrame({
            "q_t": q, "side": side, "tag": tag, "covered": ref["ok"] & (st["k"] >= 0) & (st["lt_px"] > 0),
            "age_s": st["age_ns"] / NS, "ntr": st["ntr"], "age_b": f["age_b"], "d_b": f["d_b"], "act_b": f["act_b"],
            "d": f["d"], "empty": f["empty"], "p0": f["p0"], "s0": f["s0"],
            "lt_px": st["lt_px"], "lts": lts, "lta_b": np.searchsorted(LT_AGE_EDGES_S, st["lt_age_ns"] / NS, "right"),
            "true_px": tp, "true_sz": tq, "true_empty": tp <= 0,
            "dp": adverse_steps(tp, f["p0"], side), "dp_lt": adverse_steps(tp, st["lt_px"], side),
            "move": (st["lt_px"] - np.where(st["snap_bid"] > 0, (st["snap_bid"] + st["snap_ask"]) // 2, st["lt_px"]))
                    // STEP * (1 if side == "ask" else -1)}))
    return pl.concat(rows)


def day_observations(day: dt.date, gap_ages_s=(), grid_ms: int = 1000, gap_grid_ms: int = 10_000) -> pl.DataFrame:
    inp = day_inputs(day)
    bbo = load_bbo(day)
    out = [observations(inp, bbo, query_grid(day, grid_ms, 137), 0, "natural")]
    for a in gap_ages_s:
        out.append(observations(inp, bbo, query_grid(day, gap_grid_ms, 4137), int(a * NS), f"gap{a}"))
    return pl.concat(out).with_columns(pl.lit(day.isoformat()).alias("day"))


def clock_check(day: dt.date) -> dict:
    """At S3 snapshot times both sources describe the same block: their top of book must agree."""
    inp = day_inputs(day, pad_s=0)
    bbo = load_bbo(day)
    st = inp["snap_t"]
    ref = bbo_at(bbo, st)
    ok = ref["ok"]
    eq_px = (inp["bid_px"][:, 0] == ref["bp"]) & (inp["ask_px"][:, 0] == ref["ap"])
    eq_all = eq_px & (inp["bid_sz"][:, 0] == ref["bs"]) & (inp["ask_sz"][:, 0] == ref["as"])
    return {"day": day.isoformat(), "snapshots": int(len(st)), "covered": int(ok.sum()),
            "top_px_equal": float(eq_px[ok].mean()), "top_px_sz_equal": float(eq_all[ok].mean())}


# ----------------------------------------------------------------------------------------------- fitting
KEYS_CAL = [["age_b", "d_b", "act_b"], ["age_b", "d_b"], ["age_b"]]
KEYS_TRADE = [["lts", "lta_b"], ["lts"]]


def _qs(col, q):
    return pl.col(col).quantile(q, interpolation="lower")


def fit_tables(obs: pl.DataFrame, keys: list[list[str]], base: str, min_n: int) -> dict:
    """Joint empirical calibration of (price error, size) per group, with fallback to wider groups.

    base 'p0': error vs the replay's best (cal); base 'lt': error vs the last trade (trade baseline).
    For each group: dp_c = median error, dp_a = 75th percentile (adverse to the taker); sizes conditional on the
    chosen error: if the error is 0 and the replay shows size there, a quantile of true/shown size ratio, else a
    quantile of the true size among rows with exactly that error."""
    dpcol = "dp" if base == "p0" else "dp_lt"
    o = obs.filter(pl.col("covered") & ~pl.col("true_empty"))
    o = o.with_columns(pl.when((pl.col(dpcol) == 0) & (pl.col("s0") > 0) & (base == "p0"))
                       .then(pl.col("true_sz") / pl.col("s0")).otherwise(None).alias("ratio"))
    tables = []
    for lvl, k in enumerate(keys):
        g = o.group_by(k).agg(pl.len().alias("n"), _qs(dpcol, 0.5).alias("dp_c"), _qs(dpcol, 0.75).alias("dp_a"))
        # conditional sizes at the chosen error
        for var, qsz in (("c", 0.5), ("a", 0.25)):
            sub = o.join(g.select(*k, f"dp_{var}"), on=k).filter(pl.col(dpcol) == pl.col(f"dp_{var}"))
            s = sub.group_by(k).agg(pl.len().alias(f"n_sz_{var}"), _qs("true_sz", qsz).alias(f"sz_{var}"),
                                    pl.col("ratio").drop_nulls().quantile(qsz, interpolation="lower").alias(f"r_{var}"),
                                    pl.col("ratio").drop_nulls().len().alias(f"n_r_{var}"))
            g = g.join(s, on=k, how="left")
        tables.append(g.with_columns(pl.lit(lvl).alias("level")))
    # last resort for the size, still conditional on the chosen price error: all calibration rows with that error
    by_dp = (o.group_by(pl.col(dpcol).alias("dp")).agg(pl.len().alias("n"), _qs("true_sz", 0.5).alias("sz_c"),
                                                        _qs("true_sz", 0.25).alias("sz_a")).sort("dp"))
    return {"keys": keys, "base": base, "min_n": min_n, "tables": tables, "by_dp": by_dp}


def apply_tables(obs: pl.DataFrame, fit: dict, var: str) -> pl.DataFrame:
    """Adds est_px, est_sz, est_level (calibration group level used; > 0 = wider group, flagged)."""
    keys, min_n = fit["keys"], fit["min_n"]
    o = obs.with_row_index("_r")
    res = None
    for lvl, (k, t) in enumerate(zip(keys, fit["tables"])):
        t = t.filter(pl.col("n") >= min_n).select(*k, pl.col(f"dp_{var}").alias(f"dp{lvl}"),
                                                    pl.col(f"sz_{var}").alias(f"sz{lvl}"),
                                                    pl.col(f"n_sz_{var}").alias(f"nsz{lvl}"),
                                                    pl.col(f"r_{var}").alias(f"r{lvl}"),
                                                    pl.col(f"n_r_{var}").alias(f"nr{lvl}"))
        o = o.join(t, on=k, how="left")
    L = len(keys)
    dp = pl.coalesce([pl.col(f"dp{i}") for i in range(L)])
    lvl = pl.coalesce([pl.when(pl.col(f"dp{i}").is_not_null()).then(pl.lit(i)) for i in range(L)])
    # size: at the chosen error, the most specific group with enough rows for that conditional subset
    use_ratio = (dp == 0) & (pl.col("s0") > 0) & (fit["base"] == "p0")
    r = pl.coalesce([pl.when((pl.col(f"dp{i}") == dp) & (pl.col(f"nr{i}") >= min_n)).then(pl.col(f"r{i}"))
                     for i in range(L)])
    s = pl.coalesce([pl.when((pl.col(f"dp{i}") == dp) & (pl.col(f"nsz{i}") >= min_n)).then(pl.col(f"sz{i}"))
                     for i in range(L)])
    s_lvl = pl.coalesce([pl.when((pl.col(f"dp{i}") == dp) & (pl.col(f"nsz{i}") >= min_n)).then(pl.lit(i))
                         for i in range(L)])
    if fit.get("by_dp") is not None:
        o = o.with_columns(dp.cast(pl.Int64).alias("_dp")).join(
            fit["by_dp"].select(pl.col("dp").cast(pl.Int64).alias("_dp"), pl.col(f"sz_{var}").alias("_szg")), on="_dp",
            how="left")
        s_lvl = pl.coalesce([s_lvl, pl.when(pl.col("_szg").is_not_null()).then(pl.lit(L))])
        s = pl.coalesce([s, pl.col("_szg")])
    base = pl.col("p0") if fit["base"] == "p0" else pl.col("lt_px")
    sign = pl.when(pl.col("side") == "ask").then(1).otherwise(-1)
    o = o.with_columns(dp.alias("est_dp"), lvl.alias("est_level"),
                       (base + sign * dp * STEP).alias("est_px"),
                       pl.when(use_ratio & r.is_not_null()).then((pl.col("s0") * r).floor().cast(pl.Int64))
                       .otherwise(s).alias("est_sz"),
                       s_lvl.alias("est_sz_level"), r.alias("est_ratio"), s.alias("est_size"))
    drop = [c for c in o.columns if c[:2] in ("dp", "sz", "r0", "r1", "r2") and c[2:].isdigit()
            or c[:3] in ("nsz",) or c[:2] == "nr" and c[2:].isdigit()]
    return o.drop(drop + ["_r"] + [c for c in ("_dp", "_szg") if c in o.columns])


# -------------------------------------------------------------------------------------------- IOC probes
FULL, PART_LIMIT, PART_UNKNOWN, NO_FILL, UNKNOWN = 1, 2, 3, 4, 5
STATUS_NAME = {FULL: "FULL", PART_LIMIT: "PARTIAL_BOOK_LIMIT", PART_UNKNOWN: "PARTIAL_UNKNOWN",
               NO_FILL: "NO_FILL", UNKNOWN: "UNKNOWN"}


@nb.njit(cache=True, parallel=True)
def walk_ioc(sign, lim, lots, px, sz, common):
    """IOC against known levels px/sz [N, Lv] (0 = no level). sign +1 buy (asks), -1 sell (bids).

    After the last known level at p, the rest is known to be unfillable only if no price lies strictly between
    p and the limit (|limit - p| < one step); otherwise it is UNKNOWN (liquidity not observed).
    Returns fill lots, cost (ticks*lots) of the fill, status, and cost of the first `common` lots."""
    N, Lv = px.shape
    fill = np.zeros(N, np.int64)
    cost = np.zeros(N, np.float64)
    ccost = np.zeros(N, np.float64)
    status = np.zeros(N, np.int8)
    for i in nb.prange(N):
        left = lots[i]
        cl = common[i]
        last = 0
        known_more = False
        for j in range(Lv):
            p = px[i, j]
            if p <= 0 or sz[i, j] <= 0:
                break
            if sign[i] * (p - lim[i]) > 0:
                known_more = True       # a visible level beyond the limit
                break
            last = p
            take = min(left, sz[i, j])
            fill[i] += take
            cost[i] += take * p
            tc = min(cl, take)
            ccost[i] += tc * p
            cl -= tc
            left -= take
            if left == 0:
                break
        if left == 0:
            status[i] = FULL
        else:
            if not known_more:
                # no level beyond the limit observed: is there room for an unseen price?
                ref = last if last > 0 else (px[i, 0] if px[i, 0] > 0 else 0)
                if ref > 0 and sign[i] * (lim[i] - ref) < STEP and last > 0:
                    known_more = True
            if fill[i] == 0:
                status[i] = NO_FILL if known_more else UNKNOWN
            else:
                status[i] = PART_LIMIT if known_more else PART_UNKNOWN
    return fill, cost, status, ccost


def round_limit(px_ticks: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Whole-dollar limit: floor for buys, ceil for sells (never more aggressive than asked)."""
    return np.where(sign > 0, np.floor(px_ticks / STEP), np.ceil(px_ticks / STEP)).astype(np.int64) * STEP


def tardis_depth(day: dt.date, levels: int = 5) -> dict:
    from . import tardis
    book, stats = tardis.load_book(day, levels=levels)
    book["stats"] = stats
    return book


MODELS = ("s3", "trade_c", "trade_a", "cal_c", "cal_a", "hyb_c", "hyb_a", "hyb_c_deep", "hyb_a_deep")
SWITCH_AGE_S = 1.0     # selected on calibration-day probes (configs/rl_exec_model_v1.json selection_rule)
# replay levels beyond the calibrated best are used as depth only from a snapshot at most this old at execution: the
# regular 5.4 s cadence checked against Tardis fastBook on 2026-07-01 (snapshot age p90 5.0 s); older = archive gap,
# whose pre-gap levels must never fill missing depth (user 2026-11-24)
DEPTH_MAX_AGE_S = 6.0


def deep_book(px1, sz1, s3px, s3sz, sign: int, age_s=None):
    """Calibrated best level followed by the replay levels strictly beyond it (unverified depth), only while the
    snapshot is at most DEPTH_MAX_AGE_S old."""
    beyond = (sign * (s3px - px1) > 0) & (s3px > 0) & (px1 > 0)
    if age_s is not None:
        beyond &= (np.asarray(age_s) <= DEPTH_MAX_AGE_S)[:, None]
    order = np.argsort(~beyond, axis=1, kind="stable")
    dpx = np.take_along_axis(np.where(beyond, s3px, 0), order, 1)
    dsz = np.take_along_axis(np.where(beyond, s3sz, 0), order, 1)
    return np.concatenate([px1, dpx], 1), np.concatenate([sz1, dsz], 1)


def model_books(inp: dict, bbo: dict, q: np.ndarray, fits: dict, min_age_ns: int = 0) -> dict:
    """Per side ('ask', 'bid'): px/sz [N, Lv] for every model, the BBO reference and grouping features."""
    st = s3_state(inp, q, min_age_ns, L=20)
    obs = observations(inp, bbo, q, min_age_ns)
    out = {}
    for side in ("ask", "bid"):
        o = obs.filter(pl.col("side") == side)
        books = {"s3": (st["ap"], st["as"]) if side == "ask" else (st["bp"], st["bs"])}
        for name, fit, var in (("trade_c", fits["trade"], "c"), ("trade_a", fits["trade"], "a"),
                               ("cal_c", fits["cal"], "c"), ("cal_a", fits["cal"], "a")):
            e = apply_tables(o, fit, var)
            px = e["est_px"].fill_null(0).to_numpy().astype(np.int64)
            sz = e["est_sz"].fill_null(0).to_numpy().astype(np.int64)
            ok = e["est_px"].is_not_null().to_numpy() & e["est_sz"].is_not_null().to_numpy()
            books[name] = (np.where(ok, px, 0)[:, None], np.where(ok, np.maximum(sz, 0), 0)[:, None])
            books[name + "_level"] = e["est_level"].fill_null(-1).to_numpy()
        young = (o["age_s"].to_numpy() < SWITCH_AGE_S)[:, None]
        sgn = 1 if side == "ask" else -1
        for v in ("c", "a"):
            lo, hi = books[f"cal_{v}"], books[f"trade_{v}"]
            books[f"hyb_{v}"] = (np.where(young, lo[0], hi[0]), np.where(young, lo[1], hi[1]))
            books[f"hyb_{v}_level"] = np.where(young[:, 0], books[f"cal_{v}_level"], books[f"trade_{v}_level"])
            books[f"hyb_{v}_deep"] = deep_book(*books[f"hyb_{v}"], *books["s3"], sgn, o["age_s"].to_numpy())
            books[f"hyb_{v}_deep_level"] = books[f"hyb_{v}_level"]
        ref_px, ref_sz = truth(bbo_at(bbo, q), side)
        out[side] = {"books": books, "ref": (ref_px[:, None], ref_sz[:, None]),
                     "covered": o["covered"].to_numpy(), "age_s": o["age_s"].to_numpy(), "ntr": o["ntr"].to_numpy(),
                     "move": o["move"].to_numpy(), "empty_s3": o["empty"].to_numpy(),
                     "true_empty": o["true_empty"].to_numpy()}
    return out


def probe_day(day: dt.date, fits: dict, cfg: dict, depth: bool = False, min_age_ns: int = 0,
              depth_levels: int = 5) -> pl.DataFrame:
    """depth_levels: Tardis fastBook levels used as the depth reference (5 on 2026-07-01; the 2025 days carry 20)."""
    inp = day_inputs(day)
    bbo = load_bbo(day)
    pc, tc = cfg["probes"], cfg["timing"]
    d0 = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp() * NS)
    minutes = d0 + np.arange(1440, dtype=np.int64) * 60 * NS
    anchor_t = minutes - tc["reference"]["obs_delay_ms"] * 1_000_000
    ia = np.searchsorted(inp["tr_t"], anchor_t, side="right") - 1
    anchor = np.where(ia >= 0, inp["tr_px"][np.maximum(ia, 0)], 0)
    dep = tardis_depth(day, depth_levels) if depth else None
    rows = []
    grid = [(s, o, n) for s in (1, -1) for o in pc["limit_offsets_bp"] for n in pc["notional_usd"]]
    G = len(grid)
    g_side = np.array([g[0] for g in grid])
    g_off = np.array([g[1] for g in grid], float)
    g_not = np.array([g[2] for g in grid], float)
    for arr_ms in tc["arrival_after_minute_ms"]:
        q = minutes + arr_ms * 1_000_000
        mb = model_books(inp, bbo, q, fits, min_age_ns)
        N = len(q)
        mi = np.repeat(np.arange(N), G)
        sign = np.tile(g_side, N)
        lim = round_limit(anchor[mi] * (1 + sign * np.tile(g_off, N) / 1e4), sign)
        lots = np.maximum(np.round(np.tile(g_not, N) / (anchor[mi] / 10) * 100_000).astype(np.int64), 1)
        rec = {"day": day.isoformat(), "minute": mi, "arrival_ms": arr_ms, "sign": sign,
               "off_bp": np.tile(g_off, N), "notional": np.tile(g_not, N), "lots": lots, "limit": lim,
               "anchor": anchor[mi]}
        side_of = np.where(sign > 0, "ask", "bid")
        def pick(key, model=None):
            a = mb["ask"]["books"][model] if model else mb["ask"][key]
            b = mb["bid"]["books"][model] if model else mb["bid"][key]
            if isinstance(a, tuple):
                return tuple(np.where((sign > 0)[:, None], x[mi], y[mi]) for x, y in zip(a, b))
            return np.where(sign > 0, a[mi], b[mi])
        for k in ("covered", "age_s", "ntr", "move", "empty_s3", "true_empty"):
            rec[k] = pick(k)
        rpx, rsz = (np.where((sign > 0)[:, None], mb["ask"]["ref"][j][mi], mb["bid"]["ref"][j][mi]) for j in (0, 1))
        if dep is not None:
            # depth reference: BBO top + Tardis fastBook levels strictly beyond it (last fastBook <= q)
            kd = np.searchsorted(dep["snap_t"], q, side="right") - 1
            kd = np.maximum(kd, 0)
            dpx = np.where((sign > 0)[:, None], dep["ask_px"][kd[mi], :depth_levels], dep["bid_px"][kd[mi], :depth_levels])
            dsz = np.where((sign > 0)[:, None], dep["ask_sz"][kd[mi], :depth_levels], dep["bid_sz"][kd[mi], :depth_levels])
            beyond = (sign[:, None] * (dpx - rpx) > 0) & (dpx > 0)
            # keep beyond-levels in order, compacted after the BBO level
            order = np.argsort(~beyond, axis=1, kind="stable")
            dpx = np.take_along_axis(np.where(beyond, dpx, 0), order, 1)
            dsz = np.take_along_axis(np.where(beyond, dsz, 0), order, 1)
            rpx = np.concatenate([rpx, dpx], 1)
            rsz = np.concatenate([rsz, dsz], 1)
            rec["fastbook_age_s"] = (q[mi] - dep["snap_t"][kd[mi]]) / NS
            rec["fastbook_levels"] = np.full(len(mi), dep["stats"]["levels_present_max"], np.int64)
        zero = np.zeros(len(mi), np.int64)
        rf, rcost, rst, _ = walk_ioc(sign.astype(np.int64), lim, lots, rpx, rsz, zero)
        rec.update({"ref_fill": rf, "ref_cost": rcost, "ref_status": rst,
                    "ref_best_px": rpx[:, 0], "ref_best_sz": rsz[:, 0]})
        for m in MODELS:
            px, sz = pick(None, m)
            f, c, s, cc = walk_ioc(sign.astype(np.int64), lim, lots, px, sz, rf)
            common = np.minimum(f, rf)
            _, _, _, rcc = walk_ioc(sign.astype(np.int64), lim, lots, rpx, rsz, common)
            rec.update({f"{m}_fill": f, f"{m}_cost": c, f"{m}_status": s, f"{m}_common": common,
                        f"{m}_ccost": cc, f"{m}_ref_ccost": rcc, f"{m}_best_px": px[:, 0], f"{m}_best_sz": sz[:, 0]})
            if m != "s3":
                rec[f"{m}_level"] = pick(None, m + "_level") if False else np.where(
                    sign > 0, mb["ask"]["books"][m + "_level"][mi], mb["bid"]["books"][m + "_level"][mi])
        rows.append(pl.DataFrame(rec))
    return pl.concat(rows)


def engine_table(fits: dict, var: str, max_age_s: float, switch_age_s: float | None = None) -> dict:
    """Dense lookup for the Rust engine (`exec_cal`), resolved with exactly the fallback of `apply_tables`.
    switch_age_s: snapshot age from which the trade-based table is used (None = snapshot table only)."""
    n_age, n_d, n_act = len(AGE_EDGES_S) + 1, len(D_EDGES) + 2, len(ACT_EDGES) + 1
    g = np.stack(np.meshgrid(np.arange(n_age), np.arange(n_d), np.arange(n_act), indexing="ij"), -1).reshape(-1, 3)
    keys = pl.DataFrame({"age_b": g[:, 0], "d_b": g[:, 1], "act_b": g[:, 2], "side": "ask", "p0": 0, "s0": 1,
                         "lt_px": 0})
    e = apply_tables(keys, fits["cal"], var).sort(["age_b", "d_b", "act_b"])
    dp = e["est_dp"].fill_null(np.iinfo(np.int32).min).cast(pl.Int32).to_numpy()
    out = {"age_edges_s": AGE_EDGES_S.tolist(), "d_edges": D_EDGES.tolist(), "act_edges": ACT_EDGES.tolist(),
           "step": STEP, "dp": dp.tolist(), "ratio": e["est_ratio"].fill_null(np.nan).cast(pl.Float64).to_list(),
           "size": e["est_size"].fill_null(-1).cast(pl.Int64).to_list(),
           "max_age_s": float(max_age_s) if np.isfinite(max_age_s) else None,
           "variant": var, "switch_age_s": switch_age_s,
           "level": np.maximum(e["est_level"].fill_null(-1).to_numpy(), e["est_sz_level"].fill_null(-1).to_numpy()).tolist(),
           "beyond_best": "truncate", "depth_max_age_s": DEPTH_MAX_AGE_S}
    if switch_age_s is not None:
        n_lta = len(LT_AGE_EDGES_S) + 1
        tk = pl.DataFrame({"lts": np.repeat(np.array([-1, 1], np.int8), n_lta), "lta_b": np.tile(np.arange(n_lta), 2),
                           "side": "ask", "p0": 0, "s0": 0, "lt_px": 0})
        te = apply_tables(tk, fits["trade"], var)
        out.update({"tr_age_edges_s": LT_AGE_EDGES_S.tolist(),
                    "tr_dp": te["est_dp"].fill_null(np.iinfo(np.int32).min).cast(pl.Int32).to_list(),
                    "tr_size": te["est_sz"].fill_null(-1).cast(pl.Int64).to_list(),
                    "tr_level": np.maximum(te["est_level"].fill_null(-1).to_numpy(),
                                           te["est_sz_level"].fill_null(-1).to_numpy()).tolist()})
    return out


def estimate(inp: dict, q: np.ndarray, fits: dict, var: str, switch_age_s: float | None) -> dict:
    """Python reference of the engine's estimate at query times q: {'ask'|'bid': (px, sz)} (0 = none)."""
    fake = {"bbo_t": np.array([0, 1], np.int64), **{k: np.zeros(2, np.int64) for k in
                                                    ("bbo_bp", "bbo_bs", "bbo_ap", "bbo_as")}}
    obs = observations(inp, fake, q)
    out = {}
    for side in ("ask", "bid"):
        o = obs.filter(pl.col("side") == side)
        c = apply_tables(o, fits["cal"], var)
        px, sz = c["est_px"].fill_null(0).to_numpy(), c["est_sz"].fill_null(0).to_numpy()
        if switch_age_s is not None:
            t = apply_tables(o, fits["trade"], var)
            old = o["age_s"].to_numpy() >= switch_age_s
            px = np.where(old, t["est_px"].fill_null(0).to_numpy(), px)
            sz = np.where(old, t["est_sz"].fill_null(0).to_numpy(), sz)
        out[side] = (px.astype(np.int64), sz.astype(np.int64))
    return out
