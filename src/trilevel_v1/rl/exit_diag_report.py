"""Tables of rl_b_exit_diag_v1 (see exit_diag.py and reports/rl_b_exit_diag_v1/protocol.md)."""
from __future__ import annotations

import json
import math

import polars as pl

from . import b_diag as BD
from . import hpo_run as R
from .exit_diag import OUT, REPORT, SPECIAL, SZ

ORDER = [f"{b}_s{s}" for b, s in BD.PAIRS]
CONTRASTS = (("A", "B"), ("C", "B"), ("D", "C"), ("E", "B"))
KEY = ["pair", "segment", "pos_id", "age", "horizon"]


def load():
    R_ = []
    for p in ORDER:
        x = pl.read_parquet(OUT / "pairs" / p / "replays.parquet")
        R_.append(x.with_columns(pl.lit(p).alias("pair")))
    return pl.concat(R_, how="diagonal_relaxed")


def wide(r):
    vals = ["eq", "fees", "eq_close", "fees_close", "close_req_lots", "close_fill_lots", "sl_away", "sl_away_ff",
            "sl_cancel", "sl_block", "sl_n", "tp_n", "pos"]
    meta = r.filter(pl.col("branch") == "B").select(*KEY, "k0", "H", "complete", "expo0", "eq0", "pos0", "side", "lev0",
                                                    "special", "in_protocol", "pos_end", "pos_end_how", "pos_pnl_net",
                                                    "e_status", "e_order", "e_expo_exec", "a_req_lots", "a_fill_lots")
    w = r.pivot(on="branch", index=KEY, values=vals, aggregate_function=None)
    w = w.rename({c: c.replace("_branch_", "_") for c in w.columns})
    miss = [f"{v}_{b}" for v in vals for b in ("A", "B", "C", "D", "E", "ACT") if f"{v}_{b}" not in w.columns]
    w = w.with_columns(*[pl.lit(None, pl.Float64).alias(m) for m in miss])     # e.g. no E branch at all
    return meta.join(w, on=KEY, how="left")


def contrasts(w):
    out = []
    for x, y in CONTRASTS:
        ok = pl.col("complete") & pl.col(f"eq_{x}").is_not_null() & pl.col(f"eq_{y}").is_not_null()
        okc = ok & pl.col(f"eq_close_{x}").is_not_null() & pl.col(f"eq_close_{y}").is_not_null()
        out.append(w.filter(ok).select(
            *KEY, "special", "in_protocol", "expo0",
            pl.lit(f"{x}−{y}").alias("contrast"),
            (pl.col(f"eq_{x}") - pl.col(f"eq_{y}")).alias("d_net"),
            (pl.col(f"eq_{x}") - pl.col(f"eq_{y}") + pl.col(f"fees_{x}") - pl.col(f"fees_{y}")).alias("d_bf"),
            pl.when(okc).then(pl.col(f"eq_close_{x}") - pl.col(f"eq_close_{y}")).alias("d_net_closed"),
            pl.when(okc).then(pl.col(f"eq_close_{x}") - pl.col(f"eq_close_{y}") + pl.col(f"fees_{x}") + pl.col(f"fees_close_{x}")
                              - pl.col(f"fees_{y}") - pl.col(f"fees_close_{y}")).alias("d_bf_closed")))
    return pl.concat(out)


def cstats(c, by):
    aggs = [pl.len().alias("n"), pl.struct("pair", "segment", "pos_id").n_unique().alias("positions")]
    for v in ("d_net", "d_bf", "d_net_closed", "d_bf_closed"):
        aggs += [pl.col(v).mean().alias(f"{v}_mean"), pl.col(v).median().alias(f"{v}_med"),
                 (pl.col(v) > 0).sum().alias(f"{v}_pos"), (pl.col(v) < 0).sum().alias(f"{v}_neg"),
                 pl.col(v).sum().alias(f"{v}_sum")]
    return c.group_by(by).agg(aggs).sort(by)


def md(df, cols, fmt=None):
    return BD.md(df, cols, fmt)


def _o(df, col="pair"):
    return df.with_columns(pl.col(col).replace_strict(ORDER, list(range(len(ORDER))), default=99).alias("_o")).sort("_o")


def feb06(w):
    """Timeline of the 6 Feb s37 position from the actor path of this pass (stop levels from the engine fields)."""
    a = pl.read_parquet(OUT / "pairs" / "feb_s37" / "actor_path.parquet").sort("step")
    sp = w.filter(pl.col("special") & (pl.col("pair") == "feb_s37"))
    if sp.height == 0:
        return None, None, None
    s0 = int(sp["pos_id"][0])
    r = load().filter((pl.col("pair") == "feb_s37") & (pl.col("pos_id") == s0))
    start = int(r["k0"].min() - r["age"].min())
    end = int(r["pos_end"][0])
    t = a.filter(pl.col("step").is_between(start, end)).with_columns(
        (pl.col("pos_after") / SZ * pl.col("mark_after")).abs().truediv(pl.col("equity_after")).alias("expo"),
        pl.when(pl.col("sl_px_post") > 0).then(pl.col("sl_px_post")).alias("_post"))
    t = t.with_columns(pl.col("_post").forward_fill().shift(1).alias("sl_prev_level"))
    side = int(math.copysign(1, t["pos_act_after"][0]))
    away = (pl.col("_post").is_not_null() & pl.col("sl_prev_level").is_not_null() &
            ((pl.col("_post") < pl.col("sl_prev_level")) if side > 0 else (pl.col("_post") > pl.col("sl_prev_level"))))
    t = t.with_columns(away.alias("sl_moved_away"),
                       pl.when(away).then((pl.col("_post") - pl.col("sl_prev_level")).abs()).alias("sl_move_usd"),
                       (pl.col("equity_after") - pl.col("equity_before").first()).alias("pnl_cum"))
    cols = ["step", "time_utc", "pos_before", "pos_act_after", "pos_after", "lev_after", "expo", "mark_before", "mark_after",
            "a_order", "a_sl", "a_tp", "sl_px_pre", "sl_px_post", "sl_px_end", "sl_prev_level", "sl_moved_away",
            "sl_move_usd", "sl_cancel", "sl_n", "tp_n", "equity_after", "pnl_cum", "fees"]
    return t.select(cols), sp, (start, end, side, s0)


def tighten_table():
    rows = []
    for p in ORDER:
        f = OUT / "tighten" / p / "summary.json"
        if not f.exists():
            continue
        s = R._j(f)
        t, b = s["tighten"], s["stored"]
        lg_t = sum(x["log_growth"] for x in t["segments"])
        lg_b = sum(x["log_growth"] for x in b["segments"])
        rows.append({"pair": p, "pnl_b": b["pnl_usd"], "pnl_t": t["pnl_usd"], "d_pnl": t["pnl_usd"] - b["pnl_usd"],
                     "bf_b": b["pnl_usd"] + b["fees_usd"], "bf_t": t["pnl_usd"] + t["fees_usd"],
                     "d_bf": (t["pnl_usd"] + t["fees_usd"]) - (b["pnl_usd"] + b["fees_usd"]),
                     "score_b": 1000 * b["score"], "score_t": 1000 * t["score"], "d_score": 1000 * (t["score"] - b["score"]),
                     "lg_b": lg_b, "lg_t": lg_t, "d_lg": lg_t - lg_b,
                     "dd_b": b["max_drawdown"], "dd_t": t["max_drawdown"], "d_dd": t["max_drawdown"] - b["max_drawdown"],
                     "to_b": b["turnover_usd"], "to_t": t["turnover_usd"], "d_to": t["turnover_usd"] - b["turnover_usd"],
                     "fees_b": b["fees_usd"], "fees_t": t["fees_usd"],
                     "sl_b": sum(x["sl_exits"] for x in b["segments"]), "sl_t": sum(x["sl_exits"] for x in t["segments"]),
                     "blk_away": sum(x["sl_blocked_away"] for x in t["segments"]),
                     "blk_cancel": sum(x["sl_blocked_cancel"] for x in t["segments"]),
                     "exhausted_t": t["exhausted"], "exhausted_b": b["exhausted"]})
    return pl.DataFrame(rows)


def report():
    from hlhist.io import atomic_write_parquet
    r = load()
    w = wide(r)
    c = contrasts(w)
    atomic_write_parquet(r, OUT / "replays_all.parquet")
    atomic_write_parquet(w, OUT / "replays_wide.parquet")
    atomic_write_parquet(c, OUT / "contrasts_all.parquet")
    T = {}
    summ = {p: R._j(OUT / "pairs" / p / "summary.json") for p in ORDER}
    T["checks"] = pl.DataFrame([{"pair": p, "main_replay": all(all(x["main_replay_equal"].values()) for x in s["checks"]),
                                 "twin_mismatch": sum(x["twin_b_mismatch_steps"] for x in s["checks"]),
                                 "events": sum(x["events"] for x in s["checks"]),
                                 "pool": max(x["pool_slots"] for x in s["checks"]), "s": s["elapsed_s"]}
                                for p, s in summ.items()])
    P = w.filter(pl.col("in_protocol") & pl.col("horizon").is_in(["60", "240"]))
    Pc = c.filter(pl.col("in_protocol") & pl.col("horizon").is_in(["60", "240"]))
    # counts
    ev = P.unique(["pair", "segment", "pos_id", "age"])
    cnt = ev.group_by("pair").agg(pl.struct("segment", "pos_id").n_unique().alias("positions"), pl.len().alias("points"),
                                  (pl.col("age") == 30).sum().alias("a30"), (pl.col("age") == 120).sum().alias("a120"),
                                  (pl.col("age") == 360).sum().alias("a360"),
                                  (pl.col("expo0") > 5).sum().alias("expo_gt5"),
                                  (pl.col("e_status") == "ok").sum().alias("e_ok"),
                                  (pl.col("e_status") == "no_feasible_reduction").sum().alias("e_none"),
                                  (pl.col("a_fill_lots") < pl.col("a_req_lots")).sum().alias("a_partial"))
    inc = P.group_by("pair").agg(*[(~pl.col("complete") & (pl.col("horizon") == h)).sum().alias(f"skip_end_{h}")
                                   for h in ("60", "240")],
                                 *[(pl.col("complete") & (pl.col("horizon") == h) & pl.col("eq_close_B").is_null()).sum()
                                   .alias(f"no_close_{h}") for h in ("60", "240")],
                                 (pl.col("close_fill_lots_B") < pl.col("close_req_lots_B")).sum().alias("close_partial_B"))
    T["counts"] = _o(cnt.join(inc, on="pair"))
    # contrasts
    Pc = Pc.with_columns((pl.col("pair") == "feb_s37").alias("feb37"))
    T["c_all"] = cstats(Pc, ["horizon", "contrast"])
    T["c_feb37"] = cstats(Pc.filter(pl.col("feb37")), ["horizon", "contrast"])
    T["c_ex"] = cstats(Pc.filter(~pl.col("feb37")), ["horizon", "contrast"])
    T["c_pair"] = _o(cstats(Pc, ["pair", "horizon", "contrast"]))
    T["c_age"] = cstats(Pc, ["horizon", "contrast", "age"])
    T["c_mayjun"] = cstats(Pc.filter(pl.col("pair").str.starts_with("may") | pl.col("pair").str.starts_with("jun")),
                           ["horizon", "contrast"])
    # stop behaviour inside the branches (protocol points, 240 min)
    q = P.filter(pl.col("horizon") == "240")
    T["sl_beh"] = _o(q.group_by("pair").agg(pl.len().alias("n"), pl.col("sl_away_ff_C").sum().alias("c_away"),
                                            pl.col("sl_cancel_C").sum().alias("c_cancel"),
                                            pl.col("sl_block_D").sum().alias("d_block"),
                                            (pl.col("eq_C") != pl.col("eq_B")).sum().alias("c_ne_b"),
                                            (pl.col("eq_D") != pl.col("eq_C")).sum().alias("d_ne_c"),
                                            pl.col("sl_n_B").sum().alias("sl_fills_B"), pl.col("sl_n_C").sum().alias("sl_fills_C"),
                                            pl.col("sl_n_D").sum().alias("sl_fills_D")))
    T["e_expo"] = _o(P.filter((pl.col("e_status") == "ok") & (pl.col("horizon") == "60"))
                     .group_by("pair").agg(pl.len().alias("n"), pl.col("expo0").median().alias("expo0_med"),
                                           pl.col("expo0").max().alias("expo0_max"),
                                           pl.col("e_expo_exec").median().alias("expo_exec_med"),
                                           pl.col("e_expo_exec").min().alias("expo_exec_min"),
                                           pl.col("e_expo_exec").max().alias("expo_exec_max")))
    # 6 Feb
    tl, sp, info = feb06(w)
    if tl is not None:
        atomic_write_parquet(tl, OUT / "feb06_timeline.parquet")
        start, end, side, s0 = info
        sc = c.filter((pl.col("pair") == "feb_s37") & (pl.col("pos_id") == s0))
        T["feb06_info"] = pl.DataFrame([{"start": start, "end": end, "side": side, "pos_id": s0,
                                         "t_start": str(tl["time_utc"][0]), "t_end": str(tl["time_utc"][-1]),
                                         "minutes": end - start + 1, "pnl_net": float(sp["pos_pnl_net"][0]),
                                         "end_how": sp["pos_end_how"][0],
                                         "away_moves": int(tl["sl_moved_away"].sum()),
                                         "away_usd_total": float(tl["sl_move_usd"].sum() or 0.0),
                                         "cancels": int(tl["sl_cancel"].sum()),
                                         "expo_max": float(tl["expo"].max()), "lev": int(tl["lev_after"][0])}])
        key = tl.filter((pl.col("step") == start) | (pl.col("step") == end) |
                        (pl.col("a_order") != 0) | (pl.col("sl_cancel") > 0) | (pl.col("sl_n") > 0) |
                        ((pl.col("step") - start) % 60 == 0))
        T["feb06_key"] = key
        wsp = sp.select("age", "horizon", "H", "k0", "expo0", "e_status", "e_expo_exec", "eq_ACT", "eq_A", "eq_B", "eq_C", "eq_D",
                        "eq_E", "fees_ACT", "fees_A", "fees_B", "fees_C", "fees_D", "fees_E", "eq_close_ACT", "eq_close_A",
                        "eq_close_B", "eq_close_D", "eq_close_E", "sl_n_B", "sl_n_C", "sl_n_D", "sl_n_E")
        T["feb06_br"] = wsp.with_columns(*[(pl.col(f"eq_{b}") - pl.col("eq_ACT")).alias(f"{b}_minus_act")
                                           for b in ("A", "B", "C", "D", "E")]).sort("age", "H")
    # full B with tighten-only
    tt = tighten_table()
    if tt.height:
        T["tighten"] = _o(tt)
        tt2 = tt.with_columns((pl.col("pair") == "feb_s37").alias("feb37"))
        T["tighten_sum"] = pl.concat([
            tt2.select(pl.lit("8 par").alias("set"), *[pl.col(x).sum() for x in ("d_pnl", "d_bf", "d_lg", "d_to")],
                       (pl.col("d_pnl") > 0).sum().alias("better"), pl.len().alias("n")),
            tt2.filter(~pl.col("feb37")).select(pl.lit("bez lutego s37").alias("set"),
                                                *[pl.col(x).sum() for x in ("d_pnl", "d_bf", "d_lg", "d_to")],
                                                (pl.col("d_pnl") > 0).sum().alias("better"), pl.len().alias("n")),
            tt2.filter(pl.col("pair").str.starts_with("may") | pl.col("pair").str.starts_with("jun"))
               .select(pl.lit("maj + czerwiec").alias("set"), *[pl.col(x).sum() for x in ("d_pnl", "d_bf", "d_lg", "d_to")],
                       (pl.col("d_pnl") > 0).sum().alias("better"), pl.len().alias("n"))])
    out = {k: v.to_dict(as_series=False) for k, v in T.items()}
    REPORT.mkdir(parents=True, exist_ok=True)
    R._jw(json.loads(json.dumps(out, default=str)), REPORT / "tables.json")
    print(json.dumps({k: v.height for k, v in T.items()}))
    return T


if __name__ == "__main__":
    report()
