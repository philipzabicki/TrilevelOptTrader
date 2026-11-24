"""Summaries of the execution-model study (top-of-book errors, IOC probes) for the report.

    python -m trilevel_v1.rl.execreport --run data/rl/runs/exec_model_v1 --out reports/rl_exec_model
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import execmodel as X

MODELS = list(X.MODELS)
SWITCH_AGE_S = X.SWITCH_AGE_S
HYB = {"hyb_c": ("cal_c", "trade_c"), "hyb_a": ("cal_a", "trade_a")}
TAG_ORDER = ["natural", "gap1", "gap2", "gap3", "gap4", "gap5", "gap6", "gap10", "gap30", "gap60", "gap120", "gap300",
             "gap600"]
AGE_LABELS = ["<1", "1-2", "2-3", "3-4", "4-5", "5-6", "6-10", "10-30", "30-60", "60-120", "120-300", "300-900", ">900"]


def top_errors(run: Path) -> pl.DataFrame:
    o = pl.read_parquet(run / "obs" / "control_*.parquet")
    sign = pl.when(pl.col("side") == "ask").then(1).otherwise(-1)
    o = o.with_columns(((pl.col("est_px") - pl.col("true_px")) * sign // X.STEP).alias("err"))
    hyb = [o.filter(((pl.col("model") == lo) & (pl.col("age_s") < SWITCH_AGE_S))
                    | ((pl.col("model") == hi) & (pl.col("age_s") >= SWITCH_AGE_S))).with_columns(pl.lit(h).alias("model"))
           for h, (lo, hi) in HYB.items()]
    return pl.concat([o] + hyb, how="vertical_relaxed")


def top_table(o: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    return (o.group_by(*by, "model").agg(
        pl.len().alias("n"), pl.col("est_px").is_null().mean().alias("no_estimate"),
        (pl.col("err") == 0).mean().alias("price_exact"), pl.col("err").mean().alias("err_mean_steps"),
        pl.col("err").abs().quantile(0.5).alias("abs_err_p50"), pl.col("err").abs().quantile(0.95).alias("abs_err_p95"),
        (pl.col("err") < 0).mean().alias("too_cheap"), (pl.col("err") > 0).mean().alias("too_dear"),
        (pl.col("est_sz") / pl.col("true_sz")).log(2).filter(pl.col("err") == 0).median().alias("log2_size_ratio_p50"),
        (pl.col("est_sz") > pl.col("true_sz")).filter(pl.col("err") == 0).mean().alias("size_over_share"),
        # phantom liquidity: lots offered at a price better than the true best
        (pl.col("est_sz").filter(pl.col("err") < 0).sum() / pl.len()).alias("phantom_lots_per_query"))
        .sort(*by, "model"))


def load_probes(run: Path, kind: str) -> pl.DataFrame:
    files = sorted((run / "probes").glob(f"{kind}_*.parquet"))
    p = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    return p.filter(pl.col("covered"))


def probe_long(p: pl.DataFrame) -> pl.DataFrame:
    """One row per (probe, model) with outcome vs reference."""
    base = ["day", "minute", "arrival_ms", "sign", "off_bp", "notional", "lots", "limit", "age_s", "ntr", "move",
            "ref_fill", "ref_status", "ref_cost", "ref_best_px", "ref_best_sz"]
    if "fastbook_age_s" in p.columns:
        base.append("fastbook_age_s")
    parts = []
    for m in MODELS:
        parts.append(p.select(*base, pl.lit(m).alias("model"), pl.col(f"{m}_fill").alias("fill"),
                              pl.col(f"{m}_cost").alias("cost"), pl.col(f"{m}_status").alias("status"),
                              pl.col(f"{m}_common").alias("common"), pl.col(f"{m}_ccost").alias("ccost"),
                              pl.col(f"{m}_ref_ccost").alias("ref_ccost")))
    d = pl.concat(parts)
    s = pl.col("sign")
    d = d.with_columns(
        (pl.col("ref_fill") > 0).alias("ref_can_fill"),
        ((pl.col("ref_best_px") > 0) & (s * (pl.col("limit") - pl.col("ref_best_px")) >= 0)
         & (pl.col("lots") <= pl.col("ref_best_sz"))).alias("fits_best"),
        pl.col("ref_status").is_in([X.PART_UNKNOWN, X.UNKNOWN]).alias("ref_unknown"),
        pl.col("status").is_in([X.PART_UNKNOWN, X.UNKNOWN]).alias("model_unknown"),
        ((pl.col("ccost") - pl.col("ref_ccost")) * s).alias("err_ticks_lots"))
    d = d.with_columns(
        pl.when(pl.col("common") > 0).then(pl.col("err_ticks_lots") / pl.col("ref_ccost") * 1e4).alias("err_bp"),
        (pl.col("err_ticks_lots") / X.STEP / 10 * 1e-5 * X.STEP).alias("err_usdc"),   # ticks*lots -> USD
        (pl.col("fill") - pl.col("ref_fill")).alias("pos_diff"),
        pl.col("age_s").map_batches(
            lambda a: pl.Series(np.asarray(AGE_LABELS)[np.searchsorted(X.AGE_EDGES_S, a.to_numpy(), side="right")]),
            return_dtype=pl.Utf8).cast(pl.Enum(AGE_LABELS)).alias("age_bin"))
    return d


def probe_table(d: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    known = ~pl.col("ref_unknown") & ~pl.col("model_unknown")
    return (d.group_by(*by, "model").agg(
        pl.len().alias("n_all"), pl.struct("day", "minute").n_unique().alias("minutes"),
        pl.col("ref_can_fill").sum().alias("n_ref_can_fill"), pl.col("fits_best").mean().alias("fits_best_share"),
        (pl.col("status") == X.FULL).mean().alias("full"),
        (pl.col("status") == X.PART_LIMIT).mean().alias("partial_book_limit"),
        (pl.col("status") == X.PART_UNKNOWN).mean().alias("partial_unknown"),
        (pl.col("status") == X.NO_FILL).mean().alias("no_fill"),
        (pl.col("status") == X.UNKNOWN).mean().alias("unknown"),
        (pl.col("status") == pl.col("ref_status")).mean().alias("same_status_all"),
        (pl.col("status") == pl.col("ref_status")).filter(pl.col("ref_can_fill")).mean().alias("same_status_can_fill"),
        (pl.col("fill") == pl.col("ref_fill")).filter(known).mean().alias("same_position_known"),
        pl.col("pos_diff").filter(known).mean().alias("pos_diff_mean_lots"),
        (pl.col("pos_diff") > 0).filter(known).mean().alias("overfill_share"),
        (pl.col("pos_diff") < 0).filter(known).mean().alias("underfill_share"),
        (pl.col("fill") > 0).filter(pl.col("ref_can_fill")).mean().alias("filled_when_ref_can"),
        (pl.col("fill") > 0).filter(~pl.col("ref_can_fill") & ~pl.col("ref_unknown")).mean().alias("filled_when_ref_cannot"),
        pl.col("common").filter(pl.col("common") > 0).len().alias("n_common"),
        pl.col("err_bp").filter(pl.col("common") > 0).mean().alias("err_bp_mean"),
        pl.col("err_bp").filter(pl.col("common") > 0).abs().median().alias("abs_err_bp_p50"),
        pl.col("err_bp").filter(pl.col("common") > 0).abs().quantile(0.95).alias("abs_err_bp_p95"),
        pl.col("err_usdc").filter(pl.col("common") > 0).sum().alias("err_usdc_sum"),
        pl.col("err_usdc").filter(pl.col("common") > 0).abs().median().alias("abs_err_usdc_p50"),
        pl.col("err_usdc").filter(pl.col("common") > 0).abs().quantile(0.95).alias("abs_err_usdc_p95"))
        .sort(*by, "model"))


def cluster_ci(d: pl.DataFrame, value: str, filt, reps: int = 400, seed: int = 37) -> dict:
    """Mean of `value` per model with a bootstrap over (day, minute) clusters: probes of one minute share the
    market state and are not independent."""
    out = {}
    rng = np.random.default_rng(seed)
    for m in MODELS:
        x = d.filter((pl.col("model") == m) & filt).group_by("day", "minute").agg(
            pl.col(value).sum().alias("s"), pl.len().alias("n"))
        s, n = x["s"].to_numpy().astype(float), x["n"].to_numpy().astype(float)
        if len(s) == 0:
            continue
        idx = rng.integers(0, len(s), (reps, len(s)))
        bs = s[idx].sum(1) / n[idx].sum(1)
        out[m] = {"mean": float(s.sum() / n.sum()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "clusters": int(len(s))}
    return out


def md(df: pl.DataFrame, floatfmt: int = 3) -> str:
    """Markdown table of a small summary frame (Polars' own formatter)."""
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True,
                   tbl_rows=-1, tbl_cols=-1, float_precision=floatfmt, tbl_width_chars=60_000, fmt_str_lengths=200):
        return str(df)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.execreport")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    o = top_errors(run)
    o = o.with_columns(pl.when(pl.col("tag") == "natural").then(pl.lit("natural")).otherwise(pl.col("tag")).alias("tag"))
    t_tag = top_table(o, ["tag"]).with_columns(pl.col("tag").replace_strict({t: i for i, t in enumerate(TAG_ORDER)})
                                               .alias("_o")).sort("_o", "model").drop("_o")
    atomic_write_parquet(t_tag, out / "top_by_age_tag.parquet")
    # dependence on age / move / activity for the July-like regime (natural July 1 + synthetic 1..6 s)
    reg = o.filter(pl.col("tag").is_in(["gap1", "gap2", "gap3", "gap4", "gap5", "gap6"])
                   | ((pl.col("tag") == "natural") & (pl.col("day") == "2026-07-01")))
    reg = reg.with_columns(pl.col("move").abs().clip(0, 5).alias("abs_move_steps"),
                           pl.col("act_b").replace_strict({0: "0", 1: "1-9", 2: "10-99", 3: ">=100"}).alias("trades"))
    t_move = top_table(reg, ["abs_move_steps"])
    t_act = top_table(reg, ["trades"])
    t_day = top_table(o.filter(pl.col("tag") == "natural"), ["day"])
    for n, t in (("top_by_move", t_move), ("top_by_activity", t_act), ("top_by_day_natural", t_day)):
        atomic_write_parquet(t, out / f"{n}.parquet")
    # probes
    pn = probe_long(load_probes(run, "natural"))
    ref_ms = 300
    p300 = pn.filter(pl.col("arrival_ms") == ref_ms)
    tabs = {"probe_overall": probe_table(p300, []),
            "probe_by_arrival": probe_table(pn, ["arrival_ms"]),
            "probe_by_day": probe_table(p300, ["day"]),
            "probe_by_side": probe_table(p300, ["sign"]),
            "probe_by_notional": probe_table(p300, ["notional"]),
            "probe_by_offset": probe_table(p300, ["off_bp"]),
            "probe_by_age": probe_table(p300, ["age_bin"]),
            "probe_fits_best": probe_table(p300.filter(pl.col("fits_best")), []),
            "probe_100usdc_range": probe_table(p300.filter(pl.col("notional") <= 4000), []),
            "probe_july1_depth": probe_table(p300.filter(pl.col("day") == "2026-07-01"), ["notional"])}
    tabs["probe_depth_by_size_age"] = depth_probe_table(run)
    for g in ("gap30", "gap300"):
        tabs[f"probe_{g}"] = probe_table(probe_long(load_probes(run, g)), [])
    for n, t in tabs.items():
        atomic_write_parquet(t, out / f"{n}.parquet")
    res["ci_err_bp_common"] = cluster_ci(p300.with_columns(pl.col("err_bp").fill_null(0)), "err_bp",
                                         pl.col("common") > 0)
    res["ci_same_position_known"] = cluster_ci(p300.with_columns((pl.col("fill") == pl.col("ref_fill")).cast(pl.Float64)
                                                                 .alias("same")), "same",
                                               ~pl.col("ref_unknown") & ~pl.col("model_unknown"))
    atomic_write_json(res, out / "ci.json")
    with open(out / "tables.md", "w", encoding="utf-8") as f:
        f.write("# top of book vs BBO (control days)\n\n" + md(t_tag) + "\n\n")
        for n, t in (("by |move| (July-like regime)", t_move), ("by trades since snapshot (July-like regime)", t_act),
                     ("by day (natural)", t_day)):
            f.write(f"## {n}\n\n" + md(t) + "\n\n")
        for n, t in tabs.items():
            f.write(f"## {n}\n\n" + md(t) + "\n\n")
        f.write("## cluster bootstrap\n\n```\n" + json.dumps(res, indent=1) + "\n```\n")
    print(md(tabs["probe_overall"]))
    return 0


def depth_probe_table(run: Path) -> pl.DataFrame:
    """hyb deep variants (replay_depth): IOC fills on levels beyond the calibrated best and IOC with the rest
    cancelled for missing depth data, by size class (<= / > 4 000 USD) and snapshot age at arrival; natural and
    synthetic-gap probes of the control days, arrival 300 ms."""
    parts = []
    for kind in ("natural", "gap30", "gap300"):
        p = load_probes(run, kind).filter(pl.col("arrival_ms") == 300)
        for m in ("hyb_c_deep", "hyb_a_deep"):
            parts.append(p.select(
                pl.lit(kind).alias("probes"), pl.lit(m).alias("model"), "notional", "age_s", "ref_fill", "ref_status",
                pl.col(f"{m}_fill").alias("fill"), pl.col(f"{m}_status").alias("status"),
                pl.col(f"{m}_best_sz").alias("best_sz")))
    d = pl.concat(parts).with_columns(
        pl.when(pl.col("notional") > 4000).then(pl.lit("> 4000 USD")).otherwise(pl.lit("<= 4000 USD")).alias("size"),
        pl.when(pl.col("age_s") < 1).then(pl.lit("<1s")).when(pl.col("age_s") < 30).then(pl.lit("1-30s"))
        .otherwise(pl.lit(">=30s")).alias("snapshot_age"))
    known = ~pl.col("ref_status").is_in([X.PART_UNKNOWN, X.UNKNOWN])
    return (d.group_by("probes", "model", "size", "snapshot_age").agg(
        pl.len().alias("n"), (pl.col("fill") > pl.col("best_sz")).mean().alias("deeper_level_fill_share"),
        (pl.col("status") == X.PART_UNKNOWN).mean().alias("depth_missing_share"),
        (pl.col("fill") == pl.col("ref_fill")).filter(known).mean().alias("same_position_known"),
        # age at execution of the snapshot whose levels were used beyond the best (deeper fills only)
        pl.col("age_s").filter(pl.col("fill") > pl.col("best_sz")).min().alias("deeper_levels_age_min_s"),
        pl.col("age_s").filter(pl.col("fill") > pl.col("best_sz")).max().alias("deeper_levels_age_max_s"))
        .sort("probes", "model", "size", "snapshot_age"))


if __name__ == "__main__":
    raise SystemExit(main())
