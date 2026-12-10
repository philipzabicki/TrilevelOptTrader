"""Complete minute series of mark / oracle / predicted funding (Hyperliquid asset_ctxs) with modelled gaps.

User rule 2026-12-06: every gap is filled with the best available prediction, never dropped. The archive asset_ctxs
files are truncated on many days (Hyperliquid's own S3), so the simulator inputs mark_px, oracle_px and ctx funding
are modelled on every minute without a snapshot. Every feature is causal (the 1m candles ending at the snapshot time t
and earlier), because oracle and funding are also agent observations.

ctx_model_v2 (2026-12-07; v1 = the one-feature baselines below, kept as features and as the reported reference):
  baselines  mark0 = HL close; oracle0 = Binance spot BTCUSDT close; funding0 = Hyperliquid formula
             (p + clamp(1e-4 - p, -5e-4, 5e-4)) / 8 with p = mean since the start of the hour of ln(HL close / Binance
             close) + bias (bias fitted on the fit range)
  models     LightGBM (L1) per field on 40 causal features of both 1m OHLCV sources (returns 1/2/5/15/60 min, wicks,
             body, log volume, taker imbalance, trade count, synthetic flag, HL-Binance spreads of O/H/L/C, hour mean
             and EMAs 2/10/60/480 min of the close spread, minute of hour, funding0). Targets: ln(mark / HL close),
             ln(oracle / Binance close) in bps, funding in bp per hour.
  protocol   validation fit < 2026-07-18, early stopping 2026-07-18 -> 08-01, report 2026-08-01 -> 11-01; final fit on
             every observed minute before the holdout (2026-11-01) with the tree count of the validation run. The holdout
             month is never used for fitting or reporting.
Observed snapshots (archive minute rows at hh:mm:00..02) are kept unchanged; `modelled` flags the minutes without one.

    python -m trilevel_v1.rl.ctx_model download   # Binance Vision klines (monthly + daily), sha256 checked
    python -m trilevel_v1.rl.ctx_model build
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata

VERSION = "ctx_model_v2"
UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
BINANCE_ROOT = rldata.MARKET_ROOT.resolve().parent / "binance_vision" / "spot" / "klines" / "BTCUSDT" / "1m"
BINANCE_URL = "https://data.binance.vision/data/spot"
REPAIR_CONFIG = REPO / "configs" / "market_feature_repair_mc_v2_20261201.json"
OUT = REPO / "data" / "results" / "ctx_model" / VERSION
# calendar (user decisions 2026-12-07): holdout = last month of data; nothing of it is used for fitting
RANGE_END = dt.datetime(2026, 12, 1, tzinfo=UTC)
HOLDOUT_START = dt.datetime(2026, 11, 1, tzinfo=UTC)
VALIDATION_START = dt.datetime(2026, 8, 1, tzinfo=UTC)
ES_START = VALIDATION_START - dt.timedelta(days=14)          # 2 weeks before the validation (user rule 2026-12-07)
INTEREST, CLAMP = 1e-4, 5e-4
# technical settings of the gap model (chosen 2026-12-07 before the validation run; not tuned on it)
LGB_PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.8, num_threads=16, verbose=-1, seed=37)
MAX_TREES, PATIENCE = 3000, 100
FIELDS = (("mark_px", "y_mark", "close"), ("oracle_px", "y_oracle", "b_close"), ("funding", "y_funding", None))


def funding_formula(p: np.ndarray) -> np.ndarray:
    return (p + np.clip(INTEREST - p, -CLAMP, CLAMP)) / 8.0


# ------------------------------------------------------------------------------------------------ Binance
def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) < (end.year, end.month):
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download(start: dt.date = dt.date(2025, 3, 1), end: dt.date = RANGE_END.date()) -> dict:
    """Whole months as monthly files except the last month before `end`, which is fetched as daily files."""
    BINANCE_ROOT.mkdir(parents=True, exist_ok=True)
    last = (end - dt.timedelta(days=1)).replace(day=1)
    names = [("monthly", f"BTCUSDT-1m-{ym}.zip") for ym in _months(start, last)]
    d = last
    while d < end:
        names.append(("daily", f"BTCUSDT-1m-{d:%Y-%m-%d}.zip"))
        d += dt.timedelta(days=1)
    for kind, n in names:
        for f in (n, n + ".CHECKSUM"):
            p = BINANCE_ROOT / f
            if not p.exists() or p.stat().st_size == 0:
                with urllib.request.urlopen(f"{BINANCE_URL}/{kind}/klines/BTCUSDT/1m/{f}", timeout=60) as r:
                    p.write_bytes(r.read())
        want = (BINANCE_ROOT / (n + ".CHECKSUM")).read_text().split()[0]
        if hashlib.sha256((BINANCE_ROOT / n).read_bytes()).hexdigest() != want:
            raise RuntimeError(f"{n}: sha256 mismatch")
    return {"files": len(names), "root": str(BINANCE_ROOT)}


def load_binance() -> pl.DataFrame:
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tbb", "tbq", "ig"]
    fr = []
    for f in sorted(BINANCE_ROOT.glob("BTCUSDT-1m-*.zip")):
        with zipfile.ZipFile(f) as z:
            b = z.read(z.namelist()[0])
        df = pl.read_csv(io.BytesIO(b), has_header=False, new_columns=cols, schema_overrides={"open_time": pl.Int64})
        unit = "us" if df["open_time"].max() > 10 ** 14 else "ms"   # Binance spot switched to microseconds in 2025
        fr.append(df.select(pl.from_epoch("open_time", time_unit=unit).dt.replace_time_zone("UTC")
                            .dt.cast_time_unit("us").alias("minute_start"),
                            *[pl.col(c).cast(pl.Float64).alias("b_" + c)
                              for c in ("open", "high", "low", "close", "volume", "tbb")]))
    out = pl.concat(fr).unique("minute_start").sort("minute_start")
    if out["minute_start"].diff().dt.total_minutes().drop_nulls().max() != 1:
        raise RuntimeError("Binance minute grid has gaps")
    return out


# ------------------------------------------------------------------------------------------------ features
def features(view: pl.DataFrame, bn: pl.DataFrame, bias: float) -> tuple[pl.DataFrame, list[str]]:
    hl = view.select(pl.col("minute_start").dt.cast_time_unit("us"), "open", "high", "low", "close", "volume_btc",
                     "trade_count", "taker_buy_volume_btc", "original_observed")
    g = hl.join(bn, on="minute_start", how="left").sort("minute_start")
    if g["b_close"].null_count():
        raise RuntimeError(f"{g['b_close'].null_count()} HL minutes without a Binance kline")
    L = lambda c: pl.col(c).log()  # noqa: E731
    ex, names = [], []

    def add(name, e):
        ex.append(e.alias(name)); names.append(name)
    for px, pre in (("close", "h"), ("b_close", "b")):
        for k in (1, 2, 5, 15, 60):
            add(f"{pre}_r{k}", (L(px) - L(px).shift(k)) * 1e4)
    for pre, o, h, lo, c, v, tb in (("h", "open", "high", "low", "close", "volume_btc", "taker_buy_volume_btc"),
                                    ("b", "b_open", "b_high", "b_low", "b_close", "b_volume", "b_tbb")):
        add(f"{pre}_uw", (L(h) - pl.max_horizontal(L(o), L(c))) * 1e4)
        add(f"{pre}_lw", (pl.min_horizontal(L(o), L(c)) - L(lo)) * 1e4)
        add(f"{pre}_body", (L(c) - L(o)) * 1e4)
        add(f"{pre}_lv", (pl.col(v) + 1e-5).log())
        add(f"{pre}_imb", 2 * pl.col(tb) / (pl.col(v) + 1e-9) - 1)
    add("h_ln", (pl.col("trade_count") + 1).log())
    add("h_syn", (~pl.col("original_observed")).cast(pl.Int8))
    for a, b in (("close", "b_close"), ("open", "b_open"), ("high", "b_high"), ("low", "b_low")):
        add(f"x_{a[0]}", (L(a) - L(b)) * 1e4)
    g = g.with_columns(ex).with_columns((pl.col("minute_start") + pl.duration(minutes=1)).alias("t"))
    g = g.with_columns(pl.col("t").dt.truncate("1h").alias("hh"))
    ex = []
    add("x_hour_mean", pl.col("x_c").cum_sum().over("hh") / pl.col("x_c").cum_count().over("hh"))
    for hlf in (2, 10, 60, 480):
        add(f"x_ema{hlf}", pl.col("x_c").ewm_mean(half_life=hlf))
    add("minute_of_hour", pl.col("t").dt.minute().cast(pl.Int16))
    g = g.with_columns(ex)
    p = g["x_hour_mean"].to_numpy() / 1e4 + bias
    g = g.with_columns(pl.Series("f_formula_bp", funding_formula(p) * 1e4))
    names.append("f_formula_bp")
    return g, names


def _observed(start: dt.datetime, end: dt.datetime) -> pl.DataFrame:
    files, d = [], start.date()
    while d < end.date() + dt.timedelta(days=1):
        p = rldata.MARKET_ROOT / "BTC" / "oracle" / f"asset_ctxs_{d:%Y%m%d}.parquet"
        if p.exists():
            files.append(p)
        d += dt.timedelta(days=1)
    return (pl.scan_parquet(files).select("time", "mark_px", "oracle_px", "funding", "premium")
            .with_columns(pl.col("time").dt.cast_time_unit("us").dt.truncate("1m").alias("t"))
            .sort("time").unique("t", keep="first").drop("time")
            .filter((pl.col("t") > start) & (pl.col("t") <= end)).collect())


def _fit_bias(p_hour: np.ndarray, f: np.ndarray) -> float:
    grid = np.linspace(-6e-4, 6e-4, 1201)                      # 0.01 bp steps
    return float(grid[int(np.argmin([np.abs(funding_formula(p_hour + b) - f).mean() for b in grid]))])


def _err(field: str, pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    return np.abs(np.log(pred / obs)) * 1e4 if field.endswith("_px") else np.abs(pred - obs) * 1e4


def _to_field(field: str, base_col: str | None, df: pl.DataFrame, y: np.ndarray) -> np.ndarray:
    return df[base_col].to_numpy() * np.exp(y / 1e4) if base_col else y / 1e4


def build(log=print) -> dict:
    import lightgbm as lgb
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    from trilevel_v1 import repair_mc2r
    rcfg = repair_mc2r.load_config(REPAIR_CONFIG)
    view, rman = repair_mc2r.load_view(rcfg)
    bn = load_binance()
    g0, _ = features(view, bn, 0.0)
    start, end = g0["t"].min(), g0["t"].max()
    obs = _observed(start - dt.timedelta(minutes=1), end)
    obs = obs.rename({c: f"{c}_obs" for c in ("mark_px", "oracle_px", "funding", "premium")})

    def labelled(g):
        x = g.join(obs, on="t", how="inner").drop_nulls(["mark_px_obs", "oracle_px_obs", "funding_obs"])
        return x.with_columns(((pl.col("mark_px_obs") / pl.col("close")).log() * 1e4).alias("y_mark"),
                              ((pl.col("oracle_px_obs") / pl.col("b_close")).log() * 1e4).alias("y_oracle"),
                              (pl.col("funding_obs") * 1e4).alias("y_funding"))
    x0 = labelled(g0)
    pre = x0.filter(pl.col("t") < HOLDOUT_START)
    bias_val = _fit_bias(pre.filter(pl.col("t") < ES_START)["x_hour_mean"].to_numpy() / 1e4,
                         pre.filter(pl.col("t") < ES_START)["funding_obs"].to_numpy())
    bias = _fit_bias(pre["x_hour_mean"].to_numpy() / 1e4, pre["funding_obs"].to_numpy())
    res, models = {}, {}
    for stage, b in (("validation", bias_val), ("final", bias)):
        g, feats = features(view, bn, b)
        x = labelled(g).filter(pl.col("t") < HOLDOUT_START)
        if stage == "validation":
            tr, es, va = (x.filter(pl.col("t") < ES_START), x.filter((pl.col("t") >= ES_START) &
                          (pl.col("t") < VALIDATION_START)), x.filter(pl.col("t") >= VALIDATION_START))
            rep = {"fit": [str(start), ES_START.isoformat()], "early_stopping": [ES_START.isoformat(),
                   VALIDATION_START.isoformat()], "report": [VALIDATION_START.isoformat(), HOLDOUT_START.isoformat()],
                   "rows": {"fit": tr.height, "early_stopping": es.height, "report": va.height}, "fields": {}}
            for field, tgt, base_col in FIELDS:
                dtr = lgb.Dataset(tr.select(feats).to_numpy(), tr[tgt].to_numpy())
                des = lgb.Dataset(es.select(feats).to_numpy(), es[tgt].to_numpy(), reference=dtr)
                m = lgb.train(LGB_PARAMS, dtr, MAX_TREES, valid_sets=[des],
                              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
                pr = _to_field(field, base_col, va, m.predict(va.select(feats).to_numpy(),
                                                            num_iteration=m.best_iteration))
                b0 = va[base_col].to_numpy() if base_col else va["f_formula_bp"].to_numpy() / 1e4
                ob = va[f"{field}_obs"].to_numpy()
                e0, e1 = _err(field, b0, ob), _err(field, pr, ob)
                imp = sorted(zip(m.feature_importance("gain"), feats), reverse=True)[:8]
                rep["fields"][field] = {"unit": "bps" if field.endswith("_px") else "bp per hour",
                                        "trees": int(m.best_iteration),
                                        "baseline_v1": {"mae": round(float(e0.mean()), 4),
                                                        "p99": round(float(np.percentile(e0, 99)), 4)},
                                        "gbdt": {"mae": round(float(e1.mean()), 4),
                                                 "p99": round(float(np.percentile(e1, 99)), 4)},
                                        "top_features_gain": [n for _, n in imp]}
            if field == "funding":
                rep["funding_mean_abs_observed_bp"] = round(float(np.abs(va["funding_obs"].to_numpy()).mean() * 1e4), 4)
            res["validation"] = rep
        else:
            X = x.select(feats).to_numpy()
            full = g.select(feats).to_numpy()
            pred = {}
            for field, tgt, base_col in FIELDS:
                n = res["validation"]["fields"][field]["trees"]
                m = lgb.train(LGB_PARAMS, lgb.Dataset(X, x[tgt].to_numpy()), n)
                models[field] = m
                pred[field] = _to_field(field, base_col, g, m.predict(full))
            final = g.select("t", "x_c").with_columns(
                pl.Series("mark_px_model", pred["mark_px"]), pl.Series("oracle_px_model", pred["oracle_px"]),
                pl.Series("funding_model", pred["funding"]))
    final = final.with_columns((pl.col("x_c") / 1e4 + bias).alias("premium_model")).drop("x_c")
    final = final.join(obs, on="t", how="left")
    out = final.select(
        "t",
        pl.coalesce("mark_px_obs", "mark_px_model").alias("mark_px"),
        pl.coalesce("oracle_px_obs", "oracle_px_model").alias("oracle_px"),
        pl.coalesce("funding_obs", "funding_model").alias("funding"),
        pl.coalesce("premium_obs", "premium_model").alias("premium"),
        pl.col("mark_px_obs").is_null().alias("modelled"),
        "mark_px_model", "oracle_px_model", "funding_model")
    if out.select(pl.col("mark_px", "oracle_px", "funding").null_count()).sum_horizontal().item():
        raise RuntimeError("null in the completed series")
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(out, OUT / "ctx_minutes.parquet")
    for field, m in models.items():
        m.save_model(str(OUT / f"model_{field}.txt"))
    hold = out.filter(pl.col("t") >= HOLDOUT_START)
    man = {"version": VERSION, "built_at": dt.datetime.now(UTC).isoformat(),
           "range_t": [start.isoformat(), end.isoformat()], "rows": out.height,
           "modelled_minutes": int(out["modelled"].sum()),
           "modelled_minutes_before_holdout": int(out.filter(pl.col("t") < HOLDOUT_START)["modelled"].sum()),
           "modelled_minutes_holdout": int(hold["modelled"].sum()), "holdout_rows": hold.height,
           "holdout_start": HOLDOUT_START.isoformat(),
           "funding_premium_bias": {"final": bias, "validation": bias_val},
           "validation": res["validation"], "lgb_params": LGB_PARAMS, "max_trees": MAX_TREES, "patience": PATIENCE,
           "final_fit": "every observed minute before the holdout, tree count of the validation run",
           "inputs": {"repair_version": rman["version"], "repair_view_sha256": rman["view_sha256"],
                      "binance_root": str(BINANCE_ROOT), "binance_files": len(list(BINANCE_ROOT.glob("*.zip")))},
           "output_sha256": sha256_file(OUT / "ctx_minutes.parquet"),
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]}
    atomic_write_json(man, OUT / "manifest.json")
    log(json.dumps({k: man[k] for k in ("rows", "modelled_minutes_before_holdout", "modelled_minutes_holdout",
                                         "validation")}, indent=1))
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.ctx_model")
    ap.add_argument("cmd", choices=["download", "build"])
    a = ap.parse_args(argv)
    r = download() if a.cmd == "download" else build()
    if a.cmd == "download":
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
