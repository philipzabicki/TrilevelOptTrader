"""Real-data verification of BASE25 (base-2.0) and the RAW input summary (instruction 2026-11-14 sections 4, 5, 14.1-14.4,
15). Exact equality for the kernel paths and for the 15 base-1.0 columns; the fixed tolerance of the config only for
the independent Polars reference of the HTF columns."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import polars as pl

from . import base25 as b25
from . import base_features as bf

UTC = timezone.utc


def _bars(cfg):
    from . import base_pipeline as bp
    s, e = bf.utc(cfg["range"]["start"]), bf.utc(cfg["range"]["end"])
    return bp.load_bars_range(bp.bar_root(b25.base1_cfg()), s, e)


def _cmp(a: pl.DataFrame, b: pl.DataFrame, cols, atol=0.0, rtol=0.0) -> dict:
    from .base_pipeline import _cmp as c
    return c(a, b, cols, atol, rtol)


def check(cfg: dict | None = None, seed: int = 20261114) -> dict:
    from hlhist.io import atomic_write_json
    cfg = cfg or b25.load_config()
    cfg1 = b25.base1_cfg()
    root = b25.output_root(cfg)
    tol = cfg["comparison_tolerance"]
    s, e = bf.utc(cfg["range"]["start"]), bf.utc(cfg["range"]["end"])
    bars = _bars(cfg)
    fund = b25.funding_dev(cfg)
    res: dict = {"checked_at": datetime.now(UTC).isoformat(), "code_id": b25.code_id(), "tolerance": tol,
                 "rows": bars.height}
    stored = b25.scan(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e)) \
        .sort("minute_start").collect()
    cols = [*bf.KEY, *b25.FEATURES, *b25.TECH]
    t = time.perf_counter()
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    full = b25.frame(bars, bs, hs, fund, cfg1)
    res["batch_one_call_s"] = round(time.perf_counter() - t, 3)
    res["stored_vs_batch_one_call"] = _cmp(stored, full, cols)
    res["feature_count"] = {"total": len(b25.FEATURES), "old": len(b25.OLD15), "htf": len(b25.HTF_COLUMNS),
                            "ok": len(b25.FEATURES) == 25 and len(b25.HTF_COLUMNS) == 10
                            and list(b25.FEATURES[:15]) == [*cfg1["core_feature_columns"],
                                                            *cfg1["enabled_extension_columns"]]
                            and list(b25.FEATURES) == cfg["feature_columns"]}
    # 14.1: the 15 old columns equal base-1.0 (stored) on the same range, exactly
    old_core = bf.scan_core(bf.output_root(cfg1)).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e))
    old_ext = bf.scan_ext(bf.output_root(cfg1)).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e))
    old = old_core.join(old_ext.select("minute_start", *cfg1["enabled_extension_columns"]), on="minute_start",
                        how="left", validate="1:1").sort("minute_start").collect()
    res["old15_vs_base_1_0"] = _cmp(full.select(*bf.KEY, *b25.OLD15, "input_state"),
                                    old.select(*bf.KEY, *b25.OLD15, "input_state"),
                                    [*bf.KEY, *b25.OLD15, "input_state"])
    # 14.2 / 14.3: independent Polars reference of the HTF columns and statuses
    t = time.perf_counter()
    ref = b25.reference_htf(bars)
    res["reference_s"] = round(time.perf_counter() - t, 3)
    res["htf_vs_independent_reference"] = _cmp(full.select("minute_start", *b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS),
                                               ref, [*b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS], tol["atol"],
                                               tol["rtol"])
    # 14.4: random chunkings with a JSON round trip of both states at every boundary
    rng = np.random.default_rng(seed)
    res["chunkings"] = []
    for k in (2, 7, 50, 497):
        cuts = np.sort(rng.choice(np.arange(1, bars.height), size=k - 1, replace=False))
        parts, b_, h_ = [], bf.BaseState(code_id=bf.code_id()), b25.HTFState()
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, bars.height]):
            parts.append(b25.frame(bars.slice(int(lo), int(hi - lo)), b_, h_, fund, cfg1))
            b_ = bf.BaseState.from_json(json.loads(json.dumps(b_.to_json())))
            h_ = b25.HTFState.from_json(json.loads(json.dumps(h_.to_json())))
        r = _cmp(pl.concat(parts), full, cols)
        res["chunkings"].append({"chunks": k, "ok": r["ok"], "end_state_equal": h_.key() == hs.key()})
    # per-row incremental HTF path (HTFState.update) with restarts from JSON
    t = time.perf_counter()
    inp = bf.bar_inputs(bars)
    code = full["input_state"].replace_strict({v: k for k, v in bf.INPUT_STATES.items()}, return_dtype=pl.Int8) \
        .to_numpy()
    st = b25.HTFState()
    n = bars.height
    F = np.full((n, len(b25.HTF_COLUMNS)), np.nan)
    S = np.zeros((n, len(b25.HTF_STATUS_COLUMNS)), np.int8)
    restart = set(int(x) for x in rng.choice(n, size=25, replace=False))
    for i in range(n):
        if i in restart:
            st = b25.HTFState.from_json(json.loads(json.dumps(st.to_json())))
        row = st.update(int(inp["minute_start_ns"][i]), int(code[i]), inp["o"][i], inp["h"][i], inp["l"][i],
                        inp["c"][i])
        for j, kname in enumerate(b25.HTF_COLUMNS):
            if row[kname] is not None:
                F[i, j] = row[kname]
        for j, kname in enumerate(b25.HTF_STATUS_COLUMNS):
            S[i, j] = row[kname]
    inc = full.select("minute_start").with_columns(
        **{k: pl.Series(F[:, j]).fill_nan(None) for j, k in enumerate(b25.HTF_COLUMNS)},
        **{k: pl.Series(S[:, j]).cast(pl.Int8) for j, k in enumerate(b25.HTF_STATUS_COLUMNS)})
    res["incremental_per_row"] = _cmp(inc, full.select("minute_start", *b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS),
                                      [*b25.HTF_COLUMNS, *b25.HTF_STATUS_COLUMNS]) | {
        "seconds": round(time.perf_counter() - t, 2), "restarts": len(restart), "end_state_equal": st.key() == hs.key()}
    # prefix invariance (appending the future never changes committed rows)
    res["prefix_invariance"] = []
    for frac in (0.1, 0.5, 0.9):
        p = int(n * frac)
        pre = b25.frame(bars.head(p), bf.BaseState(code_id=bf.code_id()), b25.HTFState(), fund, cfg1)
        res["prefix_invariance"].append({"rows": p, "ok": _cmp(pre, full.head(p), cols)["ok"]})
    res["gaps"] = gap_audit(bars, full)
    res["ok"] = bool(res["stored_vs_batch_one_call"]["ok"] and res["feature_count"]["ok"]
                     and res["old15_vs_base_1_0"]["ok"] and res["htf_vs_independent_reference"]["ok"]
                     and all(c["ok"] and c["end_state_equal"] for c in res["chunkings"])
                     and res["incremental_per_row"]["ok"] and res["incremental_per_row"]["end_state_equal"]
                     and all(p["ok"] for p in res["prefix_invariance"]) and res["gaps"]["ok"])
    atomic_write_json(res, root / "checks.json")
    return res


def gap_audit(bars: pl.DataFrame, full: pl.DataFrame) -> dict:
    """Null counts of the 10 HTF columns split by reason, effect of single missing minutes on 4h / 1D, and the explicit
    checks: no value 0 created by a gap, no older valid bucket used across a gap bucket, values on a gap-free fragment
    equal the reference arithmetic."""
    m = full["minute_start"].dt.epoch("ns").to_numpy() // bf.NS_MIN
    miss = (full["input_state"] == "missing").to_numpy() | (full["input_state"] == "invalid").to_numpy()
    out = {"missing_or_invalid_minutes": int(miss.sum()), "columns": {}, "intervals": {}}
    ok = True
    for sname, I in b25.HTF:
        stc = full[f"htf_status_{sname}"].to_numpy()
        for c in (f"htf_body_log_return_{sname}", f"htf_range_log_{sname}"):
            x = full[c]
            nn = x.is_null().to_numpy()
            out["columns"][c] = {"null": int(nn.sum()), "null_initial": int((nn & (stc == 1)).sum()),
                                 "null_gap_bucket": int((nn & (stc == 2)).sum()),
                                 "null_no_trade_bucket": int((nn & (stc == 3)).sum()),
                                 "null_share": float(nn.mean()),
                                 "null_without_status": int((nn & (stc == 0)).sum())}
            ok &= out["columns"][c]["null_without_status"] == 0 and not bool((~nn & (stc != 0)).any())
        bk = m // I
        gap_buckets = np.unique(bk[miss])
        if m[0] % I != 0:                         # the first partial bucket carries the initial status
            gap_buckets = gap_buckets[gap_buckets != bk[0]]
        out["intervals"][sname] = {
            "minutes": I, "buckets_with_missing_minute": int(len(gap_buckets)),
            "missing_minutes": int(miss.sum()),
            "rows_null_from_gap_buckets": int((stc == 2).sum()),
            "rows_null_from_gap_per_missing_minute": float((stc == 2).sum() / max(1, miss.sum())),
            "null_share_vs_missing_minute_share": [float((stc == 2).mean()), float(miss.mean())]}
        # a gap bucket is null exactly during the I minutes after its close (up to the next close), never an older one
        ends = (gap_buckets + 1) * I
        exp = np.zeros(len(m), bool)
        for en in ends:
            exp |= (m + 1 >= en) & (m + 1 < en + I)
        got = stc == 2
        out["intervals"][sname]["gap_rows_exactly_after_gap_buckets"] = bool(np.array_equal(exp, got))
        ok &= out["intervals"][sname]["gap_rows_exactly_after_gap_buckets"]
        body = full[f"htf_body_log_return_{sname}"].to_numpy().astype(float)
        out["intervals"][sname]["zero_body_on_gap_rows"] = int(np.sum(body[got] == 0.0))
        ok &= out["intervals"][sname]["zero_body_on_gap_rows"] == 0
    # one real fragment around the longest gap and one gap-free day (4h / 1D effect shown in the report)
    run = full.with_columns(g=pl.col("input_state") != "candle").with_columns(
        r=(pl.col("g") != pl.col("g").shift(1)).cum_sum()).filter("g").group_by("r").agg(
        pl.len().alias("len"), pl.col("minute_start").min().alias("start")).sort("len", descending=True)
    out["longest_gap"] = {"minutes": int(run["len"][0]), "start": str(run["start"][0])} if run.height else None
    out["gap_runs"] = int(run.height)
    out["gap_run_lengths"] = {str(k): int(v) for k, v in zip(*np.unique(run["len"].to_numpy(), return_counts=True))}
    out["ok"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ RAW summary
RAW_COLUMNS = ("open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count", "taker_buy_volume_btc",
               "n_liq_book", "liq_book_volume_btc")


def raw_summary(cfg: dict | None = None) -> dict:
    """Summary statistics of the raw inputs on the development range (mask: canonical candle minutes = status trades,
    quality valid; gaps are excluded, never zeros). liq_book_volume_btc = liq_book_volume_btc_e8 / 1e8 (exact
    integers of the source; e8 copies and metadata are not separate features)."""
    from . import base_pipeline as bp
    from hlhist import bars as barsmod
    cfg = cfg or b25.load_config()
    s, e = bf.utc(cfg["range"]["start"]), bf.utc(cfg["range"]["end"])
    root = bp.bar_root(b25.base1_cfg())
    files = sorted(str(p) for p in root.glob("date=*/part-0.parquet"))
    df = (pl.scan_parquet(files, schema=barsmod.BAR_SCHEMA, hive_partitioning=False)
          .filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e))
          .select("minute_start", "status", "quality", "open", "high", "low", "close", "volume_btc", "volume_quote",
                  "trade_count", "taker_buy_volume_btc", "n_liq_book",
                  (pl.col("liq_book_volume_btc_e8") / 1e8).alias("liq_book_volume_btc"), "volume_btc_e8",
                  "taker_buy_volume_btc_e8")
          .sort("minute_start").collect())
    mask = (pl.col("status") == "trades") & (pl.col("quality") == "valid")
    cand = df.filter(mask)
    out = {"range": [s.isoformat(), e.isoformat()], "grid_minutes": df.height, "candle_minutes": cand.height,
           "non_candle_minutes": df.height - cand.height,
           "status_counts": {f"{a}/{b}": int(c) for a, b, c in df.group_by("status", "quality").len().rows()},
           "mask": "status == trades and quality == valid (the canonical candle minutes); gap minutes are not zeros",
           "columns": {}}
    qs = (0.01, 0.05, 0.5, 0.95, 0.99)
    for c in RAW_COLUMNS:
        x = cand[c].cast(pl.Float64)
        v = x.drop_nulls().to_numpy()
        out["columns"][c] = {"count": int(len(v)), "missing": int(x.null_count()), "zeros": int((v == 0).sum()),
                             "min": float(v.min()), **{f"p{int(q * 100):02d}": float(np.quantile(v, q)) for q in qs},
                             "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std(ddof=1))}
    # taker buy share / imbalance (exact e8 integers)
    ve = cand["volume_btc_e8"].to_numpy().astype(np.float64)
    tb = cand["taker_buy_volume_btc_e8"].to_numpy().astype(np.float64)
    share = np.where(ve > 0, tb / np.where(ve > 0, ve, 1), np.nan)
    sv = share[np.isfinite(share)]
    out["taker_buy_share"] = {"count": int(len(sv)), "mean": float(sv.mean()),
                              **{f"p{int(q * 100):02d}": float(np.quantile(sv, q)) for q in qs}}
    return out, df
