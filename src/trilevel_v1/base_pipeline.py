"""BASE pipeline: input check, historical build (day partitions, checkpoint, resume), verification, source audit.

Layout under configs/base_features.json output.root (git-ignored):
  core/date=YYYY-MM-DD/part-0.parquet + _meta.json   key + 11 core features + technical input_state
  ext/date=YYYY-MM-DD/part-0.parquet  + _meta.json   key + enabled extension columns (only if any are enabled)
  checkpoint.json                                     state after the last committed day (never ahead of the data)
  manifest.json, checks.json, audit.json

Resume: a day is skipped when its meta has the same code id, input file hashes, range bounds and start state as
the current run; its stored end state then continues the chain. A changed day is recomputed from the stored end
state of the previous day; later days are recomputed only if their start state changes."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from hlhist import bars as barsmod
from hlhist import config as hcfg
from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file

from . import base_features as bf

log = logging.getLogger(__name__)
UTC = timezone.utc
BAR_COLUMNS = ["minute_start", "open", "high", "low", "close", "volume_btc", "status", "quality", "trade_count",
               "volume_btc_e8", "taker_buy_volume_btc_e8"]


# ------------------------------------------------------------------------------------------------ inputs
def bar_root(cfg: dict) -> Path:
    ptr = barsmod.read_pointer().get("ohlcv_1m", {})
    cur = ptr.get("current")
    if cur != cfg["input"]["bar_version"]:
        raise RuntimeError(f"promoted bar version {cur} != contract {cfg['input']['bar_version']}")
    return barsmod.version_dir(cur)


def bar_day_file(root: Path, day: datetime) -> tuple[Path, str]:
    d = root / f"date={day:%Y-%m-%d}"
    meta = json.loads((d / "_meta.json").read_text())
    if meta.get("dataset_version") != root.name:
        raise RuntimeError(f"{d}: dataset version {meta.get('dataset_version')} != {root.name}")
    return d / "part-0.parquet", meta["sha256"]


def load_bars_range(root: Path, start: datetime, end: datetime) -> pl.DataFrame:
    files = sorted(str(p) for p in root.glob("date=*/part-0.parquet"))
    return (pl.scan_parquet(files, schema=barsmod.BAR_SCHEMA, hive_partitioning=False).select(BAR_COLUMNS)
            .filter((pl.col("minute_start") >= start) & (pl.col("minute_start") < end))
            .sort("minute_start").collect())


def _counts(s: pl.Series) -> dict:
    vc = s.value_counts(sort=True)
    return {str(k): int(v) for k, v in zip(vc[s.name].to_list(), vc["count"].to_list())}


def input_check(cfg: dict) -> dict:
    root = bar_root(cfg)
    s, e = bf.utc(cfg["input"]["start"]), bf.utc(cfg["input"]["end"])
    b = load_bars_range(root, s, e)
    ms = b["minute_start"].dt.epoch("ns").to_numpy()
    t = b.filter(pl.col("status") == "trades")
    flat = t.filter((pl.col("open") == pl.col("high")) & (pl.col("high") == pl.col("low"))
                    & (pl.col("low") == pl.col("close"))).height
    res = {"bar_version": root.name, "bar_root": str(root), "start": str(s), "end_exclusive": str(e),
           "minutes": b.height, "expected_minutes": cfg["input"]["expected_minutes"],
           "contiguous": bool(len(ms) == 0 or np.all(np.diff(ms) == bf.NS_MIN)),
           "first_minute": str(b["minute_start"].min()), "last_minute": str(b["minute_start"].max()),
           "status_counts": _counts(b["status"]), "quality_counts": _counts(b["quality"]),
           "flat_candles": flat, "expected_flat_candles": cfg["input"]["expected_flat_candles"],
           "promoted_at": barsmod.read_pointer()["ohlcv_1m"]["promoted_at"]}
    res["ok"] = (res["minutes"] == res["expected_minutes"] and res["contiguous"]
                 and flat == res["expected_flat_candles"])
    return res


# ------------------------------------------------------------------------------------------------ build
def _day_bounds(day: datetime, start: datetime, end: datetime) -> tuple[datetime, datetime]:
    return max(day, start), min(day + timedelta(days=1), end)


def _write_day(core, ext, cdir: Path, edir: Path, mpath: Path, want: dict, end_state: str, day, en, cid) -> None:
    atomic_write_parquet(core, cdir / "part-0.parquet")
    meta = dict(want, rows=core.height, core_sha256=sha256_file(cdir / "part-0.parquet"), end_state_json=end_state,
                written_at=datetime.now(UTC).isoformat())
    if ext is not None:
        atomic_write_parquet(ext, edir / "part-0.parquet")
        meta["ext_sha256"] = sha256_file(edir / "part-0.parquet")
        atomic_write_json({"day": f"{day:%Y-%m-%d}", "rows": ext.height, "ext_sha256": meta["ext_sha256"],
                           "columns": en, "code_id": cid}, edir / "_meta.json")
    atomic_write_json(meta, mpath)   # day meta last: its presence marks the day complete


def build(cfg: dict | None = None, start: str | None = None, end: str | None = None, force: bool = False,
          root: Path | None = None, write_threads: int | None = None) -> dict:
    """Historical BASE for [start, end) (default: the frozen range of the contract)."""
    t0 = time.perf_counter()
    cfg = cfg or bf.load_config()
    root = root or bf.output_root(cfg)
    write_threads = write_threads or int(os.environ.get("BASE_WRITE_THREADS", "4"))
    s = bf.utc(start or cfg["input"]["start"])
    e = bf.utc(end or cfg["input"]["end"])
    broot = bar_root(cfg)
    cid = bf.code_id()
    en = cfg["enabled_extension_columns"]
    fund = bf.funding_records(cfg) if en else None
    lag_ns = int(round(cfg["time"]["history_availability_lag_s"] * bf.NS_S))
    tj = time.perf_counter()
    bf.run_kernel({k: np.zeros(1, t) for k, t in (("minute", np.int64), ("has_minute", bool), ("has_candle", bool),
                                                  ("o", float), ("h", float), ("l", float), ("c", float),
                                                  ("v", float), ("minute_start_ns", np.int64))}, bf.BaseState())
    jit_s = time.perf_counter() - tj
    state = bf.BaseState(code_id=cid)
    stats = {"days": 0, "computed": 0, "skipped": 0, "rows_written": 0, "jit_or_cache_load_s": round(jit_s, 3)}
    t_io = t_k = t_w = 0.0
    # writes are the dominant cost (fsync per file); the sequential state chain stays in this thread and only the
    # finished day frames are written by a bounded I/O pool (measured: docs/PERFORMANCE.md, BASE section)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=write_threads)
    pending: list = []
    max_inflight = 4 * write_threads
    for day in bf.days_between(s, e):
        lo, hi = _day_bounds(day, s, e)
        stats["days"] += 1
        bfile, bsha = bar_day_file(broot, day)
        cdir = bf.day_dir(root, "core", day)
        edir = bf.day_dir(root, "ext", day)
        want = {"code_id": cid, "bar_file": bfile.name, "bar_sha256": bsha, "lo": lo.isoformat(), "hi": hi.isoformat(),
                "start_state": state.state_key(), "funding_sha256": fund["sha256"] if fund else None,
                "enabled_extension_columns": en}
        mpath = cdir / "_meta.json"
        if not force and mpath.exists():
            meta = json.loads(mpath.read_text())
            if {k: meta.get(k) for k in want} == want and (cdir / "part-0.parquet").exists() and (
                    not en or (edir / "part-0.parquet").exists()):
                st = json.loads(meta["end_state_json"])
                state = bf.BaseState.from_json(st)
                stats["skipped"] += 1
                continue
        ti = time.perf_counter()
        b = (pl.scan_parquet(str(bfile), schema=barsmod.BAR_SCHEMA, hive_partitioning=False).select(BAR_COLUMNS)
             .filter((pl.col("minute_start") >= lo) & (pl.col("minute_start") < hi)).sort("minute_start").collect())
        t_io += time.perf_counter() - ti
        tk = time.perf_counter()
        inp = bf.bar_inputs(b)
        res = bf.run_kernel(inp, state)
        dec = inp["minute_start_ns"] + bf.NS_MIN + lag_ns
        core = bf.core_frame(inp, res, dec)
        ext = bf.ext_frame(cfg, inp, res, b, dec, fund) if en else None
        t_k += time.perf_counter() - tk
        end_state = json.dumps(state.to_json())
        pending.append(pool.submit(_write_day, core, ext, cdir, edir, mpath, want, end_state, day, en, cid))
        while len(pending) > max_inflight:     # bounded memory: wait for the oldest write
            pending.pop(0).result()
        stats["computed"] += 1
        stats["rows_written"] += core.height
    tw = time.perf_counter()
    for f in pending:
        f.result()
    pool.shutdown()
    t_w = time.perf_counter() - tw
    # every day of the range is durable (data, then meta) before the checkpoint moves
    atomic_write_json({"last_day": f"{bf.days_between(s, e)[-1]:%Y-%m-%d}", "last_minute_exclusive": e.isoformat(),
                       "code_id": cid, "state": state.to_json(), "written_at": datetime.now(UTC).isoformat()},
                      root / "checkpoint.json")
    # stale partitions outside the requested range are not part of this build: reported, not deleted
    present = sorted(p.parent.name for p in (root / "core").glob("date=*/_meta.json"))
    wanted = {f"date={d:%Y-%m-%d}" for d in bf.days_between(s, e)}
    stats["partitions_outside_range"] = [p for p in present if p not in wanted]
    stats.update(read_s=round(t_io, 3), compute_s=round(t_k, 3), write_wait_after_compute_s=round(t_w, 3),
                 write_threads=write_threads, wall_s=round(time.perf_counter() - t0, 3))
    write_manifest(cfg, root, s, e, stats)
    log.info("base build: %s", stats)
    return stats


# ------------------------------------------------------------------------------------------------ manifest
FORMULAS = {
    "log_return_1m": "ln(C_t) - ln(C_(t-1)); t-1 = exactly the previous calendar minute (else null)",
    "candle_body_log_return": "ln(C_t) - ln(O_t)",
    "candle_range_relative": "(H_t - L_t) / O_t",
    "candle_body_pressure": "(C_t - O_t) / (H_t - L_t); valid H = L -> 0",
    "candle_close_location": "(2*C_t - H_t - L_t) / (H_t - L_t); valid H = L -> 0",
    "log_volume_btc": "log1p(V_t / 1 BTC), V in BTC; confirmed no-trade minute -> 0",
    "log_volume_change_1m": "log1p(V_t) - log1p(V_(t-1)); exactly the previous calendar minute (else null)",
    "signed_candle_streak": "signed length of the observed run of equal sign(C-O); doji -> 0; gap/invalid breaks",
    "time_of_day_sin": "sin(2*pi*m/1440), m = minutes since UTC midnight of decision_time (with seconds)",
    "time_of_day_cos": "cos(2*pi*m/1440), m as above",
    "day_of_week": "UTC weekday of decision_time, Monday 0 .. Sunday 6 (categorical)",
    "log_trade_count_1m": "log1p(N_t), N = market trades of the canonical bar (book classes, deduplicated)",
    "taker_imbalance_1m": "(V_buy - V_sell)/(V_buy + V_sell), taker side, exact e8 integers; confirmed empty -> 0",
    "last_known_funding_rate": "latest settled fundingHistory rate available at decision_time (fraction/interval)",
    "time_to_next_funding_seconds": "next full UTC hour strictly after decision_time minus decision_time, seconds",
    "perp_oracle_log_basis": "ln(close_t) - ln(oracle_px as-of decision_time, age <= max_age_s)",
}
UNITS = {"log_return_1m": "log", "candle_body_log_return": "log", "candle_range_relative": "fraction of open",
         "candle_body_pressure": "[-1, 1]", "candle_close_location": "[-1, 1]", "log_volume_btc": "log1p(BTC)",
         "log_volume_change_1m": "log1p(BTC) difference", "signed_candle_streak": "minutes (signed count)",
         "time_of_day_sin": "[-1, 1]", "time_of_day_cos": "[-1, 1]", "day_of_week": "category 0..6",
         "log_trade_count_1m": "log1p(count)", "taker_imbalance_1m": "[-1, 1]",
         "last_known_funding_rate": "fraction per settlement interval (1 h)", "time_to_next_funding_seconds": "s",
         "perp_oracle_log_basis": "log"}


def write_manifest(cfg: dict, root: Path, s: datetime, e: datetime, stats: dict) -> dict:
    lf = bf.scan_core(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e))
    summ = lf.select(pl.len().alias("rows"), *[pl.col(c).null_count().alias(f"null_{c}") for c in bf.CORE],
                     pl.col("minute_start").min().alias("first"), pl.col("minute_start").max().alias("last")).collect()
    states = _counts(lf.select("input_state").collect()["input_state"])
    metas = sorted((root / "core").glob("date=*/_meta.json"))
    in_range = [json.loads(p.read_text()) for p in metas if p.parent.name in
                {f"date={d:%Y-%m-%d}" for d in bf.days_between(s, e)}]
    chain = "".join(m["bar_sha256"] + m["core_sha256"] + m.get("ext_sha256", "") for m in in_range)
    en = cfg["enabled_extension_columns"]
    man = {
        "schema_version": cfg["schema_version"], "contract": cfg["doc"], "config": "configs/base_features.json",
        "code_id": bf.code_id(), "git_head": bf.git_head(), "built_at": datetime.now(UTC).isoformat(),
        "core_feature_columns": list(bf.CORE), "enabled_extension_columns": en,
        "candidate_extension_columns": cfg["candidate_extension_columns"],
        "key_columns": list(bf.KEY), "technical_columns": list(bf.TECH),
        "formulas": {c: FORMULAS[c] for c in (*bf.CORE, *cfg["candidate_extension_columns"])},
        "units": {c: UNITS[c] for c in (*bf.CORE, *cfg["candidate_extension_columns"])},
        "dtypes": {c: str(bf.FEATURE_DTYPES[c]) for c in bf.CORE} | {c: str(bf.EXT_DTYPES[c]) for c in en},
        "categorical": {"day_of_week": list(range(7))},
        "sources": {"bars": {"version": cfg["input"]["bar_version"], "root": str(bar_root(cfg)),
                             "promoted_at": barsmod.read_pointer()["ohlcv_1m"]["promoted_at"]},
                    "funding": cfg["input"]["funding_file"] if en else None},
        "range": {"start": s.isoformat(), "end_exclusive": e.isoformat(), "rows": int(summ["rows"][0]),
                  "first_minute": str(summ["first"][0]), "last_minute": str(summ["last"][0])},
        "time": cfg["time"], "funding_time": cfg["funding"] if en else None,
        "null_policy": "null (never NaN, never 0) where the input is missing/invalid or the previous calendar minute "
                       "is missing; confirmed no-trade minute: V = 0 (log volume 0), no price features",
        "correction_policy": "history: frozen bar version (a new bar version = new inputs = rebuild of the affected "
                             "days); live: committed minutes are never overwritten, later data are logged as "
                             "corrections (docs/base_features_contract.md)",
        "series_start": "the first minute of the range starts a new observed streak series (no context before it)",
        "null_counts": {c: int(summ[f"null_{c}"][0]) for c in bf.CORE},
        "input_state_counts": {str(k): int(v) for k, v in states.items()},
        "partitions": len(in_range), "partition_chain_sha256": __import__("hashlib").sha256(chain.encode()).hexdigest(),
        "checkpoint": json.loads((root / "checkpoint.json").read_text())["last_minute_exclusive"]
        if (root / "checkpoint.json").exists() else None,
        "last_build": stats,
    }
    atomic_write_json(man, root / "manifest.json")
    return man


# ------------------------------------------------------------------------------------------------ checks
def reference_polars(b: pl.DataFrame) -> pl.DataFrame:
    """Independent re-statement of the candle formulas with Polars expressions (no shared code with the kernel),
    used only to verify it. Streak via run ids (Polars), not a loop."""
    cand = (pl.col("status") == "trades") & (pl.col("quality") == "valid")
    notr = pl.col("status") == "no_trades_confirmed"
    o, h, l, c = (pl.col(x) for x in ("open", "high", "low", "close"))
    v = pl.when(notr).then(0.0).otherwise(pl.col("volume_btc"))
    prev_ok = (pl.col("minute_start").diff() == pl.duration(minutes=1))
    rng = h - l
    d = b.with_columns(_c=cand, _v=pl.when(cand | notr).then(v))
    d = d.with_columns(
        candle_body_log_return=pl.when("_c").then(c.log() - o.log()),
        candle_range_relative=pl.when("_c").then(rng / o),
        candle_body_pressure=pl.when("_c").then(pl.when(rng > 0).then((c - o) / rng).otherwise(0.0)),
        candle_close_location=pl.when("_c").then(pl.when(rng > 0).then((2 * c - h - l) / rng).otherwise(0.0)),
        log_volume_btc=pl.col("_v").log1p(),
        _lc=pl.when("_c").then(c.log()),
        _sign=pl.when("_c").then(pl.when(c > o).then(1).when(c < o).then(-1).otherwise(0)),
    ).with_columns(
        log_return_1m=pl.when(prev_ok).then(pl.col("_lc") - pl.col("_lc").shift(1)),
        log_volume_change_1m=pl.when(prev_ok).then(pl.col("log_volume_btc") - pl.col("log_volume_btc").shift(1)),
    )
    brk = (pl.col("_sign").is_null() | (pl.col("_sign") == 0) | (pl.col("_sign") != pl.col("_sign").shift(1))
           | ~prev_ok.fill_null(False) | pl.col("_sign").shift(1).is_null())
    d = d.with_columns(_run=brk.fill_null(True).cum_sum())
    d = d.with_columns(signed_candle_streak=pl.when(pl.col("_sign").is_not_null()).then(
        pl.col("_sign") * pl.int_range(1, pl.len() + 1).over("_run")).cast(pl.Int32))
    return d.select("minute_start", *bf.CANDLE_FLOAT, "signed_candle_streak")


def _cmp(a: pl.DataFrame, b: pl.DataFrame, cols, atol: float, rtol: float) -> dict:
    out = {"rows_a": a.height, "rows_b": b.height, "columns": {}}
    if a.height != b.height:
        out["ok"] = False
        return out
    ok = True
    for c in cols:
        x, y = a[c], b[c]
        nm = bool((x.is_null() == y.is_null()).all())
        if x.dtype.is_float():
            xx, yy = x.to_numpy(), y.to_numpy()
            both = ~(np.isnan(xx) | np.isnan(yy))
            diff = np.abs(xx[both] - yy[both])
            mx = float(diff.max()) if diff.size else 0.0
            within = bool(np.all(diff <= atol + rtol * np.abs(yy[both])))
            exact = bool(np.all(diff == 0))
            out["columns"][c] = {"null_mask_equal": nm, "max_abs_diff": mx, "within_tol": within, "exact": exact}
            ok &= nm and within
        else:
            eq = bool((x == y).fill_null(True).all()) and nm
            out["columns"][c] = {"null_mask_equal": nm, "exact": eq}
            ok &= eq
    out["ok"] = ok
    return out


def check(cfg: dict | None = None, root: Path | None = None, seed: int = 20261108) -> dict:
    """Real-data verification of the stored build: write/read, batch (one call) vs day partitions, per-row
    incremental with checkpoint round trips, random chunkings, prefix invariance, independent Polars reference,
    decision view, calendar. Exact equality for keys/nulls/ints/kernel paths; tolerance only for the independent
    reference (configs/base_features.json comparison_tolerance, fixed before the comparison)."""
    cfg = cfg or bf.load_config()
    root = root or bf.output_root(cfg)
    tol = cfg["comparison_tolerance"]
    s, e = bf.utc(cfg["input"]["start"]), bf.utc(cfg["input"]["end"])
    b = load_bars_range(bar_root(cfg), s, e)
    stored = bf.scan_core(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e)) \
        .sort("minute_start").collect()
    cols = [*bf.KEY, *bf.CORE, *bf.TECH]
    res: dict = {"checked_at": datetime.now(UTC).isoformat(), "code_id": bf.code_id(), "tolerance": tol}
    t = time.perf_counter()
    full, st_full = bf.build_base(b, None, cfg["time"]["history_availability_lag_s"])
    res["batch_one_call_s"] = round(time.perf_counter() - t, 3)
    res["stored_vs_batch_one_call"] = _cmp(stored, full, cols, 0.0, 0.0)
    # dtype + write/read round trip of the target types
    tmp = root / "_check_roundtrip.parquet"
    atomic_write_parquet(full, tmp)
    rt = pl.read_parquet(tmp)
    tmp.unlink()
    res["write_read_roundtrip"] = _cmp(rt, full, cols, 0.0, 0.0) | {
        "schema_equal": rt.schema == full.schema,
        "dtypes": {c: str(full.schema[c]) for c in bf.CORE}}
    # random chunkings with a checkpoint JSON round trip at each boundary
    rng = np.random.default_rng(seed)
    res["chunkings"] = []
    for k in (2, 7, 50, 593):
        cuts = np.sort(rng.choice(np.arange(1, b.height), size=k - 1, replace=False))
        parts, st = [], None
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, b.height]):
            df, st = bf.build_base(b.slice(int(lo), int(hi - lo)), st, cfg["time"]["history_availability_lag_s"])
            st = bf.BaseState.from_json(json.loads(json.dumps(st.to_json())))
            parts.append(df)
        r = _cmp(pl.concat(parts), full, cols, 0.0, 0.0)
        res["chunkings"].append({"chunks": k, "ok": r["ok"], "end_state_equal": st.state_key() == st_full.state_key()})
    # per-row incremental through BaseState.update_closed_candle (the live entry point) over the whole range
    t = time.perf_counter()
    inp = bf.bar_inputs(b)
    st = bf.BaseState(code_id=bf.code_id())
    n = b.height
    F = np.full((n, 7), np.nan)
    S = np.zeros(n, np.int64)
    SV = np.zeros(n, bool)
    restart_at = set(int(x) for x in rng.choice(n, size=20, replace=False))
    for i in range(n):
        if i in restart_at:
            st = bf.BaseState.from_json(json.loads(json.dumps(st.to_json())))
        row = st.update_closed_candle(int(inp["minute_start_ns"][i]), inp["o"][i], inp["h"][i], inp["l"][i],
                                      inp["c"][i], inp["v"][i], bool(inp["has_minute"][i]), bool(inp["has_candle"][i]))
        for j, kname in enumerate(bf.CANDLE_FLOAT):
            if row[kname] is not None:
                F[i, j] = row[kname]
        if row["signed_candle_streak"] is not None:
            S[i] = row["signed_candle_streak"]
            SV[i] = True
        if i == n // 2:   # idempotent re-send of the committed minute
            again = st.update_closed_candle(int(inp["minute_start_ns"][i]), inp["o"][i], inp["h"][i], inp["l"][i],
                                            inp["c"][i], inp["v"][i], bool(inp["has_minute"][i]),
                                            bool(inp["has_candle"][i]))
            res["idempotent_resend_equal"] = again == row
    inc = full.select(*bf.KEY).with_columns(
        **{kname: pl.Series(F[:, j]).fill_nan(None) for j, kname in enumerate(bf.CANDLE_FLOAT)},
        signed_candle_streak=pl.select(pl.when(pl.Series(SV)).then(pl.Series(S).cast(pl.Int32))).to_series())
    res["incremental_per_row"] = _cmp(inc, full, [*bf.KEY, *bf.CANDLE_FLOAT, "signed_candle_streak"], 0.0, 0.0) | {
        "seconds": round(time.perf_counter() - t, 2), "restarts_from_json": len(restart_at),
        "end_state_equal": st.state_key() == st_full.state_key()}
    # prefix invariance: appending the future never changes committed rows
    res["prefix_invariance"] = []
    for frac in (0.1, 0.5, 0.9):
        p = int(b.height * frac)
        pre, _ = bf.build_base(b.head(p), None, cfg["time"]["history_availability_lag_s"])
        res["prefix_invariance"].append({"prefix_rows": p, "ok": _cmp(pre, full.head(p), cols, 0.0, 0.0)["ok"]})
    # independent Polars reference (tolerance fixed in the config before running); also the backend comparison:
    # the same candle formulas as Polars expressions (streak via run ids) vs the Numba kernel, whole range
    tp = []
    for _ in range(3):
        t = time.perf_counter()
        ref = reference_polars(b)
        tp.append(time.perf_counter() - t)
    tk = []
    for _ in range(3):
        t = time.perf_counter()
        bf.build_base(b, None, cfg["time"]["history_availability_lag_s"])
        tk.append(time.perf_counter() - t)
    res["backend_timing_s"] = {"polars_expressions_candle_only": sorted(tp), "numba_kernel_full_core_frame": sorted(tk)}
    res["independent_reference"] = _cmp(full.select("minute_start", *bf.CANDLE_FLOAT, "signed_candle_streak"),
                                        ref, [*bf.CANDLE_FLOAT, "signed_candle_streak"], tol["atol"], tol["rtol"])
    # decision view at reference times reproduces the canonical rows; a decision 1 ms earlier uses t-1
    dv = bf.decision_view(full, full["decision_time"], cfg["time"]["history_availability_lag_s"])
    res["decision_view_reference"] = _cmp(dv.rename({"source_minute_start": "minute_start"}),
                                          full, ["minute_start", *bf.CORE], 0.0, 0.0)
    early = bf.decision_view(full, full["decision_time"] - timedelta(milliseconds=1), 0.0)
    res["decision_view_1ms_early_uses_previous_minute"] = bool(
        (early["source_minute_start"] == (full["minute_start"] - timedelta(minutes=1))).all())
    # calendar uses the decision time: 23:59 candle -> decision 00:00 of the next day
    cal = full.filter(pl.col("minute_start").dt.hour() == 23).filter(pl.col("minute_start").dt.minute() == 59).head(3)
    res["calendar_midnight_rows"] = cal.select("minute_start", "decision_time", "time_of_day_sin", "time_of_day_cos",
                                               "day_of_week").with_columns(pl.col(pl.Datetime).cast(pl.String)).rows()
    flat = full.join(b.select("minute_start", "open", "high", "low", "close", "status"), on="minute_start") \
        .filter((pl.col("status") == "trades") & (pl.col("high") == pl.col("low")))
    res["flat_candles"] = {"count": flat.height, "pressure_all_zero": bool((flat["candle_body_pressure"] == 0).all()),
                           "location_all_zero": bool((flat["candle_close_location"] == 0).all()),
                           "range_all_zero": bool((flat["candle_range_relative"] == 0).all()),
                           "streak_all_zero": bool((flat["signed_candle_streak"] == 0).all())}
    gaps = full.filter(pl.col("input_state") == "missing")
    after = full.filter(pl.col("minute_start").is_in((gaps["minute_start"] + timedelta(minutes=1)).implode())
                        & (pl.col("input_state") == "candle"))
    res["gaps"] = {"missing_minutes": gaps.height,
                   "candle_features_null_on_missing": bool(gaps.select(pl.all_horizontal(
                       [pl.col(c).is_null() for c in (*bf.CANDLE_FLOAT, "signed_candle_streak")])).to_series().all()),
                   "minutes_after_gap": after.height,
                   "changes_null_after_gap": bool(after["log_return_1m"].is_null().all()
                                                  and after["log_volume_change_1m"].is_null().all()),
                   "streak_restarts_after_gap": bool(after["signed_candle_streak"].abs().le(1).all())}
    res["ok"] = bool(res["stored_vs_batch_one_call"]["ok"] and res["write_read_roundtrip"]["ok"]
                     and res["write_read_roundtrip"]["schema_equal"]
                     and all(c["ok"] and c["end_state_equal"] for c in res["chunkings"])
                     and res["incremental_per_row"]["ok"] and res["incremental_per_row"]["end_state_equal"]
                     and res.get("idempotent_resend_equal", False)
                     and all(p["ok"] for p in res["prefix_invariance"]) and res["independent_reference"]["ok"]
                     and res["decision_view_reference"]["ok"] and res["decision_view_1ms_early_uses_previous_minute"]
                     and res["flat_candles"]["count"] == cfg["input"]["expected_flat_candles"]
                     and all(v for k, v in res["flat_candles"].items() if k != "count")
                     and res["gaps"]["candle_features_null_on_missing"] and res["gaps"]["changes_null_after_gap"]
                     and res["gaps"]["streak_restarts_after_gap"])
    if cfg["enabled_extension_columns"]:
        res["extensions"] = check_ext(cfg, root, b, full)
        res["ok"] = res["ok"] and res["extensions"]["ok"]
    atomic_write_json(res, root / "checks.json")
    return res


def check_ext(cfg: dict, root: Path, b: pl.DataFrame, full: pl.DataFrame) -> dict:
    s, e = bf.utc(cfg["input"]["start"]), bf.utc(cfg["input"]["end"])
    en = cfg["enabled_extension_columns"]
    stored = bf.scan_ext(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e)) \
        .sort("minute_start").collect()
    inp = bf.bar_inputs(b)
    state_code = full["input_state"].replace_strict({v: k for k, v in bf.INPUT_STATES.items()},
                                                    return_dtype=pl.Int8).to_numpy()
    dec = full["decision_time"].dt.epoch("ns").to_numpy()
    fund = bf.funding_records(cfg)
    one = bf.ext_frame(cfg, inp, {"state": state_code}, b, dec, fund)
    out = {"stored_vs_recomputed": _cmp(stored, one, [*bf.KEY, *en], 0.0, 0.0),
           "key_equal_core": bool((stored["minute_start"] == full["minute_start"]).all()),
           "join_1to1": full.select("minute_start").join(stored, on="minute_start", how="left",
                                                         validate="1:1").height == full.height,
           "null_counts": {c: int(stored[c].null_count()) for c in en}}
    if "last_known_funding_rate" in en:
        # never a settlement before it is available: the value at d equals the latest record with time+lag <= d
        d = dec
        k = np.searchsorted(fund["avail_ns"], d, side="right") - 1
        out["funding_record_time_le_decision"] = bool(np.all(fund["time_ns"][k] <= d))
        out["funding_never_future"] = bool(np.all(fund["avail_ns"][k] <= d))
    if "time_to_next_funding_seconds" in en:
        x = stored["time_to_next_funding_seconds"]
        out["ttnf_range"] = [float(x.min()), float(x.max())]
    if "taker_imbalance_1m" in en:
        x = stored["taker_imbalance_1m"].drop_nulls()
        out["imbalance_range"] = [float(x.min()), float(x.max())]
    out["ok"] = bool(out["stored_vs_recomputed"]["ok"] and out["key_equal_core"] and out["join_1to1"]
                     and out.get("funding_never_future", True))
    return out


# ------------------------------------------------------------------------------------------------ audit
def audit(cfg: dict | None = None, root: Path | None = None, fetch: bool = True) -> dict:
    """History side of the extension audit (sources, units, coverage, gaps, availability). The live side is
    base_live (recording + comparisons); the decision table is in the report."""
    cfg = cfg or bf.load_config()
    root = root or bf.output_root(cfg)
    s, e = bf.utc(cfg["input"]["start"]), bf.utc(cfg["input"]["end"])
    b = load_bars_range(bar_root(cfg), s, e)
    t = b.filter((pl.col("status") == "trades") & (pl.col("quality") == "valid"))
    out: dict = {"audited_at": datetime.now(UTC).isoformat()}
    cols = ["n_adl", "n_vault_netting", "n_backstop_transfer", "n_liq_book", "n_offbook", "n_unknown_class"]
    ev = (pl.scan_parquet(sorted(str(p) for p in bar_root(cfg).glob("date=*/part-0.parquet")),
                          schema=barsmod.BAR_SCHEMA, hive_partitioning=False)
          .filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e) & (pl.col("status") == "trades"))
          .select("minute_start", "source", *cols).collect())
    cc = json.loads((hcfg.manifests_dir() / "candles_check.json").read_text())
    mm = cc["variants"]["main_market"]
    out["trade_count"] = {
        "source": "bars trade_count = market trades (ordinary_trade + liquidation_on_book + unknown), deduplicated "
                  "per source (tid / node_trades key), off-book classes excluded (hlhist.bars)",
        "valid_minutes": t.height, "null_on_valid": int(t["trade_count"].null_count()),
        "min": int(t["trade_count"].min()), "max": int(t["trade_count"].max()),
        "minutes_with_adl_or_vault_netting": int(ev.filter((pl.col("n_adl") > 0) | (pl.col("n_vault_netting") > 0)).height),
        "minutes_with_backstop": int(ev.filter(pl.col("n_backstop_transfer") > 0).height),
        "minutes_with_liq_on_book": int(ev.filter(pl.col("n_liq_book") > 0).height),
        "source_minutes": _counts(ev["source"]),
        "api_candle_n_check": {"range": mm["range"], "common_minutes": mm["common_minutes"],
                               "trade_count_mismatch": mm["trade_count_mismatch"],
                               "volume_mismatch": mm["volume_mismatch_gt_1e-8"],
                               "high_mismatch": mm["high_mismatch"], "low_mismatch": mm["low_mismatch"],
                               "close_mismatch": mm["close_mismatch"], "checked_at": cc["checked_at"]}}
    out["taker_side"] = {
        "source": "taker_buy_volume_btc_e8: node_trades `side` (aggressor); node_fills/by_block: side of the fill "
                  "with crossed=true (taker) of each tid pair (hlhist.parsers._merge_fills)",
        "valid_minutes": t.height, "null_on_valid": int(t["taker_buy_volume_btc_e8"].null_count()),
        "taker_buy_gt_volume": int(t.filter(pl.col("taker_buy_volume_btc_e8") > pl.col("volume_btc_e8")).height),
        "sidecar_tid_no_taker": _sidecar_sum("tid_no_taker"), "sidecar_tid_not_2_rows": _sidecar_sum("tid_not_2_rows")}
    f = pl.read_parquet(bf.REPO / cfg["input"]["funding_file"])
    fr = f.filter((pl.col("time_utc") >= s) & (pl.col("time_utc") < e)).sort("time")
    msh = fr["time"] % 3_600_000
    hrs = (fr["time"] // 3_600_000).to_numpy()
    out["funding"] = {"records_in_range": fr.height, "first": str(fr["time_utc"].min()),
                      "last": str(fr["time_utc"].max()), "file_last": str(f["time_utc"].max()),
                      "fetched_at": f["fetched_at"][0], "hour_steps": {str(k): int(v) for k, v in zip(
                          *np.unique(np.diff(hrs), return_counts=True))},
                      "hours_expected": int((e - (s.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                                                 if (s.minute or s.second) else s)).total_seconds() // 3600),
                      "ms_after_full_hour": {"median": float(msh.median()), "p99": float(msh.quantile(0.99)),
                                             "max": int(msh.max())},
                      "late_records": fr.filter(msh > 60_000).select(pl.col("time_utc").cast(pl.String)).to_series()
                      .to_list(),
                      "rate_abs_max": float(fr["funding_rate_f64"].abs().max()),
                      "unit": cfg["funding"]["rate_unit"]}
    if fetch:
        out["funding"]["api_recheck"] = _funding_api_recheck(fr)
    # oracle snapshots (audit only)
    days = bf.days_between(s - timedelta(days=1), e)
    files = [str(bf.REPO / cfg["input"]["oracle_dir"] / f"asset_ctxs_{d:%Y%m%d}.parquet") for d in days]
    files = [p for p in files if Path(p).exists()]
    o = (pl.scan_parquet(files).select("time", "oracle_px").collect().sort("time")
         .filter(pl.col("time") < e))
    sn = o["time"].dt.epoch("ns").to_numpy()
    dec = t["minute_start"].dt.epoch("ns").to_numpy() + bf.NS_MIN
    basis, age = bf.oracle_basis(dec, t["close"].to_numpy(), np.ones(len(dec), bool), sn, o["oracle_px"].to_numpy(),
                                 cfg["oracle_basis"]["max_age_s"])
    gaps = np.diff(sn) / bf.NS_S
    ok = np.isfinite(basis)
    out["oracle_basis"] = {"files": len(files), "missing_day_files": [f"{d:%Y-%m-%d}" for d in days if not Path(
        bf.REPO / cfg["input"]["oracle_dir"] / f"asset_ctxs_{d:%Y%m%d}.parquet").exists()],
        "snapshots": int(o.height), "last_snapshot": str(o["time"].max()),
        "second_of_minute_zero_share": float((o["time"].dt.second() == 0).mean()),
        "spacing_s_quantiles": {q: float(np.quantile(gaps, q)) for q in (0.01, 0.5, 0.99)},
        "gaps_over_120s": int((gaps > 120).sum()), "gap_hours_over_120s": float(gaps[gaps > 120].sum() / 3600),
        "max_age_s": cfg["oracle_basis"]["max_age_s"], "valid_minutes": int(len(dec)),
        "basis_available": int(ok.sum()), "coverage": float(ok.mean()),
        "age_s_quantiles_used": {q: float(np.quantile(age[ok], q)) for q in (0.5, 0.99, 1.0)},
        "basis_quantiles": {q: float(np.quantile(basis[ok], q)) for q in (0.001, 0.5, 0.999)},
        "nonpositive_oracle_px": int((o["oracle_px"] <= 0).sum() + o["oracle_px"].is_null().sum())}
    atomic_write_json(out, root / "audit.json")
    return out


def _sidecar_sum(key: str) -> dict:
    tot = {}
    for src in ("node_fills", "node_fills_by_block"):
        n = 0
        for js in hcfg.trades_dir(src).glob("date=*/*.json"):
            n += int(json.loads(js.read_text())["stats"].get(key, 0))
        tot[src] = n
    return tot


def _funding_api_recheck(fr: pl.DataFrame) -> dict:
    """Small public re-read of fundingHistory over the last 3 days of the range: same records and strings?"""
    from hlhist import hlapi
    t1 = int(fr["time"].max()) + 1
    t0 = t1 - 3 * 86_400_000
    try:
        recs = hlapi.info({"type": "fundingHistory", "coin": "BTC", "startTime": t0, "endTime": t1}, attempts=3)
    except Exception as ex:  # network: recorded as a limitation
        return {"error": repr(ex)[:300]}
    api = {int(r["time"]): r["fundingRate"] for r in recs}
    lw = fr.filter(pl.col("time") >= t0)
    loc = dict(zip((int(t) for t in lw["time"].to_list()), lw["funding_rate_str"].to_list()))
    common = set(api) & set(loc)
    return {"window_ms": [t0, t1], "api_records": len(api), "local_records": len(loc), "common": len(common),
            "string_mismatch": sum(api[k] != loc[k] for k in common), "only_api": len(set(api) - set(loc)),
            "only_local": len(set(loc) - set(api)), "fetched_at": datetime.now(UTC).isoformat()}


def resume_demo(cfg: dict | None = None) -> dict:
    """Incremental update + crash/resume on a scratch copy: build a prefix, extend it to the frozen end (only the
    new days are computed), then remove the last day metas / one ext file (simulated crash) and resume. Every
    partition must equal the main build byte for byte (sha256) and by content."""
    import shutil
    cfg = cfg or bf.load_config()
    main = bf.output_root(cfg)
    demo = main.parent / "_resume_demo"
    shutil.rmtree(demo, ignore_errors=True)
    out: dict = {}
    out["prefix_build"] = build(cfg, end="2026-10-01T00:00:00Z", root=demo)
    out["update_to_frozen_end"] = build(cfg, root=demo)
    days = sorted((demo / "core").glob("date=*"))
    for d in days[-5:]:
        (d / "_meta.json").unlink()
    (demo / "ext" / days[-20].name / "part-0.parquet").unlink()
    out["resume_after_simulated_crash"] = build(cfg, root=demo)
    out["rerun_no_change"] = build(cfg, root=demo)

    def digest(r: Path) -> dict:
        return {f"{k}/{p.parent.name}": sha256_file(p) for k in ("core", "ext") for p in sorted((r / k).glob("date=*/part-0.parquet"))}
    a, b = digest(main), digest(demo)
    out["partitions"] = len(a)
    out["sha256_equal_main"] = a == b
    out["content_equal_main"] = bool(bf.scan_core(main).sort("minute_start").collect().equals(
        bf.scan_core(demo).sort("minute_start").collect()) and bf.scan_ext(main).sort("minute_start").collect().equals(
        bf.scan_ext(demo).sort("minute_start").collect()))
    ca, cb = (json.loads((r / "checkpoint.json").read_text()) for r in (main, demo))
    out["checkpoint_equal_main"] = ca["state"] == cb["state"] and ca["code_id"] == cb["code_id"]
    out["ok"] = (out["sha256_equal_main"] and out["content_equal_main"] and out["checkpoint_equal_main"]
                 and out["rerun_no_change"]["computed"] == 0 and out["resume_after_simulated_crash"]["computed"] <= 21)
    shutil.rmtree(demo, ignore_errors=True)
    atomic_write_json(out, main / "resume_demo.json")
    return out


def run(stage: str = "all", start: str | None = None, end: str | None = None, force: bool = False,
        no_fetch: bool = False) -> int:
    cfg = bf.load_config()
    root = bf.output_root(cfg)
    if stage in ("inputs", "all"):
        r = input_check(cfg)
        atomic_write_json(r, root / "input_check.json")
        print(json.dumps(r, indent=1, default=str))
        if not r["ok"]:
            return 1
    if stage in ("build", "all"):
        print(json.dumps(build(cfg, start, end, force), indent=1, default=str))
    if stage in ("check", "all"):
        r = check(cfg)
        print(json.dumps({k: (v if not isinstance(v, dict) else v.get("ok", "…")) for k, v in r.items()},
                         indent=1, default=str))
        if not r["ok"]:
            return 1
    if stage in ("resume", "all"):
        r = resume_demo(cfg)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("computed", "skipped", "wall_s")})
                          for k, v in r.items()}, indent=1, default=str))
        if not r["ok"]:
            return 1
    if stage in ("audit", "all"):
        print(json.dumps(audit(cfg, fetch=not no_fetch), indent=1, default=str)[:4000])
    return 0
