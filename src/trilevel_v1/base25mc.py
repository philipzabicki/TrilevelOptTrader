"""BASE25 on the repaired feature input (schema base-2.1-mc; configs/base_features_v2_1_mc.json,
docs/market_feature_repair_mc_contract.md; instruction 2026-11-14 NAPRAWA_LUK section 5).

The same 25 columns, order and formulas as base-2.0 (base_features._candle_kernel / calendar / ext_frame and
base25._htf_kernel, all unchanged); only the input differs: the minutes repaired by repair_mc (market_feature_repair_mc_v1)
enter as normal candles through the explicit adapter `bar_inputs_mc`. The old adapter base_features.bar_inputs and its
status / quality validation are not touched (base-1.0 / base-2.0 stay reproducible with their hashes).

Technical columns (never predictors): input_state, htf_status_*, synthetic, row_available_at, features_available
(= decision_time >= row_available_at; rows of a gap are available only after the repair, the warm-up rows only after
the one-off initial calibration set of the initial gap). Also: the repaired OHLCV of the development rows for the
generators (`load_ohlcv_mc`), with `valid` = the ORIGINAL observed-candle rule (evaluation mask unchanged)."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import base25 as b25
from . import base_features as bf
from . import repair_mc as rm

REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "base_features_v2_1_mc.json"
UTC = timezone.utc
NS_MIN = bf.NS_MIN
FEATURES = b25.FEATURES
TECH = (*b25.TECH, "synthetic", "row_available_at", "features_available")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH, Path(b25.__file__), Path(bf.__file__), bf.CONFIG_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16] + "+" + rm.code_id()


def out_dir(seed: int, cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return REPO / cfg["output"]["root"] / f"seed={int(seed)}"


# ------------------------------------------------------------------------------------------------ adapter
def bar_inputs_mc(view: pl.DataFrame, rcfg: dict | None = None) -> dict[str, np.ndarray]:
    """Kernel inputs from the repaired view. Candle = observed valid candle (the base-1.0 rule) or a synthetic minute
    of market_feature_repair_mc_v1 (status synthetic_mc, quality repaired_mc_v1); confirmed no-trade minute as in
    base-1.0; anything else = missing."""
    rcfg = rcfg or rm.load_config()
    st, q, org = view["status"], view["quality"], view["origin"]
    obs = ((st == "trades") & (q == "valid") & (org == "observed")).fill_null(False).to_numpy()
    syn = ((org == "synthetic") & (st == rcfg["output"]["status_synthetic"])
           & (q == rcfg["output"]["quality_synthetic"])).fill_null(False).to_numpy()
    notr = ((st == "no_trades_confirmed") & (org == "observed")).fill_null(False).to_numpy()
    cand = obs | syn
    f = {c: view[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in ("open", "high", "low", "close")}
    v = view["volume_btc"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    v[notr] = 0.0
    ms = view["minute_start"].dt.epoch("ns").to_numpy()
    return {"minute_start_ns": ms, "minute": ms // NS_MIN, "has_minute": cand | notr, "has_candle": cand,
            "o": f["open"], "h": f["high"], "l": f["low"], "c": f["close"], "v": v, "synthetic": syn}


def frame_mc(view: pl.DataFrame, bstate: bf.BaseState, hstate: b25.HTFState, fund: dict, cfg1: dict,
             rcfg: dict | None = None) -> pl.DataFrame:
    """BASE25 rows of a repaired-view frame (sorted minutes); both states carried in place (same kernels as base-2.0)."""
    inp = bar_inputs_mc(view, rcfg)
    res = bf.run_kernel(inp, bstate)
    lag = int(round(cfg1["time"]["history_availability_lag_s"] * bf.NS_S))
    dec = inp["minute_start_ns"] + NS_MIN + lag
    core = bf.core_frame(inp, res, dec)
    ext = bf.ext_frame(cfg1, inp, res, view, dec, fund)
    hf, hs = b25.run_htf(inp, res["state"], hstate)
    cols = {k: pl.Series(k, hf[:, j]).fill_nan(None) for j, k in enumerate(b25.HTF_COLUMNS)}
    cols.update({k: pl.Series(k, hs[:, j]).cast(pl.Int8) for j, k in enumerate(b25.HTF_STATUS_COLUMNS)})
    cols["synthetic"] = pl.Series("synthetic", inp["synthetic"])
    cols["row_available_at"] = view["row_available_at"]
    out = pl.concat([core, ext.select(cfg1["enabled_extension_columns"]), pl.DataFrame(cols)], how="horizontal")
    out = out.with_columns(features_available=pl.col("decision_time") >= pl.col("row_available_at"))
    return out.select(*bf.KEY, *FEATURES, *TECH)


def dev_view(seed: int, cfg: dict | None = None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or load_config()
    v, man = rm.load_view(seed, end=cfg["range"]["end"])
    s = bf.utc(cfg["range"]["start"])
    v = v.filter(pl.col("minute_start") >= s)
    if v.height != int(cfg["range"]["expected_minutes"]):
        raise RuntimeError(f"repaired development rows {v.height} != {cfg['range']['expected_minutes']}")
    return v, man


# ------------------------------------------------------------------------------------------------ build / load
def build(seed: int = 37, cfg: dict | None = None, force: bool = False, log=print) -> dict:
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    cfg = cfg or load_config()
    d = out_dir(seed, cfg)
    view, rman = dev_view(seed, cfg)
    cid = code_id()
    key = hashlib.sha256(json.dumps({"code": cid, "view": rman["view_key"], "view_sha": rman["view_sha256"]},
                                    sort_keys=True).encode()).hexdigest()[:16]
    mp = d / "manifest.json"
    if not force and mp.exists() and (d / "base25.parquet").exists():
        m = json.loads(mp.read_text())
        if m.get("base_key") == key:
            log(f"BASE25-mc seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    cfg1 = bf.load_config()
    fund = b25.funding_dev(b25.load_config())
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    df = frame_mc(view, bs, hs, fund, cfg1)
    wall = time.perf_counter() - t0
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, d / "base25.parquet")
    nulls = df.select(*[pl.col(c).null_count().alias(c) for c in FEATURES]).row(0, named=True)
    man = {"schema_version": cfg["schema_version"], "seed": int(seed), "base_key": key, "code_id": cid,
           "repair_view_key": rman["view_key"], "repair_view_sha256": rman["view_sha256"],
           "config": "configs/base_features_v2_1_mc.json", "feature_columns": list(FEATURES),
           "technical_columns": list(TECH), "rows": df.height, "null_counts": nulls,
           "features_unavailable_rows": int((~df["features_available"]).sum()),
           "synthetic_rows": int(df["synthetic"].sum()), "end_base_state": bs.to_json(),
           "end_htf_state": hs.to_json(), "sha256": sha256_file(d / "base25.parquet"), "build_s": round(wall, 3),
           "built_at": datetime.now(UTC).isoformat(), "git_head": bf.git_head()}
    atomic_write_json(man, mp)
    log(f"BASE25-mc seed {seed}: {df.height} rows in {wall:.1f}s")
    return man


def load(seed: int = 37, require_checks: bool = True) -> tuple[list[str], np.ndarray, dict]:
    """BASE25-mc features (float64, NaN = null) on the development grid + meta."""
    cfg = load_config()
    d = out_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    if require_checks:
        chk = json.loads((d / "checks.json").read_text())
        if not chk.get("ok") or chk.get("base_key") != man["base_key"]:
            raise RuntimeError(f"BASE25-mc seed {seed}: checks missing / not ok")
    df = pl.read_parquet(d / "base25.parquet", columns=["minute_start", *FEATURES, "synthetic", "features_available"])
    if df.height != int(cfg["range"]["expected_minutes"]):
        raise RuntimeError("BASE25-mc rows")
    x = df.select([pl.col(c).cast(pl.Float64) for c in FEATURES]).fill_null(np.nan).to_numpy()
    meta = {"schema_version": man["schema_version"], "code_id": man["code_id"], "partition_chain_sha256": man["sha256"],
            "base_key": man["base_key"], "seed": int(seed), "columns": list(FEATURES),
            "minute_start_ns": df["minute_start"].dt.epoch("ns").to_numpy(),
            "synthetic": df["synthetic"].to_numpy(), "features_available": df["features_available"].to_numpy()}
    return list(FEATURES), np.ascontiguousarray(x), meta


def load_ohlcv_mc(seed: int = 37) -> dict:
    """Generator input on the development rows (the featgen.data.load_ohlcv layout): repaired minutes are normal
    values; `valid` = the original observed-candle rule of featgen.data (unchanged evaluation mask)."""
    cfg = load_config()
    v, man = dev_view(seed, cfg)
    ok = ((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("origin") == "observed")
          & (pl.col("low") > 0) & (pl.col("low") <= pl.min_horizontal("open", "close"))
          & (pl.max_horizontal("open", "close") <= pl.col("high")) & (pl.col("volume_btc") >= 0))
    v = v.with_columns(_ok=ok.fill_null(False), _syn=(pl.col("origin") == "synthetic"))
    out = {"minute_start_ns": v["minute_start"].dt.epoch("ns").to_numpy(), "valid": v["_ok"].to_numpy(),
           "synthetic": v["_syn"].to_numpy(), "repair_view_key": man["view_key"], "seed": int(seed)}
    use = pl.col("_ok") | pl.col("_syn")
    for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("volume_btc", "volume")):
        out[dst] = v.select(pl.when(use).then(pl.col(src)).otherwise(None)).to_series().cast(pl.Float64) \
            .fill_null(np.nan).to_numpy().copy()
    return out
