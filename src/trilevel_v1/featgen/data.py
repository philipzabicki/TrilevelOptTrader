"""Inputs of the generators and of the selection, as aligned numpy arrays (Polars only, no pandas).

Grid: every minute of the frozen range [2025-03-22 10:48, 2026-11-03) (850 392 rows, configs/base_features.json);
row i = minute_start i; decision at bar_end (BASE reference export). Calibration period rows are the prefix
[0, 715 032) of the same grid (configs/oracle_family.json); the Oracle tables carry decision_idx = grid index
(checked on load: minute_start must coincide).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
TARGETS_MANIFEST = ROOT / "data/results/oracle_targets/v1/final_manifest.json"
TARGETS_CHECKS = ROOT / "data/results/oracle_targets/v1/final_checks.json"
BASE_ROOT = ROOT / "data/results/base/base-1.0"
ACTIONS = ("close", "to_long", "to_short")      # non-KEEP actions; KEEP is the reference (target 0)


def _cfg(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def grid_range():
    c = _cfg("base_features.json")["input"]
    s = datetime.fromisoformat(c["start"].replace("Z", "+00:00"))
    e = datetime.fromisoformat(c["end"].replace("Z", "+00:00"))
    return s, e, int(c["expected_minutes"])


def dev_end_index() -> int:
    """Grid index of the end of the development range = calibration end 2026-08-01 (configs/oracle_family.json).
    Everything at or after it is the registered final-test / holdout range (configs/oracle_population.json fold T,
    2026-08-01 .. 2026-11-03): generator search, metric work and audits of this stage never read it."""
    s, _, _ = grid_range()
    e = datetime.fromisoformat(_cfg("oracle_family.json")["periods"]["calibration"]["end"].replace("Z", "+00:00"))
    hold = [f for f in _cfg("oracle_population.json")["calendar"]["folds"] if f["role"] == "final_test"]
    if not hold or datetime.fromisoformat(hold[0]["start"].replace("Z", "+00:00")) != e:
        raise RuntimeError("calibration end != registered final-test start")
    return int((e - s).total_seconds() // 60)


def load_ohlcv(dev_only: bool = True) -> dict:
    """OHLCV on the minute grid; source gaps / invalid candles -> NaN in every column (no repair).
    dev_only (default): only the development rows [grid start, 2026-08-01) are read; the holdout range is never
    loaded by this stage (dev_only=False exists for the historical pilot code only)."""
    from trilevel_v1 import base_pipeline as bp
    cfg = _cfg("base_features.json")
    s, e, n = grid_range()
    if dev_only:
        n = dev_end_index()
        e = s + timedelta(minutes=n)
    b = bp.load_bars_range(bp.bar_root(cfg), s, e)
    if b.height != n:
        raise RuntimeError(f"bars: {b.height} rows != {n}")
    ok = ((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("low") > 0)
          & (pl.col("low") <= pl.min_horizontal("open", "close")) & (pl.max_horizontal("open", "close") <= pl.col("high"))
          & (pl.col("volume_btc") >= 0))
    b = b.with_columns(ok.fill_null(False).alias("_ok"))
    out = {"minute_start_ns": b["minute_start"].dt.epoch("ns").to_numpy(), "valid": b["_ok"].to_numpy()}
    for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("volume_btc", "volume")):
        out[dst] = b.select(pl.when(pl.col("_ok")).then(pl.col(src)).otherwise(None)).to_series() \
            .cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    return out


def load_base(dev_only: bool = True) -> tuple[list[str], np.ndarray, dict]:
    """BASE base-1.0 core + enabled extensions joined 1:1 on minute_start; nulls -> NaN; float64.
    dev_only (default): rows before 2026-08-01 only (see dev_end_index)."""
    man = json.loads((BASE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    chk = json.loads((BASE_ROOT / "checks.json").read_text(encoding="utf-8"))
    if not chk.get("ok"):
        raise RuntimeError("BASE checks.json is not ok")
    core_cols = man["core_feature_columns"]
    ext_cols = man["enabled_extension_columns"]
    core = pl.scan_parquet(str(BASE_ROOT / "core/date=*/part-0.parquet"), hive_partitioning=False) \
        .select(["minute_start"] + core_cols)
    ext = pl.scan_parquet(str(BASE_ROOT / "ext/date=*/part-0.parquet"), hive_partitioning=False) \
        .select(["minute_start"] + ext_cols)
    gs, _, n = grid_range()
    if dev_only:
        n = dev_end_index()
        lim = gs + timedelta(minutes=n)
        core = core.filter(pl.col("minute_start") < lim)
        ext = ext.filter(pl.col("minute_start") < lim)
    df = core.join(ext, on="minute_start", how="left", validate="1:1").sort("minute_start").collect()
    if df.height != n:
        raise RuntimeError(f"BASE rows {df.height} != {n}")
    names = core_cols + ext_cols
    x = df.select([pl.col(c).cast(pl.Float64) for c in names]).fill_null(np.nan).to_numpy()
    meta = {"schema_version": man["schema_version"], "code_id": man.get("code_id"), "columns": names,
            "minute_start_ns": df["minute_start"].dt.epoch("ns").to_numpy()}
    return names, np.ascontiguousarray(x), meta


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_targets(period: str, oracle: str, verify_sha=True, allow_holdout=False) -> dict:
    """One (period, Oracle) target table as arrays. Y[:, a] = target_delta_log of ACTIONS[a] (NaN if the action is
    not legal / has no exact value); KEEP target is 0 by contract. eps_req[:, 0] KEEP, 1.. ACTIONS."""
    if period != "calibration" and not allow_holdout:
        raise RuntimeError(f"targets of period {period!r} contain the registered holdout (2026-08-01 ..): this stage "
                           "reads only the calibration (development) table")
    man = json.loads(TARGETS_MANIFEST.read_text(encoding="utf-8"))
    chk = json.loads(TARGETS_CHECKS.read_text(encoding="utf-8"))
    part = man["periods"][period]["partitions"][oracle]
    c = chk[period]["partitions"][oracle]
    if not (c["ok"] and c["complete"]):
        raise RuntimeError(f"targets {period}/{oracle} not ok/complete in final_checks.json")
    f = Path(part["targets_file"])
    if verify_sha and _sha256(f) != part["targets_sha256"]:
        raise RuntimeError(f"sha256 mismatch {f}")
    pj = json.loads(Path(part["partition_file"]).read_text(encoding="utf-8"))
    cols = (["decision_idx", "minute_start", "row_status", "state_side", "state_hold_left_min", "state_used",
             "state_left", "ref_action", "keep_reason", "keep_qstat", "keep_eps_req"]
            + [f"{a}_{k}" for a in ACTIONS for k in ("reason", "qstat", "target", "eps_req")])
    df = pl.read_parquet(f, columns=cols).sort("decision_idx")
    s, _, _ = grid_range()
    idx = df["decision_idx"].to_numpy().astype(np.int64)
    if not np.array_equal(idx, np.arange(df.height)):
        raise RuntimeError("decision_idx is not 0..n-1")
    start_ns = int(s.timestamp() * 1e9)
    ms = df["minute_start"].dt.epoch("ns").to_numpy()
    if not np.array_equal(ms, start_ns + idx * 60_000_000_000):
        raise RuntimeError("minute_start of the targets does not match the grid")

    def arr(c, dt=np.float64):
        return df[c].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(dt)

    y = np.column_stack([arr(f"{a}_target") for a in ACTIONS])
    legal = np.column_stack([(df[f"{a}_reason"] == 0).to_numpy() for a in ACTIONS])
    exact = np.column_stack([df[f"{a}_qstat"].is_in([0, 1]).to_numpy() for a in ACTIONS])
    if np.any(legal & ~exact) or np.any(np.isnan(y) & legal) or np.any(~np.isnan(y) & ~legal):
        raise RuntimeError("legal action without an exact value (or a value of an illegal action)")
    eps = np.column_stack([arr("keep_eps_req")] + [arr(f"{a}_eps_req") for a in ACTIONS])
    decision = (df["row_status"] == 0).to_numpy() & (df["keep_reason"] == 0).to_numpy()
    return {"period": period, "oracle": oracle, "n": df.height, "y": y, "legal": legal, "decision": decision,
            "eps_req": eps, "state_side": arr("state_side"), "state_hold_left": arr("state_hold_left_min"),
            "state_left": arr("state_left"), "state_used": arr("state_used"),
            "ref_action": df["ref_action"].to_numpy().astype(np.int8),
            "G_star_log": float(pj["G_star_log"]), "K": None if pj["K"] is None else int(pj["K"]), "h_min": int(pj["h_min"]), "f": pj["f"],
            "label_end_time": pj["label_end_time"], "targets_sha256": part["targets_sha256"],
            "epsilon_semantics": pj["epsilon_semantics"], "schema_version": pj["schema_version"]}
