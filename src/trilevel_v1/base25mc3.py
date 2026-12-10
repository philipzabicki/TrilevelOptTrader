"""BASE25 on the range-extended repair v2 input (schema base-2.3-mc; configs/base_features_v2_3_mc.json, user decisions
2026-12-07: data to 2026-11-30). Same code path as base25mc2 (base-2.2-mc), whose description follows:

Identical columns, order, formulas, adapter and state handling as base-2.1-mc (base25mc.frame_mc, reused unchanged);
only the repair input differs: market_feature_repair_mc_v2 (one global calibration over the whole frozen history,
holdout included; a repaired minute is available at its own decision time). Hence row_available_at = decision_time
and features_available is true on every row of the historical path: no row waits for a right anchor. The repaired
values are not causal (the calibration saw later candles); the `synthetic` column marks them.

    python -m trilevel_v1.base25mc3 build [--seed 37]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import base25 as b25
from . import base25mc as bm1
from . import base_features as bf
from . import repair_mc2r as rmr

REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "base_features_v2_3_mc.json"
UTC = timezone.utc
FEATURES = bm1.FEATURES
TECH = bm1.TECH
V1_ROOT = Path(os.environ.get("TRILEVEL_MAIN_ROOT", REPO))


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["schema_version"] != "base-2.3-mc":
        raise RuntimeError(f"{path}: not base-2.3-mc")
    return cfg


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH, Path(bm1.__file__), Path(b25.__file__), Path(bf.__file__),
              bf.CONFIG_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16] + "+" + rmr.code_id(_rcfg())


def _rcfg(cfg: dict | None = None) -> dict:
    return rmr.load_config(REPO / (cfg or load_config())["input"]["repair_config"])


def out_dir(seed: int, cfg: dict | None = None) -> Path:
    return REPO / (cfg or load_config())["output"]["root"] / f"seed={int(seed)}"


def dev_view(seed: int, cfg: dict | None = None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or load_config()
    v, man = rmr.load_view(_rcfg(cfg), seed, end=cfg["range"]["end"])
    v = v.filter(pl.col("minute_start") >= bf.utc(cfg["range"]["start"]))
    if v.height != int(cfg["range"]["expected_minutes"]):
        raise RuntimeError(f"repaired development rows {v.height} != {cfg['range']['expected_minutes']}")
    return v, man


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
            log(f"BASE25-mc v2.3 seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    cfg1 = bf.load_config()
    fund = b25.funding_dev(cfg)
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    df = bm1.frame_mc(view, bs, hs, fund, cfg1, _rcfg(cfg))
    wall = time.perf_counter() - t0
    # the historical path never waits: every row is available at its decision time
    if not (df["row_available_at"] == df["decision_time"]).all() or not df["features_available"].all():
        raise RuntimeError("base-2.3-mc: a row is not available at its decision time")
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, d / "base25.parquet")
    nulls = df.select(*[pl.col(c).null_count().alias(c) for c in FEATURES]).row(0, named=True)
    man = {"schema_version": cfg["schema_version"], "seed": int(seed), "base_key": key, "code_id": cid,
           "repair_version": rman["version"], "repair_view_key": rman["view_key"],
           "repair_view_sha256": rman["view_sha256"], "config": "configs/base_features_v2_3_mc.json",
           "feature_columns": list(FEATURES), "technical_columns": list(TECH), "rows": df.height,
           "null_counts": nulls, "features_unavailable_rows": int((~df["features_available"]).sum()),
           "synthetic_rows": int(df["synthetic"].sum()), "end_base_state": bs.to_json(),
           "end_htf_state": hs.to_json(), "sha256": sha256_file(d / "base25.parquet"), "build_s": round(wall, 3),
           "built_at": datetime.now(UTC).isoformat(), "git_head": bf.git_head()}
    atomic_write_json(man, mp)
    log(f"BASE25-mc v2.3 seed {seed}: {df.height} rows in {wall:.1f}s")
    return man


def load(seed: int = 37, cfg: dict | None = None, end: str | None = None) -> tuple[list[str], np.ndarray, dict]:
    """(feature names, float64 matrix, meta) of the built store; `end` (ISO, exclusive) cuts the rows."""
    cfg = cfg or load_config()
    d = out_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    lf = pl.scan_parquet(d / "base25.parquet")
    if end is not None:
        lf = lf.filter(pl.col("minute_start") < bf.utc(end))
    df = lf.collect()
    x = df.select([pl.col(c).cast(pl.Float64) for c in FEATURES]).fill_null(np.nan).to_numpy()
    meta = {"schema_version": man["schema_version"], "base_key": man["base_key"], "rows": df.height,
            "minute_start_ns": df["minute_start"].dt.epoch("ns").to_numpy(),
            "features_available": df["features_available"].to_numpy(), "synthetic": df["synthetic"].to_numpy(),
            "row_available_at_ns": df["row_available_at"].dt.epoch("ns").to_numpy()}
    return list(FEATURES), x, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.base25mc3")
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build(a.seed, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
