"""BASE25 on the repair v2 input (schema base-2.2-mc; configs/base_features_v2_2_mc.json, user instruction 2026-11-24).

Identical columns, order, formulas, adapter and state handling as base-2.1-mc (base25mc.frame_mc, reused unchanged);
only the repair input differs: market_feature_repair_mc_v2 (one global calibration over the whole frozen history,
holdout included; a repaired minute is available at its own decision time). Hence row_available_at = decision_time
and features_available is true on every row of the historical path: no row waits for a right anchor. The repaired
values are not causal (the calibration saw later candles); the `synthetic` column marks them.

    python -m trilevel_v1.base25mc2 build [--seed 37]
    python -m trilevel_v1.base25mc2 compare [--seed 37]     # base-2.2-mc vs base-2.1-mc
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
from . import repair_mc2 as rm2

REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "base_features_v2_2_mc.json"
UTC = timezone.utc
FEATURES = bm1.FEATURES
TECH = bm1.TECH
V1_ROOT = Path(os.environ.get("TRILEVEL_MAIN_ROOT", REPO))


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["schema_version"] != "base-2.2-mc":
        raise RuntimeError(f"{path}: not base-2.2-mc")
    return cfg


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH, Path(bm1.__file__), Path(b25.__file__), Path(bf.__file__),
              bf.CONFIG_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16] + "+" + rm2.code_id()


def out_dir(seed: int, cfg: dict | None = None) -> Path:
    return REPO / (cfg or load_config())["output"]["root"] / f"seed={int(seed)}"


def dev_view(seed: int, cfg: dict | None = None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or load_config()
    v, man = rm2.load_view(seed, end=cfg["range"]["end"])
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
            log(f"BASE25-mc v2 seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    cfg1 = bf.load_config()
    fund = b25.funding_dev(b25.load_config())
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    df = bm1.frame_mc(view, bs, hs, fund, cfg1, rm2.load_config())
    wall = time.perf_counter() - t0
    # the historical path never waits: every row is available at its decision time
    if not (df["row_available_at"] == df["decision_time"]).all() or not df["features_available"].all():
        raise RuntimeError("base-2.2-mc: a row is not available at its decision time")
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, d / "base25.parquet")
    nulls = df.select(*[pl.col(c).null_count().alias(c) for c in FEATURES]).row(0, named=True)
    man = {"schema_version": cfg["schema_version"], "seed": int(seed), "base_key": key, "code_id": cid,
           "repair_version": rm2.VERSION, "repair_view_key": rman["view_key"],
           "repair_view_sha256": rman["view_sha256"], "config": "configs/base_features_v2_2_mc.json",
           "feature_columns": list(FEATURES), "technical_columns": list(TECH), "rows": df.height,
           "null_counts": nulls, "features_unavailable_rows": int((~df["features_available"]).sum()),
           "synthetic_rows": int(df["synthetic"].sum()), "end_base_state": bs.to_json(),
           "end_htf_state": hs.to_json(), "sha256": sha256_file(d / "base25.parquet"), "build_s": round(wall, 3),
           "built_at": datetime.now(UTC).isoformat(), "git_head": bf.git_head()}
    atomic_write_json(man, mp)
    log(f"BASE25-mc v2 seed {seed}: {df.height} rows in {wall:.1f}s")
    return man


def compare(seed: int = 37, log=print) -> dict:
    """base-2.2-mc vs base-2.1-mc: observed-only rows far from a repair must be identical; report where they differ
    and how many v1 rows were unavailable at their decision time."""
    from hlhist.io import atomic_write_json
    b2 = pl.read_parquet(out_dir(seed) / "base25.parquet")
    p1 = V1_ROOT / bm1.load_config()["output"]["root"] / f"seed={int(seed)}" / "base25.parquet"
    b1 = pl.read_parquet(p1)
    if not b1["minute_start"].equals(b2["minute_start"]):
        raise RuntimeError("grids differ")
    syn = b2["synthetic"].to_numpy()
    x1 = b1.select([pl.col(c).cast(pl.Float64) for c in FEATURES]).fill_null(np.nan).to_numpy()
    x2 = b2.select([pl.col(c).cast(pl.Float64) for c in FEATURES]).fill_null(np.nan).to_numpy()
    same = (x1 == x2) | (np.isnan(x1) & np.isnan(x2))
    row_diff = ~same.all(1)
    res = {"seed": seed, "rows": int(b2.height), "synthetic_rows_v2": int(syn.sum()),
           "synthetic_rows_v1": int(b1["synthetic"].sum()),
           "rows_with_any_feature_difference": int(row_diff.sum()),
           "differing_rows_that_are_synthetic": int((row_diff & syn).sum()),
           "differing_rows_not_synthetic": int((row_diff & ~syn).sum()),
           "per_column_rows_different": {c: int((~same[:, j]).sum()) for j, c in enumerate(FEATURES)},
           "v1_rows_unavailable_at_decision": int((~b1["features_available"]).sum()),
           "v2_rows_unavailable_at_decision": int((~b2["features_available"]).sum()),
           "v1_base_sha256": json.loads((p1.parent / "manifest.json").read_text())["sha256"],
           "v2_base_sha256": json.loads((out_dir(seed) / "manifest.json").read_text())["sha256"]}
    atomic_write_json(res, out_dir(seed) / "compare_base_2_1_mc.json")
    log(json.dumps({k: v for k, v in res.items() if k != "per_column_rows_different"}))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.base25mc2")
    ap.add_argument("cmd", choices=["build", "compare"])
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    (build(a.seed, force=a.force) if a.cmd == "build" else compare(a.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
