"""Monte Carlo gap repair v2 on an extended source range (range-extension versions of market_feature_repair_mc_v2).

Config: configs/market_feature_repair_mc_v2_<YYYYMMDD>.json (default: the 2026-12-01 range, user decision
2026-12-07 to update data to 2026-11-30). The method is exactly repair_mc2 (same `repair` / `check_view` functions,
global calibration over every real candle of the processed range, historical immediate availability, RNG per durable
gap id). Only the source range, expected minutes, development end and output root differ. repair_mc2.py, its config and
views are not touched, so the keys of artifacts built on them do not move.

    python -m trilevel_v1.repair_mc2r build [--config configs/market_feature_repair_mc_v2_20261201.json] [--seed 37]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from . import base_features as bf
from . import repair_mc as rm
from . import repair_mc2 as rm2

REPO = bf.REPO
DEFAULT_CONFIG = REPO / "configs" / "market_feature_repair_mc_v2_20261201.json"
UTC = timezone.utc


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not cfg["name"].startswith(rm2.VERSION + "_") or cfg["calibration"]["mode"] != rm2.CAL_KIND or \
            cfg["availability"]["mode"] != "historical_immediate" or cfg["parent"]["name"] != rm2.VERSION:
        raise RuntimeError(f"{path}: not a range extension of {rm2.VERSION}")
    cfg["_path"] = str(path.resolve().relative_to(REPO)).replace("\\", "/")
    return cfg


def code_id(cfg: dict) -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(rm2.__file__), REPO / cfg["_path"], Path(rm.__file__)):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def view_dir(seed: int, cfg: dict) -> Path:
    return REPO / cfg["output"]["root"] / f"seed={int(seed)}"


def build(cfg: dict, seed: int | None = None, force: bool = False, log=print) -> dict:
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    df, ident = rm.load_source(cfg)
    cid = code_id(cfg)
    key = hashlib.sha256(json.dumps({"source": ident, "code": cid, "seed": seed, "version": cfg["name"]},
                                    sort_keys=True).encode()).hexdigest()[:16]
    mp = d / "manifest.json"
    if not force and mp.exists() and (d / "view.parquet").exists():
        m = json.loads(mp.read_text())
        if m.get("view_key") == key and m.get("checks_ok"):
            log(f"{cfg['name']} seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    a = rm.arrays(df)
    r, recs = rm2.repair(a, cfg, seed)
    t_rep = time.perf_counter() - t0
    view = rm.to_frame(df, r, recs, cfg)
    chk = rm2.check_view(a, r, recs, view, df)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(view, d / "view.parquet")
    atomic_write_json({"gaps": recs}, d / "gaps.json")
    atomic_write_json(chk, d / "checks.json")
    dev_end = bf.utc(cfg["source"]["development_end"])
    dev_n = int((dev_end - bf.utc(cfg["source"]["range"][0])).total_seconds() // 60)
    real = a["obs"]
    man = {"version": cfg["name"], "parent_version": rm2.VERSION, "view_key": key, "seed": seed, "source": ident,
           "code_id": cid, "config": cfg["_path"], "built_at": datetime.now(UTC).isoformat(),
           "git_head": bf.git_head(), "rows": view.height, "development_rows": dev_n,
           "calibration": {"kind": rm2.CAL_KIND, "real_minutes": int(real.sum()),
                           "real_minutes_from_development_end": int(real[dev_n:].sum()),
                           "range": cfg["source"]["range"]},
           "gap_runs": len(recs), "synthetic_rows": int(r["synthetic"].sum()),
           "development_gap_runs": sum(1 for g in recs if g["start_row"] < dev_n),
           "development_synthetic_rows": int(r["synthetic"][:dev_n].sum()),
           "view_sha256": sha256_file(d / "view.parquet"), "repair_s": round(t_rep, 3), "checks_ok": chk["ok"]}
    atomic_write_json(man, mp)
    log(f"{cfg['name']} seed {seed}: {len(recs)} gaps, {man['synthetic_rows']} rows, checks ok={chk['ok']} "
        f"({t_rep:.1f}s)")
    return man


def load_view(cfg: dict, seed: int | None = None, end: str | None = None) -> tuple[pl.DataFrame, dict]:
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    if not man.get("checks_ok"):
        raise RuntimeError(f"{cfg['name']} view seed {seed}: checks not ok")
    lf = pl.scan_parquet(str(d / "view.parquet"))
    if end is not None:
        lf = lf.filter(pl.col("minute_start") < bf.utc(end))
    return lf.collect(), man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.repair_mc2r")
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build(load_config(a.config), a.seed, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
