"""Repair of the real source gaps of the 1m market candles, version 2 (market_feature_repair_mc_v2).

Config: configs/market_feature_repair_mc_v2.json (user instruction 2026-11-24). Same Monte Carlo method, fields,
precision, anchors, RNG rule and checks as repair_mc (v1, reused here unchanged); two differences, both decided by the
user:
  * calibration: ONE global set of every real observed minute of the whole frozen source range (also the holdout rows
    >= 2026-08-01 that the frozen range contains), fitted once (return / wick histograms, volume-range map and donor
    grid of the extra fields) and used for every gap. A repaired minute before 2026-08-01 can therefore depend on later
    real candles: the v2 history is not causal for the repaired minutes;
  * historical availability: a repaired minute is available at its own decision time like an observed minute (no
    wait for the right anchor, no wait for a calibration set): row_available_at = decision_time on every row.
The synthetic-candle flags are kept (origin "synthetic", status "synthetic_mc", quality "repaired_mc_v2", column
`synthetic` downstream). v1 (repair_mc.py, its config and views) and everything built on it stay unchanged; this module
does not edit them, so their code ids and keys do not move.

    python -m trilevel_v1.repair_mc2 build [--seed 37]     # view + gaps + checks + manifest
    python -m trilevel_v1.repair_mc2 compare [--seed 37]   # v2 vs v1 on the repaired minutes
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

from . import base_features as bf
from . import repair_mc as rm

REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "market_feature_repair_mc_v2.json"
UTC = timezone.utc
NS_MIN = rm.NS_MIN
VERSION = "market_feature_repair_mc_v2"
CAL_KIND = "global_frozen_history"
V1_ROOT = Path(os.environ.get("TRILEVEL_MAIN_ROOT", REPO))


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["name"] != VERSION or cfg["calibration"]["mode"] != CAL_KIND or \
            cfg["availability"]["mode"] != "historical_immediate":
        raise RuntimeError(f"{path}: not a {VERSION} config")
    return cfg


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH, Path(rm.__file__)):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def out_root(cfg: dict | None = None) -> Path:
    return REPO / (cfg or load_config())["output"]["root"]


def view_dir(seed: int, cfg: dict | None = None) -> Path:
    return out_root(cfg) / f"seed={int(seed)}"


def global_calib(a: dict, real: np.ndarray, cfg: dict) -> tuple[rm.Calib, np.ndarray]:
    """The one calibration of v2: every real row of the processed (frozen) range."""
    idx = np.flatnonzero(real)
    return rm.Calib(a, idx, cfg), idx


def repair(a: dict, cfg: dict, seed: int, hidden: np.ndarray | None = None, only: list | None = None
           ) -> tuple[dict, list[dict]]:
    """Repair every gap of `a` (rows not observed, plus `hidden` masked observed rows) with the global calibration.
    Same outputs as repair_mc.repair; repair_available_ns / row_available_ns = the decision time of each row."""
    n = a["ms"].size
    real = a["obs"].copy()
    if hidden is not None:
        real &= ~hidden
    cal, idx = global_calib(a, real, cfg)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    syn = np.zeros(n, bool)
    gap_id = np.full(n, -1, np.int64)
    dec = a["ms"] + NS_MIN
    recs = []
    for s, e in rm.gap_runs(~real):
        if only is not None and (s, e) not in only:
            continue
        left = float(a["close"][s - 1]) if s > 0 else None
        right = float(a["open"][e]) if e < n else None
        r = rm.synth(cal, e - s, left, right, rm.gap_rng(seed, int(a["ms"][s])), cfg)
        sl = slice(s, e)
        for k in rm.PRICE:
            out[k][sl] = r[k]
            out[f"{k}_e8"][sl] = (r[k].astype(np.int64)) * 100_000_000
        out["volume_btc_e8"][sl] = r["volume_btc_e8"]
        out["volume_btc"][sl] = r["volume_btc_e8"] / 1e8
        out["taker_buy_volume_btc_e8"][sl] = r["taker_buy_volume_btc_e8"]
        out["taker_buy_volume_btc"][sl] = r["taker_buy_volume_btc_e8"] / 1e8
        out["trade_count"][sl] = r["trade_count"]
        out["volume_quote"][sl] = r["volume_quote"]
        syn[sl] = True
        gap_id[sl] = int(a["ms"][s] // NS_MIN)
        recs.append(dict(r["rec"], gap_id=rm.gap_iso(int(a["ms"][s])), start_row=int(s), end_row=int(e),
                         start=rm.gap_iso(int(a["ms"][s])),
                         end_exclusive=rm.gap_iso(int(a["ms"][s] + (e - s) * NS_MIN)),
                         left_anchor_close=left, right_anchor_open=right, calibration_kind=CAL_KIND,
                         calibration_rows=[int(idx[0]), int(idx[-1]) + 1], calibration_real_minutes=int(idx.size),
                         available_at=rm.gap_iso(int(dec[s])), availability="decision_time_of_each_minute",
                         seed=int(seed), status="REPAIRED"))
    out["synthetic"] = syn
    out["gap_id"] = gap_id
    out["repair_available_ns"] = np.where(syn, dec, np.iinfo(np.int64).min)
    out["row_available_ns"] = dec.copy()
    return out, recs


def check_view(a: dict, r: dict, recs: list[dict], view: pl.DataFrame, df_src: pl.DataFrame) -> dict:
    """The v1 checks (observed rows / flat candles unchanged, continuity, physics, anchors) + v2 availability."""
    res = rm.check_view(a, r, recs, view, df_src)
    res.pop("calibration_kinds", None)
    res["calibration_kind"] = {CAL_KIND: len(recs)}
    dec = view["minute_start"].dt.epoch("ns").to_numpy() + NS_MIN
    ra = view["row_available_at"].dt.epoch("ns").to_numpy()
    res["row_available_eq_decision_time"] = bool(np.array_equal(ra, dec))
    syn_v = (view["origin"] == "synthetic").to_numpy()
    res["synthetic_flags"] = {"origin_synthetic": int(syn_v.sum()),
                              "status_synthetic_mc": int((view["status"] == "synthetic_mc").sum()),
                              "quality_repaired_mc_v2": int((view["quality"] == "repaired_mc_v2").sum()),
                              "equal_repaired_rows": bool(syn_v.sum() == r["synthetic"].sum())}
    res["ok"] = bool(res["ok"] and res["row_available_eq_decision_time"] and res["synthetic_flags"]["equal_repaired_rows"]
                     and res["synthetic_flags"]["status_synthetic_mc"] == syn_v.sum()
                     and res["synthetic_flags"]["quality_repaired_mc_v2"] == syn_v.sum())
    return res


def build(seed: int | None = None, cfg: dict | None = None, force: bool = False, log=print) -> dict:
    """Repair the full frozen range with `seed`; write view.parquet + gaps.json + checks.json + manifest.json."""
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    cfg = cfg or load_config()
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    df, ident = rm.load_source(cfg)
    key = hashlib.sha256(json.dumps({"source": ident, "code": code_id(), "seed": seed, "version": VERSION},
                                    sort_keys=True).encode()).hexdigest()[:16]
    mp = d / "manifest.json"
    if not force and mp.exists() and (d / "view.parquet").exists():
        m = json.loads(mp.read_text())
        if m.get("view_key") == key and m.get("checks_ok"):
            log(f"repair v2 seed {seed}: up to date ({key})")
            return m
    t0 = time.perf_counter()
    a = rm.arrays(df)
    r, recs = repair(a, cfg, seed)
    t_rep = time.perf_counter() - t0
    view = rm.to_frame(df, r, recs, cfg)
    chk = check_view(a, r, recs, view, df)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(view, d / "view.parquet")
    atomic_write_json({"gaps": recs}, d / "gaps.json")
    atomic_write_json(chk, d / "checks.json")
    dev_end = bf.utc(cfg["source"]["development_end"])
    dev_n = int((dev_end - bf.utc(cfg["source"]["range"][0])).total_seconds() // 60)
    real = a["obs"]
    man = {"version": VERSION, "view_key": key, "seed": seed, "source": ident, "code_id": code_id(),
           "config": "configs/market_feature_repair_mc_v2.json", "built_at": datetime.now(UTC).isoformat(),
           "git_head": bf.git_head(), "rows": view.height, "development_rows": dev_n,
           "calibration": {"kind": CAL_KIND, "real_minutes": int(real.sum()),
                           "real_minutes_from_2026_08_01": int(real[dev_n:].sum()),
                           "range": cfg["source"]["range"]},
           "gap_runs": len(recs), "synthetic_rows": int(r["synthetic"].sum()),
           "development_gap_runs": sum(1 for g in recs if g["start_row"] < dev_n),
           "development_synthetic_rows": int(r["synthetic"][:dev_n].sum()),
           "view_sha256": sha256_file(d / "view.parquet"), "repair_s": round(t_rep, 3), "checks_ok": chk["ok"]}
    atomic_write_json(man, mp)
    log(f"repair v2 seed {seed}: {len(recs)} gaps, {man['synthetic_rows']} rows, checks ok={chk['ok']} ({t_rep:.1f}s)")
    return man


def load_view(seed: int | None = None, cfg: dict | None = None, end: str | None = None) -> tuple[pl.DataFrame, dict]:
    cfg = cfg or load_config()
    seed = int(cfg["rng"]["base_seed"] if seed is None else seed)
    d = view_dir(seed, cfg)
    man = json.loads((d / "manifest.json").read_text())
    if not man.get("checks_ok"):
        raise RuntimeError(f"repair v2 view seed {seed}: checks not ok")
    lf = pl.scan_parquet(str(d / "view.parquet"))
    if end is not None:
        lf = lf.filter(pl.col("minute_start") < bf.utc(end))
    return lf.collect(), man


def compare(seed: int = 37, log=print) -> dict:
    """v2 vs v1 view of the same seed: identical observed rows, same repaired minutes and flags, differences of the
    repaired values and of the availability (rows that v1 delayed)."""
    from hlhist.io import atomic_write_json
    v2, m2 = load_view(seed)
    # v1 views live in the main checkout's data (TRILEVEL_MAIN_ROOT, default this checkout)
    d1 = V1_ROOT / rm.load_config()["output"]["root"] / f"seed={int(seed)}"
    m1 = json.loads((d1 / "manifest.json").read_text())
    v1 = pl.read_parquet(d1 / "view.parquet")
    if v1.height != v2.height or not v1["minute_start"].equals(v2["minute_start"]):
        raise RuntimeError("v1 / v2 grids differ")
    syn1, syn2 = (v1["origin"] == "synthetic").to_numpy(), (v2["origin"] == "synthetic").to_numpy()
    obs = (v1["origin"] == "observed").to_numpy()
    cols = [c for c in rm.SRC_COLUMNS if c not in ("minute_start", "status", "quality", "gap_kind")]
    same_obs = all(v1.filter(pl.Series(obs))[c].equals(v2.filter(pl.Series(obs))[c]) for c in cols)
    dev_n = int(m2["development_rows"])
    s = np.flatnonzero(syn2)
    diff = {}
    for c in ("close", "high", "low", "volume_btc", "trade_count"):
        x1 = v1[c].cast(pl.Float64).to_numpy()[s]
        x2 = v2[c].cast(pl.Float64).to_numpy()[s]
        diff[c] = {"rows_equal": int(np.sum(x1 == x2)), "rows": int(s.size),
                   "mean_abs_rel_diff": float(np.mean(np.abs(x2 / x1 - 1.0))) if s.size else 0.0}
    dec = v1["minute_start"].dt.epoch("ns").to_numpy() + NS_MIN
    ra1 = v1["row_available_at"].dt.epoch("ns").fill_null(np.iinfo(np.int64).max).to_numpy()
    late1 = ra1 > dec
    res = {"seed": seed, "v1_view_key": m1["view_key"], "v2_view_key": m2["view_key"],
           "observed_rows_identical": bool(same_obs), "same_repaired_minutes": bool(np.array_equal(syn1, syn2)),
           "repaired_rows": int(syn2.sum()), "repaired_rows_development": int(syn2[:dev_n].sum()),
           "value_differences_on_repaired_rows": diff,
           "v1_rows_with_late_availability": int(late1.sum()),
           "v1_rows_with_late_availability_development": int(late1[:dev_n].sum()),
           "v1_late_rows_not_synthetic": int((late1 & ~syn1).sum()),
           "v2_rows_with_late_availability": 0,
           "v1_max_delay_minutes": float(((ra1[late1] - dec[late1]) / NS_MIN).max()) if late1.any() else 0.0}
    atomic_write_json(res, view_dir(seed) / "compare_v1.json")
    log(json.dumps({k: v for k, v in res.items() if k != "value_differences_on_repaired_rows"}))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.repair_mc2")
    ap.add_argument("cmd", choices=["build", "compare"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.seed, force=a.force)
    else:
        compare(37 if a.seed is None else a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
