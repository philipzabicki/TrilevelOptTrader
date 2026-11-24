"""Execution-model study driver (configs/rl_exec_model_v1.json).

    python -m trilevel_v1.rl.execstudy bbo-check   --out <dir>    # channel, coverage, clock agreement per day
    python -m trilevel_v1.rl.execstudy calibrate   --out <dir>    # fit on calibration days only
    python -m trilevel_v1.rl.execstudy control     --out <dir>    # top-of-book errors on control days
    python -m trilevel_v1.rl.execstudy probes      --out <dir>    # IOC probes on control days (+ depth day)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import execmodel as X
from . import history as H

CFG = Path("configs/rl_exec_model_v1.json")


def _days(cfg, key):
    return [dt.date.fromisoformat(d) for d in cfg["bbo_days"][key]]


def bbo_check(cfg: dict, out: Path) -> dict:
    meta = json.loads((Path("data/rl/tardis/raw") / "manifest_bbo.json").read_text())
    res = []
    for d in _days(cfg, "calibration") + _days(cfg, "control"):
        b = X.load_bbo(d)
        t = b["bbo_t"]
        g = np.diff(t) / 1e9
        d0 = int(dt.datetime.combine(d, dt.time(), dt.timezone.utc).timestamp() * X.NS)
        grid = d0 + np.arange(86_400, dtype=np.int64) * X.NS
        cov = X.bbo_at(b, grid)["ok"].mean()
        r = {"day": d.isoformat(), "updates": int(len(t)), "first": str(np.datetime64(int(t[0]), "ns")),
             "last": str(np.datetime64(int(t[-1]), "ns")), "gap_s_median": float(np.median(g)),
             "gap_s_p99": float(np.percentile(g, 99)), "gaps_gt_5s": int((g > 5).sum()), "gap_max_s": float(g.max()),
             "covered_share_1s_grid": float(cov),
             "receive_minus_exchange_ms_median": float(np.median(b["bbo_local_t"] - t) / 1e6),
             "one_sided_or_empty_rows": int(((b["bbo_bp"] <= 0) | (b["bbo_ap"] <= 0)).sum()),
             "crossed_rows": int(((b["bbo_bp"] >= b["bbo_ap"]) & (b["bbo_ap"] > 0)).sum())}
        r.update({k: v for k, v in X.clock_check(d).items() if k != "day"})
        res.append(r)
        print(r, flush=True)
    s = {"channel_evidence": cfg["bbo_days"]["source"], "files": meta, "days": res}
    atomic_write_json(s, out / "bbo_check.json")
    return s


def calibrate(cfg: dict, out: Path) -> dict:
    ages = cfg["synthetic_gaps"]["ages_s"]
    parts = []
    for d in _days(cfg, "calibration"):
        t = time.perf_counter()
        o = X.day_observations(d, ages, cfg["synthetic_gaps"]["natural_grid_ms"], cfg["synthetic_gaps"]["grid_ms"])
        atomic_write_parquet(o, out / "obs" / f"cal_{d}.parquet")
        parts.append(o)
        print(d, o.height, round(time.perf_counter() - t, 1), flush=True)
    obs = pl.concat(parts)
    n = cfg["min_bin_count"]
    fits = {"cal": X.fit_tables(obs, X.KEYS_CAL, "p0", n),
            "trade": X.fit_tables(obs.filter(pl.col("tag") == "natural"), X.KEYS_TRADE, "lt", n)}
    save_fits(fits, out / "fits")
    return {"rows": obs.height, "covered": int(obs["covered"].sum())}


def save_fits(fits: dict, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, f in fits.items():
        for i, t in enumerate(f["tables"]):
            atomic_write_parquet(t, d / f"{name}_level{i}.parquet")
        atomic_write_parquet(f["by_dp"], d / f"{name}_by_dp.parquet")
        meta[name] = {"keys": f["keys"], "base": f["base"], "min_n": f["min_n"], "levels": len(f["tables"])}
    meta["edges"] = {"age_s": X.AGE_EDGES_S.tolist(), "d_steps": X.D_EDGES.tolist(), "act_trades": X.ACT_EDGES.tolist(),
                     "last_trade_age_s": X.LT_AGE_EDGES_S.tolist(), "step_ticks": X.STEP}
    atomic_write_json(meta, d / "fits.json")


def load_fits(d: Path) -> dict:
    meta = json.loads((d / "fits.json").read_text())
    return {name: {**m, "tables": [pl.read_parquet(d / f"{name}_level{i}.parquet") for i in range(m["levels"])],
                   "by_dp": pl.read_parquet(d / f"{name}_by_dp.parquet")}
            for name, m in meta.items() if name != "edges"}


def control(cfg: dict, out: Path) -> dict:
    fits = load_fits(out / "fits")
    ages = cfg["synthetic_gaps"]["ages_s"]
    for d in _days(cfg, "control"):
        o = X.day_observations(d, ages, cfg["synthetic_gaps"]["natural_grid_ms"], cfg["synthetic_gaps"]["grid_ms"])
        o = o.filter(pl.col("covered") & ~pl.col("true_empty"))
        e = {"s3": o.with_columns(pl.when(pl.col("empty")).then(None).otherwise(pl.col("p0")).alias("est_px"),
                                  pl.when(pl.col("empty")).then(None).otherwise(pl.col("s0")).alias("est_sz"),
                                  pl.lit(0).alias("est_level"))}
        e["trade_c"] = X.apply_tables(o, fits["trade"], "c")
        e["trade_a"] = X.apply_tables(o, fits["trade"], "a")
        e["cal_c"] = X.apply_tables(o, fits["cal"], "c")
        e["cal_a"] = X.apply_tables(o, fits["cal"], "a")
        keep = ["day", "q_t", "side", "tag", "age_s", "age_b", "d_b", "act_b", "ntr", "move", "empty", "true_px",
                "true_sz"]
        rows = [v.select(*keep, pl.lit(k).alias("model"), "est_px", "est_sz", "est_level") for k, v in e.items()]
        atomic_write_parquet(pl.concat(rows, how="vertical_relaxed"), out / "obs" / f"control_{d}.parquet")
        print(d, o.height, flush=True)
    return {}


def probes(cfg: dict, out: Path, gap_ages=(30, 300)) -> dict:
    fits = load_fits(out / "fits")
    depth_day = dt.date.fromisoformat(cfg["bbo_days"]["depth_control"])
    for d in _days(cfg, "control"):
        t = time.perf_counter()
        p = X.probe_day(d, fits, cfg, depth=(d == depth_day))
        atomic_write_parquet(p, out / "probes" / f"natural_{d}.parquet")
        for a in gap_ages:
            c2 = {**cfg, "timing": {**cfg["timing"], "arrival_after_minute_ms": [cfg["timing"]["arrival_reference_ms"]]}}
            g = X.probe_day(d, fits, c2, depth=False, min_age_ns=int(a * X.NS))
            atomic_write_parquet(g, out / "probes" / f"gap{a}_{d}.parquet")
        print(d, p.height, round(time.perf_counter() - t, 1), flush=True)
    return {}


def probes_cal(cfg: dict, out: Path) -> dict:
    """Calibration-day probes (in-sample) for the snapshot-age switch rule: natural ages plus every synthetic
    age, 100 USDC range, arrival 300 ms."""
    fits = load_fits(out / "fits")
    c2 = {**cfg, "timing": {**cfg["timing"], "arrival_after_minute_ms": [cfg["timing"]["arrival_reference_ms"]]},
          "probes": {**cfg["probes"], "notional_usd": [n for n in cfg["probes"]["notional_usd"] if n <= 4000]}}
    for d in _days(cfg, "calibration"):
        for a in [0] + cfg["synthetic_gaps"]["ages_s"]:
            g = X.probe_day(d, fits, c2, depth=False, min_age_ns=int(a * X.NS))
            atomic_write_parquet(g.with_columns(pl.lit(a).alias("min_age_s")), out / "probes_cal" / f"age{a}_{d}.parquet")
        print(d, flush=True)
    return {}


def export_table(cfg: dict, out: Path, dst: Path = Path("configs/rl_exec_table_hyb_v1.json")) -> dict:
    """Engine table of the selected variant (snapshot table below the switch age, trade table above), both
    calibrations, with provenance."""
    import hashlib
    fits = load_fits(out / "fits")
    sw = 1.0
    variants = {"central": X.engine_table(fits, "c", float("inf"), sw),
                "adverse": X.engine_table(fits, "a", float("inf"), sw)}
    blob = json.dumps(variants, sort_keys=True).encode()
    fit_files = sorted((out / "fits").glob("*"))
    tab = {"schema": "rl_exec_table_v1", "model": "hyb: calibrated S3 best level below switch_age_s, trade-based above",
           "switch_age_s": sw,
           "switch_rule": cfg["selection_rule"], "calibration_days": cfg["bbo_days"]["calibration"],
           "control_days": cfg["bbo_days"]["control"], "reference": cfg["bbo_days"]["source"],
           "variant_definition": {"central": "median price error, size quantile 0.5 given that error",
                                  "adverse": "75th percentile price error (against the taker), size quantile 0.25 given that error"},
           "verified_range": "best opposite level only; snapshot age up to 900 s (synthetic gaps); deeper levels: data limit",
           "maker_fills": "NOT validated (no L4 / queue data): resting-order fills keep the replay queue model and stay flagged",
           "fits_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in fit_files},
           "sha256_of_variants": hashlib.sha256(blob).hexdigest(), "variants": variants}
    dst.write_text(json.dumps(tab, indent=1), encoding="utf-8")
    return {"written": str(dst), "sha256_of_variants": tab["sha256_of_variants"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.execstudy")
    ap.add_argument("cmd", choices=["bbo-check", "calibrate", "control", "probes", "probes-cal", "export-table"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(CFG))
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = {"bbo-check": bbo_check, "calibrate": calibrate, "control": control, "probes": probes, "probes-cal": probes_cal, "export-table": export_table}[a.cmd]
    print(json.dumps(fn(cfg, out), indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
