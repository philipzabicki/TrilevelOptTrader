"""Environment-only throughput: decisions per second of hlsim.HlEnv.step for batch x threads.

Actions are uniform over the valid (masked) catalogue, drawn with one vectorised NumPy call per step, so the
policy cost is negligible; `core_s` is the time inside HlEnv.step alone (Rust, GIL released), `loop_s`
includes action sampling and array transfer. Each point is repeated and the median and spread reported;
`speedup_vs_1thread` compares the same batch at 1 thread.

    python -m trilevel_v1.rl.bench --config configs/rl_env_smoke_v1.json --fragment btc_20260701 \
        --batches 1,16,64,256,1024 --threads 1,2,4,8,14,20 --steps 60 --repeats 3 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil

import hlsim
from hlhist.io import atomic_write_json, atomic_write_parquet

from . import env as E


def one(market, cfg, batch: int, threads: int, steps: int, seed: int) -> tuple[float, float, int]:
    core = hlsim.HlEnv(market, cfg["env"], batch, threads, [])
    rng = np.random.default_rng(seed)
    out = core.reset([E.splitmix(seed, i, 1) for i in range(batch)])
    core_s, n = 0.0, 0
    t0 = time.perf_counter()
    for _ in range(steps):
        u = rng.random(out["mask"].shape)
        u[~out["mask"]] = -1.0
        v = rng.random(out["lev_mask"].shape)
        v[~out["lev_mask"]] = -1.0
        act = np.ascontiguousarray(np.stack([u.argmax(axis=1), v.argmax(axis=1)], 1).astype(np.int64))
        t = time.perf_counter()
        out = core.step(act)
        core_s += time.perf_counter() - t
        n += batch
    return core_s, time.perf_counter() - t0, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.bench")
    ap.add_argument("--config", required=True)
    ap.add_argument("--fragment", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--threads", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    # Windows power throttling (EcoQoS) confines a session-started process to the E-cores and halves the measured
    # throughput (2026-11-24: 4096 x 20 threads 347k vs 671k decisions/s); execution only, recorded in the output
    from trilevel_v1.featgen.campaign4 import high_qos
    qos = high_qos()
    cfg = E.load_config(a.config)
    market, meta = E.make_market(a.fragment)
    one(market, cfg, 8, 2, 5, a.seed)  # warm-up
    rows = []
    proc = psutil.Process()
    for b in [int(x) for x in a.batches.split(",")]:
        for th in [int(x) for x in a.threads.split(",")]:
            reps = [one(market, cfg, b, th, a.steps, a.seed) for _ in range(a.repeats)]
            core = np.array([r[0] for r in reps])
            loop = np.array([r[1] for r in reps])
            n = reps[0][2]
            rows.append({"batch": b, "threads": th, "decisions": n,
                         "core_steps_per_s_median": float(n / np.median(core)),
                         "core_steps_per_s_min": float(n / core.max()), "core_steps_per_s_max": float(n / core.min()),
                         "loop_steps_per_s_median": float(n / np.median(loop)),
                         "rss_gb": proc.memory_info().rss / 2**30})
            print(json.dumps(rows[-1]))
    df = pl.DataFrame(rows)
    base = df.filter(pl.col("threads") == 1).select("batch", pl.col("core_steps_per_s_median").alias("b1"))
    df = df.join(base, on="batch", how="left").with_columns(
        (pl.col("core_steps_per_s_median") / pl.col("b1")).alias("speedup_vs_1thread")).drop("b1")
    out = Path(a.out)
    atomic_write_parquet(df, out / "bench_env.parquet")
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    atomic_write_json({"columns": df.to_dict(as_series=False), "fragment": a.fragment, "fragment_sha256": meta["sha256"],
                       "config": cfg["env"], "config_status": cfg.get("status"), "git_commit": commit,
                       "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
                       "physical_cpus": psutil.cpu_count(logical=False),
                       "ram_gb": psutil.virtual_memory().total / 2**30, "python": sys.version,
                       "power_throttling": qos, "command": " ".join(sys.argv)}, out / "bench_env.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
