"""Time one meta v7 seed run alone with a given number of selector workers (docs/meta_ladder_plan.md, question 3).

The stored v7 run is not touched: the seed directory is redirected under data/results/trilevel/bench_seed_run_workers.
The value must equal the stored v7 value of the same (trial, seed): worker counts never change a result.

    <python_seed_run> scripts/bench_meta7_seed_run_workers.py --name t122 --seed 37 --workers 18 --numba 12 --replay 12
(run with the environment of a v7 seed-run child: NUMBA_NUM_THREADS etc. are set by --launch)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "trilevel" / "bench_seed_run_workers"


def child(a) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from trilevel_v1.extopt import meta6 as B, meta7
    meta7.configure()
    base = meta7.own

    def own():
        o = copy.deepcopy(base())
        o["execution"].update(selector_workers=a.workers, replay_threads=a.replay)
        return o
    B.own = own
    tag = f"w{a.workers}_n{a.numba}_r{a.replay}"
    B.seed_dir = lambda cfg, tid, seed: OUT / tag / tid / f"s{int(seed)}"
    t0 = time.perf_counter()
    with B.fee_crlf():
        r = B.seed_run(a.name, a.seed)
    wall = time.perf_counter() - t0
    cfg = B.config()
    tid = r["teacher_id"]
    stored = json.loads((B.C.run_dir(cfg) / "runs" / tid / f"s{a.seed}" / "result.json").read_text(encoding="utf-8"))
    out = {"tag": tag, "name": a.name, "seed": a.seed, "wall_s": round(wall, 1), "timing": r["timing"],
           "selection_timing": r["selection"]["timing"], "value": r["value"], "stored_value": stored["value"],
           "stored_timing": stored["timing"], "equal": r["value"] == stored["value"]}
    (OUT / f"{tag}_{a.name}_s{a.seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


def launch(a) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from trilevel_v1.extopt import meta7
    meta7.configure()
    ex = meta7.own()["execution"]
    env = dict(os.environ)
    nt = str(a.numba)
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT / ex["hlsim_pylib"]), str(ROOT / "src")]), PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1", NUMBA_NUM_THREADS=nt, OMP_NUM_THREADS=nt, POLARS_MAX_THREADS=nt,
               OPENBLAS_NUM_THREADS="1", TRILEVEL_RL_DATA=str(ROOT / ex["rl_data"]))
    py = ROOT / ex["python_seed_run"]
    args = [str(py), str(Path(__file__).resolve()), "--child", "--name", a.name, "--seed", str(a.seed),
            "--workers", str(a.workers), "--numba", str(a.numba), "--replay", str(a.replay)]
    raise SystemExit(subprocess.call(args, cwd=ROOT, env=env))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--numba", type=int, required=True)
    p.add_argument("--replay", type=int, required=True)
    p.add_argument("--child", action="store_true")
    a = p.parse_args()
    (child if a.child else launch)(a)
