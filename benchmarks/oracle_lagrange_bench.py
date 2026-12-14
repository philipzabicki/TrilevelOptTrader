"""Lagrangian Oracle (oracle_lagrange) vs the exact layered budget Oracle (oracle_budget) on the meta v5/v6 market.

    python benchmarks/oracle_lagrange_bench.py [--threads 8] [--exact "2000:4"] [--exact-threads 20]
                                               [--max-cases 0] [--out reports/oracle_lagrange_bench.json]

For every exact full-range reference already cached by the meta studies (shared references directory,
ref_eval_K*_h*.json with the current reference key) the Lagrangian search is run for the same (K, h_min) and
compared with the stored exact path: count, final equity, identical trades, certified gap, wall time (stored
solve time of the exact reference for scale). --exact "K:h,K:h" additionally solves the exact Oracle fresh at
the count the Lagrangian search returned (same machine, same moment: a clean timing pair and an exact check
when the count differs from K). Nothing in the references directory is written. Run alone on the machine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8, help="lam values evaluated at once by the search")
    ap.add_argument("--exact", default="", help="comma list K:h to solve exactly fresh at the returned count")
    ap.add_argument("--exact-threads", type=int, default=20)
    ap.add_argument("--max-cases", type=int, default=0, help="0 = every cached reference")
    ap.add_argument("--only", default="", help="comma list K:h to run only these cached references")
    ap.add_argument("--spill", default=None, help="checkpoint spill directory for fresh exact solves")
    ap.add_argument("--out", default=str(ROOT / "reports" / "oracle_lagrange_bench.json"))
    a = ap.parse_args()

    import numba
    import polars as pl
    from trilevel_v1 import oracle_budget as ob, oracle_lagrange as lg
    from trilevel_v1.extopt import common as C, market5, meta6, teacher as XT
    from trilevel_v1.students.teacher import _trades_of

    cfg = meta6.config()
    t0 = time.perf_counter()
    grid = market5.Grid()
    g = grid.g
    load_s = time.perf_counter() - t0
    refdir = C.shared_dir(cfg, "references")
    key = C.sha_obj([XT.ref_key(grid), "full_range", 0, grid.n])
    print(f"market {grid.n} rows, L {g.L}, loaded in {load_s:.1f}s; references {refdir}", flush=True)

    # warm-up (JIT compile, measured separately)
    t = time.perf_counter()
    lg.solve_penalized(g, 4, 0.0)
    jit_s = time.perf_counter() - t
    t = time.perf_counter()
    one = lg.solve_penalized(g, 4, 0.0)
    pass_s = time.perf_counter() - t
    print(f"first pass (with JIT) {jit_s:.2f}s, warm pass {pass_s:.2f}s (unlimited h4: {one.n} openings)", flush=True)

    cases = []
    for fj in sorted(refdir.glob("ref_eval_K*_h*.json")):
        m = re.fullmatch(r"ref_eval_K(\d+)_h(\d+)\.json", fj.name)
        if not m:
            continue
        r = json.loads(fj.read_text())
        if r.get("key") != key or not r.get("complete"):
            continue
        cases.append((int(m[1]), int(m[2]), r, fj.with_suffix(".parquet")))
    cases.sort(key=lambda c: (c[1], c[0]))
    if a.only:
        want = {tuple(int(x) for x in it.split(":")) for it in a.only.split(",")}
        cases = [c for c in cases if (c[0], c[1]) in want]
    if a.max_cases:
        cases = cases[:a.max_cases]
    print(f"{len(cases)} cached exact references", flush=True)

    rows = []
    for K, h, r, fp in cases:
        ref_tr = _trades_of(pl.read_parquet(fp))
        t = time.perf_counter()
        s = lg.solve_lagrange(g, K, h, threads=a.threads)
        lag_s = time.perf_counter() - t
        t = time.perf_counter()
        cert = lg.certificate(g, s)
        cert_s = time.perf_counter() - t
        same = s.n_trades == len(ref_tr) and np.array_equal(s.trades[["entry", "exit", "side"]],
                                                            ref_tr[["entry", "exit", "side"]])
        row = {"K": K, "h_min": h, "status": s.status, "n_lagrange": s.n_trades, "n_exact": int(r["n_trades"]),
               "n_above": None if s.above is None else s.above.n, "lam": s.lam,
               "log_obj_lagrange": math.log(s.objective / g.equity0), "log_obj_exact": float(r["log_opt"]),
               "dlog_vs_exact_K": math.log(s.objective / g.equity0) - float(r["log_opt"]),
               "same_path": bool(same), "certified_gap_rel": cert["certified_gap_rel"],
               "gap_to_K_rel": cert["gap_to_K_rel"],
               "lagrange_s": lag_s, "certificate_s": cert_s, "passes": s.stats.get("n_passes", 1),
               "exact_stored_s": r.get("seconds"),
               "exact_stored_threads": (r.get("solver_stats") or {}).get("threads"),
               "exact_stored_stop": (r.get("solver_stats") or {}).get("stop")}
        rows.append(row)
        print(f"K {K} h {h}: n {s.n_trades} (exact {row['n_exact']}, above {row['n_above']}), "
              f"dlog {row['dlog_vs_exact_K']:.3e}, same {same}, cert {row['certified_gap_rel']:.1e}, "
              f"{lag_s:.1f}s vs stored exact {row['exact_stored_s']}", flush=True)

    fresh = []
    for item in filter(None, a.exact.split(",")):
        K, h = (int(x) for x in item.split(":"))
        t = time.perf_counter()
        s = lg.solve_lagrange(g, K, h, threads=a.threads)
        lag_s = time.perf_counter() - t
        t = time.perf_counter()
        ex = ob.solve_family(g, s.n_trades, h, threads=a.exact_threads, seg_mb=2000.0, ckpt_ram_mb=4000.0,
                             spill_dir=a.spill)
        ex_s = time.perf_counter() - t
        row = {"K": K, "h_min": h, "n_lagrange": s.n_trades, "n_above": None if s.above is None else s.above.n,
               "lagrange_s": lag_s, "exact_s": ex_s, "exact_threads": a.exact_threads, "speedup": ex_s / lag_s,
               "same_path": bool(np.array_equal(s.trades, ex.trades)), "same_objective": s.objective == ex.objective,
               "dlog": math.log(s.objective / ex.objective), "exact_layers": ex.stats.get("layers")}
        fresh.append(row)
        print(f"fresh K {K} h {h}: exact {ex_s:.0f}s vs Lagrange {lag_s:.1f}s ({row['speedup']:.0f}x), "
              f"same path {row['same_path']}, dlog {row['dlog']:.2e}", flush=True)

    out = {"commit": git_head(), "machine": platform.node(), "cpu_count": os.cpu_count(),
           "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
           "threads": a.threads, "rows_market": int(grid.n), "jit_first_pass_s": jit_s, "warm_pass_s": pass_s,
           "cached_cases": rows, "fresh_exact": fresh, "t": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
