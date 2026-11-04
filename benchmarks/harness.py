"""Run one benchmark command in a child process and record wall time + peak RSS of the process tree.

    python benchmarks/harness.py --name bars_7d --label baseline -- -m hlhist bars ...

The child is the venv Python with PYTHONPATH=src. RSS is sampled every 20 ms over the child and all of
its descendants (spawned workers included); the reported peak is the largest summed RSS seen, so very
short spikes between samples can be missed. Results are appended to benchmarks/results/<name>.jsonl
together with the commit, Python/library versions and the effective thread settings."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for mod in ("numpy", "pandas", "polars", "pyarrow", "numba", "cupy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # optional package not installed: recorded as absent
            out[mod] = None
    return out


def _commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src"], cwd=REPO) != 0
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def run_once(args: list[str], env: dict) -> dict:
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, *args], cwd=REPO, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    root = psutil.Process(p.pid)
    peak = 0
    while p.poll() is None:
        try:
            procs = [root] + root.children(recursive=True)
            rss = 0
            for q in procs:
                try:
                    rss += q.memory_info().rss
                except psutil.Error:
                    pass
            peak = max(peak, rss)
        except psutil.Error:
            pass
        time.sleep(0.02)
    wall = time.perf_counter() - t0
    err = p.stderr.read().decode(errors="replace")[-2000:] if p.stderr else ""
    return {"wall_s": round(wall, 3), "peak_rss_mb": round(peak / 2**20, 1), "returncode": p.returncode,
            "stderr_tail": err if p.returncode else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", required=True, help="baseline / polars / ... (free text)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0, help="untimed runs first (JIT cache, OS file cache)")
    ap.add_argument("--note", default="")
    ap.add_argument("--src", default=str(REPO / "src"), help="source tree to import (e.g. a baseline worktree)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    env = dict(os.environ, PYTHONPATH=a.src,
               HLHIST_DATA=os.environ.get("HLHIST_DATA", str(REPO / "data" / "hyperliquid")))
    for _ in range(a.warmup):
        run_once(cmd, env)
    runs = [run_once(cmd, env) for _ in range(a.repeat)]
    walls = sorted(r["wall_s"] for r in runs)
    rec = {"name": a.name, "label": a.label, "note": a.note, "cmd": cmd, "src": a.src,
           "commit": _commit() if a.src == str(REPO / "src") else f"worktree:{Path(a.src).parent.name}",
           "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warmup": a.warmup,
           "runs": runs, "wall_median_s": walls[len(walls) // 2], "wall_min_s": walls[0], "wall_max_s": walls[-1],
           "peak_rss_mb_max": max(r["peak_rss_mb"] for r in runs), "cpu_logical": psutil.cpu_count(),
           "cpu_physical": psutil.cpu_count(logical=False), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
           "threads_env": {k: os.environ.get(k) for k in ("POLARS_MAX_THREADS", "NUMBA_NUM_THREADS",
                                                         "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
           "versions": _versions()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{a.name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("name", "label", "commit", "wall_median_s", "wall_min_s", "wall_max_s",
                                          "peak_rss_mb_max")}))
    return 0 if all(r["returncode"] == 0 for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
