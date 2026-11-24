"""Window x architecture x PPO study on the continuous Hyperliquid BTC-PERP replay (configs/rl_window_hpo_v1.json).

    python -m trilevel_v1.rl.hpo fragments [--workers 4]        # training + evaluation fragments (development)
    python -m trilevel_v1.rl.hpo bench --out <dir>               # throughput / VRAM of every family at W = 128
    python -m trilevel_v1.rl.hpo freeze                          # plan.json (hashes, segments, startup, budgets)
    python -m trilevel_v1.rl.hpo screening                       # 16 startup + 16 TPE, Feb + Apr, seed 37, 12 M
    python -m trilevel_v1.rl.hpo runoff                          # 8 configs x Feb/Apr/Jul x seeds 37-39, 24 M
    python -m trilevel_v1.rl.hpo final                           # winner from scratch on all pre-holdout data
    python -m trilevel_v1.rl.hpo holdout                         # frozen policies + FLAT on the holdout
    python -m trilevel_v1.rl.hpo report

Every step is resumable: finished runs / evaluations are recorded in the study directory and skipped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD

STUDY = rldata.RL_ROOT / "runs" / "window_hpo_v1"
REPORT = Path("reports/rl_window_hpo_v1")


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jw(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# -------------------------------------------------------------------------------------------- fragments
def _build_train(f: dict) -> dict:
    t0 = time.perf_counter()
    d = rldata.RL_ROOT / "fragments" / f["name"]
    if not (d / "meta.json").exists():
        rldata.build_fragment(HD.utc(f["start"]), HD.utc(f["end"]), f["name"], daily=True)
    m = _j(d / "meta.json")
    return {"name": f["name"], "s": round(time.perf_counter() - t0, 1), **m["counts"]}


def _build_eval(seg: dict) -> dict:
    t0 = time.perf_counter()
    p = HD.build_eval_fragment(seg, holdout=seg["name"].startswith("eval_holdout"))
    m = _j(p / "meta.json")
    return {"name": seg["name"], "s": round(time.perf_counter() - t0, 1), **m["counts"]}


def cmd_fragments(a) -> int:
    cfg = HD.load_cfg()
    todo = [(_build_train, f) for f in HD.train_fragments(cfg)]
    blocks = ["feb", "apr", "jul"] + (["holdout"] if a.holdout else [])
    todo += [(_build_eval, s) for b in blocks for s in HD.segments(cfg, b)]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [(ex.submit(fn, x), x) for fn, x in todo]
        for fut, x in futs:
            try:
                r = fut.result()
            except Exception as e:  # reported, the others continue
                r = {"name": x["name"], "error": f"{type(e).__name__}: {e}"}
            print(json.dumps(r), flush=True)
            res.append(r)
    _jw({"built": res}, STUDY / ("fragments_holdout.json" if a.holdout else "fragments.json"))
    return 0 if not any("error" in r for r in res) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.hpo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fragments")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--holdout", action="store_true", help="also the holdout segments (final test only)")
    p = sub.add_parser("freeze")
    p.add_argument("--force", action="store_true")
    p.add_argument("--bench", default=None, help="bench.json to record in the plan")
    p = sub.add_parser("screening")
    p.add_argument("--startup-only", default=None, help="k/n: startup configs with index %% n == k (parallel workers)")
    p = sub.add_parser("runoff")
    p.add_argument("--worker", default=None, help="k/n: runoff tasks with index %% n == k")
    p.add_argument("--select-only", action="store_true")
    sub.add_parser("robustness")
    sub.add_parser("dense-days")
    p = sub.add_parser("final")
    p.add_argument("--worker", default=None, help="k/n: seeds with index %% n == k")
    sub.add_parser("holdout")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    from . import hpo_run as R
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "fragments":
        return cmd_fragments(a)
    if a.cmd == "freeze":
        p = R.freeze(a.force, _j(a.bench) if a.bench else None)
        print(json.dumps({"startup": p["startup"], "segments": {b: [(x["start"], x["end"]) for x in v]
                                                               for b, v in p["segments"].items()}}, indent=1))
    elif a.cmd == "screening":
        R.screening(a.startup_only, log=log)
    elif a.cmd == "runoff":
        R.runoff(a.worker, log=log, select_only=a.select_only)
    elif a.cmd == "robustness":
        R.runoff_robustness(log=log)
    elif a.cmd == "dense-days":
        from . import hpo_late as L
        L.dense_day_eval(log=log)
    elif a.cmd == "final":
        R.final(log=log, worker=a.worker)
    elif a.cmd == "holdout":
        from . import hpo_late as L
        L.holdout(log=log)
    elif a.cmd == "report":
        from . import hpo_report as REP
        REP.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
