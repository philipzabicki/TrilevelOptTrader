"""Driver of the simple-Student run (docs/simple_students_contract.md).

    python -m trilevel_v1.students.run                       # status only
    python -m trilevel_v1.students.run --all [--procs 4 --threads 5]
    python -m trilevel_v1.students.run --stage plan|reference|students|report [--oracles f4_h0,f8_h0]
    python -m trilevel_v1.students.run --reproduce <variant_id>  # refit one variant, compare with the stored one

Every stage resumes: plan.json pins the run id (config, compute code, data and input hashes); complete results of
the same run id are skipped; a code / config change gives a new run id (nothing mixed)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from hlhist.io import atomic_write_json

from . import common as C


def _log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


def _qos():
    from ..featgen.campaign4 import high_qos
    return high_qos()


def _keep_awake():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | SYSTEM_REQUIRED


def root(cfg) -> Path:
    return C.ROOT / cfg["run"]["root"]


def current_run(cfg) -> Path | None:
    p = root(cfg) / "CURRENT"
    return root(cfg) / p.read_text().strip() if p.exists() else None


def stage_plan(cfg) -> tuple[dict, Path]:
    from ..market import load_frozen
    from .pipeline import build_plan
    t0 = time.perf_counter()
    m = load_frozen()
    plan, m_ev = build_plan(cfg, m)
    rd = root(cfg) / plan["run_id"]
    pf = rd / "plan.json"
    if pf.exists():
        old = json.loads(pf.read_text())
        if old["run_id"] != plan["run_id"]:
            raise RuntimeError("plan.json of another run in the run directory")
        plan = old
    else:
        rd.mkdir(parents=True, exist_ok=True)
        C.save_eval_market(m_ev, rd / "eval_market.npz")
        plan["created"] = datetime.now(timezone.utc).isoformat()
        plan["frozen_before_evaluation"] = True
        atomic_write_json(plan, pf)
    (root(cfg) / "CURRENT").write_text(plan["run_id"])
    _log(f"plan {plan['run_id']}: {len(plan['oracles'])} Oracles, {plan['variants_planned']} variants "
         f"({time.perf_counter() - t0:.0f}s)")
    return plan, rd


def _ref_task(o, plan, rd, threads):
    _qos()
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    from .pipeline import reference
    t0 = time.perf_counter()
    r = reference(o, plan, rd, threads)
    return o, r["status"], r["summary"]["net_return"], r["n_trades"], time.perf_counter() - t0


def stage_reference(cfg, plan, rd, procs: int, threads: int, only=None):
    from .pipeline import controls
    controls(plan, rd)
    ors = [o for o in plan["oracles"] if only is None or o in only]
    # largest K first (longest solves)
    ors.sort(key=lambda o: -(plan["oracles"][o]["K_eval"] if plan["oracles"][o]["K_eval"] is not None else 0))
    with ProcessPoolExecutor(procs, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        futs = [ex.submit(_ref_task, o, plan, rd, threads) for o in ors]
        for f in as_completed(futs):
            o, st, ret, n, s = f.result()
            _log(f"reference {o}: {st} net_return {ret:.6g} trades {n} ({s:.0f}s)")


def _student_task(o, plan, cfg, rd, threads):
    _qos()
    _keep_awake()
    from . import pipeline as PL
    t0 = time.perf_counter()
    res = PL.run_oracle(o, plan, cfg, rd, threads, log=lambda m: print(m, flush=True))
    return o, [(r["variant_id"], r["status"]) for r in res], time.perf_counter() - t0


def stage_students(cfg, plan, rd, procs: int, threads: int, only=None):
    from .pipeline import variant_done
    ors = [o for o in plan["oracles"] if only is None or o in only]
    # most columns first (longest fits), control last
    ors.sort(key=lambda o: (o == C.CONTROL, -plan["oracles"][o]["n_added"], o))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
              "POLARS_MAX_THREADS"):
        os.environ[k] = str(threads)
    total = plan["variants_planned"]
    t0 = time.perf_counter()

    def ndone():
        return sum(variant_done(rd, C.variant_id(o, a, mo), plan["run_id"]) for o in plan["oracles"]
                   if o != C.CONTROL for a in C.ARMS for mo in C.MODELS)
    d0 = ndone()
    C.write_status(rd, stage="students", procs=procs, threads=threads, variants_done=d0, variants_planned=total)
    with ProcessPoolExecutor(procs, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        futs = {ex.submit(_student_task, o, plan, cfg, rd, threads): o for o in ors}
        for f in as_completed(futs):
            o = futs[f]
            try:
                _, vs, s = f.result()
            except Exception as e:                                 # recorded, never a zero result
                atomic_write_json({"oracle": o, "error": repr(e), "t": datetime.now(timezone.utc).isoformat(),
                                   "run_id": plan["run_id"]}, rd / "errors" / f"{o}.json")
                _log(f"ERROR {o}: {e!r}")
                continue
            d = ndone()
            el = time.perf_counter() - t0
            rate = (d - d0) / el if el > 0 else 0
            eta = (total - d) / rate / 60 if rate > 0 else float("nan")
            _log(f"oracle {o} done ({len(vs)} variants, {s:.0f}s); {d}/{total} variants, ETA {eta:.0f} min")
            C.write_status(rd, variants_done=d, eta_min=eta)
    C.write_status(rd, stage="students_finished", variants_done=ndone())


def reproduce(cfg, plan, rd, vid: str) -> dict:
    """Refit one variant into a scratch directory and compare model predictions and the replay with the stored."""
    import shutil
    import numpy as np
    import polars as pl
    from . import pipeline as PL
    o, arm, model = vid.split("__")
    stored = json.loads((rd / "variants" / vid / "result.json").read_text())
    scratch = rd / "_reproduce"
    if scratch.exists():
        shutil.rmtree(scratch)
    for f in ("eval_market.npz",):
        (scratch).mkdir(parents=True, exist_ok=True)
        shutil.copy(rd / f, scratch / f)
    inp = PL.oracle_inputs(o, cfg, plan, PL.Shared.get(cfg))
    # LightGBM deterministic = identical only with the same thread count: use the stored one
    thr = int(stored["model_info"].get("params", {}).get("num_threads", os.environ.get("NUMBA_NUM_THREADS", 5)))
    r = PL.run_variant(o, arm, model, inp, plan, cfg, scratch, thr)
    a = pl.read_parquet(rd / "variants" / vid / "decisions.parquet")
    b = pl.read_parquet(scratch / "variants" / vid / "decisions.parquet")
    pc = [c for c in a.columns if c.startswith("pred_")]
    same_dec = a.drop(pc).equals(b.drop(pc)) and all(
        np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True) for c in pc)
    pred_diff = max(float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()))) if a[c].is_not_nan().any() else 0.0
                    for c in pc)
    ta = pl.read_parquet(rd / "variants" / vid / "trades.parquet")
    tb = pl.read_parquet(scratch / "variants" / vid / "trades.parquet")
    out = {"variant_id": vid, "threads": thr, "decisions_identical": bool(same_dec), "max_abs_pred_diff": pred_diff, "trades_identical": bool(ta.equals(tb)),
           "equity_final_stored": stored["summary"]["equity_final"], "equity_final_reproduced":
               r["summary"]["equity_final"], "identical": bool(same_dec and ta.equals(tb) and
                                                               stored["summary"]["equity_final"] ==
                                                               r["summary"]["equity_final"])}
    shutil.rmtree(scratch)
    atomic_write_json(out, rd / "reproduce" / f"{vid}.json")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="simple Students v1 (no arguments: status)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stage", choices=["plan", "reference", "students", "report"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--ref-procs", type=int, default=4)
    ap.add_argument("--ref-threads", type=int, default=5)
    ap.add_argument("--oracles", default=None)
    ap.add_argument("--reproduce", default=None)
    a = ap.parse_args(argv)
    cfg = C.load_config()
    only = a.oracles.split(",") if a.oracles else None
    if not (a.all or a.stage or a.reproduce):
        rd = current_run(cfg)
        print(json.dumps(json.loads((rd / "status.json").read_text()) if rd and (rd / "status.json").exists()
                         else {"status": "no run"}, indent=1))
        return 0
    _qos()
    _keep_awake()
    plan, rd = stage_plan(cfg)
    if a.reproduce:
        print(json.dumps(reproduce(cfg, plan, rd, a.reproduce), indent=1))
        return 0
    if a.all or a.stage == "reference":
        stage_reference(cfg, plan, rd, a.ref_procs, a.ref_threads, only)
    if a.all or a.stage == "students":
        stage_students(cfg, plan, rd, a.procs, a.threads, only)
    if a.all or a.stage == "report":
        from .report import build
        build(cfg, plan, rd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
