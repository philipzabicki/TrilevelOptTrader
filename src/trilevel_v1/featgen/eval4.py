"""v4 evaluation engine (docs/feature_generators_contract.md §18-§21): one case = Oracle + frozen BASE+ (X, context,
targets, masks, schemes, F0, control corrections, three fixed shifts); one configuration = generator run ONCE (full
output set Z, for VP / RP four horizons) + four variant evaluations (s0 on its own minutes, s1..s3 jointly shifted)
-> score_v4 = s0 - max(0, s1, s2, s3).

Scheduling (one level of parallelism, threads; Numba kernels release the GIL; no nested Numba / BLAS pools): a task
"generate" per configuration; when it finishes it submits its four "variant" tasks to the same pool (never waits
inside a worker), so variants of fast configurations fill the workers while slow generators run. Every finished
variant is reported to a callback at once (the drivers checkpoint it), so a run interrupted inside a batch resumes
inside the four variants of a configuration without re-scoring finished variants (the generator is re-run: candidate
feature tables are not stored).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import common, data, gen3, metric4

V3_RUN = "data/results/featgen/v3/{oracle}/c47cf6f94d8bb25c/state.json"
SHIFT_RULE = "v4-shift-1.0"


def _col_hash(x) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()[:16]


def base_plus_spec(oracle: str, kind: str) -> list[dict]:
    """Accepted configurations entering BASE+ for a measurement case: 'BASE' -> none; 'BASEPLUS_V3' -> the complete
    technical v3 set of THE SAME Oracle (data/results/featgen/v3, development pilot 2026-11-09; technical input of
    the larger case, not an approved v4 set; no Oracle receives another Oracle's fitted columns)."""
    if kind == "BASE":
        return []
    if kind == "BASEPLUS_V3":
        st = json.loads((data.ROOT / V3_RUN.format(oracle=oracle)).read_text())
        if st.get("status") != "COMPLETE":
            raise RuntimeError(f"v3 run of {oracle} not COMPLETE")
        return [{"stage": a["stage"], "family": a["family"], "key": a["key"], "params": a["params"],
                 "columns": a["columns"]} for a in st["accepted"]]
    raise KeyError(kind)


class Case:
    """Oracle + frozen BASE+ -> StageMetric4 with the fixed shifts. `accepted` = list of configurations (family,
    params, columns) of BASE+ beyond BASE."""

    def __init__(self, oracle: str, cfg: dict, accepted: list, ctx: common.DevContext | None = None, log=print,
                 cache_dir: Path | None = None, label: str = "", stage: int | str = "-", precision: str = "cpu-f64",
                 feature_dtype: str = "float64"):
        t0 = time.perf_counter()
        self.cfg = cfg
        self.oracle = oracle
        self.label = label
        self.ctx = ctx or common.DevContext(oracle, cfg)
        self.timing = {"io_context_s": time.perf_counter() - t0 if ctx is None else 0.0}
        t1 = time.perf_counter()
        parts = [self.ctx.base_x, self.ctx.state_x]
        names = list(self.ctx.base_names) + list(self.ctx.state_names)
        for a in accepted:
            z = gen3.make(a["family"], a["params"]).run(self.ctx.cols)
            if z.shape[1] != len(a["columns"]):
                raise RuntimeError(f"accepted {a['key']}: {z.shape[1]} columns != {len(a['columns'])}")
            parts.append(z)
            names += list(a["columns"])
        X = np.ascontiguousarray(np.column_stack(parts))
        self.timing["base_plus_generate_s"] = time.perf_counter() - t1
        self.x_names = names
        self.x_hashes = [_col_hash(X[:, j]) for j in range(X.shape[1])]
        self.bp_hash = hashlib.sha1(json.dumps([names, self.x_hashes]).encode()).hexdigest()[:16]
        self.accepted = [{k: a[k] for k in ("family", "key", "params", "columns")} for a in accepted]
        self.material = {"rule": SHIFT_RULE, "oracle": oracle, "targets_sha256": self.ctx.dev["targets_sha256"],
                         "mask_hash": self.ctx.mask_hash, "dev_rows": int(self.ctx.n), "base_plus_hash": self.bp_hash,
                         "stage": stage}
        cdir = cache_dir if cache_dir is not None else data.ROOT / cfg["output"]["reference_cache"]
        t2 = time.perf_counter()
        self.sm = metric4.StageMetric4(X, names, self.ctx.prob["y"], self.ctx.prob["m"], self.ctx.block,
                                       self.ctx.block_edges, self.ctx.embargo, cfg, cache_dir=cdir, log=log,
                                       x_hashes=self.x_hashes, shift_material=self.material,
                                       precision=precision, feature_dtype=feature_dtype)
        self.timing["stage_metric_s"] = time.perf_counter() - t2
        self.timing.update({k: v for k, v in self.sm.timing.items() if k.endswith("_s")})
        self.timing["reference_cached"] = list(self.sm.timing.get("reference_cached", []))
        self.timing["prepare_total_s"] = time.perf_counter() - t0
        self.n_x = X.shape[1]
        del X

    @property
    def scope(self) -> str:
        """Scope of every score of this case: Oracle, targets, BASE+ hash, reference / metric keys, shifts."""
        return hashlib.sha1(json.dumps({"oracle": self.oracle, "targets": self.ctx.dev["targets_sha256"],
                                        "bp": self.bp_hash, "sm_scope": self.sm.scope},
                                       sort_keys=True).encode()).hexdigest()[:16]

    def describe(self) -> dict:
        return {"oracle": self.oracle, "label": self.label, "base_plus_hash": self.bp_hash, "x_columns": self.n_x,
                "x_names": self.x_names, "accepted": [(a["family"], a["key"], len(a["columns"])) for a in self.accepted],
                "metric_key": self.sm.key, "metric4": metric4.METRIC4_VERSION, "scope": self.scope,
                "shifts": self.sm.shifts, "confirm_shifts": self.sm.confirm_shifts, "shift_material": self.material,
                "timing": self.timing, "metric_summary": self.sm.summary()}


# ------------------------------------------------------------------------------------------------ evaluator
class Evaluator:
    """Parallel v4 evaluation of batches of configurations on one case (threads, `workers` = the only pool)."""

    def __init__(self, case: Case, workers: int = 8, inflight: int | None = None, pool=None, gate=None):
        """pool: shared ThreadPoolExecutor (campaign: one pool for every active Oracle; then `workers` = its size and
        the pool is not shut down here); gate: shared threading.Semaphore bounding the configurations open at once
        over all evaluators (global bound of the candidate matrices in RAM)."""
        self.case = case
        self.workers = int(workers)
        self.inflight = int(inflight or 2 * self.workers)     # configurations admitted at once (bounds RAM of Z)
        self.pool = pool
        self.gate = gate
        self._lock = threading.Lock()

    def _gen(self, fam, params, exact: bool = False):
        t0 = time.perf_counter()
        g = gen3.make(fam, params)
        Z = g.run(self.case.ctx.cols)
        if self.case.sm.feature_dtype != "float64" and not exact:           # working copy only (states / BASE untouched)
            Z = Z.astype(self.case.sm.feature_dtype)
        return Z, gen3.column_names(fam, params), time.perf_counter() - t0, int(g.state_bytes())

    def run(self, items: list[dict], on_variant=None, on_config=None, stop_after_variants: int | None = None,
            confirm: bool = False, Zcache: dict | None = None, deadline: float | None = None,
            exact: bool = False) -> dict:
        """items: {key, family, params, done: {v: variant record} (optional)}. Returns {key: record} with s0..s3,
        score_v4, timings (gen_s, variant_s, work_s = gen + variants, latency_s = first start .. last end),
        and batch stats (wall_s, busy_s, idle worker-seconds). on_variant(key, v, rec) is called (under a lock) after
        every variant; stop_after_variants simulates an interruption (remaining tasks are cancelled). `deadline`
        (time.time() epoch seconds): after it no new generator / variant task starts (running ones finish, queued
        ones return at once), stats["time_limit"] = True; the caller checkpoints the finished variants."""
        sm = self.case.sm
        t_batch = time.perf_counter()
        out = {}
        stats = {"tasks": 0, "busy_s": 0.0, "gen_busy_s": 0.0}
        state = {"n_var": 0, "stop": False, "time_limit": False}

        def over_time():
            if deadline is not None and not state["stop"] and time.time() >= deadline:
                state["stop"] = True
                state["time_limit"] = True
            return state["stop"]
        futs = []
        ex = self.pool if self.pool is not None else ThreadPoolExecutor(max_workers=self.workers)
        sem = threading.Semaphore(self.inflight)
        gate = self.gate
        released = set()

        def release(key):
            if key not in released:
                released.add(key)
                sem.release()
                if gate is not None:
                    gate.release()

        def variant_task(it, v, Z, names):
            if over_time():
                with self._lock:
                    release(it["key"])
                return
            t0 = time.perf_counter()
            r = sm.variant(Z, names, v, confirm=confirm, exact=exact)
            t1 = time.perf_counter()
            with self._lock:
                rec = out[it["key"]]
                rec["variants"][v] = r
                rec["t_end"] = max(rec.get("t_end", 0.0), t1 - t_batch)
                stats["busy_s"] += t1 - t0
                stats["tasks"] += 1
                state["n_var"] += 1
                if on_variant is not None:
                    on_variant(it["key"], v, r)
                if len(rec["variants"]) == metric4.N_SHIFTS + 1:
                    self._finish(rec)
                    release(it["key"])
                    if on_config is not None:
                        on_config(it["key"], rec)
                if stop_after_variants is not None and state["n_var"] >= stop_after_variants:
                    state["stop"] = True

        def gen_task(it):
            if over_time():
                with self._lock:
                    release(it["key"])
                return
            t0 = time.perf_counter()
            rec = out[it["key"]]
            rec["t_start"] = t0 - t_batch
            try:
                if Zcache is not None and it["key"] in Zcache:
                    Z, names = Zcache[it["key"]]
                    gs, sb = 0.0, None
                    rec["z_cache_hit"] = True
                else:
                    Z, names, gs, sb = self._gen(it["family"], it["params"], exact=exact)
            except Exception as e:                           # a generator error is a status, never a score
                with self._lock:
                    rec.update(status="FAILED_GENERATOR", error=f"{type(e).__name__}: {e}", score_v4=None,
                               gen_s=time.perf_counter() - t0)
                    release(it["key"])
                    if on_config is not None:
                        on_config(it["key"], rec)
                return
            t1 = time.perf_counter()
            rec["gen_s"] = gs
            rec["state_bytes"] = sb
            rec["z_columns"] = len(names)
            r = self.case.ctx.block >= 0
            rec["nan_share_mask_max"] = float(np.max(np.mean(~np.isfinite(Z[r]), axis=0))) if Z.size else None
            if Zcache is not None and it["key"] not in Zcache and it.get("keep_z"):
                Zcache[it["key"]] = (Z, names)
            with self._lock:
                stats["gen_busy_s"] += t1 - t0
                stats["busy_s"] += t1 - t0
                stats["tasks"] += 1
            need = [v for v in range(metric4.N_SHIFTS + 1) if v not in rec["variants"]]
            if not need:
                with self._lock:
                    self._finish(rec)
                    release(it["key"])
                    if on_config is not None:
                        on_config(it["key"], rec)
            for v in need:
                futs.append(ex.submit(variant_task, it, v, Z, names))

        for it in items:
            out[it["key"]] = {"key": it["key"], "family": it["family"], "params": it["params"],
                              "variants": dict(it.get("done") or {}), "status": "PENDING"}
        try:
            gfuts = []
            for it in items:                                 # admission: at most `inflight` configurations open
                while not sem.acquire(timeout=0.05):
                    if over_time():
                        break
                if over_time():
                    break
                if gate is not None:                         # global bound over every evaluator of the pool
                    while not gate.acquire(timeout=0.05):
                        if over_time():
                            break
                    if over_time():
                        sem.release()
                        break
                gfuts.append(ex.submit(gen_task, it))
            wait(gfuts)
            for f in gfuts:
                f.result()
            while True:                                      # variant futures are appended by the generator tasks
                pend = [f for f in list(futs) if not f.done()]
                if not pend:
                    break
                wait(pend)
            for f in futs:
                f.result()
        finally:
            if self.pool is None:
                ex.shutdown(wait=True)
        wall = time.perf_counter() - t_batch
        stats.update(wall_s=wall, workers=self.workers, inflight=self.inflight, idle_worker_s=max(0.0, self.workers * wall - stats["busy_s"]),
                     stopped=state["stop"], time_limit=state["time_limit"], configs=len(items))
        return {"records": out, "stats": stats}

    @staticmethod
    def _finish(rec):
        a = metric4.StageMetric4.assemble(rec["variants"])
        rec.update(a)
        rec["status"] = a["status"]
        rec["variant_work_s"] = float(sum(rec["variants"][v]["seconds"] for v in rec["variants"]))
        rec["work_s"] = rec["variant_work_s"] + float(rec.get("gen_s") or 0.0)
        if "t_start" in rec and "t_end" in rec:
            rec["latency_s"] = rec["t_end"] - rec["t_start"]


def compact(rec: dict) -> dict:
    """Small JSON form of a configuration record (checkpoints / CSV export)."""
    out = {k: rec.get(k) for k in ("key", "family", "params", "status", "s", "penalty", "score_v4", "shifts",
                                   "gen_s", "variant_s", "variant_work_s", "work_s", "latency_s", "z_columns",
                                   "nan_share_mask_max", "error", "z_cache_hit")}
    v = rec.get("variants") or {}
    if 0 in v:
        out["z_used"] = v[0].get("z_used")
        out["blocks0"] = v[0].get("blocks")
    out["trees_replayed"] = [v[i].get("trees_replayed") for i in sorted(v)] if v else None
    return {k: x for k, x in out.items() if x is not None}
