"""Measured costs and reproduction checks of the rule-witness trial (instruction section 5). Everything here is a
measurement on the actual machine with the sampled bank (8 192 train / 2 048 validation rows per fold); nothing is
a measurement on all minutes.

  generation     fresh computation of the three fixed candidates (one per family) from the repaired OHLCV, twice
                 (first call may include JIT / cache loading), and the read of the stored columns
  preparation    context assembly and the per-fold X / q preparation (timing/prep.jsonl of the bank runs)
  evaluation     per configuration: five folds x (true + three shifts), from the bank records
  full bank      the 432 main evaluations repeated in a scratch bank in this process: interrupted after 100 records,
                 resumed with fresh caches, compared record by record with the main bank (exact equality)
  one from scratch  three single evaluations with fresh inputs compared with the bank"""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np

from . import common, gen3, rwg_real


def _q(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)), "max": float(v.max()),
            "mean": float(v.mean())}


def run(log=print) -> dict:
    from hlhist.io import atomic_write_json
    cfg = rwg_real.load_config()
    root = rwg_real.out_root(cfg)
    meter = common.PeakRSS()
    out = {"machine": {"logical_cpus": os.cpu_count(), "processes": 1,
                       "threads_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                      "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}},
           "sample": "8192 train / 2048 validation rows per fold (sampled bank; not a measurement on all minutes)"}
    try:
        from threadpoolctl import threadpool_info
        out["machine"]["blas"] = [{k: d.get(k) for k in ("internal_api", "num_threads", "version")}
                                  for d in threadpool_info()]
    except Exception:
        out["machine"]["blas"] = "threadpoolctl not installed (thread count = environment)"
    t0 = time.perf_counter()
    m = rwg_real.Market(cfg)
    plan = rwg_real.make_plan(log=log, market=m)
    out["data_load_s"] = time.perf_counter() - t0
    # ---- generation of the fixed candidates
    gen = {}
    for k in plan["controls"]["fixed_candidates"]:
        c = m.cmap[k]
        ts = []
        for _ in range(2):
            t1 = time.perf_counter()
            x = gen3.make(c["family"], c["params"]).run(m.data.cols)
            ts.append(time.perf_counter() - t1)
        t1 = time.perf_counter()
        z, _ = m.Z(c["family"], c["params"])
        rd = time.perf_counter() - t1
        gen[k] = {"family": c["family"], "columns": c["columns"], "generate_first_s": ts[0], "generate_warm_s": ts[1],
                  "store_read_s": rd, "equals_store": bool(np.array_equal(x, z, equal_nan=True)), "rows": int(m.n)}
        log(f"  generation {c['family']} {k}: first {ts[0]:.2f}s warm {ts[1]:.2f}s, store read {rd:.2f}s")
    out["generation"] = gen
    # ---- full main bank again: interrupted, resumed, compared
    scratch = root / "scratch_main"
    if scratch.exists():
        shutil.rmtree(scratch)
    keys = [c["key"] for c in plan["pool"]]
    v = cfg["variants"]["main"]
    t1 = time.perf_counter()
    tr = rwg_real.Trial(m, scratch, plan, log=log)
    try:
        tr.run("main", rwg_real.items_pool(m, keys), (v["seed"], v["size"]), stop_after=100)
    except KeyboardInterrupt:
        pass
    n_first = len(rwg_real.bank_done(scratch, "main"))
    t2 = time.perf_counter()
    del tr
    tr = rwg_real.Trial(m, scratch, plan, log=log)                 # fresh caches: every fold context rebuilt
    tr.run("main", rwg_real.items_pool(m, keys), (v["seed"], v["size"]))
    t3 = time.perf_counter()
    a = {(r["teacher"], r["context"], r["config"]): r for r in rwg_real.bank_read(root, "main")}
    b = {(r["teacher"], r["context"], r["config"]): r for r in rwg_real.bank_read(scratch, "main")}
    same = sum(1 for k in a if k in b and a[k]["G"] == b[k]["G"] and a[k]["score"] == b[k]["score"]
               and [f["g_sum"] for f in a[k]["folds"]] == [f["g_sum"] for f in b[k]["folds"]])
    prep = [json.loads(x) for x in (scratch / "timing" / "prep.jsonl").read_text().splitlines()]
    resumed = prep[-6:]                                             # the complete rebuild after the interruption
    out["full_bank"] = {"evaluations": len(b), "interrupted_after": n_first, "first_part_s": t2 - t1,
                        "resumed_part_s": t3 - t2,
                        "context_build_s_total": float(sum(p["context_build_s"] for p in resumed)),
                        "fold_preparation_s_total": float(sum(p["folds_s"] for p in resumed)),
                        "evaluation_s_total": float(sum(r["eval_s"] for r in b.values())),
                        "candidate_read_s_total": float(sum(r["make_s"] for r in b.values())),
                        "records_equal_to_bank": same, "records_in_bank": len(a),
                        "resume_reproduces_bank": bool(same == len(a) == len(b))}
    out["preparation"] = [{"teacher": p["teacher"], "context": p["context"], "columns": p["columns"],
                           "context_build_s": p["context_build_s"],
                           "per_fold_s": _q([f["adapter_s"] + f["x_s"] + f["q_s"] for f in p["folds"]]),
                           "x_encoded": [f["x_encoded"] for f in p["folds"]],
                           "design_columns": [f["design_columns"] for f in p["folds"]]} for p in resumed]
    ev = {}
    for r in b.values():
        ev.setdefault((r["family"], r["context_columns"]), []).append(r["eval_s"])
    out["evaluation"] = [{"family": f, "context_columns": c, **_q(x)} for (f, c), x in sorted(ev.items())]
    shutil.rmtree(scratch)
    log(f"  full bank again: {len(b)} evaluations, {t3 - t1:.1f}s, equal to the bank {same}/{len(a)}")
    del tr
    # ---- single evaluations from scratch
    fx = plan["controls"]["fixed_candidates"]
    sids = cfg["teachers"]
    ones = []
    for sid, cx, k in ((sids[0], "ctx150", fx[2]), (sids[1], "ctx25", fx[0]), (sids[0], "ctx75", fx[1])):
        r = rwg_real.one(sid, cx, k, log=lambda *a_: None)
        ones.append(r)
        log(f"  one from scratch {sid} {cx} {k}: {r['wall_s']:.1f}s, equals bank {r['equals_bank']}")
    sc = root / "scratch"
    if sc.exists():
        shutil.rmtree(sc)
    out["one_from_scratch"] = ones
    out["peak_rss_gb"] = meter.gb()
    meter.stop()
    out["measured_at"] = rwg_real._now()
    atomic_write_json(out, root / "costs.json")
    atomic_write_json({"resume_reproduces_bank": out["full_bank"]["resume_reproduces_bank"],
                       "one_from_scratch_equal": [r["equals_bank"] for r in ones],
                       "generation_equals_store": [g["equals_store"] for g in gen.values()]}, root / "checks.json")
    return out
