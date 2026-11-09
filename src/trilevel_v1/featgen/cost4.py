"""Cost of the full v4 evaluation for all nine generators (instruction v4 §6-§7; config `measurement`).

Samples (written before any result): per generator 100 canonical unique valid configurations, first 10 = Latin
hypercube of 10, next 90 = Latin hypercube of 90 over the space (log strata for log parameters, balanced random cycles
for categoricals), rng SeedSequence([37, generator id, 100100]) -> data/results/featgen/v4/cost/samples.json (+ copy
in reports/featgen_v4_export/).

Per case (Oracle x BASE / BASEPLUS_V3): stage preparation timed cold (empty reference cache: I/O, BASE+ generation,
F0 x 3 schemes, X codes, control corrections, control traces) and then each generator: trial of 10 and trial of 100
configurations (cold: every configuration generated and scored, nothing reused between trials), real wall time on
`workers` threads, per configuration generator / s0 / s1..s3 / full work / latency; on BASE also the 10-trial with 1
worker; f4_h0 BASE: worker scaling 4 / 8 / 12 / 16 and cache benefit (Z kept in memory, score cache). Generator order
alternates between cases (forward / reverse). JIT: separate subprocesses with an empty NUMBA_CACHE_DIR (compile) and
with the warm cache.

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.cost4 [--skip-jit] [--redo-jit]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from . import common, data, eval4, gen3, metric4, opt4

FAMILIES = ("MA", "MACD", "BB", "KC", "ADX", "STOCH", "CHAIKIN", "VP", "RP")


def out_dir(cfg) -> Path:
    return data.ROOT / cfg["output"]["search_root_v4"] / "cost"


# ------------------------------------------------------------------------------------------------ samples
def _lhs_block(family, cfg, rng, n) -> list[dict]:
    dom = cfg["domains"]
    spec = dom["families"][family]
    cols = {}
    for k, v in spec.items():
        if isinstance(v, str):
            ch = list(dom[v])
            reps = int(math.ceil(n / len(ch)))
            seq = []
            for _ in range(reps):
                seq += list(rng.permutation(ch))
            cols[k] = [str(x) for x in seq[:n]]
            cols[k] = [cols[k][i] for i in rng.permutation(n)]
        else:
            u = (rng.permutation(n) + rng.random(n)) / n           # one point per stratum
            lo, hi = float(v["lo"]), float(v["hi"])
            if v["type"] == "int":
                if v.get("log"):
                    x = np.exp(np.log(lo) + u * (np.log(hi + 0.4999) - np.log(lo)))
                else:
                    x = lo - 0.5 + u * (hi - lo + 1.0)
                cols[k] = [int(min(max(int(round(t)), lo), hi)) for t in x]
            else:
                x = np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))) if v.get("log") else lo + u * (hi - lo)
                cols[k] = [float(t) for t in x]
    rows = []
    for i in range(n):
        raw = {k: cols[k][i] for k in spec}
        if family == "STOCH" and raw["slowK_period"] <= 1:
            raw.pop("slowK_ma_type", None)
        rows.append(raw)
    return rows


def samples(cfg) -> dict:
    m = cfg["measurement"]
    n, n0 = int(m["configs_per_generator"]), int(m["subset"])
    out = {}
    for fam in FAMILIES:
        rng = np.random.default_rng([37, opt4.FAMILY_ID[fam], 100100])
        got, seen = [], set()
        for size in (n0, n - n0):
            block = []
            while len(block) < size:
                for raw in _lhs_block(fam, cfg, rng, size - len(block)):
                    p = opt4.proposal(fam, cfg, raw, "lhs")
                    if p["params"] is None or p["key"] in seen:
                        continue
                    seen.add(p["key"])
                    block.append({"key": p["key"], "params": p["params"]})
            got += block
        out[fam] = got
    return out


# ------------------------------------------------------------------------------------------------ helpers
def _q(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(v), "median": float(np.median(a)), "mean": float(a.mean()), "p90": float(np.quantile(a, 0.9)),
            "max": float(a.max()), "min": float(a.min())}


def trial(case, fam, items, workers, Zcache=None) -> dict:
    rss = common.PeakRSS(every=0.1)
    ev = eval4.Evaluator(case, workers)
    t0 = time.perf_counter()
    r = ev.run([{"key": x["key"], "family": fam, "params": x["params"], "keep_z": Zcache is not None}
                for x in items], Zcache=Zcache)
    wall = time.perf_counter() - t0
    peak = rss.gb()
    rss.stop()
    recs = [r["records"][x["key"]] for x in items]
    st = r["stats"]
    v = lambda k: [x.get(k) for x in recs]                           # noqa: E731
    vs = [x.get("variant_s") or [None] * 4 for x in recs]
    return {"family": fam, "n": len(items), "workers": workers, "wall_s": wall,
            "per_eval_wall_s": wall / len(items), "evals_per_s": len(items) / wall,
            "gen_s": _q(v("gen_s")), "s0_s": _q([x[0] for x in vs]),
            "shifted_s": _q([sum(x[1:]) if None not in x else None for x in vs]),
            "shifted_each_s": _q([t for x in vs for t in x[1:]]),
            "work_s": _q(v("work_s")), "latency_s": _q(v("latency_s")),
            "busy_s": st["busy_s"], "idle_worker_s": st["idle_worker_s"], "peak_rss_gb": peak,
            "z_columns": _q(v("z_columns")), "status": {s: sum(1 for x in recs if x["status"] == s)
                                                         for s in {x["status"] for x in recs}},
            "trees_replayed_share": float(np.mean([t / (2 * 8) for x in recs for t in
                                                   ([y.get("trees_replayed", 0) for y in x["variants"].values()]
                                                    if x.get("variants") else [])] or [0.0])),
            "records": [eval4.compact(x) for x in recs]}


def machine() -> dict:
    import numba
    import optuna
    import polars
    import psutil
    try:
        import pymoo
        pv = pymoo.__version__
    except ImportError:                                            # pragma: no cover
        pv = None
    gpu = None
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        gpu = g.stdout.strip() or None
    except Exception:                                              # pragma: no cover
        pass
    return {"cpu": platform.processor(), "physical_cores": psutil.cpu_count(False), "logical_cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "os": platform.platform(),
            "python": sys.version.split()[0], "numpy": np.__version__, "numba": numba.__version__,
            "polars": polars.__version__, "optuna": optuna.__version__, "pymoo": pv,
            "numba_threads_env": os.environ.get("NUMBA_NUM_THREADS"), "gpu_present": gpu,
            "gpu_used": False, "gpu_note": "no GPU implementation of the v4 evaluation; GPU not measured"}


# ------------------------------------------------------------------------------------------------ JIT
def jit_probe(oracle="f4_h0"):
    """One process: case build + first evaluation of one configuration per generator (compile or cache load) and a
    second evaluation (steady). Printed as JSON (run in a subprocess by `jit`)."""
    cfg = gen3.config()
    smp = json.loads((out_dir(cfg) / "samples.json").read_text())["samples"]
    t0 = time.perf_counter()
    case = eval4.Case(oracle, cfg, [], log=lambda *a: None, label="BASE")
    out = {"case_build_s": time.perf_counter() - t0, "case_timing": case.timing, "first": {}, "second": {}}
    for fam in FAMILIES:
        x = smp[fam][0]
        for k in ("first", "second"):
            t = time.perf_counter()
            Z = gen3.make(fam, x["params"]).run(case.ctx.cols)
            case.sm.score_v4(Z, gen3.column_names(fam, x["params"]))
            out[k][fam] = time.perf_counter() - t
    print("JITPROBE " + json.dumps(out), flush=True)


def jit(cfg) -> dict:
    res = {}
    env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="numba_cold_"))
    try:
        for label, extra in (("compile_empty_cache", {"NUMBA_CACHE_DIR": str(tmp)}), ("warm_cache", {})):
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, "-c", "from trilevel_v1.featgen import cost4; cost4.jit_probe()"],
                               env=dict(env, **extra), capture_output=True, text=True, cwd=str(data.ROOT))
            line = [x for x in p.stdout.splitlines() if x.startswith("JITPROBE ")]
            if p.returncode != 0 or not line:
                raise RuntimeError(f"jit probe failed: {p.stderr[-2000:]}")
            r = json.loads(line[0][9:])
            r["process_s"] = time.perf_counter() - t0
            r["jit_s"] = {f: r["first"][f] - r["second"][f] for f in FAMILIES}
            res[label] = r
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res


# ------------------------------------------------------------------------------------------------ driver
def run(cfg=None, skip_jit=False, log=print, redo_jit=False):
    cfg = cfg or gen3.config()
    m = cfg["measurement"]
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    sp = od / "samples.json"
    if not sp.exists():
        smp = samples(cfg)
        atomic_write_json({"method": m["sampling"], "seed": 37, "created": time.time(), "samples": smp}, sp)
    smp = json.loads(sp.read_text())["samples"]
    if smp != samples(cfg):
        raise RuntimeError("stored samples differ from the frozen sampling rule")
    W = int(m["workers"])
    res_p = od / "cost.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {"machine": machine(), "cases": {}, "created": time.time()}
    if redo_jit:
        res.pop("jit", None)
    if not skip_jit and "jit" not in res:
        log("JIT probes ...")
        res["jit"] = jit(cfg)
        atomic_write_json(res, res_p)
    cases = [(o, k) for o in m["oracles"] for k in m["cases"]]
    for ci, (oracle, kind) in enumerate(cases):
        cid = f"{oracle}/{kind}"
        cr = res["cases"].setdefault(cid, {"trials": {}})
        if cr.get("done"):
            continue
        log(f"[{cid}] prepare (cold reference cache) ...")
        acc = eval4.base_plus_spec(oracle, kind)
        tmpc = Path(tempfile.mkdtemp(prefix="f0cold_"))
        try:
            t0 = time.perf_counter()
            case = eval4.Case(oracle, cfg, acc, log=lambda *a: None, cache_dir=tmpc, label=kind)
            cr["prepare_cold_s"] = time.perf_counter() - t0
        finally:
            shutil.rmtree(tmpc, ignore_errors=True)
        cr["case"] = case.describe()
        order = list(FAMILIES) if ci % 2 == 0 else list(reversed(FAMILIES))
        cr["generator_order"] = order
        for fam in order:
            for tag, n, w in (("t10_w%d" % W, 10, W), ("t100_w%d" % W, 100, W)) + \
                    ((("t10_w1", 10, 1),) if kind == "BASE" else ()):
                k = f"{fam}/{tag}"
                if k in cr["trials"]:
                    continue
                log(f"[{cid}] {fam} {tag} ...")
                cr["trials"][k] = trial(case, fam, smp[fam][:n], w)
                t = cr["trials"][k]
                log(f"   wall {t['wall_s']:.1f}s  per eval {t['per_eval_wall_s']:.3f}s  work med "
                    f"{t['work_s']['median']:.2f}s  rss {t['peak_rss_gb']:.2f}GB")
                atomic_write_json(res, res_p)
            # determinism: the 10-trial equals the first 10 of the 100-trial
            a = {r["key"]: r.get("score_v4") for r in cr["trials"][f"{fam}/t10_w{W}"]["records"]}
            b = {r["key"]: r.get("score_v4") for r in cr["trials"][f"{fam}/t100_w{W}"]["records"][:10]}
            cr.setdefault("repeat_identical", {})[fam] = a == b
        if oracle == "f4_h0" and kind == "BASE":
            for fam in ("MA", "ADX", "VP", "RP"):
                for w in (4, 12, 16):
                    k = f"{fam}/t10_w{w}"
                    if k not in cr["trials"]:
                        log(f"[{cid}] scaling {fam} w{w} ...")
                        cr["trials"][k] = trial(case, fam, smp[fam][:10], w)
                        atomic_write_json(res, res_p)
            cb = cr.setdefault("cache_benefit", {})
            for fam in FAMILIES:
                if fam in cb:
                    continue
                Zc = {}
                a = trial(case, fam, smp[fam][:10], W, Zcache=Zc)       # fills the Z cache
                b = trial(case, fam, smp[fam][:10], W, Zcache=Zc)       # generator skipped
                scores = {r["key"]: r for r in a["records"]}
                t0 = time.perf_counter()
                hits = sum(1 for x in smp[fam][:10] if x["key"] in scores)
                t_lookup = time.perf_counter() - t0
                same = all(scores[r["key"]].get("score_v4") == r.get("score_v4") for r in b["records"])
                cb[fam] = {"cold_wall_s": a["wall_s"], "z_cached_wall_s": b["wall_s"],
                           "z_cache_saving_share": 1 - b["wall_s"] / a["wall_s"], "score_cache_hits": hits,
                           "score_cache_lookup_s": t_lookup, "identical_scores": same,
                           "z_cache_bytes": int(sum(z.nbytes for z, _ in Zc.values()))}
                del Zc
                atomic_write_json(res, res_p)
        cr["done"] = True
        atomic_write_json(res, res_p)
        del case
    res["summary"] = summarize(res, cfg)
    atomic_write_json(res, res_p)
    return res


def summarize(res, cfg) -> dict:
    W = int(cfg["measurement"]["workers"])
    per = {}
    for cid, cr in res["cases"].items():
        for fam in FAMILIES:
            t = cr["trials"].get(f"{fam}/t100_w{W}")
            if t:
                per.setdefault(fam, {})[cid] = t["per_eval_wall_s"]
    med = {f: statistics.median(v.values()) for f, v in per.items()}
    order = sorted(med, key=lambda f: (-med[f], opt4.FAMILY_ID[f]))
    ranks = {}
    for cid in res["cases"]:
        r = sorted([f for f in per if cid in per[f]], key=lambda f: (-per[f][cid], opt4.FAMILY_ID[f]))
        ranks[cid] = r
    return {"cost_per_eval_parallel_s": per, "median_cost_s": med, "order_slowest_first": order,
            "order_per_case": ranks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-jit", action="store_true")
    ap.add_argument("--redo-jit", action="store_true", help="repeat the JIT probes (after a code change)")
    a = ap.parse_args(argv)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    r = run(skip_jit=a.skip_jit, log=log, redo_jit=a.redo_jit)
    print(json.dumps(r["summary"], indent=1))


if __name__ == "__main__":
    main()
