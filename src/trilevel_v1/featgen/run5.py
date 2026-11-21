"""Driver of the soft feature selection v5 (scripts/run_feature_selection_soft.ps1; docs/feature_generators_soft_v5_contract.md).

    --base          BASE25 build + checks + RAW summary
    --sensitivity   correction-depth sensitivity (2 teachers x MA/ADX/RP x 24 x depth 2/3/4)
    --pilot         2 teachers x 2 generations x 9 generators x 64 (two processes, resumable) + finalisation
    --teacher ID    one teacher's sequence (pilot teachers: budget 64; any other of the 216: only with --plan)
    --family        the full family of 216 (only with --plan of a PREPARED plan; never part of the default flow)
    --verify        addressing of the 216 teachers, pilot outputs, historical hashes
    --plan-family   budgets and cost of the full family from the measured pilot throughput (PREPARED_NOT_RUN)
    --status        status (nothing computed)
The default flow of this task (no switch in the PowerShell script) = base, sensitivity, pilot, verify, plan, report."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import gen3, metric5, select5

ROOT = select5.ROOT
UTC = timezone.utc


def out_root(cfg) -> Path:
    return ROOT / cfg["output"]["root"]


def log_to(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def log(*a):
        msg = f"{datetime.now(UTC).strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        with lock:
            print(msg, flush=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
    return log


def teacher_dir(cfg, sid) -> Path:
    return out_root(cfg) / "pilot" / sid


def git_head() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src", "configs"], cwd=ROOT) != 0
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


# ------------------------------------------------------------------------------------------------ base
def run_base(log=print) -> dict:
    from trilevel_v1 import base25, base25_check
    cfg = base25.load_config()
    st = base25.build(cfg)
    log(f"BASE25 build: {st}")
    chk = base25_check.check(cfg)
    log(f"BASE25 checks ok={chk['ok']}")
    raw, df = base25_check.raw_summary(cfg)
    select5.atomic_json(raw, base25.output_root(cfg) / "raw_summary.json")
    return {"build": st, "checks_ok": chk["ok"]}


# ------------------------------------------------------------------------------------------------ teacher run
def budget_for(cfg, sid, plan_path):
    if plan_path:
        plan = json.loads(Path(plan_path).read_text())
        if plan.get("status") != "PREPARED_NOT_RUN" and plan.get("status") != "PREPARED":
            raise RuntimeError(f"plan status {plan.get('status')!r}")
        reg = select5.metric5  # noqa: F841 (registry check below)
        if sid not in plan["teachers"]:
            raise RuntimeError(f"{sid} is not in the plan")
        return {k: int(v) for k, v in plan["budgets"].items()}, plan["plan_key"]
    if sid not in cfg["pilot"]["teachers"]:
        raise RuntimeError(f"{sid} is not a pilot teacher: other teachers of the family run only with --plan of a "
                           "prepared family plan (explicit future decision)")
    return int(cfg["pilot"]["budget_per_study"]), None


def run_teacher(sid: str, workers: int, plan_path: str | None = None, out: Path | None = None, log=print) -> dict:
    from trilevel_v1.target_eng import soft_targets as stg
    cfg = select5.load_config()
    reg = stg.load_registry()
    stg.find_entry(reg, sid, cfg["teacher"]["label_dependency_end"])           # addressable teacher of the family
    budget, plan_key = budget_for(cfg, sid, plan_path)
    select5.high_qos()
    dev = metric5.SoftDev()
    out = Path(out or (teacher_dir(cfg, sid) if plan_key is None else out_root(cfg) / "family" / plan_key / sid))
    from . import common
    meter = common.PeakRSS()
    seq = select5.Sequence(sid, dev, cfg, out, workers=workers, budget=budget, log=log, registry=reg)
    t0 = time.perf_counter()
    r = seq.run()
    seq_s = time.perf_counter() - t0
    log(f"{sid}: sequence {r['status']} in {seq_s:.0f}s")
    fin_s = None
    if r["status"] == "COMPLETE":
        t1 = time.perf_counter()
        finalize(seq, r, log=log)
        fin_s = time.perf_counter() - t1
    resf = out / "resources.json"
    prev = json.loads(resf.read_text()) if resf.exists() else {"sessions": []}
    prev["sessions"].append({"t": select5.now(), "workers": workers, "sequence_s": seq_s, "finalize_s": fin_s,
                             "peak_rss_gb": meter.gb(), "numba_threads": os.environ.get("NUMBA_NUM_THREADS"),
                             "cpu_count": os.cpu_count()})
    prev["peak_rss_gb"] = max(x["peak_rss_gb"] for x in prev["sessions"])
    if fin_s is not None:
        prev["finalize_s"] = fin_s
    select5.atomic_json(prev, resf)
    meter.stop()
    return r


def finalize(seq: select5.Sequence, r: dict, log=print) -> dict:
    """selected_features.json, BASE+ development Parquet, generator / BASE25 states, verification.json."""
    from hlhist.io import atomic_write_parquet
    from trilevel_v1 import base25
    out = seq.out
    dev = seq.dev
    base_plus = seq.base_plus(r["accepted"])
    names = base_plus.names
    bp_hash = metric5.sha([names, base_plus.hashes])
    ms = pl.Series("minute_start", dev.ohlcv["minute_start_ns"]).cast(pl.Datetime("ns", "UTC"))
    df = pl.DataFrame([ms] + [pl.Series(n, column) for n, column in zip(names, base_plus.columns)])
    atomic_write_parquet(df, out / "base_plus_dev.parquet")
    # generator states at the end of the development (continuation for later data) + BASE25 state reference
    sdir = out / "states"
    sdir.mkdir(parents=True, exist_ok=True)
    states = []
    for a in r["accepted"]:
        g = gen3.make(a["family"], a["params"])
        z = g.run(dev.cols)
        p = gen3.save_state(g, a["family"], a["params"], sdir / f"{a['family']}_{a['key']}.npz",
                            meta={"rows": int(dev.n), "anchor": "first minute of the grid 2025-03-22T10:48:00Z",
                                  "end_exclusive": "2026-08-01T00:00:00Z"})
        states.append({"key": a["key"], "family": a["family"], "path": str(p.relative_to(ROOT)),
                       "columns_equal_store": bool(np.array_equal(z, seq.store.get(a["family"], a["params"], dev.cols),
                                                                  equal_nan=True))})
    bck = json.loads((base25.output_root() / "checkpoint.json").read_text())
    select5.atomic_json(bck, sdir / "base25_checkpoint.json")
    sel = {"soft_teacher_id": seq.sid, "teacher_signature": seq.teacher.signature, "mode": metric5.MODE,
           "metric": metric5.METRIC5_VERSION, "base": "base-2.0 (BASE25)", "generations": seq.ng,
           "budget": seq.budget, "accepted": r["accepted"],
           "steps": [{k: s[k] for k in ("step", "generation", "generator", "study_key", "decision", "best_score",
                                        "base_plus_hash_before", "x_columns_before", "columns_added")}
                     for s in r["steps"]],
           "final_columns": names, "final_base_plus_hash": bp_hash, "n_columns": len(names),
           "module_hash": select5.module_hash(), "git_head": git_head(), "written_at": select5.now(),
           "meaning": "configurations selected by the v5 CV score for THIS teacher; COMPLETE describes the execution "
                      "of the scope, not a trading value and not the best teacher"}
    select5.atomic_json(sel, out / "selected_features.json")
    ver = verify_teacher(seq, r, names, base_plus, bp_hash, states, log=log)
    select5.atomic_json(ver, out / "verification.json")
    log(f"{seq.sid}: finalised, {len(names)} columns, verification ok={ver['ok']}")
    return sel


def verify_teacher(seq, r, names, base_plus, bp_hash, states, log=print) -> dict:
    """Studies complete with the budget, chain of S hashes, columns regenerated = stored, re-score of the last
    accepted configuration from scratch (no F0 cache, other worker count) equals the recorded score bitwise."""
    out = seq.out
    res = {"checked_at": select5.now(), "soft_teacher_id": seq.sid}
    studies = []
    for s in r["steps"]:
        rec = json.loads((out / "studies" / f"{s['step']}.json").read_text())
        budget = seq.budget if isinstance(seq.budget, int) else seq.budget[s["generator"]]
        studies.append({"step": s["step"], "status": rec["status"], "n_valid": rec["n_valid"], "budget": budget,
                        "shifts_recorded": bool(rec["shifts"]), "study_key_equal": rec["study_key"] == s["study_key"],
                        "decision_equal": rec["decision"]["choice"] == s["decision"]})
    res["studies"] = studies
    res["studies_ok"] = all(x["status"] == "COMPLETE" and x["n_valid"] == x["budget"] and x["study_key_equal"]
                            and x["decision_equal"] for x in studies) and len(studies) == 9 * seq.ng
    # S chain: the hash before a step equals the hash after the previous one
    chain_ok = True
    acc = []
    for s in r["steps"]:
        Xs, nm = seq._x(acc)
        h = metric5.sha([nm, [metric5.col_hash(Xs[:, j]) for j in range(Xs.shape[1])]])
        chain_ok &= h == s["base_plus_hash_before"]
        acc += [a for a in r["accepted"] if a["generation"] == s["generation"] and a["generator"] == s["generator"]]
        del Xs
    res["base_plus_chain_ok"] = bool(chain_ok)
    res["generator_states"] = states
    res["states_ok"] = all(x["columns_equal_store"] for x in states)
    # regenerate the accepted columns from the generators (not the store) and compare with the BASE+ Parquet
    pq = pl.read_parquet(out / "base_plus_dev.parquet")
    regen_ok = pq.columns[1:] == names and all(
        np.array_equal(pq[n].to_numpy(), column, equal_nan=True) for n, column in zip(names, base_plus.columns)
    )
    res["base_plus_parquet_ok"] = bool(regen_ok)
    # re-score the last accepted configuration (or the best of the last study) from scratch
    last = r["accepted"][-1] if r["accepted"] else None
    if last is not None:
        before = [a for a in r["accepted"] if a is not last]
        Xb, nb = seq._x(before)
        st = metric5.Stage(seq.teacher, Xb, nb, seq.cfg, cache_dir=None, log=log)
        st.set_shifts({"base_seed": int(seq.cfg["score"]["base_seed"]), "generation": last["generation"],
                       "generator": last["generator"]})
        Z = gen3.make(last["family"], last["params"]).run(seq.dev.cols)
        rr = st.evaluate(Z)
        res["rescore"] = {"key": last["key"], "recorded": last["score"], "recomputed": rr["score"],
                          "bitwise_equal": rr["score"] == last["score"], "f0_recomputed_without_cache": True}
        res["rescore_ok"] = res["rescore"]["bitwise_equal"]
    else:
        res["rescore_ok"] = True
        res["rescore"] = None
    res["final_base_plus_hash"] = bp_hash
    res["ok"] = bool(res["studies_ok"] and res["base_plus_chain_ok"] and res["states_ok"]
                     and res["base_plus_parquet_ok"] and res["rescore_ok"])
    return res


# ------------------------------------------------------------------------------------------------ pilot
def run_pilot(workers_per_teacher: int, numba_threads: int, log=print) -> dict:
    cfg = select5.load_config()
    procs = []
    for sid in cfg["pilot"]["teachers"]:
        env = dict(os.environ, NUMBA_NUM_THREADS=str(numba_threads), OMP_NUM_THREADS="1",
                   POLARS_MAX_THREADS=str(numba_threads), PYTHONPATH="src", PYTHONIOENCODING="utf-8",
                   PYTHONUNBUFFERED="1")
        lg = out_root(cfg) / "logs" / f"pilot_{sid}.log"
        lg.parent.mkdir(parents=True, exist_ok=True)
        f = open(lg, "a", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-u", "-m", "trilevel_v1.featgen.run5", "--teacher", sid, "--workers",
                              str(workers_per_teacher)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        procs.append((sid, p, f))
        log(f"pilot: started {sid} pid {p.pid} (workers {workers_per_teacher}, numba threads {numba_threads}), "
            f"log {lg}")
    codes = {}
    for sid, p, f in procs:
        codes[sid] = p.wait()
        f.close()
        log(f"pilot: {sid} exit {codes[sid]}")
    st = pilot_status(cfg)
    select5.atomic_json(st, out_root(cfg) / "pilot" / "pilot_status.json")
    return st


def pilot_status(cfg) -> dict:
    out = {"teachers": {}, "t": select5.now()}
    done = 0
    for sid in cfg["pilot"]["teachers"]:
        d = teacher_dir(cfg, sid)
        s = json.loads((d / "sequence.json").read_text()) if (d / "sequence.json").exists() else None
        v = json.loads((d / "verification.json").read_text()) if (d / "verification.json").exists() else None
        steps = len([x for x in s["steps"] if x["status"] == "COMPLETE"]) if s else 0
        evals = 0
        for p in sorted((d / "studies").glob("*.json")) if d.exists() else []:
            evals += sum(1 for e in json.loads(p.read_text())["evals"].values() if e.get("score") is not None)
        out["teachers"][sid] = {"status": s["status"] if s else "NOT_STARTED", "studies_complete": steps,
                                "valid_evaluations": evals, "verification_ok": v["ok"] if v else None}
        done += steps
    exp = len(cfg["pilot"]["teachers"]) * 9 * int(cfg["pilot"]["n_generations"])
    ok = all(t["status"] == "COMPLETE" and t["verification_ok"] for t in out["teachers"].values())
    out["studies_complete"] = done
    out["studies_expected"] = exp
    out["status"] = "COMPLETE" if ok and done == exp else "INCOMPLETE"
    return out


# ------------------------------------------------------------------------------------------------ verify
def verify(log=print) -> dict:
    from trilevel_v1.target_eng import soft_targets as stg
    cfg = select5.load_config()
    res = {"checked_at": select5.now(), "git_head": git_head()}
    reg = stg.load_registry()
    lde = cfg["teacher"]["label_dependency_end"]
    fam_dir = stg.family_dir()
    fverify = json.loads((fam_dir / "verify.json").read_text())
    ids, bad = [], []
    for e in reg["artifacts"]:
        sid = e["soft_teacher_id"]
        try:
            stg.parse_id(sid)
            ent = stg.find_entry(reg, sid, lde)
            man = stg.entry_dir(ent) / "manifest.json"
            ok = man.exists() and stg.sha256_file(man) == ent["manifest_sha256"] and ent["status"] == "COMPLETE"
            lab = stg.entry_dir(ent) / "labels.parquet"
            ok &= lab.exists() and lab.stat().st_size == ent["files"]["labels"]["bytes"]
            ids.append(sid)
            if not ok:
                bad.append(sid)
        except Exception as ex:   # recorded per id
            bad.append(f"{sid}: {ex!r}"[:200])
    res["family"] = {"registry_entries": len(reg["artifacts"]), "addressable": len(ids), "bad": bad,
                     "unique_ids": len(set(ids)), "family_verify_ok": bool(fverify.get("family_status") == "COMPLETE"
                                                             and fverify.get("registry_complete")
                                                             and fverify.get("loader_read_all")
                                                             and fverify.get("n_verified_ok") == 216),
                     "family_verify_file": str((fam_dir / "verify.json").relative_to(ROOT)),
                     "integrity_reused": "full loader read and sha256 of all 216 label files were verified by the "
                                         "family run (verify.json); here: registry addressing, manifest sha256, label "
                                         "file size, driver wiring (Teacher construction for 3 ids); no fits",
                     "driver_wiring": {}}
    dev = metric5.SoftDev()
    for sid in (ids[0], ids[len(ids) // 2], ids[-1]):
        t = metric5.Teacher(sid, dev, cfg, registry=reg)
        res["family"]["driver_wiring"][sid] = {"evaluated_minutes": int(t.mask.sum()),
                                               "folds": [len(f["train"]) for f in t.folds]}
    res["family"]["ok"] = (len(ids) == 216 and not bad and len(set(ids)) == 216
                           and res["family"]["family_verify_ok"])
    before = json.loads((out_root(cfg) / "historical_hashes_before.json").read_text())
    now_h = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in before["files"]}
    from . import common
    res["historical"] = {"files_unchanged": {f: now_h[f] == h for f, h in before["files"].items()},
                         "v4_score_module_hash": common.module_hash(common.V4_SCORE_MODULES),
                         "v4_score_module_hash_unchanged": common.module_hash(common.V4_SCORE_MODULES)
                         == before["v4_score_module_hash"]}
    res["historical"]["ok"] = all(res["historical"]["files_unchanged"].values()) and \
        res["historical"]["v4_score_module_hash_unchanged"]
    try:
        from . import data
        data.load_targets("calibration", cfg["pilot"]["teachers"][0])
        res["legacy_refuses_soft"] = False
    except Exception as ex:
        res["legacy_refuses_soft"] = type(ex).__name__ == "UnsupportedTargetSemantics"
    res["pilot"] = pilot_status(cfg)
    res["ok"] = bool(res["family"]["ok"] and res["historical"]["ok"] and res["legacy_refuses_soft"])
    select5.atomic_json(res, out_root(cfg) / "verify.json")
    return res


# ------------------------------------------------------------------------------------------------ family
def run_family(plan_path: str, processes: int, workers: int, numba_threads: int, log=print) -> dict:
    """Full family campaign from a PREPARED plan (explicit future decision): teachers in `processes` concurrent
    subprocesses, each resumable; never started by the default flow."""
    plan = json.loads(Path(plan_path).read_text())
    if plan.get("status") != "PREPARED_NOT_RUN":
        raise RuntimeError("only a PREPARED_NOT_RUN plan can be started")
    cfg = select5.load_config()
    todo = list(plan["teachers"])
    running = []
    while todo or running:
        while todo and len(running) < processes:
            sid = todo.pop(0)
            d = out_root(cfg) / "family" / plan["plan_key"] / sid
            if (d / "verification.json").exists() and json.loads((d / "verification.json").read_text()).get("ok"):
                continue
            env = dict(os.environ, NUMBA_NUM_THREADS=str(numba_threads), OMP_NUM_THREADS="1", PYTHONPATH="src",
                       PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            lg = out_root(cfg) / "family" / plan["plan_key"] / "logs" / f"{sid}.log"
            lg.parent.mkdir(parents=True, exist_ok=True)
            f = open(lg, "a", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u", "-m", "trilevel_v1.featgen.run5", "--teacher", sid,
                                  "--workers", str(workers), "--plan", str(plan_path)], cwd=ROOT, env=env, stdout=f,
                                 stderr=subprocess.STDOUT)
            running.append((sid, p, f))
        for x in list(running):
            if x[1].poll() is not None:
                x[2].close()
                running.remove(x)
                log(f"family: {x[0]} exit {x[1].returncode}")
        time.sleep(5)
    return {"status": "FINISHED_RUN", "plan_key": plan["plan_key"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--teacher")
    ap.add_argument("--family", action="store_true")
    ap.add_argument("--plan")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--plan-family", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--numba-threads", type=int, default=10)
    ap.add_argument("--processes", type=int, default=2)
    a = ap.parse_args(argv)
    cfg = select5.load_config()
    log = log_to(out_root(cfg) / "logs" / "run5.log")
    if a.teacher:
        log = log_to(out_root(cfg) / "logs" / f"teacher_{a.teacher}.log")
        r = run_teacher(a.teacher, a.workers, a.plan, log=log)
        return 0 if r["status"] == "COMPLETE" else 1
    if a.base:
        r = run_base(log)
        if not r["checks_ok"]:
            return 1
    if a.sensitivity:
        from . import sens5
        select5.high_qos()
        r = sens5.run(out_root(cfg) / "sensitivity", workers=a.workers, log=log)
        sens5.analyse(out_root(cfg) / "sensitivity")
        log(f"sensitivity {r['status']} {len(r['evals'])} evaluations in {r['wall_s']:.0f}s")
    if a.pilot:
        r = run_pilot(a.workers, a.numba_threads, log)
        log(f"pilot {r['status']}: {r['studies_complete']}/{r['studies_expected']} studies")
    if a.family:
        if not a.plan:
            log("--family needs --plan <prepared plan.json> (explicit future decision); nothing started")
            return 2
        run_family(a.plan, a.processes, a.workers, a.numba_threads, log)
    if a.verify:
        r = verify(log)
        log(f"verify ok={r['ok']} family={r['family']['ok']} historical={r['historical']['ok']} "
            f"pilot={r['pilot']['status']}")
    if a.plan_family:
        from . import plan5
        r = plan5.build(log=log)
        log(f"family plan {r['status']}: {r['plan_key']}")
    if a.report:
        from . import report5
        report5.write_all(log=log)
    if a.status:
        print(json.dumps(pilot_status(cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
