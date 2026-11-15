"""Coordinator of the external Oracle-parameter optimiser (docs/oracle_external_opt_contract.md).

    python -m trilevel_v1.extopt.run                  status (nothing is computed)
    ... --plan            freeze the plan before any result: config sha, code, calendar, the eight start proposals
    ... --checks          checks without a market result (start plan, ids outside the 216 archive, cheap-function
                          test of the TPE phase and of the resume cycle)
    ... --first-fold      trial 0, fold 0 through every stage, measured separately (counts for the final result)
    ... --run             execute / resume until the authorised budget of full evaluations is told, then store the
                          next proposal as PENDING (no expensive evaluation)
    ... --continue N      authorise N more full evaluations (the pending proposal is taken first), then --run
    ... --fold T K        re-derive both accounts of trial number T, fold K from the saved artefacts
    ... --check-winner    Pareto selection + recomputation of the nine fold accounts of the selected trial
    ... --report          tables, figures and the report (reads saved artefacts only)

One coordinator owns the ledger (trials.json, atomic): a proposal is written before any computation; results are
told to the sampler in trial-number order; a proposal of the TPE phase is a pure function of the told trials and the
seed (space.propose), so a restart or another number of workers cannot lose, repeat or redraw a trial. The expensive
stages of a (trial, fold) unit run in worker processes: teacher (exact paths + soft targets, CPU), features (v5
selection, CPU), student (GRU + replay, GPU environment); every stage is checkpointed and skipped when finished."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import common as C
from . import space as S

LEDGER_VERSION = "xo-ledger-1.0"
PENDING, RUNNING, COMPLETE = "PENDING", "RUNNING", "COMPLETE"


# ------------------------------------------------------------------------------------------------ ledger
def ledger_path(cfg) -> Path:
    return C.run_dir(cfg) / "trials.json"


def load_ledger(cfg) -> dict | None:
    return C.jread(ledger_path(cfg))


def save_ledger(cfg, led: dict) -> None:
    led["updated_at"] = C.now()
    C.jwrite(led, ledger_path(cfg))


def trial_name(n: int) -> str:
    return f"t{int(n):02d}"


def new_trial(number: int, p: dict, origin: str, extra: dict | None = None) -> dict:
    return dict({"number": int(number), "name": trial_name(number), "origin": origin, "params": S.record(p),
                 "teacher_id": S.teacher_id(p), "state": PENDING, "X": None, "Y": None, "proposed_at": C.now(),
                 "told_at": None}, **(extra or {}))


def told(led: dict) -> list[dict]:
    """Told trials in ledger order (the information the sampler has)."""
    out = []
    for t in led["trials"]:
        if t["state"] != COMPLETE:
            break
        out.append({"params": S.from_record(t["params"]), "X": t["X"], "Y": t["Y"]})
    return out


def n_evaluated(led: dict) -> int:
    return sum(1 for t in led["trials"] if t["state"] == COMPLETE and not t.get("reused_from"))


def authorised(led: dict) -> int:
    return int(sum(g["n"] for g in led["budget"]["grants"]))


def mirror_optuna(cfg, led: dict) -> dict:
    """Persistent Optuna study (RDB) holding the told trials in ledger order; appended, never rewritten."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    db = C.run_dir(cfg) / "optuna.db"
    study = optuna.create_study(study_name=cfg["protocol_version"], storage=f"sqlite:///{db.as_posix()}",
                                directions=["maximize", "maximize"], load_if_exists=True)
    have = study.get_trials(deepcopy=False)
    tl = told(led)
    for i, t in enumerate(have):
        if (i >= len(tl) or list(t.values) != [tl[i]["X"], tl[i]["Y"]]
                or t.params != S.frozen_trial(cfg, tl[i]["params"], tl[i]["X"], tl[i]["Y"]).params):
            raise RuntimeError("optuna.db differs from the ledger: refusing to continue")
    for t in tl[len(have):]:
        study.add_trial(S.frozen_trial(cfg, t["params"], t["X"], t["Y"]))
    return {"file": C.rel(db), "trials": len(study.get_trials(deepcopy=False))}


def propose_next(cfg, led: dict, log=C.log) -> dict:
    """Append proposal number len(trials) (all earlier trials told). A proposal equal to a told teacher reuses its
    result without a new evaluation."""
    n = len(led["trials"])
    if any(t["state"] != COMPLETE for t in led["trials"]):
        raise RuntimeError("a proposal needs every earlier trial told")
    spy = {}
    p = S.propose(cfg, told(led), n, spy)
    tr = new_trial(n, p, "tpe", {"sampler": spy})
    if n >= int(cfg["sampler"]["n_startup_trials"]) and not spy["model_based"]:
        raise RuntimeError(f"proposal {n} was drawn by the random start-up sampler, not by TPE")
    same = next((t for t in led["trials"] if t["teacher_id"] == tr["teacher_id"]), None)
    if same is not None:
        tr.update(state=COMPLETE, X=same["X"], Y=same["Y"], told_at=C.now(), reused_from=same["name"])
    led["trials"].append(tr)
    save_ledger(cfg, led)
    log(f"proposal {tr['name']} ({'TPE' if spy['model_based'] else 'random start-up'} after {spy['n_told']} told "
        f"trials): {json.dumps(tr['params'])}" + (f" = {same['name']} (result reused)" if same else ""))
    return tr


# ------------------------------------------------------------------------------------------------ plan
def calendar_table(cfg, grid) -> list[dict]:
    out = []
    for f in C.folds(cfg):
        te, ve = grid.row(f["train"][1]), grid.row(f["valid"][1])
        out.append({"fold": f["fold"], "train_utc": f["train_utc"], "valid_utc": f["valid_utc"],
                    "history_start_utc": C.expanding_config(cfg)["periods"]["history_start"],
                    "train_rows": [0, te], "valid_rows": [te, ve], "support_first_row": int(grid.warm),
                    "train_minutes_after_warmup": te - int(grid.warm), "valid_minutes": ve - te,
                    "valid_candles": int(np.asarray(grid.m.valid[te:ve]).sum()),
                    "train_valid_candles_after_warmup": int(np.asarray(grid.m.valid[grid.warm:te]).sum())})
    return out


def make_plan(cfg, log=C.log) -> dict:
    import optuna
    from . import market as EX
    from . import teacher as T
    rd = C.run_dir(cfg)
    cfg_sha = C.sha_file(C.CONFIG)
    old = C.jread(rd / "plan.json")
    if old is not None:
        if old["config_sha256"] != cfg_sha:
            raise SystemExit("plan refused: a plan of another config exists in this run directory (new run_label)")
        if load_ledger(cfg) is None:
            # Recover a crash between the atomic plan write and the first ledger write.
            trials = [new_trial(i, S.from_record(p), "lhs") for i, p in enumerate(old["start_plan"])]
            save_ledger(cfg, {"version": LEDGER_VERSION, "protocol_version": cfg["protocol_version"],
                             "config_sha256": cfg_sha, "created_at": old["t"], "trials": trials,
                             "budget": {"grants": [{"t": old["t"], "n": int(old["budget"]["full_evaluations"]),
                                                      "reason": "initial budget (recovered frozen plan)"}]}})
        log("plan already frozen (same config)")
        return old
    led = load_ledger(cfg)
    if led is not None:
        raise SystemExit("plan refused: a ledger exists without a plan")
    start = S.lhs_plan(cfg)
    cov = S.lhs_coverage(cfg, start)
    if not cov["ok"]:
        raise SystemExit(f"start plan does not cover its strata: {cov}")
    grid = EX.DevGrid(C.expanding_config(cfg))
    cal = calendar_table(cfg, grid)
    trials = [new_trial(i, p, "lhs") for i, p in enumerate(start)]
    ktab = []
    for t in trials:
        p = S.from_record(t["params"])
        ktab.append({"name": t["name"], "teacher_id": t["teacher_id"], "K_train": [
            T.fold_K(p, grid.history_ns, f["train"][1]) for f in C.folds(cfg)], "K_valid": [
            T.fold_K(p, f["valid"][0], f["valid"][1]) for f in C.folds(cfg)]})
    nf, ng = len(cal), int(cfg["features"]["n_generations"])
    n_gen = len(json.loads((C.ROOT / cfg["features"]["v5_config"]).read_text())["flow"]["order"])
    b = int(cfg["budget"]["full_evaluations"])
    plan = {"t": C.now(), "kind": "extopt_plan", "protocol_version": cfg["protocol_version"],
            "config": C.rel(C.CONFIG), "config_sha256": cfg_sha, "code_hash": C.code_hash(), "git": C.git(),
            "seed": int(cfg["seed"]), "space": cfg["space"], "startup": cfg["startup"], "sampler": dict(
                cfg["sampler"], optuna=optuna.__version__, class_defaults="TPESampler(seed, n_startup_trials); every "
                "other argument at the default of the installed version"),
            "budget": cfg["budget"], "pareto": cfg["pareto"], "start_plan": [dict(t["params"], name=t["name"],
                                                                                  teacher_id=t["teacher_id"])
                                                                             for t in trials],
            "start_plan_coverage": cov, "start_plan_K": ktab, "calendar": cal,
            "counts": {"full_evaluations": b, "student_fits": b * nf, "generator_studies": b * nf * ng * n_gen,
                       "generator_configurations": b * nf * ng * n_gen * int(cfg["features"]["budget_per_study"])},
            "frozen_before_first_result": True, "correction": cfg.get("correction")}
    if cfg.get("correction"):
        original = C.jread(C.ROOT / "reports/oracle_external_opt_invalid_20261115/plan.json")
        if original is None or [S.record(S.from_record(p)) for p in original["start_plan"]] != \
                [t["params"] for t in trials]:
            raise RuntimeError("corrected plan differs from the original eight outer proposals")
        plan["original_eight_proposals_identical"] = True
    C.jwrite(plan, rd / "plan.json")
    led = {"version": LEDGER_VERSION, "protocol_version": cfg["protocol_version"], "config_sha256": cfg_sha,
           "created_at": C.now(), "trials": trials,
           "budget": {"grants": [{"t": C.now(), "n": b, "reason": "budget of the first run (config)"}]}}
    save_ledger(cfg, led)
    log(f"plan frozen: {len(trials)} start proposals, {nf} folds, budget {b} full evaluations")
    for t in trials:
        log(f"  {t['name']} {t['teacher_id']} {json.dumps(t['params'])}")
    return plan


def require_plan(cfg) -> tuple[dict, dict]:
    plan, led = C.jread(C.run_dir(cfg) / "plan.json"), load_ledger(cfg)
    if plan is None or led is None:
        raise SystemExit("no frozen plan: run --plan first")
    if (C.run_dir(cfg) / "protocol_invalid.json").exists():
        raise SystemExit("this run is technically invalid; use its documented corrected plan")
    if plan["config_sha256"] != C.sha_file(C.CONFIG) or led["config_sha256"] != plan["config_sha256"]:
        raise SystemExit("the config changed after the plan was frozen: refusing (a change needs a new run_label)")
    if "code_hash" in plan and C.code_hash() != plan["code_hash"]:
        amendment = C.jread(C.run_dir(cfg) / "plan_amendments.json") or {}
        if (amendment.get("original_code_hash") != plan["code_hash"]
                or amendment.get("current_code_hash") != C.code_hash()):
            raise SystemExit("source changed without a matching documented plan amendment: refusing cached results")
    return plan, led


# ------------------------------------------------------------------------------------------------ unit state
def teacher_marker(cfg, tid: str, k: int) -> Path:
    return C.fold_dir(cfg, tid, k) / "teacher.json"


def unit_stage(cfg, tid: str, k: int) -> str | None:
    """The next unfinished stage of a (trial, fold) unit, or None when the fold result exists."""
    fd = C.fold_dir(cfg, tid, k)
    if (C.jread(fd / "student" / "result.json") or {}).get("complete"):
        return None
    if (C.jread(fd / "features" / "selected_features.json") or {}).get("complete"):
        return "student"
    if (C.jread(teacher_marker(cfg, tid, k)) or {}).get("complete"):
        return "features"
    return "teacher"


def trial_result(cfg, tr: dict, write: bool = True) -> dict | None:
    """X, Y of a trial from its nine fold results (None until every fold is finished; never a zero for a gap)."""
    nf = int(cfg["calendar"]["n_folds"])
    rs = [C.jread(C.fold_dir(cfg, tr["teacher_id"], k) / "student" / "result.json") for k in range(nf)]
    if any(r is None or not r.get("complete") for r in rs):
        return None
    xo = [r["oracle"]["log_equity_ratio"] for r in rs]
    ys = [r["student"]["log_equity_ratio"] for r in rs]
    out = {"t": C.now(), "name": tr["name"], "teacher_id": tr["teacher_id"], "params": tr["params"],
           "X": float(np.mean(xo)), "Y": float(np.mean(ys)), "n_folds": nf,
           "oracle_log_ratio": xo, "student_log_ratio": ys,
           "student_pnl_usdc_sum": float(sum(r["student"]["pnl_usdc"] for r in rs)),
           "oracle_pnl_usdc_sum": float(sum(r["oracle"]["pnl_usdc"] for r in rs)),
           "student_fees_sum": float(sum(r["student"]["fees"] for r in rs)),
           "student_openings_sum": int(sum(r["student"]["openings"] for r in rs)),
           "student_positive_folds": int(sum(y > 0 for y in ys)),
           "folds": [C.rel(C.fold_dir(cfg, tr["teacher_id"], k) / "student" / "result.json") for k in range(nf)],
           "complete": True}
    if write:
        C.jwrite(out, C.trial_dir(cfg, tr["teacher_id"]) / "result.json")
    return out


def tell_ready(cfg, led: dict, log=C.log) -> int:
    """Tell finished trials in trial-number order (a later trial waits for every earlier one)."""
    n = 0
    for tr in led["trials"]:
        if tr["state"] == COMPLETE:
            continue
        res = trial_result(cfg, tr)
        if res is None:
            break
        tr.update(state=COMPLETE, X=res["X"], Y=res["Y"], told_at=C.now())
        save_ledger(cfg, led)
        mirror_optuna(cfg, led)
        log(f"told {tr['name']}: X {res['X']:.5f}  Y {res['Y']:.5f}")
        n += 1
    return n


# ------------------------------------------------------------------------------------------------ workers
def worker_env(cfg, stage: str) -> dict:
    ex = cfg["execution"]
    env = dict(os.environ)
    nt = {"teacher": ex["solver_threads"], "features": ex["numba_threads_per_feature_process"],
          "student": ex.get("student_cpu_threads", 4)}[stage]
    env.update(PYTHONPATH="src", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", NUMBA_NUM_THREADS=str(nt),
               OMP_NUM_THREADS=str(nt), POLARS_MAX_THREADS=str(nt), OPENBLAS_NUM_THREADS="1",
               TRILEVEL_EXTOPT_CONFIG=str(C.CONFIG))
    return env


def launch(cfg, stage: str, units: list[tuple[int, int]]):
    ex = cfg["execution"]
    py = C.ROOT / ex["python"]["gpu" if stage == "student" else "cpu"]
    logd = C.ROOT / "logs" / "extopt"
    logd.mkdir(parents=True, exist_ok=True)
    tag = f"{stage}_{trial_name(units[0][0])}_f{units[0][1]}" + (f"_n{len(units)}" if len(units) > 1 else "")
    lf = open(logd / f"{cfg['run']['run_label']}_{tag}.utf8.log", "ab")
    cmd = [str(py), "-u", "-m", "trilevel_v1.extopt.run", "--worker", stage, "--units",
           ",".join(f"{n}:{k}" for n, k in units)]
    pr = subprocess.Popen(cmd, cwd=C.ROOT, env=worker_env(cfg, stage), stdout=lf, stderr=subprocess.STDOUT)
    return {"proc": pr, "log": lf, "stage": stage, "units": units, "t0": time.time(), "tag": tag}


def run_worker(cfg, stage: str, units: list[tuple[int, int]]) -> int:
    """Worker process: one stage for the given (trial number, fold) units, in order."""
    from . import market as EX
    from . import teacher as T
    C.high_qos()
    led = load_ledger(cfg)
    folds = C.folds(cfg)
    by = {t["number"]: t for t in led["trials"]}
    ex = cfg["execution"]
    if stage == "teacher":
        te_cfg = json.loads((C.ROOT / "configs" / "target_engineering_soft_position_v1.json").read_text())
        grid = EX.DevGrid(C.expanding_config(cfg))
        for n, k in units:
            tr = by[n]
            p, tid = S.from_record(tr["params"]), tr["teacher_id"]
            if (C.jread(teacher_marker(cfg, tid, k)) or {}).get("complete"):
                continue
            peak = C.Peak()
            t0 = time.perf_counter()
            rt, rv = T.fold_references(cfg, grid, p, folds[k], int(ex["solver_threads"]))
            t1 = time.perf_counter()
            lab = T.fold_labels(cfg, grid, p, tid, folds[k], rt, te_cfg)
            t2 = time.perf_counter()
            C.jwrite({"t": C.now(), "teacher_id": tid, "fold": k, "train_reference": T.ref_meta(rt),
                      "valid_reference": T.ref_meta(rv), "labels_key": lab["manifest"]["key"],
                      "labels_cached": lab["cached"],
                      "timing": {"solve_wall_s": t1 - t0, "solve_train_s": rt.get("seconds"),
                                 "solve_valid_s": rv.get("seconds"), "labels_wall_s": t2 - t1,
                                 "joint_s": lab["manifest"]["timing"]["joint_s"]},
                      "solver_threads": int(ex["solver_threads"]), "peak_rss_gib": peak.gib(), "complete": True},
                     teacher_marker(cfg, tid, k))
            C.log(f"{tr['name']} fold {k}: teacher done (solve {t1 - t0:.1f}s, labels {t2 - t1:.1f}s)")
    elif stage == "features":
        from . import features as F
        dev = F.ExtDev(cfg)
        warm = int(C.expanding_config(cfg)["periods"]["warmup_minutes"])
        for n, k in units:
            tr = by[n]
            lab = T.load_labels(cfg, tr["teacher_id"], k)
            if lab is None:
                raise RuntimeError(f"{tr['name']} fold {k}: labels missing")
            F.run_fold(cfg, dev, tr["teacher_id"], folds[k], lab, warm, int(ex["feature_workers_per_process"]))
    elif stage == "student":
        from .. import base25mc
        from . import student as ST
        grid = EX.DevGrid(C.expanding_config(cfg))
        names, bx, meta = base25mc.load(int(cfg["features"]["base"]["repair_seed"]))
        if not np.array_equal(meta["minute_start_ns"], grid.t_ns):
            raise RuntimeError("repaired BASE25 grid != market grid")
        base = (names, bx, np.asarray(meta["features_available"], bool))
        for n, k in units:
            tr = by[n]
            with C.file_lock(C.run_dir(cfg) / "gpu.lock", wait=True):
                ST.run_fold(cfg, grid, base, S.from_record(tr["params"]), tr["teacher_id"], folds[k],
                            after_complete=C.exit_worker if os.name == "nt" else None)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    return 0


# ------------------------------------------------------------------------------------------------ scheduler
def schedule(cfg, led: dict, only: list[tuple[int, int]] | None = None, log=C.log) -> dict:
    """Run every unfinished stage of the untold trials of the ledger (or of `only`) in worker processes until the
    units are finished. Slots: 1 teacher process, feature_processes feature processes, 1 GPU process."""
    ex = cfg["execution"]
    nf = int(cfg["calendar"]["n_folds"])
    by = {t["number"]: t for t in led["trials"]}
    units = only or [(t["number"], k) for t in led["trials"] if t["state"] != COMPLETE for k in range(nf)]
    cap = {"teacher": 1, "features": int(ex["feature_processes"]), "student": int(ex["gpu_processes"])}
    running: list[dict] = []
    failed: dict = {}
    t_start = time.time()
    last_status = 0.0
    while True:
        busy = {u for w in running for u in w["units"]}
        todo = {st: [] for st in cap}
        open_units = 0
        for u in units:
            st = unit_stage(cfg, by[u[0]]["teacher_id"], u[1])
            if st is None:
                continue
            open_units += 1
            if u in busy or failed.get((st, u), 0) >= 2:
                continue
            todo[st].append(u)
        for st in ("student", "features", "teacher"):
            free = cap[st] - sum(1 for w in running if w["stage"] == st)
            while free > 0 and todo[st]:
                if st == "features":
                    batch = [todo[st].pop(0)]
                elif st == "teacher":
                    n0 = todo[st][0][0]
                    batch = [u for u in todo[st] if u[0] == n0]
                    todo[st] = [u for u in todo[st] if u[0] != n0]
                else:
                    batch = [todo[st].pop(0)]
                w = launch(cfg, st, batch)
                running.append(w)
                free -= 1
                log(f"start {w['tag']} ({len(batch)} unit(s))")
        if not running:
            break
        time.sleep(2.0)
        for w in list(running):
            rc = w["proc"].poll()
            if rc is None:
                continue
            running.remove(w)
            w["log"].close()
            dt = time.time() - w["t0"]
            if rc != 0:
                for u in w["units"]:
                    if unit_stage(cfg, by[u[0]]["teacher_id"], u[1]) == w["stage"]:
                        failed[(w["stage"], u)] = failed.get((w["stage"], u), 0) + 1
                log(f"FAILED {w['tag']} (exit {rc}, {dt:.0f}s) - see logs/extopt")
            else:
                log(f"done {w['tag']} ({dt:.0f}s)")
            tell_ready(cfg, led, log)
        if time.time() - last_status > 30:
            last_status = time.time()
            C.jwrite({"t": C.now(), "pid": os.getpid(), "elapsed_s": time.time() - t_start, "open_units": open_units,
                      "running": [{"tag": w["tag"], "units": w["units"], "seconds": time.time() - w["t0"]}
                                  for w in running],
                      "failed": [{"stage": k[0], "unit": k[1], "attempts": v} for k, v in failed.items()]},
                     C.run_dir(cfg) / "status.json")
    tell_ready(cfg, led, log)
    bad = [k for k, v in failed.items() if v >= 2]
    return {"failed": bad, "seconds": time.time() - t_start}


def run(cfg, log=C.log) -> int:
    plan, led = require_plan(cfg)
    sess = C.jread(C.run_dir(cfg) / "sessions.json") or []
    sess.append({"t": C.now(), "pid": os.getpid(), "git": C.git(), "code_hash": C.code_hash(),
                 "execution": cfg["execution"], "cpu_count": os.cpu_count()})
    C.jwrite(sess, C.run_dir(cfg) / "sessions.json")
    mirror_optuna(cfg, led)
    tell_ready(cfg, led, log)
    guard = 0
    while True:
        A = authorised(led)
        open_tr = [t for t in led["trials"] if t["state"] != COMPLETE]
        ev = n_evaluated(led)
        budget_open = [t for t in open_tr if ev + sum(1 for x in open_tr if x["number"] <= t["number"]) <= A]
        if budget_open:
            for t in budget_open:
                if t["state"] == PENDING:
                    t["state"] = RUNNING
            save_ledger(cfg, led)
            only = [(t["number"], k) for t in budget_open for k in range(int(cfg["calendar"]["n_folds"]))]
            r = schedule(cfg, led, only, log)
            if r["failed"]:
                log(f"stopped: {len(r['failed'])} unit stage(s) failed twice: {r['failed']}")
                return 3
            continue
        if open_tr:                     # a pending proposal beyond the authorised budget: stored, not evaluated
            log(f"budget of {A} full evaluations used; {open_tr[0]['name']} stays PENDING: "
                f"{json.dumps(open_tr[0]['params'])}")
            break
        guard += 1
        if guard > 50:
            raise RuntimeError("50 consecutive proposals without a new evaluation")
        propose_next(cfg, led, log)
    C.jwrite({"t": C.now(), "pid": os.getpid(), "phase": "budget_complete", "evaluated": n_evaluated(led),
              "authorised": authorised(led)}, C.run_dir(cfg) / "status.json")
    return 0


def first_fold(cfg, log=C.log) -> dict:
    """Trial 0, fold 0 through every stage (each measured separately); the result is a part of the final run."""
    plan, led = require_plan(cfg)
    tr = led["trials"][0]
    if tr["state"] == PENDING:
        tr["state"] = RUNNING
        save_ledger(cfg, led)
    t0 = time.time()
    r = schedule(cfg, led, [(0, 0)], log)
    if r["failed"]:
        raise SystemExit(f"first fold failed: {r['failed']}")
    fd = C.fold_dir(cfg, tr["teacher_id"], 0)
    te, fe, st = (C.jread(fd / "teacher.json"), C.jread(fd / "features" / "selected_features.json"),
                  C.jread(fd / "student" / "result.json"))
    out = {"t": C.now(), "trial": tr["name"], "teacher_id": tr["teacher_id"], "fold": 0,
           "wall_s_this_session": time.time() - t0,
           "solve_s": te["timing"]["solve_wall_s"], "soft_labels_s": te["timing"]["labels_wall_s"],
           "feature_selection_wall_s": fe["timing"]["sequence_wall_s"],
           "column_generation_cpu_s": fe["timing"]["generation_cpu_s_sum"],
           "v5_evaluation_cpu_s": fe["timing"]["evaluation_cpu_s_sum"],
           "v5_stage_prepare_s": fe["timing"]["stage_prepare_s_sum"],
           "gru_train_s": st["timing"]["train_s"], "gru_predict_s": st["timing"]["predict_s"],
           "replay_s": st["timing"]["replay_s"], "student_inputs_s": st["timing"]["inputs_s"] +
           st["timing"]["preprocessing_s"],
           "peak_rss_gib": {"teacher": te["peak_rss_gib"], "features": fe["peak_rss_gib"],
                            "student": st["peak_rss_gib"]}, "peak_vram_gb": st["model"]["peak_vram_gb"],
           "training_rows": st["rows"]["training_rows"], "n_columns": fe["n_columns"],
           "execution": cfg["execution"]}
    C.jwrite(out, C.run_dir(cfg) / "first_fold.json")
    # A projection, not a substitute for any of the remaining 71 measured folds.
    left = int(cfg["budget"]["full_evaluations"]) * int(cfg["calendar"]["n_folds"]) - 1
    scale = np.mean([f["train_minutes_after_warmup"] for f in plan["calendar"]]) / out["training_rows"]
    per_teacher = out["solve_s"] + out["soft_labels_s"]
    per_features = out["feature_selection_wall_s"] / max(1, int(cfg["execution"]["feature_processes"]))
    per_gpu = (out["gru_train_s"] * scale + out["gru_predict_s"] + out["replay_s"])
    eta = {"remaining_folds": left, "hours_pipeline_projection": left * max(per_teacher, per_features, per_gpu) / 3600,
           "hours_serial_projection": left * (per_teacher + out["feature_selection_wall_s"] + per_gpu) / 3600,
           "assumptions": "First-fold timings; GRU scales with mean training rows; teacher solve and feature widths "
                          "can differ greatly across proposals. Pipeline overlap assumes resource availability. "
                          "These are estimates, not measured completion times."}
    C.jwrite(eta, C.run_dir(cfg) / "eta.json")
    log("ETA projection: " + json.dumps(eta))
    log("first fold measured: " + json.dumps({k: (round(v, 1) if isinstance(v, float) else v)
                                              for k, v in out.items() if k.endswith("_s")}))
    return out


# ------------------------------------------------------------------------------------------------ checks
def cheap_objective(p: dict) -> tuple[float, float]:
    """Controlled cheap objective of the technical test (never a market result)."""
    import math
    f = 200.0 if p["f_mode"] == S.UNLIMITED else p["f"]
    x = math.log(f) - 0.002 * p["h_min"]
    y = -abs(math.log(p["tau"]) - math.log(0.001)) - 0.01 * abs(p["W"] - 20) - 0.1 * abs(math.log(f) - 1.0)
    return float(x), float(y)


def run_checks(cfg, log=C.log) -> dict:
    """Checks that need no market result (see module doc). Written to <run>/checks.json."""
    start = S.lhs_plan(cfg)
    out = {"t": C.now(), "start_plan_coverage": S.lhs_coverage(cfg, start),
           "start_plan_reproducible": [S.record(a) for a in start] == [S.record(b) for b in S.lhs_plan(cfg)]}
    ids = [S.teacher_id(p) for p in start]
    reg_ids = None
    try:
        from ..target_eng import soft_targets as stg
        reg = stg.load_registry()
        reg_ids = {e["soft_teacher_id"] for e in reg.get("entries", reg.get("teachers", []))}
    except Exception as e:                                    # registry unavailable: the path must work anyway
        out["registry_note"] = f"216 registry not read ({type(e).__name__})"
    out["teacher_ids_outside_216_registry"] = None if reg_ids is None else not (set(ids) & reg_ids)
    # TPE phase on the cheap objective: the ninth proposal depends on the returned values; start-up does not
    vals = [cheap_objective(p) for p in start]
    tl = [{"params": p, "X": v[0], "Y": v[1]} for p, v in zip(start, vals)]
    tl2 = [{"params": p, "X": -v[0], "Y": -v[1]} for p, v in zip(start, vals)]
    spy, spy7 = {}, {}
    p9, p9b, p9c = S.propose(cfg, tl, 8, spy), S.propose(cfg, tl2, 8), S.propose(cfg, tl, 8)
    p8, p8b = S.propose(cfg, tl[:7], 7, spy7), S.propose(cfg, tl2[:7], 7)
    out["tpe_phase"] = {"ninth_is_model_based": bool(spy["model_based"]), "random_calls": spy["random_calls"],
                        "ninth_depends_on_values": S.record(p9) != S.record(p9b),
                        "ninth_reproducible": S.record(p9) == S.record(p9c),
                        "below_threshold_is_random": not spy7["model_based"],
                        "below_threshold_independent_of_values": S.record(p8) == S.record(p8b),
                        "optuna": spy["optuna"]}
    # continuation cycle on the cheap objective: ask -> (interrupt) -> tell, twelve trials, twice
    def cycle(interrupt_every):
        led = {"trials": [new_trial(i, p, "lhs") for i, p in enumerate(start)]}
        for t in led["trials"]:
            t["X"], t["Y"] = cheap_objective(S.from_record(t["params"]))
            t["state"] = COMPLETE
        seq = []
        while len(led["trials"]) < 12:
            n = len(led["trials"])
            p = S.propose(cfg, told(led), n)
            tr = new_trial(n, p, "tpe")
            led["trials"].append(tr)
            if interrupt_every and n % interrupt_every == 0:          # restart between proposal and result
                led = json.loads(json.dumps(led))
                tr = led["trials"][-1]
                assert S.record(S.from_record(tr["params"])) == tr["params"]
            tr["X"], tr["Y"] = cheap_objective(S.from_record(tr["params"]))
            tr["state"] = COMPLETE
            seq.append(tr["params"])
        return seq
    a, b = cycle(0), cycle(1)
    out["continuation_cycle"] = {"trials": 12, "same_proposals_after_restarts": a == b,
                                 "distinct_proposals": len({json.dumps(x, sort_keys=True) for x in a}) == len(a)}
    out["unlimited_and_aliases"] = {
        "unlimited_has_no_numeric_f": all(S.record(p)["f"] is None for p in start if p["f_mode"] == S.UNLIMITED),
        "h_min_single_representation": min(p["h_min"] for p in start) >= 1 and cfg["space"]["h_min"]["lo"] == 1,
        "hex_round_trip": all(S.record(S.from_record(S.record(p))) == S.record(p) for p in start + [p9, p8])}
    out["ok"] = bool(out["start_plan_coverage"]["ok"] and out["start_plan_reproducible"] and
                     out["teacher_ids_outside_216_registry"] in (True, None) and
                     all(v for k, v in out["tpe_phase"].items() if isinstance(v, bool)) and
                     all(out["continuation_cycle"][k] for k in ("same_proposals_after_restarts",
                                                                "distinct_proposals")) and
                     all(out["unlimited_and_aliases"].values()))
    C.jwrite(out, C.run_dir(cfg) / "checks.json")
    log(f"checks ok = {out['ok']}: {json.dumps(out['tpe_phase'])}")
    return out


def check_fold(cfg, number: int, k: int) -> dict:
    from . import market as EX
    from . import student as ST
    _, led = require_plan(cfg)
    tr = led["trials"][number]
    grid = EX.DevGrid(C.expanding_config(cfg))
    return ST.recompute_accounts(cfg, grid, S.from_record(tr["params"]), tr["teacher_id"], C.folds(cfg)[k])


def selection(cfg, led: dict) -> dict:
    """Pareto front and the frozen knee rule of pareto.py on the told, evaluated trials (ids = trial names)."""
    from .. import pareto
    tr = [t for t in led["trials"] if t["state"] == COMPLETE and not t.get("reused_from")]
    ids = [t["name"] for t in tr]
    X, Y = np.array([t["X"] for t in tr]), np.array([t["Y"] for t in tr])
    sel = pareto.select(ids, X, Y)
    return {"ids": ids, "X": X.tolist(), "Y": Y.tolist(), **sel, "all_Y_negative": bool((Y < 0).all()),
            "flat": {"X": 0.0, "Y": 0.0}, "n": len(ids)}


def check_winner(cfg, log=C.log) -> dict:
    from . import market as EX
    from . import student as ST
    _, led = require_plan(cfg)
    sel = selection(cfg, led)
    tr = next(t for t in led["trials"] if t["name"] == sel["selected"])
    grid = EX.DevGrid(C.expanding_config(cfg))
    p = S.from_record(tr["params"])
    rows = [ST.recompute_accounts(cfg, grid, p, tr["teacher_id"], f) for f in C.folds(cfg)]
    X = float(np.mean([r["oracle_log_ratio"] for r in rows]))
    Y = float(np.mean([r["student_log_ratio"] for r in rows]))
    out = {"t": C.now(), "selection": sel, "selected": tr["name"], "teacher_id": tr["teacher_id"],
           "params": tr["params"], "folds": rows, "X_recomputed": X, "Y_recomputed": Y,
           "X_equal": X == tr["X"], "Y_equal": Y == tr["Y"],
           "all_folds_equal": all(r["student_equal"] and r["oracle_equal"] for r in rows)}
    C.jwrite(out, C.run_dir(cfg) / "winner_check.json")
    log(f"winner {tr['name']}: X {X:.5f} (stored {tr['X']:.5f}), Y {Y:.5f} (stored {tr['Y']:.5f}); replays equal "
        f"{out['all_folds_equal']}")
    return out


# ------------------------------------------------------------------------------------------------ status / CLI
def status(cfg) -> dict:
    led = load_ledger(cfg)
    out = {"protocol_version": cfg["protocol_version"], "run_dir": C.rel(C.run_dir(cfg)),
           "plan": (C.run_dir(cfg) / "plan.json").exists()}
    if led is None:
        return out
    nf = int(cfg["calendar"]["n_folds"])
    out.update(authorised=authorised(led), evaluated=n_evaluated(led), trials=[])
    for t in led["trials"]:
        st = [unit_stage(cfg, t["teacher_id"], k) for k in range(nf)]
        out["trials"].append({"name": t["name"], "state": t["state"], "origin": t["origin"], "params": t["params"],
                              "X": t["X"], "Y": t["Y"], "folds_done": sum(s is None for s in st),
                              "next_stage": {s: st.count(s) for s in ("teacher", "features", "student") if s in st}})
    s = C.jread(C.run_dir(cfg) / "status.json")
    if s:
        out["coordinator"] = s
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("plan", "checks", "first-fold", "run", "check-winner", "report"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--continue", dest="cont", type=int, default=0, metavar="N")
    ap.add_argument("--fold", nargs=2, type=int, metavar=("TRIAL", "FOLD"))
    ap.add_argument("--worker", default=None)
    ap.add_argument("--units", default=None)
    a = ap.parse_args(argv)
    cfg = C.load_config()
    if a.worker:
        units = [tuple(int(x) for x in u.split(":")) for u in a.units.split(",")]
        with ExitStack() as locks:
            for n, k in sorted(units):
                locks.enter_context(C.file_lock(C.run_dir(cfg) / "locks" / f"{a.worker}_{n}_{k}.lock", wait=True))
            rc = run_worker(cfg, a.worker, units)
        C.exit_worker(rc)
    if not any((a.plan, a.checks, a.first_fold, a.run, a.check_winner, a.report, a.cont, a.fold)):
        print(json.dumps(status(cfg), indent=1))
        return 0
    with C.coordinator_lock(cfg):
        return dispatch(cfg, a)


def dispatch(cfg, a) -> int:
    C.high_qos()
    if a.plan:
        make_plan(cfg)
    if a.checks:
        if not run_checks(cfg)["ok"]:
            return 2
    if a.first_fold:
        first_fold(cfg)
    if a.cont:
        _, led = require_plan(cfg)
        if a.cont < 1:
            raise SystemExit("--continue needs a positive number of full evaluations")
        led["budget"]["grants"].append({"t": C.now(), "n": int(a.cont), "reason": "explicit additional budget "
                                        "(--continue)"})
        save_ledger(cfg, led)
        C.log(f"budget raised to {authorised(led)} full evaluations")
    rc = 0
    if a.run or a.cont:
        rc = run(cfg)
        if rc:
            from .report import build
            build(cfg)
            return rc
    if a.fold:
        print(json.dumps(check_fold(cfg, a.fold[0], a.fold[1]), indent=1))
    if a.check_winner:
        check = check_winner(cfg)
        if not (check["X_equal"] and check["Y_equal"] and check["all_folds_equal"]):
            return 2
    if a.report:
        from .report import build
        build(cfg)
    return rc


if __name__ == "__main__":
    sys.exit(main())
