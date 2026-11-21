"""Trilevel coordinator maximising only the final Student's after-cost log equity ratio."""
from __future__ import annotations

import argparse
import math
import subprocess

from . import common as C, meta, run as R, space as S

OBJECTIVE = "student_log_equity_ratio"


def objective_value(trial):
    return trial.get("objective_Y", trial["Y"])


def history(ledger):
    return [{"params": S.from_record(t["params"]), "Y": objective_value(t)}
            for t in ledger["trials"] if t["state"] == R.COMPLETE]


def observation(cfg, item):
    from optuna.trial import create_trial

    params = S._optuna_params(item["params"])
    distributions = S.distributions(cfg)
    y = item["Y"]
    if not math.isfinite(y) and not (y == -math.inf and cfg["sampler"].get("allow_nonpositive_equity")):
        raise ValueError("non-finite Student result")
    return create_trial(value=float(y), params=params,
                        distributions={k: distributions[k] for k in params})


def propose(cfg, measurements, number, *, exclude=frozenset()):
    import optuna

    if number != len(measurements) or number < cfg["sampler"]["n_startup_trials"]:
        raise ValueError("TPE requires the complete prefix after startup")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=S.make_sampler(cfg, number))
    for item in measurements:
        study.add_trial(observation(cfg, item))
    for _ in range(100):
        trial = study.ask()
        params = S.suggest(cfg, trial)
        if S.teacher_id(params) not in exclude:
            return params
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
    raise RuntimeError("TPE could not propose a distinct Oracle configuration")


def next_trial(cfg, ledger, *, exclude=frozenset()):
    import optuna

    trials = ledger["trials"]
    n = len(trials)
    p = propose(cfg, history(ledger), n, exclude=exclude)
    info = {"objective": OBJECTIVE, "optuna": optuna.__version__, "sampler_seed": S.sampler_seed(cfg, n), "n_told": n}
    if "objective_policy" in ledger:
        info["objective_policy"] = ledger["objective_policy"]
    return R.new_trial(n, p, "tpe", {"sampler": info})


def migrate(cfg, ledger):
    """Replace only an unstarted legacy TPE proposal. One atomic commit includes its archived record."""
    existing = ledger.get("objective")
    if existing == OBJECTIVE:
        return
    if existing is not None:
        raise ValueError(f"unrecognised ledger objective: {existing}")
    trials = ledger["trials"]
    if any(t["number"] != i for i, t in enumerate(trials)):
        raise ValueError("trial numbers are not in ledger order")
    old = None
    if trials and trials[-1]["origin"] == "tpe" and trials[-1]["state"] == R.PENDING:
        old = trials[-1]
        if old["X"] is not None or old["Y"] is not None:
            raise ValueError("pending proposal already has results")
    prefix = trials[:-1] if old else trials
    if any(t["origin"] == "tpe" and t["state"] != R.COMPLETE for t in prefix):
        raise ValueError("cannot replace a TPE proposal with work in progress")
    updated = dict(ledger, trials=list(prefix), objective=OBJECTIVE,
                   objective_change={"at": C.now(), "completed_at_change": R.n_evaluated(ledger),
                                     "superseded_pending": old})
    if prefix and all(t["state"] == R.COMPLETE for t in prefix):
        updated["trials"].append(next_trial(cfg, updated))
    R.save_ledger(cfg, updated)
    ledger.update(updated)


def mirror(cfg, ledger, *, db=None):
    """Rebuild the Optuna database from the authoritative ledger after an interrupted write."""
    import optuna

    db = C.run_dir(cfg) / "student_objective.db" if db is None else db
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    storage = optuna.storages.RDBStorage(f"sqlite:///{db.as_posix()}")
    try:
        study = optuna.create_study(direction="maximize", storage=storage,
                                    study_name=OBJECTIVE, load_if_exists=True)
        if [d.name for d in study.directions] != ["MAXIMIZE"]:
            raise RuntimeError("incompatible student study")
        records = history(ledger)
        stored = study.get_trials(deepcopy=False)
        if len(stored) > len(records):
            raise RuntimeError("student database ahead of ledger")
        for i, item in enumerate(records):
            row = observation(cfg, item)
            if i >= len(stored):
                study.add_trial(row)
            elif (stored[i].value != row.value or stored[i].params != row.params
                  or stored[i].distributions != row.distributions):
                raise RuntimeError(f"student database differs at observation {i}")
    finally:
        storage.remove_session()
        storage.engine.dispose()


def publish(cfg, ledger):
    """Derived outputs can be rebuilt on resume after any interrupted write."""
    mirror(cfg, ledger)
    rd = C.run_dir(cfg)
    complete = [t for t in ledger["trials"] if t["state"] == R.COMPLETE]
    best = max(complete, key=lambda t: t["Y"], default=None)
    C.jwrite({"objective": OBJECTIVE, "selected": best["name"] if best else None,
              "Y": best["Y"] if best else None, "n_complete": len(complete)}, rd / "student_selection.json")
    # Preserve recorded feature/weight information for all measured trials when switching objectives.
    path = rd / "configurations.json"
    registry = C.jread(path)
    if registry is None:
        plan = C.jread(rd / "plan.json")
        meta.write_registry(cfg, ledger, plan["refit_and_replay"]["fold"])
        registry = C.jread(path)
    by_trial = {(r["name"], r["teacher_id"]): r for r in registry["trials"]}
    rows = []
    for t in ledger["trials"]:
        row = dict(by_trial.get((t["name"], t["teacher_id"]), {}))
        row.update({k: t[k] for k in ("name", "teacher_id", "params", "state", "X", "Y")})
        row.setdefault("base", cfg["features"]["base"])
        rows.append(row)
    C.jwrite(dict(registry, objective=OBJECTIVE, trials=rows), path)


def evaluate(cfg, grid, data, ledger, t, inner, outer):
    from . import student as ST

    t["state"] = R.RUNNING
    R.save_ledger(cfg, ledger)
    meta.prepare(cfg, grid, data, t, outer)
    meta.write_registry(cfg, ledger, outer["fold"])
    meta.prepare_calibration(cfg, grid, t, inner)
    subprocess.run([str(C.ROOT / cfg["execution"]["python"]["gpu"]), "-u", "-m", meta.MODULE,
                    "--student", str(t["number"])], cwd=C.ROOT, env=R.worker_env(cfg, "student"), check=True)
    res = ST.load_result(cfg, t["teacher_id"], outer["fold"])
    check = ST.recompute_accounts(cfg, grid, S.from_record(t["params"]), t["teacher_id"], outer)
    if not check["oracle_equal"] or not check["student_equal"]:
        raise RuntimeError("saved final predictions failed replay")
    t.update(state=R.COMPLETE, X=res["oracle"]["log_equity_ratio"], Y=res["student"]["log_equity_ratio"],
             told_at=C.now())
    R.save_ledger(cfg, ledger)
    meta.write_registry(cfg, ledger, outer["fold"])


def run(cfg, additional=0, total_evaluations=None):
    inner, outer = meta.calendar(C.folds(cfg))
    ledger = meta.plan(cfg, inner, outer)
    if total_evaluations is not None:
        meta.authorise_total(cfg, ledger, total_evaluations)
    migrate(cfg, ledger)
    if additional:
        ledger["budget"]["grants"].append({"n": additional, "t": C.now(), "reason": "explicit continuation"})
        R.save_ledger(cfg, ledger)
    grid = data = None
    while True:
        waiting = next((t for t in ledger["trials"] if t["state"] != R.COMPLETE), None)
        if waiting is None:
            waiting = next_trial(cfg, ledger)
            ledger["trials"].append(waiting)
            R.save_ledger(cfg, ledger)
        if R.n_evaluated(ledger) >= R.authorised(ledger):
            break
        same = next((t for t in ledger["trials"] if t["state"] == R.COMPLETE and
                     t["teacher_id"] == waiting["teacher_id"]), None)
        if same is not None:
            waiting.update(state=R.COMPLETE, X=same["X"], Y=same["Y"], reused_from=same["name"], told_at=C.now())
            R.save_ledger(cfg, ledger)
            continue
        if grid is None:
            from . import features as F, market as M
            grid, data = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg)
        evaluate(cfg, grid, data, ledger, waiting, inner, outer)
    publish(cfg, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--migrate", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--continue", type=int, dest="additional")
    parser.add_argument("--total-evaluations", type=int,
                        help="explicit total authorised budget, persisted across restarts (requires --run)")
    args = parser.parse_args()
    if args.total_evaluations is not None and not args.run:
        parser.error("--total-evaluations requires --run")
    if args.additional is not None and args.additional < 1:
        parser.error("--continue requires a positive number of additional evaluations")
    cfg = meta.config()
    with C.coordinator_lock(cfg):
        if args.migrate:
            ledger = R.load_ledger(cfg)
            if ledger is None:
                parser.error("no existing study to migrate")
            migrate(cfg, ledger)
            publish(cfg, ledger)
        else:
            run(cfg, args.additional, args.total_evaluations)
            ledger = R.load_ledger(cfg)
        from .study_status import status_lines
        for line in status_lines(ledger, cfg["replay"]["equity0"]):
            print(line)


if __name__ == "__main__":
    main()
