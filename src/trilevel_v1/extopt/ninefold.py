"""Isolated nine-fold Student objective. Ledger is authoritative; Optuna is a mirror.

--plan freezes pilot parameters, random proposals, budgets, calendar and engines.
--run resumes only this study. --continue N explicitly grants N more evaluations.
"""
from __future__ import annotations

import argparse
import math
import platform
import subprocess
import time
from pathlib import Path

from . import common as C, meta, run as R, space as S, student_objective as SO
from .generator_budget import WEIGHTS, allocate

PROTOCOL = "trilevel_ninefold_student_v3"
OBJECTIVE = "student_mean_ninefold_log_equity_ratio"
CONFIG = C.ROOT / "configs/trilevel_ninefold_v3.json"
MODULE = "trilevel_v1.extopt.ninefold"


def config():
    own = C.jread(CONFIG)
    cfg = meta.config()
    cfg.update(protocol_version=PROTOCOL, run=own["run"], seed=own["seed"], ninefold=own)
    cfg["features"].pop("budget_per_study")
    cfg["features"]["generator_budget_per_generation"] = own["generator_budget_per_generation"]
    cfg["sampler"].update(n_startup_trials=0, kind="single-objective TPE, no random startup")
    cfg["startup"] = own["startup"]
    cfg["budget"] = {"full_evaluations": own["startup"]["full_evaluations"]}
    ov = C.jread(C.run_dir(cfg) / "execution.json")
    if ov:
        if set(ov) - set(cfg["execution"]):
            raise ValueError("unknown execution override")
        cfg["execution"].update(ov)
    return cfg


def ranking(trials):
    complete = [t for t in trials if t["state"] == R.COMPLETE]
    if any(t["Y"] is None or math.isnan(t["Y"]) or t["Y"] == math.inf for t in complete):
        raise ValueError("invalid completed Student objective")
    return sorted(complete, key=lambda t: (-t["Y"], t["number"]))


def pilot_top(ledger):
    out, seen = [], set()
    for t in ranking(ledger["trials"]):
        p = S.from_record(t["params"])
        identity = S.teacher_id(p)
        if identity not in seen:
            out.append(t)
            seen.add(identity)
        if len(out) == 5:
            return out
    raise ValueError("pilot needs five completed unique configurations")


def freeze_pilot(cfg):
    rd = C.run_dir(cfg)
    path = rd / "source_pilot.json"
    saved = C.jread(path)
    if saved:
        return saved
    source = C.ROOT / cfg["ninefold"]["source_pilot"]
    # Refuse a snapshot while any coordinator owns the source ledger.
    with C.file_lock(source / "coordinator.lock"):
        ledger = C.jread(source / "trials.json")
        if ledger["objective"] != SO.OBJECTIVE:
            raise ValueError("source pilot is not ranked by its active Student objective")
        if R.n_evaluated(ledger) != cfg["ninefold"]["source_completed_trials"]:
            raise ValueError("source completion count differs from the user's snapshot decision")
        selected = pilot_top(ledger)
        saved = {"source": C.rel(source), "ledger_sha256": C.sha_file(source / "trials.json"),
                 "plan_sha256": C.sha_file(source / "plan.json"), "ledger": ledger,
                 "ranking": [{"name": t["name"], "number": t["number"], "Y": t["Y"], "params": t["params"]}
                             for t in ranking(ledger["trials"])],
                 "selected": [{"name": t["name"], "number": t["number"], "params": t["params"],
                               "teacher_id": t["teacher_id"], "origin": t["origin"]} for t in selected],
                 "decision": cfg["ninefold"]["source_decision"], "frozen_at": C.now()}
        C.jwrite(saved, path)
    return saved


def random_start(cfg, selected):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=cfg["seed"]))
    seen = {S.teacher_id(S.from_record(t["params"])) for t in selected}
    out = []
    for _ in range(10000):
        tr = study.ask()
        p = S.suggest(cfg, tr)
        study.tell(tr, state=optuna.trial.TrialState.FAIL)
        key = S.teacher_id(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(S.record(p))
        if len(out) == 5:
            return out
    raise RuntimeError("random proposals exhausted without five unique configurations")


def engine_files():
    files = set(C.HERE.glob("*.py"))
    for directory in (C.ROOT / "src/trilevel_v1/students/market_only", C.ROOT / "src/trilevel_v1/students/neural"):
        files.update(directory.glob("*.py"))
    return {C.rel(p): C.sha_file(p) for p in sorted(files)}


def plan(cfg):
    import optuna
    from . import features as F, market as M, teacher as T
    from ..featgen import select5
    from ..target_eng import run as TE
    rd = C.run_dir(cfg)
    old = C.jread(rd / "plan.json")
    config_files = [CONFIG, meta.CONFIG, C.ROOT / cfg["calendar"]["expanding_config"],
                    C.ROOT / cfg["features"]["v5_config"], C.ROOT / "configs/feature_generators.json",
                    C.ROOT / "configs/target_engineering_soft_position_v1.json",
                    C.ROOT / cfg["student"]["recipe_copy"]]
    fixed = {"protocol": PROTOCOL, "configs": {C.rel(p): C.sha_file(p) for p in config_files},
             "engines": engine_files(), "selector": select5.module_hash(),
             "target_engine": TE.code_key(TE.CODE_FILES_JOINT), "optuna": optuna.__version__,
             "python": platform.python_version(), "generator_weights": WEIGHTS,
             "generator_allocations": allocate(cfg["features"]["generator_budget_per_generation"]),
             "generator_budget_per_generation": cfg["features"]["generator_budget_per_generation"],
             "generations": 2, "seed": cfg["seed"], "objective": OBJECTIVE,
             "student_cv": meta.calendar(C.folds(cfg))[0], "selection_horizon": meta.calendar(C.folds(cfg))[1],
             "stopping": C.expanding_config(cfg)["early_stopping"], "equity0": cfg["replay"]["equity0"],
             "validation_reuse": cfg["ninefold"]["validation_reuse"], "refit": False,
             "startup": cfg["startup"], "further_tpe_evaluations": None}
    if list(F.v5_config(cfg)["flow"]["order"]) != list(WEIGHTS):
        raise RuntimeError("generator order differs from allocation order")
    if old:
        if old["fixed"] != fixed or old["source_snapshot_sha256"] != C.sha_file(rd / "source_pilot.json"):
            raise RuntimeError("frozen nine-fold plan differs; refuse to mix engines/configs/source")
    else:
        source = freeze_pilot(cfg)
        random = random_start(cfg, source["selected"])
        grid, data = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg)
        old = {"fixed": fixed, "created_at": C.now(), "git": C.git(),
               "source_snapshot_sha256": C.sha_file(rd / "source_pilot.json"),
               "source_selected": source["selected"], "random": random,
               "data": {"features": data.data_key, "reference": T.ref_key(grid)},
               "cache_keys": {"references": "range, K/unlimited, h_min, teacher code, data hash, mtm_v2",
                              "targets": "full teacher manifest key incl tau/W and source path SHA",
                              "features": "prefix data + labels + complete v5 config (allocated budgets) + selector",
                              "models": "protocol, feature set, fold, target key, preprocessing, validation path, recipe"}}
        C.jwrite(old, rd / "plan.json")
    ledger = R.load_ledger(cfg)
    if ledger is None:
        trials = [R.new_trial(i, S.from_record(t["params"]), "pilot_recomputed", {"source": t})
                  for i, t in enumerate(old["source_selected"])]
        trials += [R.new_trial(i + 5, S.from_record(p), "random") for i, p in enumerate(old["random"])]
        ledger = {"protocol_version": PROTOCOL, "objective": OBJECTIVE, "trials": trials,
                  "budget": {"grants": [{"n": 10, "reason": "approved five pilot recomputations + five random"}]}}
        R.save_ledger(cfg, ledger)
    if ledger["protocol_version"] != PROTOCOL or ledger["objective"] != OBJECTIVE:
        raise RuntimeError("foreign ledger")
    initial = [t["params"] for t in old["source_selected"]] + old["random"]
    if ([t["params"] for t in ledger["trials"][:10]] != initial or
            [t["number"] for t in ledger["trials"]] != list(range(len(ledger["trials"])))):
        raise RuntimeError("ledger proposals differ from frozen startup/order")
    return old, ledger


def aggregate(results, folds, epoch, feature_key, equity0=10000.0):
    from . import student as ST
    if len(results) != 9 or len(folds) != 9 or any(r is None or not r.get("complete") for r in results):
        raise ValueError("all nine complete folds are required")
    logs, ends, pnl = [], [], []
    for r, f in zip(results, folds):
        if (r["fold"] != f["fold"] or r["valid_utc"] != f["valid_utc"] or
                r["train_utc"] != f["train_utc"] or r["model"]["epochs"] != epoch or
                r["features"]["unit_key"] != feature_key or r["equity0"] != equity0 or
                r["terminal"] != "mtm_v2" or not r["student"]["checks_ok"]):
            raise ValueError("fold identity/common epoch/account contract differs")
        a = ST.account(r["student"], r["equity0"])
        if a["log_equity_ratio"] != r["student"]["log_equity_ratio"]:
            raise ValueError("stored fold score differs from terminal equity")
        logs.append(a["log_equity_ratio"])
        ends.append(r["student"]["equity_final"])
        pnl.append(r["student"]["pnl_usdc"])
    y = sum(logs) / 9
    return {"Y": y, "geometric_return": math.expm1(y), "fold_log_returns": logs, "fold_equity_final": ends,
            "fold_returns": [e / equity0 - 1 for e in ends], "worst_fold": folds[logs.index(min(logs))]["fold"],
            "positive_folds": sum(g > 0 for g in logs), "sum_pnl_nine_separate_accounts_usdc": sum(pnl),
            "selected_epochs": epoch}


def history(ledger):
    return [{"params": S.from_record(t["params"]), "Y": t["Y"]}
            for t in ledger["trials"] if t["state"] == R.COMPLETE]


def observation(cfg, item):
    from optuna.trial import create_trial
    y = float(item["Y"])
    if math.isnan(y) or y == math.inf:
        raise ValueError("invalid Student observation")
    params = S._optuna_params(item["params"])
    d = S.distributions(cfg)
    return create_trial(value=y, params=params, distributions={k: d[k] for k in params})


def next_trial(cfg, ledger):
    import optuna
    observations = history(ledger)
    n = len(ledger["trials"])
    if n != len(observations) or n < 10:
        raise ValueError("TPE requires a complete prefix including ten fresh observations")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=S.make_sampler(cfg, n))
    for row in observations:
        study.add_trial(observation(cfg, row))
    random_calls = []
    rnd = study.sampler._random_sampler
    original = rnd.sample_independent

    def spy(*a, **kw):
        random_calls.append(1)
        return original(*a, **kw)
    rnd.sample_independent = spy
    p = S.suggest(cfg, study.ask())
    if random_calls:
        raise RuntimeError("unexpected outer random startup")
    return R.new_trial(n, p, "TPE", {"sampler": {"objective": OBJECTIVE, "n_told": n,
                          "sampler_seed": S.sampler_seed(cfg, n), "random_calls": 0, "optuna": optuna.__version__}})


def publish(cfg, ledger):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    rd = C.run_dir(cfg)
    storage = optuna.storages.RDBStorage(f"sqlite:///{(rd / 'optuna.db').as_posix()}")
    try:
        study = optuna.create_study(direction="maximize", storage=storage, study_name=OBJECTIVE, load_if_exists=True)
        stored = study.get_trials(deepcopy=False)
        records = history(ledger)
        if len(stored) > len(records):
            raise RuntimeError("Optuna ahead of authoritative ledger")
        for i, row in enumerate(records):
            obs = observation(cfg, row)
            if i >= len(stored):
                study.add_trial(obs)
            elif (stored[i].value != obs.value or stored[i].params != obs.params or
                  stored[i].distributions != obs.distributions):
                raise RuntimeError("Optuna differs from authoritative ledger")
    finally:
        storage.remove_session()
        storage.engine.dispose()
    ranked = ranking(ledger["trials"])
    C.jwrite({"objective": OBJECTIVE, "ranking": [{k: t[k] for k in
                ("number", "name", "params", "Y", "origin", "summary")} for t in ranked],
              "stage_complete": R.n_evaluated(ledger) >= 10, "search_complete": False}, rd / "student_selection.json")


def evaluate(cfg, grid, data, ledger, t, inner, outer):
    from . import features as F, student as ST
    t.update(state=R.RUNNING)
    R.save_ledger(cfg, ledger)
    meta.prepare(cfg, grid, data, t, outer)
    meta.prepare_calibration(cfg, grid, t, inner)
    subprocess.run([str(C.ROOT / cfg["execution"]["python"]["gpu"]), "-u", "-m", MODULE,
                    "--student", str(t["number"])], cwd=C.ROOT, env=R.worker_env(cfg, "student"), check=True)
    tid = t["teacher_id"]
    es = C.jread(C.trial_dir(cfg, tid) / "early_stopping.json")
    sel = F.load_selected(cfg, tid, outer["fold"])
    results = [ST.load_result(cfg, tid, f["fold"]) for f in inner]
    summary = aggregate(results, inner, es["selected_epochs"], sel["unit_key"])
    for f in inner:
        check = ST.recompute_accounts(cfg, grid, S.from_record(t["params"]), tid, f)
        if not check["oracle_equal"] or not check["student_equal"]:
            raise RuntimeError("saved prediction failed independent replay")
    C.jwrite(dict(summary, complete=True, replay_verified=True), C.trial_dir(cfg, tid) / "aggregate.json")
    t.update(state=R.COMPLETE, Y=summary["Y"], summary=summary, told_at=C.now())
    R.save_ledger(cfg, ledger)


def run(cfg, additional=0):
    from . import features as F, market as M, teacher as T
    p, ledger = plan(cfg)
    if additional:
        ledger["budget"]["grants"].append({"n": additional, "t": C.now(), "reason": "explicit continuation"})
        R.save_ledger(cfg, ledger)
    inner, outer = p["fixed"]["student_cv"], p["fixed"]["selection_horizon"]
    grid = data = None
    while True:
        waiting = next((t for t in ledger["trials"] if t["state"] != R.COMPLETE), None)
        if waiting is None:
            waiting = next_trial(cfg, ledger)
            ledger["trials"].append(waiting)
            R.save_ledger(cfg, ledger)
        publish(cfg, ledger)
        if R.n_evaluated(ledger) >= R.authorised(ledger):
            break
        if grid is None:
            grid, data = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg)
            if {"features": data.data_key, "reference": T.ref_key(grid)} != p["data"]:
                raise RuntimeError("market data differs from frozen plan")
        started = time.perf_counter()
        evaluate(cfg, grid, data, ledger, waiting, inner, outer)
        waiting["wall_s_this_session"] = time.perf_counter() - started
        R.save_ledger(cfg, ledger)
    status(cfg, ledger)


def status(cfg, ledger=None):
    from . import features as F
    ledger = ledger or R.load_ledger(cfg)
    if ledger is None:
        print("Nowe study nie ma jeszcze planu.")
        return
    print(f"Wykonane/przyznane pełne triale: {R.n_evaluated(ledger)}/{R.authorised(ledger)}")
    budget = allocate(cfg["features"]["generator_budget_per_generation"])
    for t in ledger["trials"]:
        s = t.get("summary")
        print(f"{t['name']} {t['state']} {t['origin']}: {t['params']}")
        if s:
            print(f"  Wspólna epoka {s['selected_epochs']}; geometryczny średni zwrot: {s['geometric_return']:+.4%}; "
                  f"najgorszy fold: {s['worst_fold']}; dodatnie: {s['positive_folds']}/9")
            print(f"  Zwroty foldów: {s['fold_returns']}")
        out = F.feat_dir(cfg, t["teacher_id"], 9)
        done = 0
        for generation in (1, 2):
            progress = []
            for name, limit in budget.items():
                rec = C.jread(out / "studies" / f"g{generation}_{name}.json") or {}
                count = sum(e.get("score") is not None for e in rec.get("evals", {}).values())
                done += count
                progress.append(f"{name} {count}/{limit}")
            if any((out / "studies").glob(f"g{generation}_*.json")):
                print(f"  Generacja {generation}: " + ", ".join(progress))
        print(f"  Budżet generatorów: {done}/{2 * sum(budget.values())}")
    print("Strojenie na developmencie: wspólne walidacje ES i celu ekonomicznego. "
          "Geometryczny średni zwrot dziewięciu osobnych rachunków; wyszukiwanie pozostaje otwarte.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--plan", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--continue", type=int, dest="additional")
    actions.add_argument("--student", type=int)
    args = parser.parse_args()
    if args.additional is not None and args.additional <= 0:
        parser.error("--continue requires a positive additional budget")
    cfg = config()
    if args.status:
        status(cfg)
        return
    if args.student is not None:
        from .ninefold_student import train
        p = C.jread(C.run_dir(cfg) / "plan.json")
        t = R.load_ledger(cfg)["trials"][args.student]
        with C.file_lock(C.trial_dir(cfg, t["teacher_id"]) / "student.lock", wait=True):
            train(cfg, t, p["fixed"]["student_cv"], p["fixed"]["selection_horizon"])
        C.exit_worker()
    with C.coordinator_lock(cfg):
        if args.plan:
            plan(cfg)
        else:
            C.high_qos()
            started, at = time.perf_counter(), C.now()
            session = {"started_at": at, "git": C.git(), "execution": cfg["execution"]}
            C.jwrite({"phase": "running", "t": at}, C.run_dir(cfg) / "status.json")
            try:
                run(cfg, args.additional or 0)
                session["status"] = "budget_exhausted"
            except BaseException:
                session["status"] = "interrupted"
                raise
            finally:
                session.update(ended_at=C.now(), wall_s=time.perf_counter() - started)
                sp = C.run_dir(cfg) / "sessions.json"
                sessions = C.jread(sp) or []
                C.jwrite(sessions + [session], sp)
                C.jwrite({"phase": "budget_complete" if session["status"] == "budget_exhausted" else "interrupted",
                          "t": C.now()}, C.run_dir(cfg) / "status.json")
            from .ninefold_report import report
            print(report(cfg))


if __name__ == "__main__":
    main()
