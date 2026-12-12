"""Coordinator for the full-development Oracle and the single July Student replay."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import common as C, run as R, space as S, student_objective as SO
from . import next_status as NS_STATUS
from . import oracle_cache as OC
from . import oracle_zero_penalty as Z
from . import feature_eval_memory as FM
from . import feature_store_memory as SM

PROTOCOL = "trilevel_full_oracle_v4"
CONFIG = C.ROOT / "configs/trilevel_next_search_space.json"
BASE_CONFIG = C.ROOT / "configs/oracle_external_opt_v1_1.json"
TARGET_CONFIG = C.ROOT / "configs/target_engineering_soft_position_v1.json"
MODULE = "trilevel_v1.extopt.next_study"
SLOT = 0


def directory(cfg):
    return C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]


def config():
    own = C.jread(CONFIG)
    cfg = C.jread(BASE_CONFIG)
    student_config = cfg["calendar"]["expanding_config"]
    cfg.update(protocol_version=own["protocol_version"], seed=own["seed"], space=own["space"],
               calendar=dict(own["calendar"], expanding_config=student_config), startup=own["startup"],
               feature_domains=own["feature_domains"])
    cfg["run"] = {"root": "data/results/trilevel", "run_label": PROTOCOL, "shared_subdir": PROTOCOL}
    cfg["sampler"].update(kind="single-objective TPE", n_startup_trials=0, allow_nonpositive_equity=True)
    fs = own["feature_selection"]
    sample = fs["sample"]
    width = sample["sequence_minutes"]
    if width is not None and (type(width) is not int or width < 2 or any(sample[k] % width for k in ("train", "val"))):
        raise ValueError("v5 sequence length must be at least two minutes and divide both sample budgets")
    calendar = cfg["calendar"]
    cfg["features"].update(
        n_generations=fs["generations"], budget_per_study=fs["budget_per_generator"],
        mode="full_development_teacher_v5",
        persist_selected_columns=False,
        teacher={"kind": "soft_position_probabilities", "source": "one full-development Oracle",
                 "label_dependency_end": calendar["holdout_start"]},
        inner_cv={"folds": len(calendar["feature_validation_starts"]),
                  "blocks": len(calendar["feature_validation_starts"]) + 1, "sample": sample},
    )
    cfg["student"].pop("epochs")
    cfg["execution"]["feature_workers_per_process"] = fs["workers"]
    return cfg


def generator_config(cfg):
    overrides = cfg["feature_domains"]
    gc = C.jread(C.ROOT / overrides["base_config"])
    domains = gc["domains"]
    for family, values in overrides["family_overrides"].items():
        domains["families"][family].update(values)
    for family, keys in overrides["remove_fixed"].items():
        for key in keys:
            del domains["fixed"][family][key]
    return gc


def ns(utc: str) -> int:
    return int(datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()) * 10**9


def calendar(cfg):
    spec = cfg["calendar"]
    starts = spec["feature_validation_starts"]
    cut, replay, end = (spec[k] for k in ("feature_cutoff", "replay_start", "holdout_start"))
    start = spec["supervised_start"]
    edges = [*starts, cut, replay, end]
    if not ns(spec["history_start"]) < ns(start) < ns(edges[0]):
        raise ValueError("invalid training history")
    if any(ns(b) - ns(a) != 30 * 1440 * C.NS_MIN for a, b in zip(edges, edges[1:])):
        raise ValueError("expected consecutive 30-day development blocks")
    return {"feature_folds": [{"train_utc": [start, a], "valid_utc": [a, b]}
                              for a, b in zip(starts, edges[1:])],
            "calibration": {"train_utc": [start, cut], "valid_utc": [cut, replay]},
            "refit_and_replay": {"train_utc": [start, replay], "valid_utc": [replay, end]},
            "oracle_utc": [spec["history_start"], end]}


def ranked(ledger):
    complete = [t for t in ledger["trials"] if t["state"] == R.COMPLETE]
    return sorted(complete, key=lambda t: (-SO.objective_value(t), t["number"]))


def startup(cfg):
    spec = cfg["startup"]
    source = C.jread(C.ROOT / spec["source_ledger"])
    if source is None:
        raise FileNotFoundError(spec["source_ledger"])
    expected = spec["source_trials"]
    top = ranked(source)[:len(expected)]
    if [t["name"] for t in top] != expected:
        raise ValueError("the source ranking differs from the agreed seed trials")
    candidates = [{"origin": "source_oracle", "source_trial": t["name"],
                   "params": S.record(S.from_record(t["params"]))} for t in top]
    random = spec["random"]
    if random["method"] != "latin_hypercube_v1" or random["unlimited_rows"] != 1:
        raise ValueError("invalid Latin hypercube configuration")
    lhs_cfg = dict(cfg, startup={"n": random["n"]})
    lhs = S.lhs_plan(lhs_cfg)
    if not S.lhs_coverage(lhs_cfg, lhs)["ok"]:
        raise RuntimeError("incomplete Latin hypercube")
    candidates.extend({"origin": "lhs", "params": S.record(p)} for p in lhs)
    for candidate in candidates:
        S.validate(cfg, S.from_record(candidate["params"]))
    if len({S.teacher_id(S.from_record(t["params"])) for t in candidates}) != spec["full_evaluations"]:
        raise ValueError("startup requires distinct Oracle configurations")
    return candidates


def plan(cfg, saved_startup=None):
    from ..featgen import mcmp, select5
    from ..students import teacher, v2common
    from ..target_eng import run as target
    from . import student as ST

    order = C.jread(C.ROOT / cfg["features"]["v5_config"])["flow"]["order"]
    budget = cfg["features"]["budget_per_study"]
    if set(order) != set(budget) or len(order) != len(budget):
        raise ValueError("feature budgets must name every generator once")
    ecfg = C.expanding_config(cfg)
    return {"protocol_version": PROTOCOL, "objective": SO.OBJECTIVE,
            "objective_policy": Z.POLICY,
            "calendar": calendar(cfg), "source_ledger": cfg["startup"]["source_ledger"],
            "startup": startup(cfg) if saved_startup is None else saved_startup,
            "startup_evaluations": cfg["startup"]["full_evaluations"],
            "oracle_space": cfg["space"], "oracle_terminal": cfg["replay"]["terminal"],
            "feature_order": order, "generations": cfg["features"]["n_generations"],
            "feature_budget_per_generator": budget, "feature_budget_per_generation": sum(budget.values()),
            "feature_sample": cfg["features"]["inner_cv"]["sample"],
            "feature_workers": cfg["execution"]["feature_workers_per_process"],
            "generator_config_hash": C.sha_obj(generator_config(cfg)),
            "student": ST.recipe_of(cfg), "stopping": ecfg["early_stopping"],
            "student_config_hash": C.sha_obj(ecfg),
            "market_data_hash": teacher.CAL_DATA_HASH,
            "seed": cfg["seed"], "equity0": cfg["replay"]["equity0"],
            "inputs": {C.rel(p): C.sha_file(p) for p in (
                CONFIG, BASE_CONFIG, TARGET_CONFIG, C.ROOT / cfg["features"]["v5_config"],
            )},
            "code": {"engine": C.code_hash(), "selector": select5.module_hash(),
                     "oracle_cache": C.sha_file(Path(OC.__file__)),
                     "oracle_zero_penalty": C.sha_file(Path(Z.__file__)),
                     "feature_sampling": C.sha_file(Path(mcmp.__file__)),
                     "oracle": v2common.code_hash(v2common.MOD_TEACHER),
                     "targets": target.code_key(target.CODE_FILES_JOINT),
                     "student_engine": v2common.code_hash(tuple(f"students/market_only/{name}.py" for name in (
                         "family_refit", "es", "train", "nets", "predict", "prep", "evaluate", "labels",
                     ))),
                     "driver": C.sha_file(Path(__file__)),
                     "objective": C.sha_file(Path(SO.__file__)),
                     "student": C.sha_file(Path(__file__).with_name("next_student.py")),
                     "feature_eval_memory": FM.module_sha(),
                     "feature_store_memory": SM.module_sha()}}


def require_plan(cfg, start=False):
    path = directory(cfg) / "plan.json"
    old = C.jread(path)
    if old is None:
        if not start:
            raise RuntimeError("use --start to authorise the new study")
        old = plan(cfg)
        C.jwrite(old, path)
    else:
        current = plan(cfg, old["startup"])
        if old != current:
            saved = C.jread(path.with_name(OC.AMENDMENT_FILE))
            penalty = C.jread(path.with_name(Z.AMENDMENT_FILE))
            memory = C.jread(path.with_name(FM.AMENDMENT_FILE))
            store = C.jread(path.with_name(SM.AMENDMENT_FILE))
            if store is not None:
                if store != SM.amendment(old, current, saved, penalty, memory):
                    raise RuntimeError("the current code differs from the saved feature store amendment")
            elif memory is not None:
                if memory != FM.amendment(old, current, saved, penalty):
                    raise RuntimeError("the current code differs from the saved evaluation feature amendment")
            elif penalty is not None:
                if penalty != Z.amendment(old, current, saved):
                    raise RuntimeError("the current code differs from the saved objective amendment")
            elif saved is None or saved != OC.amendment(old, current):
                raise RuntimeError("the current code or config differs from the saved study plan")
    return old


def initial_ledger(spec):
    trials = []
    for number, candidate in enumerate(spec["startup"]):
        extra = {"source_trial": candidate["source_trial"]} if "source_trial" in candidate else None
        trials.append(R.new_trial(number, S.from_record(candidate["params"]), candidate["origin"], extra))
    return {"protocol_version": PROTOCOL, "objective": SO.OBJECTIVE, "plan_key": C.sha_obj(spec),
            "objective_policy": Z.POLICY,
            "trials": trials, "budget": {"grants": [{"n": spec["startup_evaluations"], "reason": "startup"}]}}


def load_ledger(cfg, spec):
    ledger = R.load_ledger(cfg)
    if ledger is None or ledger["plan_key"] != C.sha_obj(spec):
        raise RuntimeError("missing ledger or incompatible study plan")
    return ledger


def build_inputs(cfg, grid, data, tr, cal, gc):
    import numpy as np
    from . import features as F, teacher as T

    p, tid = S.from_record(tr["params"]), tr["teacher_id"]
    out = C.trial_dir(cfg, tid)
    if not np.array_equal(data.bmeta["minute_start_ns"], grid.t_ns):
        raise RuntimeError("feature input grid differs from the development market")
    NS_STATUS.progress(out, "oracle")
    rt = full_reference(cfg, grid, p, cal)
    full_period = {"fold": SLOT, "train": [grid.history_ns, grid.holdout_ns],
                   "train_utc": cal["oracle_utc"], "valid_utc": []}
    NS_STATUS.progress(out, "labels")
    labels = T.fold_labels(cfg, grid, p, tid, full_period, rt, C.jread(TARGET_CONFIG))
    cutoff = cal["calibration"]["train_utc"][1]
    end_row = grid.row(ns(cutoff))
    feature_period = dict(full_period, train=[grid.history_ns, ns(cutoff)],
                          train_utc=[cal["oracle_utc"][0], cutoff])
    feature_labels = {"q": labels["q"][:end_row - 1], "manifest": labels["manifest"]}
    edges = [grid.warm, *(grid.row(ns(f["valid_utc"][0])) for f in cal["feature_folds"]), end_row - 1]
    NS_STATUS.progress(out, "features")
    return F.run_fold(cfg, data, tid, feature_period, feature_labels, grid.warm,
                      cfg["execution"]["feature_workers_per_process"], edges=edges, generator_cfg=gc)


def full_reference(cfg, grid, p, cal, compute=True):
    from . import teacher as T

    expected = cfg["calendar"]["supervised_start"]
    if (grid.history_ns != ns(cal["oracle_utc"][0]) or grid.holdout_ns != ns(cal["oracle_utc"][1]) or
            grid.history_ns + grid.warm * C.NS_MIN != ns(expected)):
        raise RuntimeError("development data differs from the frozen calendar")
    K = T.fold_K(p, grid.history_ns, grid.holdout_ns)
    july = grid.row(ns(cal["refit_and_replay"]["valid_utc"][0]))
    return T.reference(cfg, grid, 0, grid.n, "full_development", K, p["h_min"],
                       cfg["execution"]["solver_threads"], compute=compute, equity_row=july - 1)


def publish(cfg, ledger):
    from . import features as F, next_student as NS

    rd = directory(cfg)
    SO.mirror(cfg, ledger)
    complete = ranked(ledger)
    best = complete[0] if complete else None
    C.jwrite({"objective": SO.OBJECTIVE, "selected": best["name"] if best else None,
              "Y": best["Y"] if best else None, "objective_Y": SO.objective_value(best) if best else None,
              "objective_policy": ledger.get("objective_policy"),
              "n_complete": len(complete)}, rd / "student_selection.json")
    rows = []
    for t in ledger["trials"]:
        tid = t["teacher_id"]
        row = {k: t[k] for k in ("name", "origin", "teacher_id", "params", "state", "X", "Y")}
        sel = F.load_selected(cfg, tid, SLOT)
        if sel:
            row.update(feature_set=sel["unit_key"], columns=sel["final_columns"],
                       generators=sel["accepted"], steps=sel["steps"])
        if t["state"] == R.COMPLETE:
            od = C.trial_dir(cfg, tid)
            r = C.jread(od / "result.json")
            row.update(calibration=C.rel(od / "early_stopping.json"), refit=C.rel(od / "final_refit.json"),
                       selected_epochs=r["model"]["epochs"], weights=r["model"]["weights"],
                       student=r["student"], oracle=r["oracle"], result=C.rel(NS.result_path(cfg, tid)))
            row["objective_Y"] = SO.objective_value(t)
            row["objective_adjustment"] = t.get("objective_adjustment")
        rows.append(row)
    C.jwrite({"meta_study": PROTOCOL, "objective": SO.OBJECTIVE,
              "objective_policy": ledger.get("objective_policy"), "trials": rows}, rd / "configurations.json")


def propose(cfg, ledger):
    used = {t["teacher_id"] for t in ledger["trials"]}
    t = SO.next_trial(cfg, ledger, exclude=used)
    ledger["trials"].append(t)
    R.save_ledger(cfg, ledger)


def evaluate(cfg, grid, data, tr, cal, gc, plan_key):
    from . import next_student as NS

    tid = tr["teacher_id"]
    path = NS.result_path(cfg, tid)
    existing = C.jread(path)
    if existing:
        return NS.check_result(cfg, tid, plan_key, existing)
    selected = build_inputs(cfg, grid, data, tr, cal, gc)
    C.log(f"{tr['name']}: Student calibration and refit")
    NS_STATUS.progress(path.parent, "student_inputs")
    exe = C.ROOT / cfg["execution"]["python"]["gpu"]
    subprocess.run([str(exe), "-m", MODULE, "--worker", str(tr["number"])],
                   env=R.worker_env(cfg, "student"), cwd=C.ROOT, check=True)
    rt = full_reference(cfg, grid, S.from_record(tr["params"]), cal, compute=False)
    NS_STATUS.progress(path.parent, "replay")
    return NS.replay_student(cfg, grid, tid, cal, plan_key, selected, rt)


def run(cfg, start=False, total=None):
    from . import features as F, market as M

    if not start and not (directory(cfg) / "plan.json").is_file():
        raise RuntimeError("use --start to authorise the new study")
    if cfg["features"]["inner_cv"]["sample"]["sequence_minutes"] is None:
        raise RuntimeError("set feature_selection.sample.sequence_minutes before starting v4")
    with C.coordinator_lock(cfg), NS_STATUS.session(directory(cfg)):
        spec = require_plan(cfg, start)
        ledger = R.load_ledger(cfg)
        if ledger is None:
            ledger = initial_ledger(spec)
            R.save_ledger(cfg, ledger)
        ledger = load_ledger(cfg, spec)
        if total is not None:
            if R.n_evaluated(ledger) < spec["startup_evaluations"]:
                raise ValueError("additional TPE evaluations require a completed startup")
            from .meta import authorise_total
            authorise_total(dict(cfg, startup={"n": spec["startup_evaluations"]}), ledger, total)
        publish(cfg, ledger)
        grid = data = gc = None
        while R.n_evaluated(ledger) < R.authorised(ledger):
            if all(t["state"] == R.COMPLETE for t in ledger["trials"]):
                propose(cfg, ledger)
            trial = next(t for t in ledger["trials"] if t["state"] != R.COMPLETE)
            trial["state"] = R.RUNNING
            R.save_ledger(cfg, ledger)
            C.log(f"{trial['name']}: {trial['origin']} | {R.n_evaluated(ledger)}/{R.authorised(ledger)} complete")
            if grid is None:
                NS_STATUS.progress(C.trial_dir(cfg, trial["teacher_id"]), "market")
                grid, data, gc = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg), generator_config(cfg)
            r = evaluate(cfg, grid, data, trial, spec["calendar"], gc, ledger["plan_key"])
            y = r["student"]["log_equity_ratio"]
            if math.isnan(y) or y == math.inf:
                raise RuntimeError(f"{trial['name']}: invalid Student objective")
            trial.update(state=R.COMPLETE, X=r["oracle"]["july_log_equity_ratio"], Y=y, told_at=C.now())
            Z.apply_penalty(trial)
            R.save_ledger(cfg, ledger)
            publish(cfg, ledger)
        if all(t["state"] == R.COMPLETE for t in ledger["trials"]):
            propose(cfg, ledger)
            publish(cfg, ledger)


def worker(cfg, number):
    from . import next_student as NS

    spec = require_plan(cfg)
    ledger = load_ledger(cfg, spec)
    t = ledger["trials"][number]
    if t["number"] != number or t["state"] != R.RUNNING:
        raise ValueError("worker requires the authorised running trial")
    tid = t["teacher_id"]
    with C.file_lock(C.trial_dir(cfg, tid) / "student.lock", wait=True):
        NS.train(cfg, tid, S.from_record(t["params"]), spec["calendar"], ledger["plan_key"])
        C.exit_worker(0)


def status(cfg):
    return NS_STATUS.snapshot(directory(cfg), PROTOCOL, cfg["replay"]["equity0"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("plan", "status", "start", "run"):
        action.add_argument(f"--{name}", action="store_true")
    action.add_argument("--total-evaluations", type=int)
    action.add_argument("--worker", type=int)
    parser.add_argument("--json", action="store_true", help="emit JSON for --status")
    a = parser.parse_args(argv)
    if a.json and not a.status:
        parser.error("--json requires --status")
    cfg = config()
    if a.plan:
        old = C.jread(directory(cfg) / "plan.json")
        print(json.dumps(plan(cfg, old["startup"] if old else None), indent=2))
    elif a.status:
        view = status(cfg)
        print(json.dumps(view, indent=2) if a.json else "\n".join(NS_STATUS.lines(view)))
    elif a.worker is not None:
        worker(cfg, a.worker)
    else:
        run(cfg, start=a.start, total=a.total_evaluations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
