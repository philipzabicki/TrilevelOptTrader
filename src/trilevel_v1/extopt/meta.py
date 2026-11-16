"""One v5 sequence and one refitted market Student per sampled Oracle."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import common as C
from . import run as R
from . import space as S

PROTOCOL = "trilevel_single_selection_v2"
MODULE = "trilevel_v1.extopt.meta"
CONFIG = C.ROOT / "configs/oracle_external_opt_v1_1.json"


def config():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["protocol_version"] = PROTOCOL
    cfg["run"] = {"root": "data/results/trilevel", "run_label": PROTOCOL}
    cfg["features"]["inner_cv"].update(folds=9, blocks=10)
    cfg["student"].pop("epochs")
    return cfg


def calendar(existing):
    """Reserve the final development block for a single replay of the refit.
    Place nine rolling Student validation blocks of the existing width inside training.
    """
    from ..students.market_only.folds import expanding_folds

    outer = dict(existing[-1], fold=len(existing))
    start, end = outer["train"]
    width = outer["valid"][1] - end
    initial = end - start - len(existing) * width
    if len(existing) != 9 or initial <= 0 or width % C.NS_MIN:
        raise ValueError("unexpected development calendar")
    folds = expanding_folds(start, end, initial // C.NS_MIN, width // C.NS_MIN, width // C.NS_MIN)
    if len(folds) != 9 or folds[-1]["valid"][1] != end:
        raise ValueError("rolling validation must end at the refit cutoff")
    return folds, outer


def plan(cfg, inner, outer):
    from ..featgen import select5

    d = C.run_dir(cfg)
    ec = C.expanding_config(cfg)
    order = C.jread(C.ROOT / cfg["features"]["v5_config"])["flow"]["order"]
    proposed = [R.new_trial(i, p, "lhs") for i, p in enumerate(S.lhs_plan(cfg))]
    spec = {"protocol": PROTOCOL, "source_config": C.sha_file(CONFIG), "engine": C.code_hash(),
            "driver": C.sha_file(Path(__file__)), "selector": select5.module_hash(),
            "student_config": C.sha_obj(ec), "v5_config": C.sha_file(C.ROOT / cfg["features"]["v5_config"]),
            "oracle_parameters": [t["params"] for t in proposed],
            "generator_order": order, "generations": cfg["features"]["n_generations"],
            "valid_configs_per_study": cfg["features"]["budget_per_study"],
            "feature_cv": cfg["features"]["inner_cv"], "student_cv": inner, "refit_and_replay": outer,
            "stopping": ec["early_stopping"], "equity0": cfg["replay"]["equity0"]}
    if len(order) != 9 or len(proposed) != 8:
        raise RuntimeError("expected nine generators and eight startup trials")
    old = C.jread(d / "plan.json")
    if old is not None and old != spec:
        amendment = C.jread(d / "driver_amendment.json") or {}
        if (amendment.get("original_driver_sha256") != old.get("driver") or
                amendment.get("current_driver_sha256") != spec["driver"] or
                dict(old, driver=spec["driver"]) != spec):
            raise RuntimeError("study plan differs from the saved plan")
    if old is None:
        C.jwrite(spec, d / "plan.json")
    led = R.load_ledger(cfg)
    if led is None:
        led = {"protocol_version": PROTOCOL, "trials": proposed,
               "budget": {"grants": [{"n": cfg["budget"]["full_evaluations"], "reason": "initial run"}]}}
        R.save_ledger(cfg, led)
    return led


def authorise_total(cfg, ledger, total):
    """Persist an explicit total budget; repeating the same command never adds trials."""
    current = R.authorised(ledger)
    if total < current or total < cfg["startup"]["n"]:
        raise ValueError(f"total evaluations must be at least the saved budget ({current}) and startup count")
    if total > current:
        ledger["budget"]["grants"].append({"t": C.now(), "n": total - current,
            "reason": "explicit total budget (--total-evaluations)", "total": total})
        R.save_ledger(cfg, ledger)
    C.log(f"authorised {R.authorised(ledger)} full evaluations ({R.n_evaluated(ledger)} complete)")


def write_registry(cfg, ledger, final_id):
    from . import features as F
    from . import student as ST

    trials = []
    for t in ledger["trials"]:
        tid = t["teacher_id"]
        sel = F.load_selected(cfg, tid, final_id)
        row = {k: t[k] for k in ("name", "teacher_id", "state", "params", "X", "Y")}
        row["base"] = cfg["features"]["base"]
        if sel:
            row.update(feature_set=sel["unit_key"], columns=sel["final_columns"], generators=[
                {k: a[k] for k in ("generation", "generator", "key", "params", "columns", "score")}
                for a in sel["accepted"]], steps=sel["steps"])
        r = ST.load_result(cfg, tid, final_id)
        if r:
            row.update(final_refit=C.rel(C.trial_dir(cfg, tid) / "final_refit.json"),
                       selected_epochs=r["model"]["epochs"], weights=r["model"]["weights"],
                       account_start_usdc=r["equity0"], account_end_usdc=r["student"]["equity_final"],
                       student_pnl_usdc=r["student"]["pnl_usdc"])
        trials.append(row)
    C.jwrite({"meta_study": PROTOCOL, "trials": trials}, C.run_dir(cfg) / "configurations.json")


def prepare(cfg, grid, data, tr, outer):
    from . import features as F
    from . import teacher as T

    tid, p = tr["teacher_id"], S.from_record(tr["params"])
    target_cfg = C.jread(C.ROOT / "configs/target_engineering_soft_position_v1.json")
    threads = cfg["execution"]["solver_threads"]
    rt, _ = T.fold_references(cfg, grid, p, outer, threads)
    labels = T.fold_labels(cfg, grid, p, tid, outer, rt, target_cfg)
    selected = F.run_fold(cfg, data, tid, outer, labels, grid.warm, cfg["execution"]["feature_workers_per_process"])
    if len(selected["inner_folds"]) != 9 or selected["n_studies"] != 18:
        raise RuntimeError("expected one two-pass sequence, nine validation folds per candidate")
    return selected


def prepare_calibration(cfg, grid, tr, inner):
    from . import teacher as T

    tid, p = tr["teacher_id"], S.from_record(tr["params"])
    target_cfg = C.jread(C.ROOT / "configs/target_engineering_soft_position_v1.json")
    for f in inner:
        rt, _ = T.fold_references(cfg, grid, p, f, cfg["execution"]["solver_threads"])
        T.fold_labels(cfg, grid, p, tid, f, rt, target_cfg)


def train(cfg, tid, p, inner, outer):
    from ..students.market_only import evaluate as EV, expanding as EX, family_refit as FR, labels as LB
    from ..students.market_only.prep import fit, apply, sha
    from ..students.market_only.predict import predict_scores, target_sides
    from ..students.market_only.train import TrainData, SOFT
    from . import features as F, market as M, student as ST, teacher as T

    ec = C.expanding_config(cfg)
    grid, data = M.DevGrid(ec), F.ExtDev(cfg)
    if not np.array_equal(data.bmeta["minute_start_ns"], grid.t_ns):
        raise RuntimeError("BASE and market minute grids differ")
    sel = F.load_selected(cfg, tid, outer["fold"])
    od = C.trial_dir(cfg, tid)
    saved = C.jread(od / "early_stopping.json")
    es, tc = ec["early_stopping"], ec["training"]
    if saved is None:
        end = grid.row(outer["train"][1])
        X, names = F.assemble(cfg, sel, data.base_names, data.base_x, end)
        X[np.isinf(X)] = np.nan
        recipe = ST.recipe_of(cfg)
        fold_inputs, models = {}, {}
        for f in inner:
            k = f["fold"]
            te, ve = T.fold_rows(grid, f)
            rt, rv = T.fold_references(cfg, grid, p, f, 1, compute=False)
            lab = T.load_labels(cfg, tid, k)
            if lab["manifest"]["source"]["source_sha256"] != rt["source_sha256"]:
                raise RuntimeError("calibration labels differ from the training reference")
            rows = LB.support_rows(rt["g"].n, rt["g"].L, grid.warm)
            rows = rows[data.available[rows]]
            unknown = data.available_at[:te] > f["train"][1]
            counts = np.r_[0, unknown.cumsum()]
            rows = rows[counts[rows + 1] == counts[rows - recipe["L"] + 1]]
            pp = fit(X[:te], rows)
            side = LB.reference_side(rv["g"], rv["trades"])
            fold_inputs[k] = (te, ve, rows, lab["q"][rows], pp, rv["g"], side)
            sig = {"study": PROTOCOL, "feature_set": sel["unit_key"], "columns": names, "fold": f,
                   "labels": lab["manifest"]["key"], "scaler": sha(pp), "validation_ref": rv["source_sha256"]}
            models[k] = FR.FoldModel(recipe, len(rows), len(names), tc, es, od / "calibration" / str(k),
                                     sig, tc["step_mode"], "cuda")

        def data_of(k):
            te, ve, rows, q, pp, g, side = fold_inputs[k]
            d = TrainData(apply(X[:ve], pp), rows, q, "cuda", target_kind=SOFT)
            vr = np.arange(g.L, dtype=np.int64)

            def validate(model):
                scores = predict_scores(model, d.X, te + vr)
                sides = ST.carry_unavailable(target_sides(scores), data.available[te + vr])
                pos = EV.raw_positions(EV.full_targets(g.n, vr, sides), g.exe, 0, g.L)
                return EX.metrics_summary(EV.compare(side, pos, grid.minutes[te:ve], 0, g.L), sides)
            return d, validate

        stop = FR.common_loop(models, data_of, es["patience"], es["min_delta"], es["max_epochs"], log=C.log)
        saved = {"feature_set": sel["unit_key"], "curves_J": FR.fold_curves(models), "stopping": stop,
                 "selected_epochs": int(stop["best_epoch"])}
        C.jwrite(saved, od / "early_stopping.json")
        del models, fold_inputs, X
    if saved["feature_set"] != sel["unit_key"]:
        raise RuntimeError("early-stopping curves belong to different inputs")
    # A new model and optimiser in a distinct directory; resume only this refit's own checkpoint.
    cfg["student"]["epochs"] = saved["selected_epochs"]
    cfg["student"]["lr_horizon_epochs"] = es["max_epochs"]
    result = ST.run_fold(cfg, grid, (data.base_names, data.base_x, data.available), p, tid, outer)
    if (result["features"]["unit_key"] != saved["feature_set"] or
            result["model"]["epochs"] != saved["selected_epochs"]):
        raise RuntimeError("refit differs from the selected features or stopping epoch")
    C.jwrite({"role": "refit on the whole training interval", "train_utc": outer["train_utc"],
              "replay_utc": outer["valid_utc"], "feature_set": saved["feature_set"],
              "columns": sel["final_columns"], "epochs": saved["selected_epochs"],
              "weights": result["model"]["weights"], "weights_sha256": result["model"]["weights_sha256"],
              "selection_metric": "mean validation J", "calibration": C.rel(od / "early_stopping.json")},
             od / "final_refit.json")


def run_study(cfg, inner, outer, total_evaluations=None):
    from . import features as F, market as M, student as ST

    led = plan(cfg, inner, outer)
    if total_evaluations is not None:
        authorise_total(cfg, led, total_evaluations)
    final_id = outer["fold"]
    write_registry(cfg, led, final_id)
    grid, data = M.DevGrid(C.expanding_config(cfg)), F.ExtDev(cfg)
    guard = 0
    while True:
        t = next((t for t in led["trials"] if t["state"] != R.COMPLETE), None)
        if t is None:
            guard += 1
            if guard > 50:
                raise RuntimeError("50 consecutive proposals without a new evaluation")
            R.propose_next(cfg, led)
            write_registry(cfg, led, final_id)
            continue
        if R.n_evaluated(led) >= R.authorised(led):
            break
        guard = 0
        t["state"] = R.RUNNING
        R.save_ledger(cfg, led)
        write_registry(cfg, led, final_id)
        prepare(cfg, grid, data, t, outer)
        write_registry(cfg, led, final_id)
        prepare_calibration(cfg, grid, t, inner)
        subprocess.run([str(C.ROOT / cfg["execution"]["python"]["gpu"]), "-u", "-m", MODULE,
                        "--student", str(t["number"])], cwd=C.ROOT, env=R.worker_env(cfg, "student"), check=True)
        tid = t["teacher_id"]
        res = ST.load_result(cfg, tid, final_id)
        check = ST.recompute_accounts(cfg, grid, S.from_record(t["params"]), tid, outer)
        if not check["oracle_equal"] or not check["student_equal"]:
            raise RuntimeError("saved final predictions failed replay")
        t.update(state=R.COMPLETE, X=res["oracle"]["log_equity_ratio"], Y=res["student"]["log_equity_ratio"],
                 told_at=C.now())
        R.save_ledger(cfg, led)
        R.mirror_optuna(cfg, led)
        write_registry(cfg, led, final_id)
    R.mirror_optuna(cfg, led)
    C.jwrite(R.selection(cfg, led), C.run_dir(cfg) / "pareto.json")
    write_registry(cfg, led, final_id)
    C.log(f"budget complete: {R.n_evaluated(led)}/{R.authorised(led)} evaluations; {t['name']} stays PENDING")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", action="store_true")
    group.add_argument("--student", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--total-evaluations", type=int,
                        help="explicit total authorised budget, persisted across restarts (requires --run)")
    args = parser.parse_args()
    if args.total_evaluations is not None and not args.run:
        parser.error("--total-evaluations requires --run")
    cfg = config()
    if not args.run and args.student is None:
        led = R.load_ledger(cfg) or {"trials": []}
        if "budget" in led:
            print(f"Budget: {R.n_evaluated(led)}/{R.authorised(led)} full evaluations complete")
        for t in led["trials"]:
            print(t["name"], t["state"], t["params"], t["X"], t["Y"])
        if not led["trials"]:
            print("No trials started")
        return
    inner, outer = calendar(C.folds(cfg))
    if args.student is not None:
        tr = R.load_ledger(cfg)["trials"][args.student]
        train(cfg, tr["teacher_id"], S.from_record(tr["params"]), inner, outer)
        C.exit_worker()
    with C.coordinator_lock(cfg):
        run_study(cfg, inner, outer, args.total_evaluations)


if __name__ == "__main__":
    main()
