"""Richer feature fit on the leader of the meta-study trilevel_meta_v5 (configs/meta5_leader_fit_v1.json).

User 2026-12-08: after the study window, take the leader (highest Y), run the v5 feature selection on its Oracle with
2 passes x 10240 configurations (study split x10) on a 4x selector sample, then train the study's Student on the
3 folds and report Y with the same objective. The study (its plan, ledger and code) is not touched: this module only
reads the study ledger and reuses the study's shared exact Oracle references; everything else lives in its own run
directory data/results/trilevel/meta5_leader_fit_v1/<trial name>.

    python -m trilevel_v1.extopt.leaderfit5 [--config PATH] --plan | --run [--trial tNN] | --worker tNN

--config selects another protocol file of the same shape (e.g. configs/meta5_sample_test_v1.json, user 2026-12-09:
study settings with only the 4x selector sample, on the study top 3); default is the leader-fit protocol.
--seed N (user 2026-12-09, configs/meta5_seed_avg_v1.json: average the study top 5 over seeds) replaces every seed of
one evaluation by N: the selector sample, the v5 TPE base seed, the v5 validation-shift base seed and the Student
training seed. The study's modules are not edited; the overrides are applied in this process only and recorded in the
plan. Seed runs live in <protocol>/<trial>/s<N>.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import common as C
from . import meta5 as M

LEADER_CONFIG = C.ROOT / "configs" / "meta5_leader_fit_v1.json"
PROTOCOL = "meta5_leader_fit_v1"


def use(path: str | None):
    """Switch to another protocol file; its protocol_version names the run directory."""
    global LEADER_CONFIG, PROTOCOL
    if path:
        LEADER_CONFIG = Path(path).resolve()
        PROTOCOL = C.jread(LEADER_CONFIG)["protocol_version"]
MODULE = "trilevel_v1.extopt.leaderfit5"


SEED: int | None = None


def use_seed(seed: int | None):
    """Override all seeds of one evaluation in this process (study modules untouched)."""
    global SEED
    SEED = None if seed is None else int(seed)
    if SEED is None:
        return
    from . import features as F
    v5, ec = F.v5_config, C.expanding_config

    def v5_seeded(cfg):
        c5 = v5(cfg)
        c5["score"] = dict(c5["score"], base_seed=SEED)
        c5["flow"] = dict(c5["flow"], optimizer=dict(c5["flow"]["optimizer"], base_seed=SEED))
        return c5

    def ec_seeded(cfg):
        e = ec(cfg)
        e["training"] = dict(e["training"], seed=SEED)
        return e
    from . import student as ST
    rec = ST.recipe_of

    def recipe_unseeded(cfg):
        # the recipe check compares the stored recipe copy (seed 37) with the expanding config: run it on the
        # original config; training then reads the replaced seed through C.expanding_config
        C.expanding_config = ec
        try:
            return rec(cfg)
        finally:
            C.expanding_config = ec_seeded
    F.v5_config, C.expanding_config, ST.recipe_of = v5_seeded, ec_seeded, recipe_unseeded


def seeds_record(cfg: dict) -> dict | None:
    if SEED is None:
        return None
    from . import features as F
    c5 = F.v5_config(cfg)
    return {"seed": SEED, "selector_sample": cfg["features"]["inner_cv"]["sample"]["seed"],
            "v5_tpe_base_seed": c5["flow"]["optimizer"]["base_seed"], "v5_shift_base_seed": c5["score"]["base_seed"],
            "student_training_seed": C.expanding_config(cfg)["training"]["seed"]}


def study_ledger() -> dict:
    cfg = M.config()
    return C.jread(M.directory(cfg) / "trials.json")


def leader(name: str | None = None) -> dict:
    led = study_ledger()
    if any(t["state"] == "RUNNING" for t in led["trials"]):
        raise RuntimeError("the study still has a running trial")
    if name is not None:
        return next(t for t in led["trials"] if t["name"] == name)
    return M.ranked(led)[0]


def config(trial: dict) -> dict:
    lf = C.jread(LEADER_CONFIG)
    cfg = M.config()
    budget = dict(lf["feature_budget_per_generator"])
    if sum(budget.values()) != int(lf["feature_budget_per_pass"]):
        raise ValueError("generator budgets must sum to the budget per pass")
    if set(budget) != set(cfg["features"]["budget_per_study"]):
        raise ValueError("budgets must name the study's generators")
    s = dict(lf["selector_sample"])
    s.pop("note", None)
    if SEED is not None:
        s["seed"] = SEED
    if any(s[k] % s["sequence_minutes"] for k in ("train", "val")):
        raise ValueError("sequence length must divide both sample budgets")
    cfg["features"].update(n_generations=int(lf["feature_generations"]), budget_per_study=budget)
    cfg["features"]["inner_cv"] = dict(cfg["features"]["inner_cv"], sample=s)
    # own run directory; exact Oracle references stay in the study's shared directory (same files, no re-solve)
    cfg["run"] = {"root": "data/results/trilevel", "run_label": f"{PROTOCOL}/{trial['name']}"
                  + ("" if SEED is None else f"/s{SEED}"),
                  "shared_subdir": M.PROTOCOL}
    cfg["protocol_version"] = PROTOCOL
    return cfg


def spec(cfg: dict, trial: dict) -> dict:
    return {"protocol_version": PROTOCOL, "leader_config": C.sha_file(LEADER_CONFIG),
            "study": {"plan_key": study_ledger()["plan_key"], "trial": trial["name"], "teacher_id": trial["teacher_id"],
                      "params": trial["params"], "Y": trial["Y"]},
            "feature_budget_per_generator": cfg["features"]["budget_per_study"],
            "generations": cfg["features"]["n_generations"], "feature_sample": cfg["features"]["inner_cv"]["sample"],
            "calendar": M.calendar(cfg), "student": M.checkpoint_rule(cfg),
            **({} if SEED is None else {"seeds": seeds_record(cfg)}),
            "code": {"driver": C.sha_file(Path(__file__)), "study_driver": C.sha_file(Path(M.__file__))}}


def run(name: str | None):
    from . import market5
    trial = leader(name)
    cfg = config(trial)
    d = M.directory(cfg)
    d.mkdir(parents=True, exist_ok=True)
    sp = spec(cfg, trial)
    old = C.jread(d / "plan.json")
    if old is not None and old != sp:
        raise RuntimeError("the saved plan of this leader fit differs from the current code / config")
    C.jwrite(sp, d / "plan.json")
    key = C.sha_obj(sp)
    p = trial["params"]
    C.log(f"{PROTOCOL} {trial['name']}{'' if SEED is None else f' seed {SEED}'} (study Y {trial['Y']:.5f}; f {p.get('f')}, h_min {p['h_min']}, tau {p['tau']}, "
          f"W {p['W']}): {cfg['features']['n_generations']} passes x "
          f"{sum(cfg['features']['budget_per_study'].values())}, sample {cfg['features']['inner_cv']['sample']}")
    grid, data, gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
    cal = sp["calendar"]
    _, rt = M.build_inputs(cfg, grid, data, trial, cal, gc)
    C.log(f"{trial['name']}: feature fit done; Student on {len(cal['folds'])} folds")
    exe = M.main_root() / cfg["execution"]["python"]["gpu"]
    env = M.R.worker_env(cfg, "student")
    env.update({k: v for k, v in __import__("os").environ.items() if k.startswith("TRILEVEL_META5_")})
    subprocess.run([str(exe), "-m", MODULE, "--config", str(LEADER_CONFIG), "--worker", trial["name"]]
                   + ([] if SEED is None else ["--seed", str(SEED)]), env=env,
                   cwd=C.ROOT, check=True)
    folds_res = [C.jread(M.fold_path(cfg, trial["teacher_id"], f["fold"]) / "student.json") for f in cal["folds"]]
    months = M.evaluate_months(cfg, grid, trial["teacher_id"], cal, rt, folds_res)
    y = float(np.mean([m["relative_ce_drop"] for m in months]))
    res = {"plan": key, "objective": M.OBJECTIVE, "Y": y, "months": months, "study_Y": trial["Y"],
           "study_trial": trial["name"], "seed": SEED, "params": p, "complete": True, "t": C.now()}
    C.jwrite(res, d / "result.json")
    C.log(f"{trial['name']}{'' if SEED is None else f' s{SEED}'}: {PROTOCOL} Y {y:.5f} (study {trial['Y']:.5f}) | months "
          + ", ".join(f"{m['relative_ce_drop']:.4f}" for m in months))


def worker(name: str):
    trial = leader(name)
    cfg = config(trial)
    sp = C.jread(M.directory(cfg) / "plan.json")
    M.train(cfg, trial["teacher_id"], M.S.from_record(trial["params"]), sp["calendar"], C.sha_obj(sp))
    C.exit_worker(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--worker")
    ap.add_argument("--trial")
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    use(a.config)
    use_seed(a.seed)
    if a.plan:
        t = leader(a.trial)
        print(json.dumps(spec(config(t), t), indent=1))
    elif a.worker:
        worker(a.worker)
    else:
        C.high_qos()
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        run(a.trial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
