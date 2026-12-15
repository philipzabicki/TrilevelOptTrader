"""Stage-1 meta-study driver with the seed ladder (docs/meta_ladder_plan.md; user decisions 2026-12-15).

The v7 driver (meta7: Lagrangian Oracle, v6 seed run) with three changes, nothing else:
  1. seed ladder 1 -> 2 -> 4 seeds per trial (extopt/ladder.py) instead of 2 seeds for every trial;
  2. Gaussian-process assessment (extopt/gp_smooth.py): smoothed value logged after each told trial; the final
     check takes the top N by the GP mean (raw means and TPE are unchanged by it);
  3. inadmissible trials told to TPE as infeasible (Optuna constraint "folds_not_passed") instead of
     "worst admissible minus 1";
  4. TPE proposals with a fixed lag (ladder.tpe_lag = 1): proposal n knows trials 0..n-2, trial n-1 is pending, so
     two trials run at a time (user 2026-12-15 22:52).
Start list: a Hall of Fame file (one leader per earlier study; scripts/stage1_hall_of_fame.py) and an optional
Latin hypercube. Every study uses fresh seeds (user 2026-12-15 22:15).

    TRILEVEL_META_LADDER_CONFIG=configs/<study>.json  (study values null in the template until the user decides)
    python -m trilevel_v1.extopt.meta_ladder --plan | --status
    python -m trilevel_v1.extopt.meta_ladder --run --start --total N     (user-approved budget)
    python -m trilevel_v1.extopt.meta_ladder --run [--total N]
    python -m trilevel_v1.extopt.meta_ladder --final
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import common as C, gp_smooth as G, ladder as L, meta6 as B, meta7 as M7, run as R, space as S

CONFIG = C.ROOT / os.environ.get("TRILEVEL_META_LADDER_CONFIG", "configs/meta_ladder_template.json")
MODULE = "trilevel_v1.extopt.meta_ladder"
VERSION = "meta-ladder-1.0"
_M7_CODE_FILES = M7.code_files                       # captured before configure() replaces it


def own() -> dict:
    o = C.jread(CONFIG)
    if o is None:
        raise FileNotFoundError(CONFIG)
    return o


def required(path: str):
    """A study value the user decides; refuses to run while it is null in the config."""
    x = own()
    for k in path.split("."):
        x = x[k]
    if x is None:
        raise RuntimeError(f"{path} is not decided (null in {C.rel(CONFIG)})")
    return x


def ladder_seeds() -> list[int]:
    s = [int(v) for v in required("seeds.ladder")]
    if len(s) != 4 or len(set(s)) != 4:
        raise ValueError("seeds.ladder needs 4 distinct seeds (slots s1..s4)")
    return s


def n_folds() -> int:
    return len(B.calendar(B.config())["folds"])


# ------------------------------------------------------------------------------------------------ start list
def seed_trials(cfg: dict) -> list[dict]:
    s = required("startup.seed_trials")
    hof = C.jread(C.ROOT / s["measures"])          # the Hall of Fame file (key name kept for the v6 plan)
    out, seen = [], set()
    for x in hof["hall_of_fame"]:
        p = S.from_record(x["params"])
        S.validate(cfg, p)
        tid = S.teacher_id(p)
        if tid in seen:                                     # the same parameters led two studies (v6 t01 = v7 t00)
            continue
        seen.add(tid)
        out.append({"origin": "seed", "source_study": x["study"], "source_trial": x["leader"],
                    "source_score": float(x["value"]), "params": S.record(p)})
    return out


def random_points(cfg: dict) -> list[dict]:
    """Plain independent random start points (user 2026-12-16 00:36: 25 random, not LHS), a pure function of the
    config: f log-uniform, h_min / W uniform integers, tau log-uniform over the search space; f_mode "unlimited"
    with probability startup.random.unlimited_p (user decision)."""
    r = own()["startup"].get("random")
    if not r:
        return []
    n, p_unl = int(r["n"]), r["unlimited_p"]
    if p_unl is None:
        raise RuntimeError("startup.random.unlimited_p is not decided (null)")
    s = cfg["space"]
    rng = np.random.default_rng([int(r["seed"]), 8801])
    lu = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    out = []
    for _ in range(n):
        unl = bool(rng.random() < float(p_unl))
        f = lu(s["f"]["finite"]["lo"], s["f"]["finite"]["hi"])          # drawn always: the stream does not
        h = int(rng.integers(s["h_min"]["lo"], s["h_min"]["hi"] + 1))     # depend on the mode
        tau = lu(s["tau"]["lo"], s["tau"]["hi"])
        w = int(rng.integers(s["W"]["lo"], s["W"]["hi"] + 1))
        q = {"f_mode": S.UNLIMITED if unl else S.FINITE, "f": None if unl else f, "h_min": h, "tau": tau, "W": w}
        S.validate(cfg, q)
        out.append(q)
    return out


def startup(cfg: dict) -> list[dict]:
    """The Hall of Fame, then the random points (no Latin hypercube in ladder studies)."""
    if own()["startup"].get("latin_hypercube"):
        raise RuntimeError("ladder studies start without the Latin hypercube (user 2026-12-16)")
    cands = seed_trials(cfg)
    seen = {S.teacher_id(S.from_record(c["params"])) for c in cands}
    for q in random_points(cfg):
        if S.teacher_id(q) in seen:
            raise ValueError("a random point repeats an earlier start trial")
        seen.add(S.teacher_id(q))
        cands.append({"origin": "random", "params": S.record(q)})
    return cands


def extend_startup() -> dict:
    """Append the random points to the saved plan and ledger after every saved start trial was told (coordinator
    stopped). As meta7.extend_startup: allowed plan changes are the start list (old list kept as prefix), its
    length, the code hash of this driver and the config hash."""
    cfg = B.config()
    with C.coordinator_lock(cfg), B.fee_crlf():
        path = C.run_dir(cfg) / "plan.json"
        old, led = C.jread(path), R.load_ledger(cfg)
        if old is None or led is None or led["plan_key"] != C.sha_obj(old):
            raise RuntimeError("no saved plan / ledger of this run")
        st = startup(cfg)
        n0 = len(old["startup"])
        if st[:n0] != old["startup"] or len(st) <= n0:
            raise RuntimeError("the new start list does not extend the saved one")
        if len(led["trials"]) != n0 or any(t["state"] != R.COMPLETE for t in led["trials"]):
            raise RuntimeError("extend only after every saved start trial is told and before any TPE proposal")
        new = plan(cfg, st)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if not set(diff) <= {"startup", "startup_evaluations", "code", "v6_inputs"}:
            raise RuntimeError(f"the extension would change more than the start list: {diff}")
        me, cf = C.rel(Path(__file__)), C.rel(CONFIG)
        if [k for k in set(old["code"]) | set(new["code"]) if old["code"].get(k) != new["code"].get(k)] not in ([], [me]):
            raise RuntimeError("code other than the ladder driver changed")
        if [k for k in set(old["v6_inputs"]) | set(new["v6_inputs"])
                if old["v6_inputs"].get(k) != new["v6_inputs"].get(k)] not in ([], [cf]):
            raise RuntimeError("inputs other than the study config changed")
        for n, c in enumerate(st[n0:], start=n0):
            led["trials"].append(R.new_trial(n, S.from_record(c["params"]), c["origin"]))
        rec = {"t": C.now(), "added": len(st) - n0, "old_plan_key": led["plan_key"], "new_plan_key": C.sha_obj(new),
               "changed": diff}
        tag = C.now().replace(":", "").replace("-", "")[:15]
        C.jwrite(old, C.run_dir(cfg) / f"plan_before_extension_{tag}.json")
        C.jwrite(rec, C.run_dir(cfg) / f"plan_extension_{tag}.json")
        C.jwrite(new, path)
        led.setdefault("plan_key_history", []).append({"plan_key": led["plan_key"], "until": C.now()})
        led["plan_key"] = C.sha_obj(new)
        R.save_ledger(cfg, led)
    return rec


def code_files() -> list[Path]:
    src = C.ROOT / "src" / "trilevel_v1" / "extopt"
    return _M7_CODE_FILES() + [Path(__file__), src / "ladder.py", src / "gp_smooth.py"]


def plan(cfg: dict, saved_startup=None) -> dict:
    for k in ("protocol_version", "run.run_label", "seeds.ladder", "startup.seed_trials"):
        required(k)
    ladder_seeds()
    p = M7.plan(cfg, saved_startup)
    o = own()
    p["driver_version"] = VERSION
    p["ladder"] = {k: v for k, v in o["ladder"].items() if not k.startswith("_")}
    p["inadmissible_to_tpe"] = "constraint folds_not_passed (extopt/ladder.py)"
    p["gp"] = {k: v for k, v in o["gp"].items() if not k.startswith("_")}
    p.pop("reuse_v6_seed_runs", None)
    p.pop("final", None)                     # the final check (seeds, top N) is decided after the search
    p["seeds"] = {"ladder": o["seeds"]["ladder"]}
    p.pop("tell_amendments", None)
    return p


def configure() -> None:
    """The v7 configuration of the v6 driver, then this study's config, start list and plan."""
    M7.configure()
    B.CONFIG = CONFIG
    B.MODULE = MODULE
    B.VERSION = VERSION
    B.own = own
    M7.own = own
    M7.CONFIG = CONFIG
    M7.seed_trials = seed_trials
    M7.startup = startup
    B.startup = startup
    B.code_files = code_files
    M7.code_files = code_files
    B.plan = plan


def reuse_none(cfg, tid, labels_key):                     # meta7.prepare reuses v6 seed runs only in v7
    return []


# ------------------------------------------------------------------------------------------------ GP assessment
def gp_points(trials: list[dict]) -> list[dict]:
    return [{"name": t["name"], "params": t["params"], "seeds": [v for v in (t.get("seeds") or {}).values()]}
            for t in trials if t["state"] == R.COMPLETE and t.get("admissible")]


def gp_line(led: dict, name: str) -> str:
    try:
        a = G.assess(gp_points(led["trials"]), starts=int(own()["gp"]["starts_during"]))
    except Exception as e:                                  # assessment only: never stops the study
        return f"GP: error {type(e).__name__}"
    if a is None:
        return "GP: too little data"
    t = a["trials"].get(name)
    lead = min(a["trials"].items(), key=lambda kv: kv[1]["rank"])
    own_part = "" if t is None else f"GP {t['mean']:+.3f} ± {t['sd']:.3f} (rank {t['rank']}/{a['n']}); "
    return own_part + f"GP leader {lead[0]} {lead[1]['mean']:+.3f}"


# ------------------------------------------------------------------------------------------------ coordinator
def tell(cfg: dict, led: dict, t: dict, seeds: list[int], rules: dict) -> None:
    rs = [B.seed_result(cfg, t["teacher_id"], s) for s in seeds]
    o = L.outcome(rs, n_folds(), rules["inadmissible_value"])
    t.update(state=R.COMPLETE, X=None, told_at=C.now(), **o)
    p = t["params"]
    B.log(f"{t['name']} ({t['origin']}): value {t['Y']:+.4f} | seeds " + ", ".join(
        f"s{r['seed']} {'-' if r['value'] is None else format(r['value'], '+.3f')}" for r in rs)
        + (f" | violation {o['violation']}" if o["violation"] else "")
        + f" | f {p.get('f')} h_min {p['h_min']} tau {p['tau']:.3g} W {p['W']} | " + gp_line(led, t["name"]))


def propose(cfg: dict, led: dict) -> None:
    import optuna
    n = len(led["trials"])
    lag = int(own()["ladder"]["tpe_lag"])
    p = L.propose(cfg, led["trials"], n, lag, exclude={t["teacher_id"] for t in led["trials"]})
    t = R.new_trial(n, p, "tpe", {"sampler": {"objective": led["objective"], "optuna": optuna.__version__,
                                              "sampler_seed": S.sampler_seed(cfg, n), "n_told": n - lag,
                                              "n_pending": lag,
                                              "constraint": L.CONSTRAINT}})
    led["trials"].append(t)
    R.save_ledger(cfg, led)
    B.log(f"{t['name']}: TPE proposal {t['params']}")


def run(start: bool = False, total: int | None = None) -> None:
    C.high_qos()
    B.keep_awake()
    cfg = B.config()
    rules = B.pnl_rules()
    seeds, near = ladder_seeds(), float(own()["ladder"]["near_leader"])
    with C.coordinator_lock(cfg), B.fee_crlf():
        spec = B.require_plan(cfg, start)
        led = R.load_ledger(cfg)
        if led is None:
            led = B.initial_ledger(spec)
            led["objective"] = "mean SQN of the ladder seeds"
            R.save_ledger(cfg, led)
        if led["plan_key"] != C.sha_obj(spec):
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            if total < R.authorised(led):
                raise ValueError("the total cannot shrink")
            if total > R.authorised(led):
                led["budget"]["grants"].append({"n": total - R.authorised(led), "reason": "user grant", "t": C.now()})
                R.save_ledger(cfg, led)
        if R.authorised(led) == 0:
            raise RuntimeError("no approved budget: start with --total N (the user approves N)")
        lanes = B.Lanes(cfg)
        try:
            while True:
                lanes.poll()
                changed = False
                n_auth = R.authorised(led)
                for t in led["trials"]:
                    if t["state"] == R.COMPLETE or t["number"] >= n_auth:
                        continue
                    pr = B.prepared(cfg, t["teacher_id"])
                    if pr is None:
                        lanes.prepare(t["name"], t["teacher_id"])
                        continue
                    if pr.get("labels_refused"):
                        t.update(state=R.COMPLETE, X=None, Y=float(rules["inadmissible_value"]), admissible=False,
                                 labels_refused=pr["labels_refused"], violation=n_folds() + 1, seeds=None,
                                 told_at=C.now())
                        B.log(f"{t['name']}: labels refused -> {t['Y']}")
                        changed = True
                        continue
                    res = {s: B.seed_result(cfg, t["teacher_id"], s) for s in seeds}
                    res = {s: r for s, r in res.items() if r is not None or (t["teacher_id"], s) in lanes.runs}
                    action, ss = L.step(t, led["trials"], res, seeds, near)
                    if action == "run":
                        for s in ss:
                            if lanes.seed(t["name"], t["teacher_id"], s) and t["state"] == R.PENDING:
                                t["state"] = R.RUNNING
                                changed = True
                    elif action == "tell":
                        tell(cfg, led, t, ss, rules)
                        changed = True
                if changed:
                    R.save_ledger(cfg, led)
                    B.publish(cfg, led)
                if R.n_evaluated(led) >= n_auth and not lanes.busy():
                    break
                lag = int(own()["ladder"]["tpe_lag"])
                n = len(led["trials"])
                if n < n_auth and all(t["state"] == R.COMPLETE for t in led["trials"][:max(0, n - lag)]):
                    propose(cfg, led)
                time.sleep(3)
        finally:
            lanes.stop()
        B.publish(cfg, led)
        B.log(f"{R.n_evaluated(led)}/{R.authorised(led)} trials complete")


def final() -> None:
    """Top N by the GP mean (all admissible told trials): the final seeds; final value = mean SQN over all its seeds
    (ladder + final), any inadmissible seed -> the inadmissible value; leader = highest final value."""
    C.high_qos()
    B.keep_awake()
    cfg = B.config()
    rules = B.pnl_rules()
    extra = [int(s) for s in required("seeds.final_extra")]
    top_n = int(required("final.top"))
    with C.coordinator_lock(cfg), B.fee_crlf():
        spec = B.require_plan(cfg)
        led = R.load_ledger(cfg)
        if led["plan_key"] != C.sha_obj(spec) or R.n_evaluated(led) < R.authorised(led) \
                or any(t["state"] != R.COMPLETE for t in led["trials"][:R.authorised(led)]):
            raise RuntimeError("the search is not finished")
        a = G.assess(gp_points(led["trials"]), starts=int(own()["gp"]["starts_final"]))
        if a is None:
            raise RuntimeError("too little data for the GP assessment")
        by = {t["name"]: t for t in led["trials"]}
        top = [by[n] for n, _ in sorted(a["trials"].items(), key=lambda kv: kv[1]["rank"])[:top_n]]
        lanes = B.Lanes(cfg)
        try:
            while True:
                lanes.poll()
                todo = [(t, s) for t in top for s in extra if B.seed_result(cfg, t["teacher_id"], s) is None]
                if not todo and not lanes.busy():
                    break
                for t, s in todo:
                    lanes.seed(t["name"], t["teacher_id"], s)
                time.sleep(3)
        finally:
            lanes.stop()
        rows = []
        for t in top:
            ss = [int(s) for s in t["seeds"]] + extra
            rs = [B.seed_result(cfg, t["teacher_id"], s) for s in ss]
            y, adm = B.trial_value(rs, rules)
            g = a["trials"][t["name"]]
            rows.append({"name": t["name"], "params": t["params"], "search_value": t["Y"], "gp_mean": g["mean"],
                         "gp_rank": g["rank"], "final_value": y, "admissible": adm,
                         "seeds": {str(r["seed"]): r["value"] for r in rs}})
        rows.sort(key=lambda r: -r["final_value"])
        C.jwrite({"rule": "top N by GP mean; final value = mean SQN over the ladder and final seeds, any "
                  f"inadmissible seed -> {rules['inadmissible_value']}", "final_seeds": extra,
                  "gp": {k: v for k, v in a.items() if k != "trials"}, "leader": rows[0]["name"], "trials": rows,
                  "t": C.now()}, C.run_dir(cfg) / "final.json")
        B.log("final: " + " | ".join(f"{r['name']} {r['final_value']:+.3f} (GP rank {r['gp_rank']})" for r in rows))


def main(argv=None) -> int:
    import sys
    configure()
    M7.reuse_v6 = reuse_none
    B.run = run
    B.final = final
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv == ["--extend-startup"]:
        print(json.dumps(extend_startup(), indent=1))
        return 0
    return B.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
