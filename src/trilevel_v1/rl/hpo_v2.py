"""Reduced-budget campaign of the window study (configs/rl_window_hpo_v2.json, user instruction 2026-11-24).

    python -m trilevel_v1.rl.hpo_v2 freeze
    python -m trilevel_v1.rl.hpo_v2 screen   [--worker k/n]   # 16 configs x Feb / Apr, seed 37, 3 M
    python -m trilevel_v1.rl.hpo_v2 promote  [--worker k/n]   # 6 configs resumed to 6 M, Feb / Apr
    python -m trilevel_v1.rl.hpo_v2 finalists [--worker k/n]  # 2 configs x Feb / Apr / Jul x seeds 37-39, 6 + 12 M
    python -m trilevel_v1.rl.hpo_v2 adverse                   # adverse calibration of the finalists' runs
    python -m trilevel_v1.rl.hpo_v2 dense                     # finalists on the Tardis dense-mark days
    python -m trilevel_v1.rl.hpo_v2 final    [--worker k/n]   # frozen choice from scratch on all pre-holdout data
    python -m trilevel_v1.rl.hpo_v2 holdout
    python -m trilevel_v1.rl.hpo_v2 report

Environment, features, segments, models, PPO, precision and metric are those of rl_window_hpo_v1 (trilevel_v1.rl.hpo_run
code, run directory data/rl/runs/window_hpo_v1/v2). One run directory per (configuration, block, seed): screening,
promotion and the 6 / 12 M points of seed 37 on Feb / Apr are the same run, resumed from its full-state checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
from pathlib import Path

import numpy as np

from . import hpo_data as HD
from . import hpo_run as R

CFG2 = Path("configs/rl_window_hpo_v2.json")
V1 = rldata_root = R.rldata.RL_ROOT / "runs" / "window_hpo_v1"
V2 = V1 / "v2"
REPORT = Path("reports/rl_window_hpo_v1")


def activate() -> None:
    R.STUDY = V2


def cfg() -> dict:
    """v1 config with the v2 schedule / budgets."""
    c = copy.deepcopy(HD.load_cfg())
    c2 = R._j(CFG2)
    rp = c["research_parameters"]
    rp["iters_per_fragment"] = c2["research_parameters"]["iters_per_fragment"]
    rp["schedule_order"] = "lowdisc"
    rp["budget_iterations"] = c2["research_parameters"]["budget_iterations"]
    return c


def rd(name: str, block: str, seed: int) -> Path:
    return V2 / "runs" / name / f"{block}_s{seed}"


def configs() -> list[dict]:
    return [{"name": c["name"], "params": R.canon(c)} for c in R._j(V1 / "plan.json")["startup"]]


# -------------------------------------------------------------------------------------------- freeze
def freeze() -> dict:
    import subprocess
    p1 = R._j(V1 / "plan.json")
    c = cfg()
    frags = HD.train_fragments(c)
    bud = c["research_parameters"]["budget_iterations"]
    cover = {}
    from .hpo_train import visit_sequence
    for b in ("feb", "apr", "jul", "final"):
        fr = HD.block_fragments(c, frags, b)
        first = bud["screening"] if b in ("feb", "apr") else bud["final_stage"][0]
        seq = visit_sequence(fr, 37, 1, first, "lowdisc")
        cover[b] = {"fragments": len(fr), "first_checkpoint_iterations": first,
                    "distinct_fragments_seed37_by_first_checkpoint": len({f for _, f, _ in seq})}
    v1_runs = []
    for d in sorted((V1 / "screening").glob("*/*_s37")):
        rec = R._j(d / "run.json") if (d / "run.json").exists() else None
        v1_runs.append({"run": f"{d.parent.name}/{d.name}", "checkpoints": sorted(rec["checkpoints"]) if rec else [],
                        "evaluated": sorted(rec["evals"]) if rec else [],
                        "budget_decisions": 196 * 61440 if rec else None})
    p = {"schema": "rl-window-hpo-plan-2.0", "config": str(CFG2).replace("\\", "/"),
         "config_sha256": R._sha_file(CFG2), "base_plan": "data/rl/runs/window_hpo_v1/plan.json",
         "base_plan_config_sha256": p1["config_sha256"], "features": p1["features"], "segments": p1["segments"],
         "segments_holdout": p1["segments_holdout"], "excluded_days": p1["excluded_days"],
         "precision": p1["precision"], "micro_batch": p1["micro_batch"], "criterion": p1["criterion"],
         "configs": configs(), "budgets": bud, "schedule": "lowdisc, 1 iteration per visit", "coverage_plan": cover,
         "v1_status": {"runs": v1_runs, "stopped": "at the nearest checkpoint of the two running runs (user "
                       "instruction); driver stopped before any further stage; runoff never started"},
         "v1_reuse": "none: every v1 checkpoint is at 12 M decisions on the v1 schedule (4 iterations per visit, "
                     "random permutation); the v2 screening point is 3 M on the low-discrepancy 1-iteration schedule. "
                     "v1 12 M results are reported separately, compared only with each other",
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = V2 / "plan.json"
    if dst.exists():
        old = R._j(dst)
        if old["config_sha256"] != p["config_sha256"] or old["configs"] != p["configs"]:
            raise RuntimeError("v2 plan exists with different content")
        return old
    R._jw(p, dst)
    R._jw(p, REPORT / "plan_v2.json")
    return p


def _split(items, worker):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    return [x for i, x in enumerate(items) if i % n == k]


def score(name: str, block: str, seed: int, it: int, variant: str = "central"):
    p = rd(name, block, seed) / "run.json"
    if not p.exists():
        return None
    e = R._j(p)["evals"].get(str(it) if variant == "central" else f"{it}_{variant}")
    return None if e is None else e["score"]


# ----------------------------------------------------------------------------------------- stages
def screen(worker=None, log=print):
    c, bud = cfg(), cfg()["research_parameters"]["budget_iterations"]
    tasks = [(x, b) for x in configs() for b in ("feb", "apr")]
    for x, b in _split(tasks, worker):
        R.train_and_eval(c, x["params"], b, 37, rd(x["name"], b, 37), bud["screening"], [bud["screening"]], log=log)


def screen_table() -> list[dict]:
    bud = cfg()["research_parameters"]["budget_iterations"]["screening"]
    out = []
    for x in configs():
        s = {b: score(x["name"], b, 37, bud) for b in ("feb", "apr")}
        out.append({**x, "feb": s["feb"], "apr": s["apr"],
                    "score": None if None in s.values() else (s["feb"] + s["apr"]) / 2})
    return out


def promotion_selection() -> list[dict]:
    p = V2 / "promotion_selection.json"
    if p.exists():
        return R._j(p)["selected"]
    tab = screen_table()
    if any(r["score"] is None for r in tab):
        raise RuntimeError("screening incomplete")
    order = {r["name"]: i for i, r in enumerate(tab)}
    ranked = sorted(tab, key=lambda r: (-r["score"], order[r["name"]]))
    sel = []
    for fam in ("mlp", "gru", "tcn", "transformer"):
        b = next(r for r in ranked if r["params"]["family"] == fam)
        sel.append({**b, "why": f"best {fam}"})
    rest = [r for r in ranked if r["name"] not in {s["name"] for s in sel}]
    sel += [{**r, "why": "next best of the rest"} for r in rest[:2]]
    R._jw({"selected": sel, "rule": cfg()["research_parameters"].get("promotion_rule", ""),
           "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, p)
    return sel


def promote(worker=None, log=print):
    c, bud = cfg(), cfg()["research_parameters"]["budget_iterations"]
    sel = promotion_selection()
    tasks = [(x, b) for x in sel for b in ("feb", "apr")]
    for x, b in _split(tasks, worker):
        R.train_and_eval(c, x["params"], b, 37, rd(x["name"], b, 37), bud["promotion"],
                         [bud["screening"], bud["promotion"]], log=log)


def promote_table() -> list[dict]:
    bud = cfg()["research_parameters"]["budget_iterations"]
    out = []
    for x in promotion_selection():
        s = {b: score(x["name"], b, 37, bud["promotion"]) for b in ("feb", "apr")}
        out.append({"name": x["name"], "params": x["params"], "why": x["why"], "screen_score": x["score"],
                    "feb": s["feb"], "apr": s["apr"],
                    "score": None if None in s.values() else (s["feb"] + s["apr"]) / 2})
    return out


def finalist_selection() -> list[dict]:
    p = V2 / "finalists.json"
    if p.exists():
        return R._j(p)["selected"]
    tab = promote_table()
    if any(r["score"] is None for r in tab):
        raise RuntimeError("promotion incomplete")
    order = {r["name"]: i for i, r in enumerate(tab)}
    sel = sorted(tab, key=lambda r: (-r["score"], order[r["name"]]))[:2]
    R._jw({"selected": sel, "rule": "two best promoted configurations by the mean of the Feb and Apr 6 M scores",
           "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, p)
    return sel


def finalist_tasks():
    return [(x, b, s) for x in finalist_selection() for b in ("feb", "apr", "jul") for s in (37, 38, 39)]


def finalists(worker=None, log=print):
    c, bud = cfg(), cfg()["research_parameters"]["budget_iterations"]
    for x, b, s in _split(finalist_tasks(), worker):
        R.train_and_eval(c, x["params"], b, s, rd(x["name"], b, s), bud["final_stage"][-1], bud["final_stage"], log=log)


def finalist_table() -> dict:
    bud = cfg()["research_parameters"]["budget_iterations"]["final_stage"]
    rows, cand = [], []
    sel = finalist_selection()
    for x in sel:
        for it in bud:
            v = []
            for b in ("feb", "apr", "jul"):
                for s in (37, 38, 39):
                    sc, ad = score(x["name"], b, s, it), score(x["name"], b, s, it, "adverse")
                    p = rd(x["name"], b, s) / "run.json"
                    e = R._j(p)["evals"].get(str(it)) if p.exists() else None
                    rows.append({"trial": x["name"], "iterations": it, "block": b, "seed": s, "score": sc,
                                 "adverse_score": ad, "pnl_usd": None if e is None else e["pnl_usd"]})
                    v.append(sc)
            ok = all(q is not None for q in v)
            cand.append({"trial": x["name"], "iterations": it, "mean_score": float(np.mean(v)) if ok else None,
                         "complete": ok})
    order = {x["name"]: i for i, x in enumerate(sel)}
    win = None
    if all(cd["complete"] for cd in cand):
        win = max(cand, key=lambda cd: (cd["mean_score"], -order[cd["trial"]], -cd["iterations"]))
    return {"rows": rows, "candidates": cand, "winner": win}


def adverse(log=print):
    c = cfg()
    bud = c["research_parameters"]["budget_iterations"]["final_stage"]
    for x, b, s in finalist_tasks():
        d = rd(x["name"], b, s)
        rec = R._j(d / "run.json")
        for it in bud:
            key = f"{it}_adverse"
            if key in rec["evals"]:
                continue
            rec["evals"][key] = R.evaluate_ckpt(c, b, d / rec["checkpoints"][str(it)]["path"], "adverse")
            R._jw(rec, d / "run.json")
            log(json.dumps({"adverse": f"{x['name']}/{b}_s{s}", "it": it, "score": rec["evals"][key]["score"]}))


def dense(log=print):
    """Finalists (both budgets, every seed) on the Tardis dense-mark day of each block, one-day accounts."""
    from . import densemark as DM
    from . import hpo_eval as EV
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    from .hpo_late import DENSE_DAYS
    c = cfg()
    bud = c["research_parameters"]["budget_iterations"]["final_stage"]
    out_p = V2 / "dense_days.json"
    res = R._j(out_p) if out_p.exists() else {"rows": []}
    have = {(r["trial"], r["block"], r["seed"], r["iterations"], r["variant"]) for r in res["rows"]}
    for block, day in DENSE_DAYS.items():
        fs, X = R.block_table(c, block)
        fw = HM.FeatureWindow(X)
        d0 = dt.date.fromisoformat(day)
        seg = {"name": f"dense_{block}", "start": f"{day}T00:00:00+00:00",
               "end": f"{(d0 + dt.timedelta(days=1)).isoformat()}T00:00:00+00:00", "days": 1.0}
        pols, keys = [], []
        for x in finalist_selection():
            for s in (37, 38, 39):
                d = rd(x["name"], block, s)
                rec = R._j(d / "run.json")
                for it in bud:
                    pols.append(load_eval_actor(d / rec["checkpoints"][str(it)]["path"], fw, R.device())[0])
                    keys.append((x["name"], s, it))
        for variant in ("archive", "minute", "dense"):
            if all((k[0], block, k[1], k[2], variant) in have for k in keys):
                continue
            market, info = DM.day_market(d0, variant, end_ns=True)
            r = EV.run_segment(c, seg, pols, fs, "central", R.threads(), R.device(), market=market)
            for (name, s, it), x in zip(keys, r["per_policy"]):
                res["rows"].append({"trial": name, "block": block, "day": day, "seed": s, "iterations": it,
                                    "variant": variant, "log_growth": x["log_growth"], "pnl_usd": x["pnl_usd"],
                                    "exhausted": x["exhausted"], "sl_exits": x["sl_exits"], "tp_exits": x["tp_exits"],
                                    "marks_in_day": info["marks_in_day"]})
            R._jw(res, out_p)
            log(json.dumps({"dense_day": day, "variant": variant, "policies": len(keys)}))


def final(worker=None, log=print):
    c = cfg()
    fz = V2 / "final" / "frozen_choice.json"
    if not fz.exists():
        tab = finalist_table()
        w = tab["winner"]
        if w is None:
            raise RuntimeError("final stage incomplete")
        sel = {x["name"]: x for x in finalist_selection()}
        R._jw({"trial": w["trial"], "params": sel[w["trial"]]["params"], "iterations": w["iterations"],
               "decisions": w["iterations"] * c["research_parameters"]["decisions_per_iteration"],
               "final_stage_mean_score": w["mean_score"], "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, fz)
    ch = R._j(fz)
    for s in _split([37, 38, 39], worker):
        R.train_and_eval(c, ch["params"], "final", s, R.run_dir("final", ch["trial"], "final", s), ch["iterations"],
                         [ch["iterations"]], log=log, evaluate=False)


def holdout(log=print):
    import importlib
    from . import hpo_late
    importlib.reload(hpo_late)          # binds STUDY = v2 directory
    hpo_late.holdout(log=log)


def v1_evals(log=print):
    """Evaluate the v1 12 M checkpoints whose evaluation was cut by the stop (kept as v1 results, 12 M only)."""
    c = HD.load_cfg()
    saved = R.STUDY
    R.STUDY = V1
    try:
        for d in sorted((V1 / "screening").glob("*/*_s37")):
            rp = d / "run.json"
            if not rp.exists():
                continue
            rec = R._j(rp)
            for k, ck in rec["checkpoints"].items():
                if k in rec["evals"]:
                    continue
                rec["evals"][k] = R.evaluate_ckpt(c, rec["block"], d / ck["path"], "central",
                                                  d / f"eval_{int(k):04d}_central.npz")
                R._jw(rec, rp)
                log(json.dumps({"v1_eval": f"{d.parent.name}/{d.name}", "ckpt": k, "score": rec["evals"][k]["score"]}))
    finally:
        R.STUDY = saved
        R._FEAT.pop("block", None)
        R._FEAT.pop("X", None)


def eval_ckpt(name: str, block: str, seed: int, it: int, log=print) -> dict:
    """Evaluate one registered checkpoint of a v2 run (central, same path as train_and_eval); no training, no stage."""
    c = cfg()
    d = rd(name, block, seed)
    rec = R._j(d / "run.json")
    key = str(it)
    if key not in rec["checkpoints"]:
        raise RuntimeError(f"{d}: checkpoint {it} not registered in run.json")
    if key in rec["evals"]:
        return rec["evals"][key]
    ck = rec["checkpoints"][key]
    rec["evals"][key] = R.evaluate_ckpt(c, block, d / ck["path"], "central", d / f"eval_{it:04d}_central.npz")
    rec["evals"][key]["evaluated_by"] = "hpo_v2 eval-ckpt (single checkpoint, campaign paused)"
    R._jw(rec, d / "run.json")
    log(json.dumps({"run": f"{name}/{block}_s{seed}", "ckpt": it, "score": rec["evals"][key]["score"],
                    "pnl_usd": rec["evals"][key]["pnl_usd"]}))
    return rec["evals"][key]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.hpo_v2")
    ap.add_argument("cmd", choices=["freeze", "screen", "promote", "finalists", "adverse", "dense", "final",
                                    "holdout", "report", "select", "v1-evals", "eval-ckpt"])
    ap.add_argument("--worker", default=None)
    ap.add_argument("--run", default=None, help="eval-ckpt: NAME/BLOCK_sSEED@ITER, e.g. s10/apr_s37@49")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "freeze":
        p = freeze()
        print(json.dumps({"coverage_plan": p["coverage_plan"], "v1_reuse": p["v1_reuse"]}, indent=1))
    elif a.cmd == "select":
        print(json.dumps({"promotion": [x["name"] for x in promotion_selection()]}))
    elif a.cmd == "report":
        from . import hpo_report2
        hpo_report2.main()
    elif a.cmd == "eval-ckpt":
        nm, rest = a.run.split("/")
        bs, it = rest.split("@")
        b, sd = bs.split("_s")
        eval_ckpt(nm, b, int(sd), int(it), log=log)
    elif a.cmd == "v1-evals":
        v1_evals(log=log)
    elif a.cmd in ("adverse", "dense", "holdout"):
        globals()[a.cmd](log=log)
    else:
        globals()[a.cmd](a.worker, log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
