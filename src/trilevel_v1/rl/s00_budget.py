"""Repeatability and training budget of s00 (configs/rl_s00_budget_v1.json, user instruction 2026-11-25).

    python -m trilevel_v1.rl.s00_budget freeze
    python -m trilevel_v1.rl.s00_budget budget [--worker k/n]   # 4 runs: seed 37 resumed 49 -> 98, seed 38 0 -> 98
    python -m trilevel_v1.rl.s00_budget decide                  # rule on the 49 / 98 scores (fixed once)
    python -m trilevel_v1.rl.s00_budget extend [--worker k/n]   # only if the rule says so: the 4 runs to 196
    python -m trilevel_v1.rl.s00_budget control-rev            # s00 98 checkpoints re-evaluated with reversal counts
    python -m trilevel_v1.rl.s00_budget actions [--worker k/n]  # only if the rule says so: target-exposure variant
    python -m trilevel_v1.rl.s00_budget table

Training / evaluation are hpo_run.train_and_eval / evaluate_ckpt with the v2 configuration (hpo_v2.cfg); run
directory data/rl/runs/s00_budget_v1/runs/s00/<block>_s<seed>. The seed-37 runs register the v2 ckpt_0049.pt (read in
place, never rewritten) and its v2 evaluation as their 49 point and resume from it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_run as R
from . import hpo_v2 as V2

CFG = Path("configs/rl_s00_budget_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "s00_budget_v1"
REPORT = Path("reports/rl_s00_budget_v1")
S00 = V2.V2 / "runs" / "s00"
BLOCKS = ("feb", "apr")
SEEDS = (37, 38)


def activate() -> None:
    R.STUDY = STUDY


def cfg(action_set: str | None = None) -> dict:
    """v2 configuration; action_set "taker_target" switches the trading head to target exposure (hpo_data.env_config)."""
    c = V2.cfg()
    if action_set is not None:
        c["research_parameters"]["action_set"] = action_set
    return c


TARGET = "s00_target"


def target_params() -> dict:
    return {**R.plan()["params"], "action_set": "taker_target"}


def rp() -> dict:
    return R._j(CFG)["research_parameters"]


def rd(block: str, seed: int, name: str = "s00") -> Path:
    return STUDY / "runs" / name / f"{block}_s{seed}"


def s00_params() -> dict:
    return R._j(S00 / "feb_s37" / "run.json")["params"]


def freeze() -> dict:
    p2 = R._j(V2.V2 / "plan.json")
    v2s = {}
    for b in BLOCKS:
        rec = R._j(S00 / f"{b}_s37" / "run.json")
        v2s[b] = {"run": f"data/rl/runs/window_hpo_v1/v2/runs/s00/{b}_s37", "ckpt_0049_sha256":
                  R._sha_file(S00 / f"{b}_s37" / "ckpt_0049.pt"), "score_49": rec["evals"]["49"]["score"],
                  "scaler_sha": rec["train"][-1]["scaler_sha"]}
    p = {"schema": "rl-s00-budget-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": R._sha_file(CFG),
         "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json", "base_plan_config_sha256": p2["config_sha256"],
         "features": p2["features"], "segments": {b: p2["segments"][b] for b in BLOCKS},
         "precision": p2["precision"], "micro_batch": p2["micro_batch"], "criterion": p2["criterion"],
         "params": s00_params(), "budgets": rp()["budget_iterations"], "extension": rp()["extension_iterations"],
         "decisions_per_iteration": cfg()["research_parameters"]["decisions_per_iteration"],
         "runs": [{"block": b, "seed": s} for b in BLOCKS for s in SEEDS], "v2_seed37": v2s,
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = STUDY / "plan.json"
    if dst.exists():
        old = R._j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("plan.json exists with different content")
        return old
    R._jw(p, dst)
    R._jw(p, REPORT / "plan.json")
    return p


def _split(items, worker):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    return [x for i, x in enumerate(items) if i % n == k]


def _register_v2(block: str, d: Path) -> None:
    """Seed 37: the v2 checkpoint (in place) and its v2 evaluation are the 49 point of the new run."""
    rp_ = d / "run.json"
    if rp_.exists():
        return
    src = S00 / f"{block}_s37"
    srec = R._j(src / "run.json")
    c = srec["checkpoints"]["49"]
    if not c["resumable"]:
        raise RuntimeError(f"{src}: ckpt 49 not resumable")
    d.mkdir(parents=True, exist_ok=True)
    R._jw({"params": srec["params"], "block": block, "seed": 37,
           "checkpoints": {"49": {**c, "from_screening": str(src / c["path"])}},
           "evals": {"49": {**srec["evals"]["49"], "source": "v2 screening evaluation (reused)"}},
           "v2_train": srec["train"]}, rp_)


def _scaler_check(block: str) -> None:
    a, b = STUDY / "scalers" / f"{block}.json", V2.V2 / "scalers" / f"{block}.json"
    if a.exists() and R._j(a) != R._j(b):
        raise RuntimeError(f"scaler of {block} differs from v2")


def run(block: str, seed: int, target: int, ckpts: list[int], log=print) -> dict:
    d = rd(block, seed)
    if seed == 37:
        _register_v2(block, d)
    rec = R.train_and_eval(cfg(), R.plan()["params"], block, seed, d, target, ckpts, log=log)
    _scaler_check(block)
    return rec


def budget(worker=None, log=print):
    bud = R.plan()["budgets"]
    for t in _split(R.plan()["runs"], worker):
        run(t["block"], t["seed"], bud[-1], bud, log=log)


def ev(block: str, seed: int, it: int, name: str = "s00") -> dict | None:
    p = rd(block, seed, name) / "run.json"
    if not p.exists():
        return None
    rec = R._j(p)
    e = rec["evals"].get(str(it))
    if e is None:
        return None
    segs = e["segments"]
    return {"block": block, "seed": seed, "iterations": it,
            "decisions": it * R.plan()["decisions_per_iteration"], "score": e["score"], "pnl_usd": e["pnl_usd"],
            "fees_usd": sum(s["fees_usd"] for s in segs), "turnover_usd": sum(s["turnover_usd"] for s in segs),
            "funding_usd": sum(s["funding_usd"] for s in segs), "max_drawdown": max(s["max_drawdown"] for s in segs),
            "exhausted": any(s["exhausted"] for s in segs), "sl_exits": sum(s["sl_exits"] for s in segs),
            "tp_exits": sum(s["tp_exits"] for s in segs),
            "minutes_in_position": sum(s["minutes_in_position"] for s in segs),
            "days": sum(s["days"] for s in segs), "reversals": sum(s.get("reversals", 0) for s in segs)
            if all("reversals" in s for s in segs) else None}


def budget_diffs(a: int, b: int) -> dict:
    rows, means = [], {}
    for s in SEEDS:
        v = []
        for blk in BLOCKS:
            x, y = ev(blk, s, b), ev(blk, s, a)
            d = None if x is None or y is None else {k: x[k] - y[k] for k in
                                                     ("score", "pnl_usd", "turnover_usd", "fees_usd", "max_drawdown")}
            rows.append({"block": blk, "seed": s, f"{b}-{a}": d})
            v.append(None if d is None else d["score"])
        means[s] = None if None in v else float(np.mean(v))
    return {"per_run": rows, "mean_score_diff_per_seed": means}


def decide() -> dict:
    p = STUDY / "decision.json"
    if p.exists():
        return R._j(p)
    a, b = R.plan()["budgets"]
    bd = budget_diffs(a, b)
    if any(v is None for v in bd["mean_score_diff_per_seed"].values()):
        raise RuntimeError("budget runs incomplete")
    up = all(v > 0 for v in bd["mean_score_diff_per_seed"].values())
    d = {"rule": R._j(CFG)["user_decisions"]["rule"], **bd, "both_seeds_increase": up,
         "next": "extend to 196 iterations" if up else "action comparison (target exposure vs current actions)",
         "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    R._jw(d, p)
    R._jw(d, REPORT / "decision.json")
    return d


def extend(worker=None, log=print):
    d = decide()
    if not d["both_seeds_increase"]:
        log(json.dumps({"extend": "not run: the rule chose the action comparison"}))
        return
    pl_ = R.plan()
    ck = pl_["budgets"] + [pl_["extension"]]
    for t in _split(pl_["runs"], worker):
        run(t["block"], t["seed"], pl_["extension"], ck, log=log)


def control_rev(log=print):
    """Re-evaluate the s00 98-iteration checkpoints (same path) to get reversal / position-change counts; the score
    must reproduce the recorded one exactly (deterministic evaluation)."""
    it = R.plan()["budgets"][-1]
    for b in BLOCKS:
        for s in SEEDS:
            d = rd(b, s)
            rec = R._j(d / "run.json")
            key = f"{it}_rev"
            if key in rec["evals"]:
                continue
            e = R.evaluate_ckpt(cfg(), b, d / rec["checkpoints"][str(it)]["path"], "central")
            if e["score"] != rec["evals"][str(it)]["score"]:
                raise RuntimeError(f"{d}: re-evaluation {e['score']} != {rec['evals'][str(it)]['score']}")
            rec["evals"][key] = e
            R._jw(rec, d / "run.json")
            log(json.dumps({"control_rev": f"{b}_s{s}", "score": e["score"],
                            "reversals": sum(x["reversals"] for x in e["segments"])}))


def actions(worker=None, log=print):
    d = decide()
    if d["both_seeds_increase"]:
        log(json.dumps({"actions": "not run: the rule chose the budget extension"}))
        return
    it = R.plan()["budgets"][-1]
    ap = STUDY / "actions_plan.json"
    if not ap.exists():
        env = R.HD.env_config(cfg("taker_target"))["env"]
        R._jw({"schema": "rl-s00-target-plan-1.0", "decision": "data/rl/runs/s00_budget_v1/decision.json",
               "params": target_params(), "iterations": it,
               "decisions": it * R.plan()["decisions_per_iteration"], "control": "s00 runs of this study at "
               f"{it} iterations (same blocks, seeds, initial weights: torch.manual_seed(seed) before the build)",
               "action_set": "taker_target", "catalog": ["KEEP", "target 0 (close)"] +
               [f"long target {f}" for f in env["size_fracs"]] + [f"short target {f}" for f in env["size_fracs"]],
               "target_definition": "technical choice of this implementation (not a user decision): target lots = "
               "side * floor(frac * (|position| if on that side else 0 + floor(free * leverage / limit price))), i.e. "
               "the existing size level as a fraction of the largest position reachable on that side now under the "
               "existing margin rules (reversal: new side from the free balance before the close); order = target - "
               "position, one taker IOC at the existing protection; reduce-only when it only reduces; no order "
               "(masked) when already at the target",
               "engine_tests": "rust/hlsim/src/tests.rs target_* (KEEP, increase, partial reduction, reversal, close, "
               "mask), tests/test_rl_taker_target.py (real fragment, binding)",
               "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, ap)
    for t in _split(R.plan()["runs"], worker):
        R.train_and_eval(cfg("taker_target"), target_params(), t["block"], t["seed"], rd(t["block"], t["seed"], TARGET),
                         it, [it], log=log)


def action_table() -> list[dict]:
    it = R.plan()["budgets"][-1]
    out = []
    for s in SEEDS:
        for b in BLOCKS:
            c = ev(b, s, it)
            rc = R._j(rd(b, s) / "run.json")["evals"].get(f"{it}_rev")
            t = ev(b, s, it, TARGET)
            if c is None or t is None:
                continue
            c["reversals"] = None if rc is None else sum(x["reversals"] for x in rc["segments"])
            c["position_changes"] = None if rc is None else sum(x["position_changes"] for x in rc["segments"])
            rt = R._j(rd(b, s, TARGET) / "run.json")["evals"][str(it)]
            t["position_changes"] = sum(x["position_changes"] for x in rt["segments"])
            row = {"block": b, "seed": s, "s00": c, "target": t,
                   "target_minus_s00": {k: (None if c[k] is None else t[k] - c[k]) for k in
                                        ("score", "pnl_usd", "turnover_usd", "fees_usd", "max_drawdown", "reversals",
                                         "position_changes")},
                   "target_vs_flat": {"score": t["score"], "pnl_usd": t["pnl_usd"], "above_flat": t["score"] > 0}}
            out.append(row)
    return out


def table() -> dict:
    pl_ = R.plan()
    its = pl_["budgets"] + [pl_["extension"]]
    rows = [e for s in SEEDS for b in BLOCKS for it in its if (e := ev(b, s, it)) is not None]
    out = {"rows": rows, "diff_98_49": budget_diffs(*pl_["budgets"])}
    if any(r["iterations"] == pl_["extension"] for r in rows):
        out["diff_196_98"] = budget_diffs(pl_["budgets"][-1], pl_["extension"])
    if (STUDY / "decision.json").exists():
        out["decision"] = R._j(STUDY / "decision.json")
    at = action_table()
    if at:
        out["actions"] = at
        out["actions_mean_score_diff_per_seed"] = {
            s: float(np.mean([r["target_minus_s00"]["score"] for r in at if r["seed"] == s]))
            for s in SEEDS if sum(r["seed"] == s for r in at) == len(BLOCKS)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.s00_budget")
    ap.add_argument("cmd", choices=["freeze", "budget", "decide", "extend", "control-rev", "actions", "table"])
    ap.add_argument("--worker", default=None)
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "freeze":
        print(json.dumps(freeze()["v2_seed37"], indent=1))
    elif a.cmd in ("budget", "extend", "actions"):
        globals()[a.cmd](a.worker, log=log)
    elif a.cmd == "control-rev":
        control_rev(log=log)
    elif a.cmd == "decide":
        print(json.dumps(decide(), indent=1))
    elif a.cmd == "table":
        t = table()
        R._jw(t, STUDY / "table.json")
        R._jw(t, REPORT / "table.json")
        print(json.dumps(t, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
