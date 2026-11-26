"""PPO stage of the architecture study (configs/rl_arch_study_v1.json).

    python -m trilevel_v1.rl.arch_ppo freeze --models a,b,...     # PPO plan (models, budgets, blocks, seeds)
    python -m trilevel_v1.rl.arch_ppo stage1 [--worker k/n]       # every model: Feb / Apr, seed 37, 3 M (ckpt 12/25/49)
    python -m trilevel_v1.rl.arch_ppo promote --finalists a,b,c   # record the finalists (rule in the plan)
    python -m trilevel_v1.rl.arch_ppo final [--worker k/n]        # finalists + s00: Feb / Apr / Jul x 37 / 38 / 39 to 6 M
    python -m trilevel_v1.rl.arch_ppo table

Everything except the network is the rl_window_hpo_v2 setting (hpo_v2.cfg: environment, taker / SL-TP actions,
DeltaE reward in USDC, execution hyb + replay_depth central, per-block scaler, low-discrepancy fragment schedule,
PPO settings of s00, bf16 autocast, continuous evaluation account per common segment, FLAT = 0). The architectures
start from random weights (torch.manual_seed(seed) before the build). Baseline = s00 (MLP W1 2 x 128, family mlp,
account at the input), run again here with the same seed so its curve has the same checkpoints; its 49 / 98 scores
must equal the stored s00_budget_v1 ones (deterministic training).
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

CFG = Path("configs/rl_arch_study_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "arch_study_v1" / "ppo"
REPORT = Path("reports/rl_arch_study_v1")
S00_STORED = rldata.RL_ROOT / "runs" / "s00_budget_v1" / "runs" / "s00"
STAGE1 = {"blocks": ["feb", "apr"], "seeds": [37], "target": 49, "ckpts": [12, 25, 49]}
FINAL = {"blocks": ["feb", "apr", "jul"], "seeds": [37, 38, 39], "target": 98, "ckpts": [12, 25, 49, 98]}


def activate() -> None:
    R.STUDY = STUDY


def cfg() -> dict:
    return V2.cfg()


def s00_params() -> dict:
    return R._j(V2.V2 / "runs" / "s00" / "feb_s37" / "run.json")["params"]


def arch_params(spec: dict, name: str) -> dict:
    s = s00_params()
    return {"family": "arch", "window": int(spec["window"]), "width": int(s["width"]), "lr": s["lr"],
            "gamma": s["gamma"], "entropy_coeff": s["entropy_coeff"], "arch": name, "arch_spec": spec}


def rd(name: str, block: str, seed: int) -> Path:
    return STUDY / "runs" / name / f"{block}_s{seed}"


def freeze(models: list[str]) -> dict:
    imp = R._j(rldata.RL_ROOT / "runs" / "arch_study_v1" / "imitation_plan.json")
    by = {s["name"]: s for s in imp["specs"]}
    p2 = R._j(V2.V2 / "plan.json")
    params = {"s00": s00_params()}
    for m in models:
        if m == "s00":
            continue
        params[m] = arch_params(by[m]["spec"], m)
    p = {"schema": "rl-arch-ppo-plan-1.0", "config": str(CFG).replace("\\", "/"),
         "config_sha256": R._sha_file(CFG), "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json",
         "base_plan_config_sha256": p2["config_sha256"], "features": p2["features"],
         "segments": {b: p2["segments"][b] for b in ("feb", "apr", "jul")}, "precision": p2["precision"],
         "micro_batch": p2["micro_batch"], "criterion": p2["criterion"], "models": ["s00"] + [m for m in models
                                                                                              if m != "s00"],
         "params": params, "stage1": STAGE1, "final": FINAL,
         "decisions_per_iteration": cfg()["research_parameters"]["decisions_per_iteration"],
         "selection": R._j(CFG)["research_parameters"].get("ppo_stage_rules"),
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = STUDY / "plan.json"
    if dst.exists():
        old = R._j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("ppo plan.json exists with different content")
        return old
    R._jw(p, dst)
    R._jw(p, REPORT / "ppo_plan.json")
    return p


def _split(items, worker):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    return [x for i, x in enumerate(items) if i % n == k]


def run(name: str, block: str, seed: int, target: int, ckpts: list[int], log=print) -> dict:
    pl_ = R.plan()
    return R.train_and_eval(cfg(), pl_["params"][name], block, seed, rd(name, block, seed), target, ckpts, log=log)


def stage1_tasks() -> list[tuple]:
    pl_ = R.plan()
    # expensive models first so that the two workers finish together
    return [(m, b, s) for m in pl_["models"] for b in STAGE1["blocks"] for s in STAGE1["seeds"]]


def stage1(worker=None, log=print) -> None:
    for m, b, s in _split(stage1_tasks(), worker):
        run(m, b, s, STAGE1["target"], STAGE1["ckpts"], log=log)


def s00_reproduction() -> list[dict]:
    out = []
    for b in ("feb", "apr"):
        for s in (37, 38):
            mine = rd("s00", b, s) / "run.json"
            old = S00_STORED / f"{b}_s{s}" / "run.json"
            if not mine.exists() or not old.exists():
                continue
            a, o = R._j(mine)["evals"], R._j(old)["evals"]
            for it in ("49", "98"):
                if it in a and it in o:
                    out.append({"block": b, "seed": s, "iteration": int(it), "here": a[it]["score"],
                                "stored": o[it]["score"], "equal": a[it]["score"] == o[it]["score"]})
    return out


def promote(finalists: list[str]) -> dict:
    p = STUDY / "finalists.json"
    if p.exists():
        old = R._j(p)
        if old["finalists"] != finalists:
            raise RuntimeError("finalists already recorded differently")
        return old
    d = {"finalists": finalists, "baseline": "s00", "rule": R._j(CFG)["research_parameters"].get("ppo_stage_rules"),
         "stage1_table": table()["stage1"], "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    R._jw(d, p)
    R._jw(d, REPORT / "ppo_finalists.json")
    return d


def final_tasks() -> list[tuple]:
    fin = R._j(STUDY / "finalists.json")["finalists"]
    return [(m, b, s) for s in FINAL["seeds"] for m in ["s00"] + fin for b in FINAL["blocks"]]


def final(worker=None, log=print) -> None:
    for m, b, s in _split(final_tasks(), worker):
        run(m, b, s, FINAL["target"], FINAL["ckpts"], log=log)


def ev(name: str, block: str, seed: int, it: int) -> dict | None:
    p = rd(name, block, seed) / "run.json"
    if not p.exists():
        return None
    rec = R._j(p)
    e = rec["evals"].get(str(it))
    if e is None:
        return None
    segs = e["segments"]
    tr = [t for t in rec.get("train", []) if t["to_iteration"] >= it]
    return {"model": name, "block": block, "seed": seed, "iterations": it,
            "decisions": it * R.plan()["decisions_per_iteration"], "score": e["score"], "pnl_usd": e["pnl_usd"],
            "fees_usd": sum(s["fees_usd"] for s in segs), "turnover_usd": sum(s["turnover_usd"] for s in segs),
            "funding_usd": sum(s["funding_usd"] for s in segs), "max_drawdown": max(s["max_drawdown"] for s in segs),
            "exhausted": any(s["exhausted"] for s in segs),
            "trades": sum(s.get("position_changes", 0) for s in segs),
            "reversals": sum(s.get("reversals", 0) for s in segs),
            "minutes_in_position": sum(s["minutes_in_position"] for s in segs),
            "days": sum(s["days"] for s in segs),
            "train_wall_s_total": sum(t["wall_s"] for t in rec.get("train", [])),
            "train_wall_s_segment": tr[0]["wall_s"] if tr else None,
            "vram_gb": max((t["cuda_max_alloc_gb"] for t in rec.get("train", [])), default=None),
            "eval_s": e.get("eval_s")}


def paired(models: list[str], blocks, seeds, it: int) -> list[dict]:
    out = []
    for m in models:
        for b in blocks:
            for s in seeds:
                x, c = ev(m, b, s, it), ev("s00", b, s, it)
                if x is None:
                    continue
                out.append({**x, "minus_s00_score": None if c is None else x["score"] - c["score"],
                            "minus_s00_pnl": None if c is None else x["pnl_usd"] - c["pnl_usd"],
                            "vs_flat_score": x["score"], "vs_flat_pnl": x["pnl_usd"]})
    return out


def robustness(rows: list[dict], key: str) -> dict:
    """Mean of `key` over all (block, seed) cells, without the best block, without the best seed, sign counts."""
    v = [r for r in rows if r[key] is not None]
    if not v:
        return {}
    vals = np.array([r[key] for r in v])
    by_b, by_s = {}, {}
    for r in v:
        by_b.setdefault(r["block"], []).append(r[key])
        by_s.setdefault(r["seed"], []).append(r[key])
    bb = max(by_b, key=lambda k: np.mean(by_b[k]))
    bs = max(by_s, key=lambda k: np.mean(by_s[k]))
    wo_b = [r[key] for r in v if r["block"] != bb]
    wo_s = [r[key] for r in v if r["seed"] != bs]
    mean = float(vals.mean())
    res = {"n": len(v), "mean": mean, "median": float(np.median(vals)), "positive": int((vals > 0).sum()),
           "best_block": bb, "mean_without_best_block": float(np.mean(wo_b)) if wo_b else None,
           "best_seed": bs, "mean_without_best_seed": float(np.mean(wo_s)) if wo_s else None,
           "per_block_mean": {k: float(np.mean(x)) for k, x in by_b.items()},
           "per_seed_mean": {str(k): float(np.mean(x)) for k, x in by_s.items()}}
    lo = [mean, res["mean_without_best_block"], res["mean_without_best_seed"]]
    lo = [x for x in lo if x is not None]
    n = len(v)
    if all(x > 0 for x in lo) and res["positive"] * 3 >= 2 * n:
        res["verdict"] = "positive"
    elif all(x < 0 for x in lo) and (n - res["positive"]) * 3 >= 2 * n:
        res["verdict"] = "negative"
    else:
        res["verdict"] = "unresolved"
    res["verdict_rule"] = ("positive / negative only if the mean, the mean without the best block and the mean "
                           "without the best seed share the sign and >= 2/3 of the cells have it; otherwise "
                           "unresolved")
    return res


def table() -> dict:
    pl_ = R.plan()
    out = {"stage1": {str(it): paired(pl_["models"], STAGE1["blocks"], STAGE1["seeds"], it) for it in STAGE1["ckpts"]},
           "s00_reproduction": s00_reproduction()}
    if (STUDY / "finalists.json").exists():
        fin = R._j(STUDY / "finalists.json")["finalists"]
        out["finalists"] = fin
        out["final"] = {}
        for it in FINAL["ckpts"]:
            rows = paired(["s00"] + fin, FINAL["blocks"], FINAL["seeds"], it)
            out["final"][str(it)] = {"rows": rows, "summary": {
                m: {"minus_s00": robustness([r for r in rows if r["model"] == m], "minus_s00_score"),
                    "vs_flat": robustness([r for r in rows if r["model"] == m], "vs_flat_score"),
                    "minus_s00_pnl": robustness([r for r in rows if r["model"] == m], "minus_s00_pnl"),
                    "vs_flat_pnl": robustness([r for r in rows if r["model"] == m], "vs_flat_pnl")}
                for m in ["s00"] + fin}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.arch_ppo")
    ap.add_argument("cmd", choices=["freeze", "stage1", "promote", "final", "table"])
    ap.add_argument("--worker", default=None)
    ap.add_argument("--models")
    ap.add_argument("--finalists")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "freeze":
        print(json.dumps(freeze(a.models.split(","))["models"]))
    elif a.cmd == "stage1":
        stage1(a.worker, log=log)
    elif a.cmd == "promote":
        print(json.dumps(promote(a.finalists.split(","))["finalists"]))
    elif a.cmd == "final":
        final(a.worker, log=log)
    else:
        t = table()
        R._jw(t, STUDY / "table.json")
        R._jw(t, REPORT / "ppo_table.json")
        print(json.dumps({k: v for k, v in t.items() if k != "stage1"}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
