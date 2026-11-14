"""Plan of the full family campaign 216 x 2 x 9 = 3888 studies from the measured pilot throughput (instruction
2026-11-14 section 12). Status PREPARED_NOT_RUN: written before any future run, started only by an explicit later
decision (run5 --family --plan <plan.json>).

Budget per generator: n = max(64, 8 * floor(300 * throughput / 8)), throughput = unique valid evaluations per second
of candidate evaluation measured in the pilot (median over the pilot studies of the generator; one teacher process
with the pilot worker count, two processes running at once). 300 s converts into a fixed count; it is not a timeout.
Separate cost terms: reference preparation (F0 + control + binning per stage, as a function of the BASE+ width),
TPE proposals (per batch, growing with the number of told trials), writes, concurrency."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import metric5, select5


def _pilot_records(cfg):
    from .run5 import teacher_dir
    out = []
    for sid in cfg["pilot"]["teachers"]:
        d = teacher_dir(cfg, sid)
        seq = json.loads((d / "sequence.json").read_text())
        res = json.loads((d / "resources.json").read_text()) if (d / "resources.json").exists() else {}
        for s in seq["steps"]:
            rec = json.loads((d / "studies" / f"{s['step']}.json").read_text())
            ev_wall = float(sum(sum(b.get("eval_wall_s", [])) for b in rec["batches"]))
            prop = [(i, float(b.get("propose_s", 0.0))) for i, b in enumerate(rec["batches"])]
            out.append({"teacher": sid, "step": s["step"], "generator": s["generator"],
                        "generation": s["generation"], "n_valid": rec["n_valid"], "eval_wall_s": ev_wall,
                        "throughput": rec["n_valid"] / ev_wall if ev_wall > 0 else None,
                        "kx": s["x_columns_before"], "stage": s["stage_timing"], "propose": prop,
                        "study_wall_s": rec["wall_s"], "session_s": s["session_s"],
                        "decision": s["decision"], "columns_added": s["columns_added"]})
        out[-1]["resources"] = res
    return out


def build(log=print) -> dict:
    from trilevel_v1.target_eng import soft_targets as stg
    cfg = select5.load_config()
    recs = _pilot_records(cfg)
    order = cfg["flow"]["order"]
    thr = {g: float(np.median([r["throughput"] for r in recs if r["generator"] == g])) for g in order}
    budgets = {g: int(max(64, 8 * int(300 * thr[g] / 8))) for g in order}
    # reference preparation cost vs BASE+ width (stages with a fresh F0; cached stages excluded)
    pts = [(r["kx"], r["stage"]["f0_s"] + r["stage"]["control_s"] + r["stage"]["binning_s"]) for r in recs
           if r["stage"].get("f0_cached") == [] and r["stage"]["f0_s"] > 0]
    kxs = np.array([p[0] for p in pts], float)
    cs = np.array([p[1] for p in pts], float)
    a, b = (np.polyfit(kxs, cs, 1) if len(pts) >= 2 and np.ptp(kxs) > 0 else (0.0, float(np.mean(cs))))
    # TPE proposal cost per batch vs number of told trials (startup batches excluded: no model)
    px, py = [], []
    for r in recs:
        for i, s in r["propose"]:
            if i * 8 >= 32:
                px.append(i * 8)
                py.append(s)
    pa, pb = (np.polyfit(px, py, 1) if len(px) >= 2 else (0.0, 0.0))

    def propose_cost(n):
        return float(sum(max(0.0, pa * t + pb) for t in range(32, n, 8)))
    # per-teacher cost with the pilot's mean BASE+ growth (kx before each step) and these budgets
    steps = {}
    for r in recs:
        steps.setdefault(r["step"], []).append(r)
    per_teacher = 0.0
    detail = []
    for sk, rr in sorted(steps.items(), key=lambda kv: (int(kv[0][1]), order.index(kv[1][0]["generator"]))):
        g = rr[0]["generator"]
        kx = float(np.mean([x["kx"] for x in rr]))
        prep = float(max(0.0, a * kx + b))
        ev = budgets[g] / thr[g]
        pc = propose_cost(budgets[g])
        per_teacher += prep + ev + pc
        detail.append({"step": sk, "generator": g, "budget": budgets[g], "mean_kx_pilot": kx, "prep_s": prep,
                       "eval_s": ev, "propose_s": pc})
    finalize_s = float(np.mean([r.get("resources", {}).get("finalize_s", 0.0) for r in recs if "resources" in r]
                               or [0.0]))
    per_teacher += finalize_s
    procs = 2
    reg = stg.load_registry()
    teachers = [e["soft_teacher_id"] for e in reg["artifacts"]]
    total_h = 216 * per_teacher / procs / 3600
    peak = [r.get("resources", {}).get("peak_rss_gb") for r in recs if r.get("resources")]
    plan = {"status": "PREPARED_NOT_RUN", "kind": "soft_v5_family_plan", "created_at": select5.now(),
            "studies": len(teachers) * 9 * int(cfg["flow"]["n_generations"]), "teachers": teachers,
            "generations": int(cfg["flow"]["n_generations"]), "order": order, "budgets": budgets,
            "budget_rule": cfg["family_plan"]["rule"], "throughput_evals_per_s": thr,
            "throughput_source": "pilot: median over the studies of the generator (2 teachers x 2 generations), one "
                                 "teacher process with the pilot workers, two processes at once",
            "pilot_measurements": [{k: r[k] for k in ("teacher", "step", "generator", "n_valid", "eval_wall_s",
                                                      "throughput", "kx", "study_wall_s")} for r in recs],
            "cost_model": {"prep_s_vs_kx": {"slope_s_per_column": float(a), "intercept_s": float(b),
                                            "points": [[float(x), float(y)] for x, y in pts]},
                           "propose_s_per_batch_vs_trials": {"slope": float(pa), "intercept": float(pb)},
                           "finalize_s_per_teacher": finalize_s, "per_teacher_steps": detail,
                           "per_teacher_s": per_teacher, "concurrent_processes": procs,
                           "workers_per_process": "pilot value (see run5 --pilot)",
                           "peak_rss_gb_per_process_pilot": peak,
                           "assumptions": "BASE+ growth of the pilot teachers; throughput of the pilot BASE+ widths "
                                          "(wider BASE+ in later steps is inside the medians of the generation-2 "
                                          "studies); concurrency as in the pilot (2 processes)",
                           "total_wall_h": total_h, "total_wall_days": total_h / 24},
            "evaluations_total": int(len(teachers) * int(cfg["flow"]["n_generations"]) * sum(budgets.values())),
            "start_command": "scripts/run_feature_selection_soft.ps1 -Family -Plan "
                             "data/results/featgen/soft_v5/family_plan/plan.json (explicit future decision only)",
            "note": "the plan only converts measured throughput into fixed counts; it does not start the campaign and "
                    "does not mix the COMPLETE export of the 216 targets with the completion of 3888 studies"}
    plan["plan_key"] = metric5.sha({k: plan[k] for k in ("teachers", "budgets", "order", "generations")})
    out = select5.ROOT / cfg["output"]["root"] / "family_plan" / "plan.json"
    select5.atomic_json(plan, out)
    log(f"family plan: budgets {budgets}, per teacher {per_teacher / 3600:.2f} h, total {total_h:.1f} h with "
        f"{procs} processes")
    return plan
