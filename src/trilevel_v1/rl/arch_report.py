"""Tables of the architecture study (configs/rl_arch_study_v1.json).

    python -m trilevel_v1.rl.arch_report imitation S1|S2     # ranking table json
    python -m trilevel_v1.rl.arch_report select              # PPO candidates by the frozen rule (S1 + S2)
    python -m trilevel_v1.rl.arch_report ledger              # every configuration / split / seed / checkpoint
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import arch_imit as A

OUT = A.STUDY
REPORT = A.REPORT


def prior_reference(split: str) -> dict:
    """Constant model per (teacher, pre side) with the fit-row frequencies: its validation log loss; AP of a
    constant score = base rate of the type."""
    feat, d = A.prepared(split, int(A.rp()["window_minutes"]))
    out = {}
    for t in A.TEACHERS:
        f, v = d["fit"][t], d["valid"][t]
        P = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                P[a, b] = ((f["pre"] == a) & (f["post"] == b)).sum() + 0.5
            P[a] /= P[a].sum()
        out[t] = {"logloss": float(-np.log(P[v["pre"], v["post"]]).mean())}
    out["logloss_mean"] = float(np.mean([out[t]["logloss"] for t in A.TEACHERS]))
    return out


def imitation(split: str) -> dict:
    plan = A._J(OUT / "imitation_plan.json")
    rows = []
    for s in plan["specs"]:
        p = A.IMIT / split / f"{s['name']}_s{plan['seed']}" / "result.json"
        if not p.exists():
            continue
        r = A._J(p)
        v = r["valid"]
        row = {"name": s["name"], "family": s["family"], "role": s["role"], "score": v["score"],
               "logloss_mean": v["logloss_mean"], "best_step": r["best_step"],
               "params_encoder": r["cost"]["params_encoder"], "train_s": r["cost"]["train_s"],
               "s_per_step": r["cost"]["s_per_step"], "vram_peak_gb": r["cost"]["vram_peak_gb"]}
        for t in A.TEACHERS:
            ty = v[t]["types"]
            row[t] = {"mean_ap": v[t]["mean_ap"], "logloss": v[t]["logloss"],
                      "ap": {k: ty[k]["ap"] for k in A.TYPES},
                      "lift": {k: (ty[k]["ap"] / ty[k]["base_rate"] if ty[k]["base_rate"] and ty[k]["ap"] is not None
                                   and ty[k]["ap"] == ty[k]["ap"] else None) for k in A.TYPES},
                      "groups": v[t]["groups"]}
        rows.append(row)
    n = len(rows)
    for t in A.TEACHERS:
        order = sorted(rows, key=lambda r: -(r[t]["mean_ap"] or -1))
        for i, r in enumerate(order):
            r[t]["rank"] = i + 1
        med = float(np.median([r[t]["mean_ap"] for r in rows])) if rows else None
        for r in rows:
            r[t]["above_median"] = r[t]["mean_ap"] > med
    order = sorted(range(n), key=lambda i: (-(rows[i]["score"] or -1), i))
    for k, i in enumerate(order):
        rows[i]["rank"] = k + 1
    # hybrid vs its two controls
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(r)
    triples = {}
    for f, rs in fam.items():
        h = [r for r in rs if r["role"] == "hybrid"]
        if not h:
            continue
        h = h[0]
        triples[f] = {"hybrid": h["name"], "controls": {c["name"]: {t: {"hybrid_minus_control_ap": h[t]["mean_ap"] -
                                                                         c[t]["mean_ap"]} for t in A.TEACHERS}
                                                        for c in rs if c is not h}}
    base = {}
    feat, d = A.prepared(split, int(A.rp()["window_minutes"]))
    for t in A.TEACHERS:
        base[t] = {k: float(((d["valid"][t]["pre"] == a) & (d["valid"][t]["post"] == b)).sum()
                            / max(1, (d["valid"][t]["pre"] == a).sum())) for k, (a, b) in A.TYPE_CELL.items()}
        base[t]["mean_ranked"] = None
    return {"split": split, "n": n, "rows": rows, "triples": triples, "prior": prior_reference(split),
            "base_rates": base}


def select() -> dict:
    """Frozen rule (configs/rl_arch_study_v1.json research_parameters.ppo_selection_rule) on the S1 ranking."""
    t1 = imitation("S1")
    rows = {r["name"]: r for r in t1["rows"]}
    order = sorted(t1["rows"], key=lambda r: r["rank"])
    hyb_both = [r["name"] for r in order if r["role"] == "hybrid" and all(r[t]["above_median"] for t in A.TEACHERS)]
    mech = "pr_h"
    strong = [h for h in hyb_both if h != mech][:3]
    if mech in hyb_both[:3]:
        strong = [h for h in hyb_both][:3]
        mech_pick = "moe_h" if "moe_h" not in strong else None
        mech_note = "pr_h qualified as strong hybrid; mechanism place -> moe_h"
    else:
        mech_pick = mech
        mech_note = "pr_h enters as the mechanism pick"
    spec = []
    for t in A.TEACHERS:
        o = [x for x in A.TEACHERS if x != t][0]
        for r in order:
            if r[t]["rank"] == 1 and not r[o]["above_median"]:
                spec.append((r[t]["mean_ap"], r["name"], t))
    spec = sorted(spec, reverse=True)[:1]
    simple = [r["name"] for r in order if r["role"] in ("baseline", "strong_control")][:2]
    models = ["s00"]
    for x in [s for s in simple if s != "b_mlp"]:
        if len([m for m in models if m not in ("s00",)]) < 1:
            models.append(x)
    models += strong
    if spec and spec[0][1] not in models:
        models.append(spec[0][1])
    if mech_pick and mech_pick not in models:
        models.append(mech_pick)
    best_h = strong[0] if strong else None
    control = None
    if best_h:
        fam = rows[best_h]["family"]
        ctr = [r for r in order if r["family"] == fam and r["role"] == "control"]
        if ctr and len(models) < 8:
            control = ctr[0]["name"]
            models.append(control)
    return {"hybrids_above_median_both": hyb_both, "strong_hybrids": strong, "specialist": spec,
            "simple_two_best": simple, "mechanism_pick": mech_pick, "mechanism_note": mech_note,
            "control_of_best_hybrid": control, "ppo_models_s1": models[:8]}


def ledger() -> dict:
    """Every configuration / split / seed / checkpoint with its path, so that any stage can be resumed."""
    from . import arch_ppo as P
    P.activate()
    plan = A._J(OUT / "imitation_plan.json")
    rows = []
    for split in ("S1", "S2"):
        for s in plan["specs"]:
            d = A.IMIT / split / f"{s['name']}_s{plan['seed']}"
            if (d / "result.json").exists():
                r = A._J(d / "result.json")
                rows.append({"stage": f"imitation_{split}", "name": s["name"], "seed": plan["seed"],
                             "checkpoint": r["checkpoint"], "best_step": r["best_step"], "steps": r["steps"],
                             "score": r["valid"]["score"], "ownstate": (d / "ownstate.json").exists(),
                             "resume": f"scripts/run_rl_arch_study.ps1 -Stage {'screen' if split == 'S1' else 'check'}"})
    pp = A.STUDY / "ppo" / "runs"
    for d in sorted(pp.glob("*/*")):
        rp = d / "run.json"
        if not rp.exists():
            continue
        r = A._J(rp)
        for it, c in sorted(r["checkpoints"].items(), key=lambda kv: int(kv[0])):
            e = r["evals"].get(it)
            rows.append({"stage": "ppo", "name": d.parent.name, "block": r["block"], "seed": r["seed"],
                         "iteration": int(it), "checkpoint": str((d / c["path"]).relative_to(A.rldata.WT_ROOT))
                         .replace("\\", "/"), "resumable": c["resumable"],
                         "score": None if e is None else e["score"], "pnl_usd": None if e is None else e["pnl_usd"]})
    out = {"schema": "rl-arch-ledger-1.0", "rows": rows}
    A._JW(out, OUT / "ledger.json")
    A._JW(out, REPORT / "ledger.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["imitation", "select", "ledger"])
    ap.add_argument("split", nargs="?", default="S1")
    a = ap.parse_args(argv)
    if a.cmd == "imitation":
        t = imitation(a.split)
        A._JW(t, OUT / f"imitation_table_{a.split}.json")
        A._JW(t, REPORT / f"imitation_table_{a.split}.json")
        for r in sorted(t["rows"], key=lambda r: r["rank"]):
            print(f"{r['rank']:2d} {r['name']:12s} {r['role']:15s} score={r['score']:.5f} "
                  f"t221={r['t221']['mean_ap']:.5f}(#{r['t221']['rank']}) t68={r['t68']['mean_ap']:.5f}"
                  f"(#{r['t68']['rank']}) ll={r['logloss_mean']:.4f} step={r['best_step']} {r['train_s']:.0f}s "
                  f"{r['vram_peak_gb']:.2f}GB")
        print("prior", t["prior"])
    elif a.cmd == "ledger":
        print(len(ledger()["rows"]))
    else:
        s = select()
        A._JW(s, OUT / "ppo_selection_s1.json")
        print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
