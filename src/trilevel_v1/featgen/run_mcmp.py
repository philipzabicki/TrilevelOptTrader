"""Driver of the gap repair + experimental metric comparison (scripts/run_gap_repair_metric_comparison.ps1;
instruction TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md v1).

    --repair     repair seeds 37 / 38 / 39, BASE25-mc builds, stream / BASE checks (full for 37, light for 38 / 39),
                 hidden-candle check
    --controls   synthetic controls with a known answer (methods A, B, v5)
    --features   generator columns of the pool and of the contexts on the repaired inputs (feature store)
    --compare    plan (before results) + all variants of the real comparison (resumable bank)
    --scaling    full fold-5 measurement (method B run; method A measured, run or NOT_RUN_COST)
    --report     analyses, small tables / figures, the two reports
    --status     status (nothing computed)
Without a switch: repair, controls, features, compare, scaling, report (each step resumes / skips finished work;
a normal resume never changes draws or parameters)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

from . import mcmp, select5

UTC = timezone.utc
ROOT = mcmp.ROOT


def log_to(name):
    path = ROOT / "data/results/featgen/metric_comparison/logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(*a):
        msg = f"{datetime.now(UTC).strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def step_repair(log):
    from hlhist.io import atomic_write_json
    from trilevel_v1 import base25mc, repair_mc, repair_mc_check
    rcfg = repair_mc.load_config()
    for s in [rcfg["rng"]["base_seed"], *rcfg["rng"]["robustness_seeds"]]:
        repair_mc.build(s, log=log)
        base25mc.build(s, log=log)
    sc = repair_mc.view_dir(37) / "stream_check.json"
    if not sc.exists() or not json.loads(sc.read_text()).get("ok"):
        r = repair_mc_check.stream_check(37, log=log)
        atomic_write_json(r, sc)
    for s in [rcfg["rng"]["base_seed"], *rcfg["rng"]["robustness_seeds"]]:
        d = base25mc.out_dir(s)
        m = json.loads((d / "manifest.json").read_text())
        c = d / "checks.json"
        if not c.exists() or json.loads(c.read_text()).get("base_key") != m["base_key"] \
                or not json.loads(c.read_text()).get("ok"):
            repair_mc_check.check_base(s, full=(s == rcfg["rng"]["base_seed"]), log=log)
    hc = repair_mc.out_root() / "hidden_check" / "hidden_seed37.json"
    if not hc.exists():
        repair_mc_check.hidden_check(37, log=log)


def step_controls(log):
    from . import mcmp_synth
    out = ROOT / mcmp.load_config()["output"]["root"] / "synthetic"
    r = mcmp_synth.run(out, log=log)
    mcmp_synth.analyse(out)
    log(f"controls done in {r['wall_s']:.0f}s")


def step_features(log):
    from . import gen3, mcmp_real
    plan = mcmp_real.make_plan(log=log)
    sub = set(plan["pool"]["subset"])
    for rep in sorted({v["repair"] for v in plan["variants"].values()}):
        data = mcmp_real.RealData(rep)
        t = time.perf_counter()
        items = [c for c in plan["pool"]["candidates"] if rep == 37 or c["key"] in sub]
        for sid, tp in plan["teachers"].items():
            for cx in tp["contexts"]:
                items += cx["configs"]
        seen = set()
        for c in items:
            k = (c["family"], gen3.key(c["family"], c["params"]))
            if k in seen:
                continue
            seen.add(k)
            data.gen(c["family"], c["params"])
        log(f"features repair {rep}: {len(seen)} configurations in {time.perf_counter() - t:.0f}s")


def step_compare(log, only=None):
    from . import mcmp_real
    r = mcmp_real.run(only, log=log)
    log(f"compare done in {r['wall_s']:.0f}s")


def step_scaling(log):
    from . import mcmp_scaling
    mcmp_scaling.run(log=log)


def step_report(log):
    from . import mcmp_report
    mcmp_report.run(log=log)


def status() -> dict:
    from . import mcmp_real
    cfg = mcmp.load_config()
    root = mcmp_real.out_root(cfg)
    st = {"plan": (root / "plan.json").exists()}
    if st["plan"]:
        plan = json.loads((root / "plan.json").read_text())
        st["plan_key"] = plan["plan_key"]
        for v, vv in plan["variants"].items():
            n_c = len(plan["pool"]["candidates"]) if vv["scope"] == "all" else len(plan["pool"]["subset"])
            n_x = len(vv.get("contexts") or ["ctx25", "ctx75", "ctx150"])
            st[v] = f"{len(mcmp_real.bank_done(root, v))}/{n_c * n_x * len(plan['teachers'])}"
    syn = root / "synthetic" / "results.jsonl"
    st["synthetic_results"] = len(syn.read_text().splitlines()) if syn.exists() else 0
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    for s in ("repair", "controls", "features", "compare", "scaling", "report", "status"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("--variants", default="")
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    select5.high_qos()
    steps = [s for s in ("repair", "controls", "features", "compare", "scaling", "report") if getattr(a, s)]
    if not steps:
        steps = ["repair", "controls", "features", "compare", "scaling", "report"]
    for s in steps:
        log = log_to(s)
        log(f"step {s} start")
        if s == "compare":
            step_compare(log, [x for x in a.variants.split(",") if x] or None)
        else:
            globals()[f"step_{s}"](log)
        log(f"step {s} done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
