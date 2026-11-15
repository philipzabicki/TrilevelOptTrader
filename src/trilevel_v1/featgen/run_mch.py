"""Driver of the generator-metric choice experiment (scripts/run_feature_metric_choice.ps1; instruction
TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md).

    --plan       freeze the plan (sources, periods, blocks, items) and check the known-answer construction numerically
                 (truth signs, valid masses) before any method is run
    --controls   known-answer scenarios: 24 realisations on BASE25 and the first 6 on the 149-column contexts,
                 both teachers, both methods, embedded and independent feature on the same target copy
    --market     original targets on BASE25: 18 subset configurations + family winners of the previous report + slow
                 noise, both methods, sampled minutes and all allowed validation minutes; agreement with the old banks
    --costs      measured preparation / evaluation times of both methods (BASE25 and 149 columns)
    --dense_controls  supplement (added after the sampled control results, not in the frozen plan): the first 6
                 realisations on BASE25 with contributions on all allowed validation minutes
    --report     small tables and figures (reports/metric_choice)
    --status     status (nothing computed)
Without a switch: plan, controls, market, costs, report. Finished units are never recomputed; a resume never changes
draws or parameters."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from . import select5

ORDER = ("plan", "controls", "market", "costs", "report")
EXTRA = ("dense_controls",)


def log_to(name):
    from . import mch_real
    path = mch_real.out_root() / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(*a):
        msg = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def step_plan(log):
    from . import mch_real
    p = mch_real.make_plan(log=log)
    if not p["known_answer_check"]["ok"]:
        raise RuntimeError(f"known-answer check failed: {p['known_answer_check']['failures'][:5]}")


def step_controls(log):
    from . import mch_real
    log(f"controls: {mch_real.run_controls(log=log)} new units")


def step_market(log):
    from . import mch_real
    log(f"market: {mch_real.run_market(log=log)} new units")


def step_dense_controls(log):
    from . import mch_real
    log(f"dense controls (supplement after the sampled results): {mch_real.run_controls_dense(log=log)} new units")


def step_costs(log):
    from . import mch_real
    mch_real.run_costs(log=log)


def step_report(log):
    from . import mch_report
    mch_report.run(log=log)


def status() -> dict:
    from . import mch_real
    cfg = mch_real.load_config()
    root = mch_real.out_root(cfg)
    st = {"plan": (root / "plan.json").exists()}
    if st["plan"]:
        plan = json.loads((root / "plan.json").read_text())
        st["plan_key"] = plan["plan_key"]
        st["known_answer_check_ok"] = plan["known_answer_check"]["ok"]
        st["controls"] = f"{len(mch_real.bank_read(root, 'controls'))}/{plan['counts']['control_records']}"
        st["market"] = f"{len(mch_real.bank_read(root, 'market'))}/{plan['counts']['market_records']}"
        st["costs"] = (root / "costs.json").exists()
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    for s in (*ORDER, *EXTRA, "status"):
        ap.add_argument(f"--{s}", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    select5.high_qos()
    for s in [s for s in (*ORDER[:-1], *EXTRA, ORDER[-1]) if getattr(a, s)] or list(ORDER):
        log = log_to(s)
        log(f"step {s} start")
        globals()[f"step_{s}"](log)
        log(f"step {s} done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
