"""Driver of the rule-witness gain trial on the 72 frozen configurations (scripts/run_feature_rule_gain_trial.ps1;
instruction TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md).

    --reference  the delivered prototype vs the port on the same synthetic arrays (must pass before the market)
    --plan       plan with the identifiers of inputs / samples / controls (written before the first evaluation)
    --main       72 configurations x 2 teachers x 3 contexts (432 evaluations, 5 folds, true + 3 shifts)
    --controls   representation of BASE+, noise / width, context members (reported separately)
    --repeat     the 18-configuration subset: sampling seeds 38 / 39 and the larger stored sample
    --costs      measured generation / preparation / evaluation times + one evaluation from scratch vs the bank
    --report     small tables (reports/rule_gain_trial)
    --status     status (nothing computed)
    --one T C K  one evaluation from scratch: teacher id, context id (ctx25 / ctx75 / ctx150), configuration key
Without a switch: reference, plan, main, controls, repeat, costs, report. Every step resumes: finished bank lines
are never recomputed and a resume never changes draws or parameters."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from . import mcmp, select5

ROOT = mcmp.ROOT
ORDER = ("reference", "plan", "main", "controls", "repeat", "costs", "report")


def log_to(name):
    from . import rwg_real
    path = rwg_real.out_root() / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(*a):
        msg = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def step_reference(log):
    from hlhist.io import atomic_write_json
    from . import rwg_real, rwg_ref
    r = rwg_ref.compare(log=log)
    root = rwg_real.out_root()
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(r, root / "reference.json")
    log(f"reference vs port: {r['n_cases']} cases, max |diff| {r['max_abs_diff']}, "
        f"rule / h mismatches {len(r['rule_or_h_mismatches'])}, ok={r['ok']}")
    if not r["ok"]:
        raise RuntimeError("the port does not reproduce the reference; the market steps are not run")


def _require_reference():
    from . import rwg_real
    p = rwg_real.out_root() / "reference.json"
    if not p.exists() or not json.loads(p.read_text()).get("ok"):
        raise RuntimeError("run --reference first (the prototype must be reproduced before the market)")


def step_plan(log):
    from . import rwg_real
    _require_reference()
    rwg_real.make_plan(log=log)


def _run(log, steps):
    from . import rwg_real
    _require_reference()
    r = rwg_real.run(steps, log=log)
    log(f"{'/'.join(steps)} done in {r['wall_s']:.0f}s (data load {r['data_load_s']:.1f}s)")


def step_main(log):
    _run(log, ("main",))


def step_controls(log):
    _run(log, ("controls",))


def step_repeat(log):
    _run(log, ("repeat",))


def step_costs(log):
    from . import rwg_costs
    rwg_costs.run(log=log)


def step_report(log):
    from . import rwg_report
    rwg_report.run(log=log)


def status() -> dict:
    from . import rwg_real
    root = rwg_real.out_root()
    st = {"reference": (root / "reference.json").exists(), "plan": (root / "plan.json").exists()}
    if st["plan"]:
        plan = json.loads((root / "plan.json").read_text())
        c = plan["counts"]
        st["plan_key"] = plan["plan_key"]
        want = {"main": c["main_configurations"], **c["repeat_configurations"], "ctl_repr": c["ctl_repr"],
                "ctl_noise": c["ctl_noise"], "ctl_width": c["ctl_width"], "ctl_members": c["ctl_members"]}
        for v, n in want.items():
            st[v] = f"{len(rwg_real.bank_done(root, v))}/{n}"
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    for s in (*ORDER, "status"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("--one", nargs=3, metavar=("TEACHER", "CONTEXT", "KEY"))
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    select5.high_qos()
    if a.one:
        from . import rwg_real
        print(json.dumps(rwg_real.one(*a.one, log=lambda *x: None), indent=1))
        return 0
    steps = [s for s in ORDER if getattr(a, s)] or list(ORDER)
    for s in steps:
        log = log_to(s)
        log(f"step {s} start")
        globals()[f"step_{s}"](log)
        log(f"step {s} done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
