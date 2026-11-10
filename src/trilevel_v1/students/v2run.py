"""Driver of the Students v2 MTM pilot (docs/simple_students_v2_contract.md).

    python -m trilevel_v1.students.v2run                     # status (nothing is computed)
    python -m trilevel_v1.students.v2run --stage A [--procs 5 --threads 3]
    python -m trilevel_v1.students.v2run --stage B [--threads 16]    # teacher (budgeted) + L2 / pi0 + eval
    python -m trilevel_v1.students.v2run --stage C                   # only if the frozen B rule allows it
    python -m trilevel_v1.students.v2run --stage report

Resume = the same command: complete results with the same version key are reused; the B / C budget clocks are
cumulative and a reached limit is never reopened (the command then only rebuilds the status / report)."""
from __future__ import annotations

import argparse
import json
import sys

from . import v2common as V


def status(cfg) -> dict:
    rd = V.run_dir(cfg)
    out = {"run_id": V.run_id(cfg), "run_dir": str(rd)}
    for st, f in (("A", rd / "A" / "status_A.json"), ("B", rd / "B" / "status_B.json"), ("C", rd / "C" / "status_C.json")):
        out[st] = json.loads(f.read_text()) if f.exists() else {"status": "NOT_STARTED"}
    try:
        from .teacher import status as tst
        out["B_teacher"] = tst(cfg)
    except Exception as e:  # noqa: BLE001 - status only
        out["B_teacher"] = repr(e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Students v2 MTM pilot (no arguments: status)")
    ap.add_argument("--stage", choices=["A", "B", "C", "report"])
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--teacher-worker", action="store_true")
    a = ap.parse_args(argv)
    cfg = V.load_config()
    if a.teacher_worker:
        from .teacher import worker
        return worker(a.threads)
    if not a.stage:
        print(json.dumps(status(cfg), indent=1, default=str))
        return 0
    from ..featgen.campaign4 import high_qos
    high_qos()
    if a.stage == "A":
        from .revalue import run_stage
        print(json.dumps(run_stage(cfg, a.procs, max(1, a.threads)), indent=1))
    elif a.stage == "B":
        from .teacher import supervise
        st = supervise(cfg, a.threads)
        V.log(f"teacher: {json.dumps(st, default=str)[:600]}")
        from .pilot import run_b
        print(json.dumps(run_b(cfg, a.threads), indent=1, default=str)[:4000])
    elif a.stage == "C":
        from .pilot import run_c
        print(json.dumps(run_c(cfg, a.threads), indent=1, default=str)[:4000])
    elif a.stage == "report":
        from .report_v2 import build
        print(build(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
