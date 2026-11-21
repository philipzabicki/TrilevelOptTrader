"""Continue the existing v4 TPE study one trial at a time until a wall-clock deadline."""
from __future__ import annotations

import argparse
import math
import os
import subprocess
from datetime import datetime, timedelta, timezone

import psutil

from . import common as C, next_status as STATUS, next_study as N, run as R


def now():
    return datetime.now(timezone.utc)


def run_one(cfg, total):
    exe = C.ROOT / cfg["execution"]["python"]["cpu"]
    subprocess.run([str(exe), "-m", N.MODULE, "--total-evaluations", str(total)],
                   cwd=C.ROOT, check=True)


def continue_until(cfg, hours=None, *, deadline=None):
    if (hours is None) == (deadline is None):
        raise ValueError("specify either hours or an absolute deadline")
    if hours is not None and (not math.isfinite(hours) or hours <= 0):
        raise ValueError("hours must be positive and finite")
    if deadline is not None:
        if deadline.tzinfo is None or deadline.utcoffset() is None:
            raise ValueError("the deadline must include a time zone")
        deadline = deadline.astimezone(timezone.utc)
        if deadline <= now():
            raise ValueError("the deadline must be in the future")
    rd = N.directory(cfg)
    plan = N.require_plan(cfg)
    with C.file_lock(rd / "time_window.lock"):
        if STATUS.running(C.jread(rd / "session.json")):
            raise RuntimeError("the v4 coordinator is already running")
        ledger = N.load_ledger(cfg, plan)
        start_count = R.n_evaluated(ledger)
        if start_count < plan["startup_evaluations"] or R.authorised(ledger) != start_count:
            raise RuntimeError("the deadline runner requires a completed startup and no outstanding evaluations")
        start = now()
        if deadline is None:
            deadline = start + timedelta(hours=hours)
        elif deadline <= start:
            raise ValueError("the deadline passed before the study could start")
        record = {"pid": os.getpid(), "process_created": psutil.Process().create_time(),
                  "started_at": start.isoformat(), "deadline": deadline.isoformat(),
                  "start_completed": start_count, "admitted": start_count}
        path = rd / STATUS.TIME_WINDOW_FILE
        C.jwrite(record, path)
        C.log(f"TPE window open until {deadline.isoformat()} (UTC), starting after {start_count} results")
        try:
            while now() < deadline:
                trials = ledger["trials"]
                complete = R.n_evaluated(ledger)
                if not trials or trials[-1]["origin"].lower() != "tpe" or trials[-1]["state"] != R.PENDING:
                    raise RuntimeError("expected a saved pending TPE proposal")
                if R.authorised(ledger) != complete:
                    raise RuntimeError("unexpected outstanding evaluation outside the deadline runner")
                total = complete + 1
                record.update(admitted=total, current_trial=trials[-1]["name"])
                C.jwrite(record, path)
                if now() >= deadline:
                    break
                try:
                    run_one(cfg, total)
                except subprocess.CalledProcessError:
                    last = C.jread(rd / "session.json") or {}
                    if not last.get("error", "").startswith("PermissionError:") or now() >= deadline:
                        raise
                    C.log("Retrying the same evaluation after a transient file permission error")
                    run_one(cfg, total)
                ledger = N.load_ledger(cfg, plan)
                if R.n_evaluated(ledger) != total or R.authorised(ledger) != total:
                    raise RuntimeError("deadline runner expected exactly one additional completed evaluation")
        except BaseException as e:
            C.jwrite(dict(record, ended_at=now().isoformat(), error=f"{type(e).__name__}: {e}"[:500]), path)
            raise
        done = R.n_evaluated(ledger)
        C.jwrite(dict(record, ended_at=now().isoformat(), admitted=done, completed=done), path)
        C.log(f"TPE window closed after {done - start_count} additional evaluations ({done} total)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    limit = parser.add_mutually_exclusive_group(required=True)
    limit.add_argument("--hours", type=float)
    limit.add_argument("--until", type=datetime.fromisoformat, help="absolute ISO-8601 deadline including time zone")
    args = parser.parse_args()
    continue_until(N.config(), args.hours, deadline=args.until)


if __name__ == "__main__":
    main()
