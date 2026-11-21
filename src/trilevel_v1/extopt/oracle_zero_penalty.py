"""Amend v4 observations whose full Oracle earns exactly zero in the July replay."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import common as C, oracle_cache as OC, run as R, student_objective as SO

POLICY = "oracle_zero_july_penalty_v1"
PENALTY = -1.0
AMENDMENT_FILE = "oracle_zero_penalty_amendment.json"
PREVIOUS_CODE = {
    "driver": "308cd540d72ce54c150ff097ca7dddd5facfd918540509e889f871c9d86c4c0b",
    "objective": "e8f0026ff7d5e1b86b855011c1ae4b949a805173a4b2120ed16412cfc9b6d4a0",
    "oracle_cache": "635ec0573720df6304bbf64bcca259cd7f99510da9556535b5a0831edeaa5cb8",
}


def apply_penalty(trial):
    if trial["X"] == 0.0:
        trial.update(objective_Y=PENALTY, objective_adjustment=POLICY)


def amendment(frozen, current, cache_amendment):
    before = dict(current)
    if before.pop("objective_policy") != POLICY:
        raise ValueError("unexpected Oracle return policy")
    code = dict(before["code"])
    code.pop("oracle_zero_penalty")
    before["code"] = dict(code, **PREVIOUS_CODE)
    if cache_amendment != OC.amendment(frozen, before):
        raise RuntimeError("cannot apply the objective change to an unrecognised frozen plan")
    return {"kind": POLICY, "original_plan_key": C.sha_obj(frozen),
            "before": PREVIOUS_CODE,
            "after": {k: current["code"][k] for k in (*PREVIOUS_CODE, "oracle_zero_penalty")}}


def updated_ledger(cfg, ledger):
    from . import space as S

    trials = ledger["trials"]
    completed, pending = trials[:-1], trials[-1]
    if (len(completed) != R.authorised(ledger) or any(t["state"] != R.COMPLETE for t in completed)
            or pending["state"] != R.PENDING or pending["origin"] != "tpe"):
        raise RuntimeError("expected an exhausted budget and only the next TPE proposal pending")
    if pending["X"] is not None or pending["Y"] is not None:
        raise RuntimeError("pending proposal already has results")
    rows = [dict(t) for t in completed]
    for t in rows:
        apply_penalty(t)
    change = {"rule": POLICY, "penalty": PENALTY, "at": C.now(), "completed": len(rows),
              "penalised": [t["name"] for t in rows if "objective_adjustment" in t],
              "superseded_pending": pending}
    revised = dict(ledger, trials=rows, objective_policy=POLICY, objective_change=change)
    rows.append(SO.next_trial(cfg, revised, exclude={S.teacher_id(S.from_record(t["params"])) for t in rows}))
    return revised


def migrate(cfg):
    from hlhist.io import _atomic
    from . import next_study as N

    rd = N.directory(cfg)
    frozen = C.jread(rd / "plan.json")
    if frozen is None:
        raise RuntimeError("expected an existing v4 study")
    with C.file_lock(rd / "time_window.lock"), C.coordinator_lock(cfg):
        record = rd / AMENDMENT_FILE
        if record.exists():
            N.require_plan(cfg)
            return N.load_ledger(cfg, frozen)["objective_change"]
        current = N.plan(cfg, frozen["startup"])
        change = amendment(frozen, current, C.jread(rd / OC.AMENDMENT_FILE))
        N.load_ledger(cfg, frozen)
        src = R.ledger_path(cfg)
        db = rd / "student_objective.db"
        audit = rd / "objective_migrations" / POLICY
        original = audit / "trials.before.json"
        old_db = audit / "student_objective.before.db"
        if not original.exists():
            _atomic(original, lambda tmp: shutil.copyfile(src, tmp))
        if not old_db.exists():
            _atomic(old_db, lambda tmp: shutil.copyfile(db, tmp))
        staged = audit / "trials.after.json"
        prepared = C.jread(staged)
        if prepared is None:
            prepared = {"amendment": change, "ledger": updated_ledger(cfg, C.jread(original))}
            C.jwrite(prepared, staged)
        if prepared["amendment"] != change:
            raise RuntimeError("the staged objective migration belongs to different code")
        revised = prepared["ledger"]
        _atomic(db, lambda tmp: SO.mirror(cfg, revised, db=Path(tmp)))
        R.save_ledger(cfg, revised)
        N.publish(cfg, revised)
        C.jwrite(change, record)
        return revised["objective_change"]


if __name__ == "__main__":
    from .next_study import config

    print(json.dumps(migrate(config()), indent=2))
