"""Amend the v4 plan for evaluation features generated in memory instead of the `feature_store_eval` archive.

Decision of the user 2026-11-29: the archive of extended feature columns was deleted (219 GB, 4832 files, 3 of
4835 references shared between trials) and its writer removed. `features.assemble` now regenerates the same
columns causally from row 0 with the same generators and checks the known training prefix exactly, as before;
only the per-trial record names a hash of the values instead of an archive file. Proposals, seeds, labels,
selected features, training and accounting are unchanged."""
from __future__ import annotations

from pathlib import Path

from . import common as C, oracle_zero_penalty as Z

POLICY = "feature_eval_in_memory_v1"
AMENDMENT_FILE = "feature_eval_memory_amendment.json"
# Fingerprints of the v4 engine and driver before this change (as pinned by the objective amendment).
PREVIOUS_CODE = {
    "engine": "7cb8ae6ab80ff19e",
    "driver": "f61006bc76d710396ed6d8ef9d262f3fe9849db62d44beda9e39f008c5ab18ad",
}


def module_sha() -> str:
    return C.sha_file(Path(__file__))


def amendment(frozen, current, cache_amendment, penalty_amendment):
    """Describe this change on top of the saved objective amendment, or refuse any other difference."""
    code = dict(current["code"])
    if code.pop("feature_eval_memory", None) != module_sha():
        raise ValueError("plan does not record the in-memory evaluation feature module")
    before = dict(current, code=dict(code, **PREVIOUS_CODE))
    if penalty_amendment is None or penalty_amendment != Z.amendment(frozen, before, cache_amendment):
        raise RuntimeError("cannot apply the evaluation feature change to an unrecognised plan")
    return {"kind": POLICY, "original_plan_key": C.sha_obj(frozen), "before": PREVIOUS_CODE,
            "after": {"engine": current["code"]["engine"], "driver": current["code"]["driver"],
                      "feature_eval_memory": current["code"]["feature_eval_memory"]},
            "removed_store": "feature_store_eval"}


def record(cfg):
    """Write the amendment once for the paused study; repeating it with the same code is a no-op."""
    from . import next_study as N, oracle_cache as OC

    rd = N.directory(cfg)
    with C.coordinator_lock(cfg):
        frozen = C.jread(rd / "plan.json")
        current = N.plan(cfg, frozen["startup"])
        change = amendment(frozen, current, C.jread(rd / OC.AMENDMENT_FILE), C.jread(rd / Z.AMENDMENT_FILE))
        saved = C.jread(rd / AMENDMENT_FILE)
        if saved is not None and saved != change:
            raise RuntimeError("the saved evaluation feature amendment refers to another code version")
        C.jwrite(change, rd / AMENDMENT_FILE)
    return change


if __name__ == "__main__":
    import json

    from . import next_study as N

    print(json.dumps(record(N.config()), indent=1))
