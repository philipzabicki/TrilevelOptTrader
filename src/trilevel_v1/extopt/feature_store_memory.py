"""Resume v4 with selected feature columns generated on demand, preserving the original plan key."""
from __future__ import annotations

from pathlib import Path

from . import common as C, feature_eval_memory as FM, oracle_cache as OC, oracle_zero_penalty as Z

AMENDMENT_FILE = "feature_store_memory_amendment.json"
PREVIOUS_CODE = {
    "engine": "22adf1c7407c900d",
    "driver": "01b2c9dc427e5bfc1c6e1b51fa4eaed968fd865f0afa23fdae6dd80a909a3a35",
}


def module_sha() -> str:
    return C.sha_file(Path(__file__))


def amendment(frozen, current, cache, penalty, evaluation):
    code = dict(current["code"])
    if code.pop("feature_store_memory", None) != module_sha():
        raise ValueError("plan does not record the in-memory feature store module")
    before = dict(current, code=dict(code, **PREVIOUS_CODE))
    if evaluation is None or evaluation != FM.amendment(frozen, before, cache, penalty):
        raise RuntimeError("cannot apply the feature store change to an unrecognised plan")
    return {"kind": "feature_store_in_memory_v1", "original_plan_key": C.sha_obj(frozen),
            "before": PREVIOUS_CODE,
            "after": {k: current["code"][k] for k in (*PREVIOUS_CODE, "feature_store_memory")},
            "removed_store": "feature_store"}


def record(cfg):
    from . import next_study as N

    rd = N.directory(cfg)
    with C.file_lock(rd / "time_window.lock"), C.coordinator_lock(cfg):
        frozen = C.jread(rd / "plan.json")
        current = N.plan(cfg, frozen["startup"])
        change = amendment(frozen, current, C.jread(rd / OC.AMENDMENT_FILE),
                           C.jread(rd / Z.AMENDMENT_FILE), C.jread(rd / FM.AMENDMENT_FILE))
        path = rd / AMENDMENT_FILE
        saved = C.jread(path)
        if saved is None:
            C.jwrite(change, path)
        elif saved != change:
            raise RuntimeError("the saved feature store amendment refers to another code version")
        N.require_plan(cfg)
    return change


if __name__ == "__main__":
    import json

    from . import next_study as N

    print(json.dumps(record(N.config()), indent=1))
