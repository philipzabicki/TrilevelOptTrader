"""Unit tests for meta9 driver, config, Hall of Fame v2, and non-interference with meta8."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_py(code: str) -> str:
    env = dict(os.environ, PYTHONPATH="src")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    return res.stdout


def test_hall_of_fame_v2_adds_meta8_t187_without_touching_v1():
    v1 = json.loads((ROOT / "reports/stage1_hall_of_fame.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "reports/stage1_hall_of_fame_v2.json").read_text(encoding="utf-8"))
    assert v1["unique_param_sets"] == 9
    assert v2["unique_param_sets"] == 10
    assert v2["hall_of_fame"][:-1] == v1["hall_of_fame"]
    last = v2["hall_of_fame"][-1]
    assert last["study"] == "trilevel_meta_v8"
    assert last["leader"] == "t187"
    assert last["params"]["h_min"] == 637
    assert last["params"]["W"] == 6
    assert last["same_params_as"] is None


def test_meta9_plan_and_startup_counts():
    # Run in clean subprocess so global configure() state stays isolated from other tests
    code = """
import json
from trilevel_v1.extopt import meta9, meta6 as B
meta9.configure()
p = B.plan(B.config())
out = {
    "protocol_version": p["protocol_version"],
    "driver_version": p["driver_version"],
    "seeds": p["seeds"],
    "n_startup": len(p["startup"]),
    "n_seed": sum(1 for x in p["startup"] if x["origin"] == "seed"),
    "n_random": sum(1 for x in p["startup"] if x["origin"] == "random"),
    "n_unlim_random": sum(1 for x in p["startup"] if x["origin"] == "random" and x["params"]["f_mode"] == "unlimited"),
    "stage1_v2": p["stage1_v2"],
    "has_stage1_v2_code": "src/trilevel_v1/featgen/stage1_v2.py" in p["code"],
    "has_rp_norm_code": "src/trilevel_v1/featgen/rp_norm.py" in p["code"],
    "has_hof_v2_input": "reports/stage1_hall_of_fame_v2.json" in p["v6_inputs"],
    "t09_source": (p["startup"][9]["source_study"], p["startup"][9]["source_trial"]),
}
print(json.dumps(out))
"""
    d = json.loads(_run_py(code))
    assert d["protocol_version"] == "trilevel_meta_v9"
    assert d["driver_version"] == "meta9-1.0"
    assert d["seeds"] == {"ladder": [49, 50, 51, 52]}
    assert d["n_startup"] == 35
    assert d["n_seed"] == 10
    assert d["n_random"] == 25
    assert d["stage1_v2"]["rp_semantics"] == "rp4-3.1(rp-2.2)"
    assert d["stage1_v2"]["split_validation"] is True
    assert d["stage1_v2"]["full_pool_rounds"] is True
    assert d["has_stage1_v2_code"] and d["has_rp_norm_code"] and d["has_hof_v2_input"]
    assert d["t09_source"] == ["trilevel_meta_v8", "t187"]


def test_meta9_does_not_break_meta8_plan():
    code = """
import os
os.environ["TRILEVEL_META_LADDER_CONFIG"] = "configs/meta8_v1.json"
from trilevel_v1.extopt import meta6 as B, meta_ladder as ML
ML.configure()
with B.fee_crlf():
    B.require_plan(B.config())
print("OK")
"""
    assert "OK" in _run_py(code)


def test_stage1_final_check_2_configures_meta9_and_matches_plan():
    code = """
import json
from trilevel_v1.extopt import common as C, stage1_final as SF
fc = C.jread(C.ROOT / "configs/stage1_final_check_2.json")
G, B, ML, R = SF.configure_source(fc)
assert B.MODULE == "trilevel_v1.extopt.meta9"
cfg = B.config()
with B.fee_crlf():
    B.require_plan(cfg)
led = R.load_ledger(cfg)
pool = [t for t in led["trials"] if t["state"] == R.COMPLETE and t.get("admissible")]
raw = [t["name"] for t in sorted(pool, key=lambda t: -t["Y"])[:int(fc["selection"]["raw_top"])]]
a = G.assess(ML.gp_points(led["trials"]), starts=int(fc["selection"]["gp_starts"]))
gp = [n for n, _ in sorted(a["trials"].items(), key=lambda kv: kv[1]["rank"])[:int(fc["selection"]["gp_top"])]]
picks = list(dict.fromkeys(raw + gp))
print(json.dumps({"raw": raw, "gp": gp, "picks": picks, "seeds": fc["final_seeds"]}))
"""
    d = json.loads(_run_py(code))
    assert d["raw"] == ["t46", "t61", "t69", "t105"]
    assert d["gp"] == ["t29", "t60", "t04"]
    assert d["picks"] == ["t46", "t61", "t69", "t105", "t29", "t60", "t04"]
    assert d["seeds"] == [53, 54, 55]


def test_stage1_final_check_1_backward_compat():
    code = """
from trilevel_v1.extopt import common as C, stage1_final as SF
fc = C.jread(C.ROOT / "configs/stage1_final_check_1.json")
G, B, ML, R = SF.configure_source(fc)
assert B.MODULE == "trilevel_v1.extopt.meta_ladder"
with B.fee_crlf():
    B.require_plan(B.config())
print("OK")
"""
    assert "OK" in _run_py(code)
