"""Campaign driver v4 (featgen/campaign4.py, search4.py; instruction KAMPANIA_ZESTAWY_CECH_PER_ORACLE 2026-11-09 §10):
stage seeds, tolerance check, proposal guard, Oracle independence, BASE+ after acceptance / skip, exact budgets of
unique valid evaluations (TPE beyond the 32 start proposals), precision scope + float64 verification + one fallback,
resume and worker-count invariance, whole VP / RP sets in export, state continuation, no holdout read."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import importlib.util
import pytest

from trilevel_v1.featgen import campaign4, common, data, eval4, gen3, search4, study4

needs_data = pytest.mark.skipif(not data.TARGETS_MANIFEST.exists(), reason="local target / BASE data missing")
needs_pymoo = pytest.mark.skipif(importlib.util.find_spec("pymoo") is None, reason="pymoo not installed")


def test_stage_seed_stable_distinct_and_not_python_hash():
    a = search4.stage_seed(37, "f4_h0", 0, "RP")
    assert a == search4.stage_seed(37, "f4_h0", 0, "RP")
    seeds = {search4.stage_seed(37, o, si, f) for o in ("f4_h0", "f1_h0") for si, f in enumerate(("RP", "VP", "MA"))}
    assert len(seeds) == 6
    assert search4.stage_seed(38, "f4_h0", 0, "RP") != a
    # fixed value: sha256 based, identical in every process (no PYTHONHASHSEED dependence)
    import hashlib
    h = hashlib.sha256(json.dumps([37, "f4_h0", 0, "RP"]).encode()).digest()
    assert a == int.from_bytes(h[:4], "little") % (2 ** 31 - 1)


def test_compare_exec_tolerance_and_near_zero():
    told = {"s": [0.05, 0.001, 0.0, -0.002], "score_v4": 0.049}
    ok = {"s": [0.05 + 1e-9, 0.001, 0.0, -0.002], "score_v4": 0.049 + 1e-9}
    r = search4.compare_exec(told, ok)
    assert r["pass"] and "s2" in r["near_zero"] and r["max_abs_err"] < 1e-8
    bad = {"s": [0.06, 0.001, 0.0, -0.002], "score_v4": 0.059}
    assert not search4.compare_exec(told, bad)["pass"]
    assert not search4.compare_exec(told, {"s": [None, 0.001, 0.0, -0.002], "score_v4": None})["pass"]


class _FakeSM:
    shifts = [1, 2, 3]
    confirm_shifts = [4, 5, 6]


class _FakeCase:
    scope, oracle, label, bp_hash = "s", "o", "l", "b"
    sm = _FakeSM()


class _FailEval:
    workers = 1

    def run(self, items, on_variant=None, on_config=None, **k):
        for it in items:
            on_config(it["key"], {"key": it["key"], "family": it["family"], "params": it["params"],
                                  "status": "FAILED_GENERATOR", "score_v4": None, "variants": {}})
        return {"records": {}, "stats": {"stopped": False}}


def test_proposal_guard_stalls_instead_of_endless_attempts(tmp_path):
    cfg = gen3.config()
    rec = study4.run_study(_FakeCase(), _FailEval(), "ADX", "tpe", 5, 2, tmp_path / "s.json", cfg,
                           max_proposal_factor=20)
    assert rec["status"] == "STALLED" and rec["stalled"]["proposals"] >= 40 and study4.n_valid(rec) == 0
    assert sum(len(b["proposals"]) for b in rec["batches"]) < 40 + 8           # stops at the first batch past 20 x


def _small_cfg(root: Path, order=("ADX", "MA"), budgets=None):
    cfg = gen3.config()
    cfg["fit_v4"]["order"] = list(order)
    cfg["fit_v4"]["campaign"].update(order=list(order), budgets=budgets or {"ADX": 40, "MA": 6}, root=str(root))
    return cfg


@needs_data
def test_plan_id_depends_on_definition_not_on_resources(tmp_path):
    cfg = gen3.config()
    p = campaign4.build_plan(cfg)
    assert len(p["oracles_fit"]) == 24 and p["control"] == "f0_h0" and p["budget_per_oracle"] == 8450
    assert p["order"] == ["RP", "VP", "ADX", "MACD", "CHAIKIN", "KC", "BB", "STOCH", "MA"]
    cfg2 = gen3.config()
    cfg2["fit_v4"]["campaign"]["resources"]["workers"] = 3
    assert campaign4.build_plan(cfg2)["campaign_id"] == p["campaign_id"]
    cfg3 = gen3.config()
    cfg3["fit_v4"]["campaign"]["budgets"]["MA"] = 1461
    assert campaign4.build_plan(cfg3)["campaign_id"] != p["campaign_id"]
    assert set(common.V4_SCORE_MODULES) >= {"metric4.py", "opt4.py", "study4.py", "search4.py", "gen3.py"}
    assert "eval4.py" in common.V4_EXEC_MODULES


@needs_data
@needs_pymoo
def test_small_campaign_independence_base_plus_budgets_resume_and_workers(tmp_path):
    cfg = _small_cfg(tmp_path / "camp")
    c = campaign4.Campaign(cfg, log=lambda *a: None)
    st = c.run(workers=4, active=2, gate=16, prep=2, oracles=["f1_h0", "f4_h0"])
    assert st["oracles_complete"] == 2 and not st["errors"] and not st["reads"]["holdout_read"]
    states = {o: json.loads((c.odir(o) / "state.json").read_text()) for o in ("f1_h0", "f4_h0")}
    for o, s in states.items():
        assert s["status"] == "COMPLETE" and s["precision"] == "hist-f32"
        for si, fam in enumerate(("ADX", "MA")):
            g = s["stages"][str(si)]
            run = g["runs"][g["exec"]]
            assert run["n_valid"] == {"ADX": 40, "MA": 6}[fam]                  # exact budget of valid evaluations
            assert g["best"]["verification"]["exec"] == "cpu-f64"
            assert g["status"] in search4.DONE
        g0, g1 = s["stages"]["0"], s["stages"]["1"]
        bp0, bp1 = g0["runs"][g0["exec"]], g1["runs"][g1["exec"]]
        if g0["status"] == "ACCEPTED_V4":                                       # BASE+ grows by the whole set
            assert bp1["base_plus_columns"] == bp0["base_plus_columns"] + g0["columns_added"]
            assert bp1["base_plus_hash"] != bp0["base_plus_hash"]
        else:
            assert bp1["base_plus_hash"] == bp0["base_plus_hash"]
        ad = json.loads((c.odir(o) / "stage0_ADX_hist-f32.json").read_text())
        modes = [p["mode"] for b in ad["batches"] for p in b["proposals"]]
        assert "tpe" in modes and modes[:32].count("shared_start") == 32        # adaptive phase reached
        ver = json.loads((c.odir(o) / "verification.json").read_text())
        assert ver["ok"] and ver["checks"]["state_continuation"] and ver["checks"]["reproduce_columns"]
    a, b = states["f1_h0"], states["f4_h0"]
    assert a["stage_seeds"] != b["stage_seeds"]
    assert a["stages"]["0"]["runs"]["hist-f32"]["shifts"] != b["stages"]["0"]["runs"]["hist-f32"]["shifts"]
    # the same Oracle alone, other worker count, interrupted and resumed -> identical history and decisions
    s4 = search4.Search4("f1_h0", cfg, tmp_path / "alone", ["ADX", "MA"], {"ADX": 40, "MA": 6},
                         cfg["fit_v4"]["seed"], precision="hist-f32", workers=1, plan_id=c.cid,
                         log=lambda *x: None, cache_dir=data.ROOT / cfg["output"]["reference_cache"],
                         shared=c.shared)
    r = s4.run(deadline=time.time() + 25)
    assert r["status"] in ("PARTIAL_TIME_LIMIT", "COMPLETE")
    s4.workers = 3
    r = s4.run()
    assert r["status"] == "COMPLETE"
    for si, fam in enumerate(("ADX", "MA")):
        x = json.loads((c.odir("f1_h0") / f"stage{si}_{fam}_hist-f32.json").read_text())
        y = json.loads((tmp_path / "alone" / f"stage{si}_{fam}_hist-f32.json").read_text())
        assert [bb["proposals"] for bb in x["batches"]] == [bb["proposals"] for bb in y["batches"]]
        assert {k: (e["score_v4"], e["s"], e["order"]) for k, e in x["evals"].items()} == \
            {k: (e["score_v4"], e["s"], e["order"]) for k, e in y["evals"].items()}
    assert [q["key"] for q in r["accepted"]] == [q["key"] for q in a["accepted"]]
    # a stored state of another plan is refused before any completed stage is skipped
    s5 = search4.Search4("f1_h0", cfg, tmp_path / "alone", ["ADX", "MA"], {"ADX": 41, "MA": 6},
                         cfg["fit_v4"]["seed"], plan_id=c.cid, shared=c.shared, log=lambda *x: None)
    with pytest.raises(RuntimeError, match="refusing"):
        s5.run()
    man = c.write_manifest()
    assert man["oracles"]["f0_h0"]["status"] == "CONTROL_FLAT_BASE"


@needs_data
def test_failed_verification_repeats_stage_once_in_f64(tmp_path, monkeypatch):
    cfg = _small_cfg(tmp_path / "camp", order=("ADX",), budgets={"ADX": 33})
    orig = search4.compare_exec
    monkeypatch.setattr(search4, "compare_exec", lambda a, b: dict(orig(a, b), **{"pass": False}))
    s4 = search4.Search4("f4_h0", cfg, tmp_path / "fb", ["ADX"], {"ADX": 33}, 37, precision="hist-f32", workers=4,
                         plan_id="t", log=lambda *x: None, cache_dir=data.ROOT / cfg["output"]["reference_cache"])
    st = s4.run()
    g = st["stages"]["0"]
    assert st["status"] == "COMPLETE" and g["exec"] == "cpu-f64" and len(g["exec_fallback"]) == 1
    assert g["runs"]["hist-f32"]["scope"] != g["runs"]["cpu-f64"]["scope"]
    assert (tmp_path / "fb" / "stage0_ADX_hist-f32.json").exists()
    f64 = json.loads((tmp_path / "fb" / "stage0_ADX_cpu-f64.json").read_text())
    assert study4.n_valid(f64) == 33 and len(f64["batches"]) >= 5                 # full budget, new history
    assert g["best"]["verification"]["exec"] == "cpu-f64"


@needs_data
@needs_pymoo
def test_export_whole_vp_rp_sets_states_and_continuation(tmp_path):
    cfg = _small_cfg(tmp_path / "camp")
    c = campaign4.Campaign(cfg, log=lambda *a: None)
    campaign4._install_read_spy()
    c.ensure_shared()
    ctx = common.DevContext("f4_h0", cfg, shared=c.shared)
    rp, vp = gen3.source_default("RP"), gen3.source_default("VP")
    acc = [{"stage": 0, "family": "RP", "key": gen3.key("RP", rp), "params": rp, "columns": gen3.column_names("RP", rp),
            "score_v4_f64": 0.1, "confirm_score_v4_f64": 0.1, "exec": "hist-f32"},
           {"stage": 1, "family": "VP", "key": gen3.key("VP", vp), "params": vp, "columns": gen3.column_names("VP", vp),
            "score_v4_f64": 0.1, "confirm_score_v4_f64": 0.1, "exec": "hist-f32"}]
    st = {"accepted": acc, "stages": {"0": {"family": "RP", "status": "ACCEPTED_V4", "exec": "hist-f32", "runs": {},
                                            "columns_added": 28},
                                      "1": {"family": "MA", "status": "ACCEPTED_V4", "exec": "hist-f32", "runs": {},
                                            "columns_added": len(acc[1]["columns"])}}}
    c.plan["order"] = ["RP", "VP"]
    spec = c.export_oracle("f4_h0", st, ctx)
    assert [g["n_columns"] for g in spec["generators"]] == [28, len(gen3.column_names("VP", vp))]
    assert spec["n_total"] == spec["n_base"] + spec["n_added"] and spec["n_added"] == 28 + spec["generators"][1]["n_columns"]
    assert not set(spec["columns"]) & {"state_side", "state_hold_left", "budget_rate"}
    ver = json.loads((c.odir("f4_h0") / "verification.json").read_text())
    assert ver["ok"] and all(v["continuation"] and v["final_state"] for v in ver["per_generator"].values())
    head = gen3.load_state(c.odir("f4_h0") / spec["generators"][0]["state_file"], "RP", rp)[1]
    assert head["candles_processed"] == ctx.n and head["last_minute_start"].startswith("2026-07-31T23:59")
    rr = c.reproduce("f4_h0")
    assert rr["equal_to_stored_table"] and not rr["reads"]["holdout_read"]


def test_shared_pool_and_gate_release_all_slots():
    """Evaluator with a shared pool / global gate frees every slot (no leak across batches)."""
    gate = threading.Semaphore(3)
    pool = ThreadPoolExecutor(2)

    class SM:
        feature_dtype = "float64"

        def variant(self, Z, names, v, confirm=False, exact=False):
            return {"v": v, "shift": v, "score": 0.1 * (v == 0), "status": "OK", "seconds": 0.0,
                    "trees_replayed": 0}

    class Ctx:
        block = np.zeros(10, np.int64)
        cols = {}

    class Case:
        sm, ctx = SM(), Ctx()
    ev = eval4.Evaluator(Case(), 2, inflight=2, pool=pool, gate=gate)
    ev._gen = lambda f, p, exact=False: (np.zeros((10, 1)), ["z"], 0.0, 0)
    for _ in range(3):
        r = ev.run([{"key": f"k{i}", "family": "MA", "params": {}} for i in range(5)])
        assert all(x["status"] == "OK" for x in r["records"].values())
    assert all(gate.acquire(timeout=0.1) for _ in range(3))
    pool.shutdown()


def test_claims_are_exclusive_and_dead_claims_taken_over(tmp_path):
    class Stub:
        odir = lambda self, o: tmp_path / o                                  # noqa: E731
    s = Stub()
    claim = campaign4.Campaign._claim.__get__(s)
    release = campaign4.Campaign._release.__get__(s)
    assert claim("o1") and claim("o1")                                      # own pid may re-claim
    (tmp_path / "o2").mkdir()
    (tmp_path / "o2" / "claim.json").write_text(json.dumps({"pid": 4, "t": "x"}))   # pid 4 = System (alive)
    assert not claim("o2")
    (tmp_path / "o2" / "claim.json").write_text(json.dumps({"pid": 2 ** 30, "t": "x"}))   # dead process
    assert claim("o2")
    release("o1")
    assert not (tmp_path / "o1" / "claim.json").exists()


def test_high_qos_is_execution_only():
    r = campaign4.high_qos()
    assert isinstance(r, dict) and "applied" in r
