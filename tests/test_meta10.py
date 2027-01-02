"""Unit and integration tests for meta10 (multi-horizon bands, log_growth_dd, median Rung-3, HoF v3)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.extopt import meta10 as M10
from trilevel_v1.extopt import meta10_q75 as M10Q
from trilevel_v1.extopt import space as S
from trilevel_v1.nets2 import es_select as ES

ROOT = Path(__file__).resolve().parents[1]


def _run_py(code: str) -> str:
    env = dict(os.environ, PYTHONPATH="src")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    return res.stdout


def test_hall_of_fame_v3_appends_meta9_leaders_and_preserves_v2():
    v2 = json.loads((ROOT / "reports/stage1_hall_of_fame_v2.json").read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / "reports/stage1_hall_of_fame_v3.json").read_text(encoding="utf-8"))
    assert v2["unique_param_sets"] == 10
    assert v3["unique_param_sets"] == 14
    assert v3["hall_of_fame"][: len(v2["hall_of_fame"])] == v2["hall_of_fame"]
    added = v3["hall_of_fame"][len(v2["hall_of_fame"]) :]
    assert [(x["study"], x["leader"], x["params"]["h_min"]) for x in added] == [
        ("trilevel_meta_v9", "t46", 575),
        ("trilevel_meta_v9", "t29", 114),
        ("trilevel_meta_v9", "t60", 122),
        ("trilevel_meta_v9", "t105", 694),
    ]
    for x in v3["hall_of_fame"]:
        p = S.from_record(x["params"])
        assert S.record(p) == x["params"]


def test_hall_of_fame_v4_appends_meta10_band_leaders_and_preserves_v3():
    v3 = json.loads((ROOT / "reports/stage1_hall_of_fame_v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((ROOT / "reports/stage1_hall_of_fame_v4.json").read_text(encoding="utf-8"))
    assert v3["unique_param_sets"] == 14
    assert v4["unique_param_sets"] == 20
    assert v4["hall_of_fame"][: len(v3["hall_of_fame"])] == v3["hall_of_fame"]
    added = v4["hall_of_fame"][len(v3["hall_of_fame"]) :]
    assert [(x["study"], x["leader"], x["params"]["h_min"]) for x in added] == [
        ("trilevel_meta_v10_b1", "t72", 14),
        ("trilevel_meta_v10_b1", "t86", 16),
        ("trilevel_meta_v10_b2", "t77", 118),
        ("trilevel_meta_v10_b2", "t65", 106),
        ("trilevel_meta_v10_b3", "t103", 220),
        ("trilevel_meta_v10_b3", "t72", 160),
    ]
    for x in v4["hall_of_fame"]:
        p = S.from_record(x["params"])
        assert S.record(p) == x["params"]


def test_hall_of_fame_v5_appends_final_check_3_winner_and_preserves_v4():
    v4 = json.loads((ROOT / "reports/stage1_hall_of_fame_v4.json").read_text(encoding="utf-8"))
    v5 = json.loads((ROOT / "reports/stage1_hall_of_fame_v5.json").read_text(encoding="utf-8"))
    assert v4["unique_param_sets"] == 20
    assert v5["unique_param_sets"] == 21
    assert v5["hall_of_fame"][: len(v4["hall_of_fame"])] == v4["hall_of_fame"]
    added = v5["hall_of_fame"][len(v4["hall_of_fame"]) :]
    assert [(x["study"], x["leader"], x["params"]["h_min"]) for x in added] == [("trilevel_meta_v10_b1", "t90", 18)]
    for x in v5["hall_of_fame"]:
        p = S.from_record(x["params"])
        assert S.record(p) == x["params"]


def test_log_growth_dd_math_and_properties():
    # Exact identity: E0=1000 -> peak 1200 -> trough 960 (20% DD) -> end 1152 (+15.2%)
    eq = np.array([1000.0, 1200.0, 960.0, 1152.0])
    h = M10.hourly_logret(eq)
    score, lg, dd = M10.log_growth_dd_components(h)
    assert math.isclose(lg, math.log(1152.0 / 1000.0), abs_tol=1e-12)
    assert math.isclose(dd, 0.20, abs_tol=1e-12)
    assert math.isclose(score, math.log(1.152 * 0.80), abs_tol=1e-12)

    # Invariance to starting equity E0 (1000 vs 250000)
    assert math.isclose(M10.log_growth_dd(M10.hourly_logret(eq * 250.0)), score, abs_tol=1e-12)

    # Micro-size (+0.2% return, 0.05% DD) is strictly crushed by real +20% return, 5% DD
    micro = M10.log_growth_dd(M10.hourly_logret(np.array([1000.0, 1002.5, 1002.0, 1002.0])))
    sized = M10.log_growth_dd(M10.hourly_logret(np.array([1000.0, 1260.0, 1197.0, 1200.0])))
    assert micro < 0.003 and sized > 0.12 and sized > 40.0 * micro

    # Strictly monotonic on negative returns (no raw-Calmar sign flip bug)
    loss_dd20 = M10.log_growth_dd(M10.hourly_logret(np.array([1000.0, 800.0])))
    loss_dd50 = M10.log_growth_dd(M10.hourly_logret(np.array([1000.0, 500.0, 800.0])))
    assert loss_dd20 > loss_dd50

    # Chronological multi-month pooling captures multi-month drawdown
    m1 = M10.hourly_logret(np.array([1000.0, 900.0]))  # -10%
    m2 = M10.hourly_logret(np.array([1000.0, 900.0]))  # -10%
    m3 = M10.hourly_logret(np.array([1000.0, 1000.0]))
    s3, lg3, dd3 = M10.log_growth_dd_components(np.concatenate([m1, m2, m3]))
    assert math.isclose(dd3, 0.19, abs_tol=1e-12)
    assert math.isclose(lg3, math.log(0.81), abs_tol=1e-12)
    assert math.isclose(s3, math.log(0.81 * 0.81), abs_tol=1e-12)

    # Edge cases: flat, liquidation floor, empty, NaN
    assert M10.log_growth_dd(np.zeros(10)) == 0.0
    liq = M10.log_growth_dd(M10.hourly_logret(np.array([1000.0, 0.0, 0.0])))
    assert math.isfinite(liq) and liq < -30.0
    assert math.isnan(M10.log_growth_dd(np.zeros(0)))
    assert math.isnan(M10.log_growth_dd(np.array([0.01, float("nan")])))


def test_choose_pair_v10_and_prefilter_bit_for_bit_parity():
    rule = {"checkpoint_rule": "ce_1se", "metric": "log_growth_dd", "min_es_closes": 2, "smooth_theta": False}
    # 4 checkpoints: ckpt 1 has min CE (1.00, se=0.05 -> thresh=1.05); ckpt 0 (1.20) & ckpt 3 (1.10) excluded;
    # ckpt 1 (1.00) & ckpt 2 (1.04) allowed.
    es_ce = np.array([1.20, 1.00, 1.04, 1.10])
    es_ce_se = np.array([0.05, 0.05, 0.05, 0.05])
    thetas = [0.0, 0.4, 0.8]
    pairs_all = np.array([[ci, th] for ci in range(4) for th in thetas], dtype=np.float64)
    es_closes_all = np.array([5, 5, 5,  1, 3, 3,  4, 4, 4,  5, 5, 5], dtype=np.int32)
    # Give excluded ckpt 0 & 3 huge equity, ckpt 1 th=0.0 huge equity (but closes=1 -> excluded),
    # tie ckpt 1 th=0.4 and ckpt 2 th=0.0 -> earlier ckpt 1 th=0.4 must win!
    eq_all = np.tile(np.array([1000.0, 1000.0, 1000.0]), (len(pairs_all), 1))
    eq_all[0] = [1000.0, 1500.0, 1500.0]   # ckpt 0 excluded by ce_1se
    eq_all[3] = [1000.0, 1400.0, 1400.0]   # ckpt 1 th=0.0 excluded by min_es_closes=2
    eq_all[4] = [1000.0, 1100.0, 1100.0]   # ckpt 1 th=0.4 -> winner
    eq_all[5] = [1000.0, 1100.0, 1100.0]   # ckpt 1 th=0.8 -> tie, larger theta loses
    eq_all[6] = [1000.0, 1100.0, 1100.0]   # ckpt 2 th=0.0 -> tie, later ckpt loses
    eq_all[9] = [1000.0, 1600.0, 1600.0]   # ckpt 3 excluded by ce_1se

    idx_all, score_all = M10.choose_pair_v10(pairs_all, es_closes_all, eq_all, es_ce, es_ce_se, rule)
    assert idx_all == 4
    assert tuple(pairs_all[idx_all]) == (1.0, 0.4)

    # Pre-filtered replay (only allowed checkpoints [1, 2]) must match bit-for-bit!
    allowed = sorted(ES.allowed_checkpoints("ce_1se", es_ce, es_ce_se))
    assert allowed == [1, 2]
    mask = np.isin(pairs_all[:, 0].astype(int), allowed)
    idx_sub, score_sub = M10.choose_pair_v10(
        pairs_all[mask], es_closes_all[mask], eq_all[mask], es_ce, es_ce_se, rule
    )
    assert tuple(pairs_all[mask][idx_sub]) == tuple(pairs_all[idx_all])
    assert score_sub == score_all


def test_prefilter_parity_on_cached_es_bench():
    d = ROOT / ".cache/es_rule_bench/t105_s49"
    if not (d / "meta.json").exists():
        pytest.skip("es_rule_bench cache not present")
    rule = {"checkpoint_rule": "ce_1se", "metric": "log_growth_dd", "min_es_closes": 2, "smooth_theta": False}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    for fm in meta["folds"]:
        z = np.load(d / f"fold{fm['fold']}.npz")
        es_ce = np.array([c["es_ce"] for c in fm["ckpts"]], dtype=np.float64)
        es_ce_se = np.array([c["es_ce_block_se"] for c in fm["ckpts"]], dtype=np.float64)
        i_all, s_all = M10.choose_pair_v10(z["pairs"], z["es_closes"], z["es_eq"], es_ce, es_ce_se, rule)
        allowed = sorted(ES.allowed_checkpoints("ce_1se", es_ce, es_ce_se))
        mask = np.isin(z["pairs"][:, 0].astype(int), allowed)
        i_sub, s_sub = M10.choose_pair_v10(z["pairs"][mask], z["es_closes"][mask], z["es_eq"][mask], es_ce, es_ce_se, rule)
        assert (i_all is None) == (i_sub is None)
        if i_all is not None:
            assert tuple(z["pairs"][i_all]) == tuple(z["pairs"][mask][i_sub])
            assert s_all == s_sub


def _res(seed, value, folds_ok=3):
    adm = value is not None
    return {
        "seed": seed,
        "value": value,
        "admissible": adm,
        "folds": [{"admissible": True}] * folds_ok + ([] if adm else [{"admissible": False}]),
    }


def _told(n, y, seeds, adm=True):
    return {"number": n, "name": f"t{n:02d}", "state": "COMPLETE", "Y": y, "admissible": adm, "seeds": {str(s): y for s in seeds}}


def test_ladder_median_rung3_and_scale_invariance():
    seeds = [110, 111, 112, 113]
    me = {"number": 5, "name": "t05", "state": "PENDING"}
    # Earlier admissible >=2-seed trials: t00 (+0.20, 4s), t01 (+0.05, 2s), t02 (-0.10, 2s) -> median = +0.05.
    # t03 (-0.50, 1s) and t04 (inadmissible, 2s) must NOT enter Rung-3 median pool!
    earlier = [
        _told(0, 0.20, seeds, adm=True),
        _told(1, 0.05, seeds[:2], adm=True),
        _told(2, -0.10, seeds[:2], adm=True),
        _told(3, -0.50, seeds[:1], adm=True),
        _told(4, -10.0, seeds[:2], adm=False),
    ]
    trials = earlier + [me]

    # Empty earlier passes everything
    first = {"number": 0, "name": "t00", "state": "PENDING"}
    assert M10.ladder_step_v10(first, [first], {110: _res(110, -5.0)}, seeds) == ("run", [111])
    assert M10.ladder_step_v10(first, [first], {110: _res(110, -5.0), 111: _res(111, -5.0)}, seeds) == ("run", [112, 113])

    # Rung-2 median of (+0.20, +0.05, -0.10, -0.50, -inf) = -0.10
    assert M10.ladder_step_v10(me, trials, {110: _res(110, -0.11)}, seeds) == ("tell", [110])
    assert M10.ladder_step_v10(me, trials, {110: _res(110, -0.10)}, seeds) == ("run", [111])

    # Rung-3 median of (+0.20, +0.05, -0.10) = +0.05
    assert M10.ladder_step_v10(me, trials, {110: _res(110, 0.00), 111: _res(111, 0.09)}, seeds) == ("tell", [110, 111])  # mean 0.045 < 0.05
    assert M10.ladder_step_v10(me, trials, {110: _res(110, 0.00), 111: _res(111, 0.10)}, seeds) == ("run", [112, 113])   # mean 0.05 >= 0.05

    # Rung-3 upper quartile Q75 of (+0.20, +0.05, -0.10) = +0.125
    assert M10Q.ladder_step_q(me, trials, {110: _res(110, 0.10), 111: _res(111, 0.14)}, seeds, rung3_q=0.75) == ("tell", [110, 111])  # mean 0.12 < 0.125
    assert M10Q.ladder_step_q(me, trials, {110: _res(110, 0.10), 111: _res(111, 0.15)}, seeds, rung3_q=0.75) == ("run", [112, 113])   # mean 0.125 >= 0.125
    with pytest.raises(ValueError):
        M10Q.gate_rung3_quantile(0.0, earlier, 1.5)

    # Exact scale invariance across 100x and 0.01x rescaling (both Q50 and Q75)
    for scale in (0.01, 100.0):
        scaled_earlier = [
            dict(t, Y=t["Y"] * scale if t["admissible"] else t["Y"]) for t in earlier
        ]
        scaled_trials = scaled_earlier + [me]
        assert M10.ladder_step_v10(me, scaled_trials, {110: _res(110, 0.0), 111: _res(111, 0.09 * scale)}, seeds) == ("tell", [110, 111])
        assert M10.ladder_step_v10(me, scaled_trials, {110: _res(110, 0.0), 111: _res(111, 0.10 * scale)}, seeds) == ("run", [112, 113])
        assert M10Q.ladder_step_q(me, scaled_trials, {110: _res(110, 0.10 * scale), 111: _res(111, 0.14 * scale)}, seeds, rung3_q=0.75) == ("tell", [110, 111])
        assert M10Q.ladder_step_q(me, scaled_trials, {110: _res(110, 0.10 * scale), 111: _res(111, 0.15 * scale)}, seeds, rung3_q=0.75) == ("run", [112, 113])

    # Waits if an earlier trial is still RUNNING
    waiting = earlier[:-1] + [dict(earlier[-1], state="RUNNING")] + [me]
    assert M10.ladder_step_v10(me, waiting, {110: _res(110, 0.50)}, seeds) == ("wait", None)
    assert M10.ladder_step_v10(me, waiting, {110: _res(110, 0.50), 111: _res(111, 0.50)}, seeds) == ("wait", None)


def test_log_uniform_h_min_random_points_and_tpe_and_gp(monkeypatch):
    cfg = {
        "seed": 101,
        "sampler": {"n_startup_trials": 0},
        "space": {
            "f": {"modes": ["finite", "unlimited"], "finite": {"lo": 0.01, "hi": 512.0}},
            "h_min": {"lo": 2, "hi": 30, "log": True, "type": "int", "unit": "minutes"},
            "tau": {"lo": 1e-5, "hi": 0.1},
            "W": {"lo": 1, "hi": 60},
        },
    }
    o = {"startup": {"random": {"n": 2000, "seed": 202612301, "unlimited_p": 0.1}}}
    monkeypatch.setattr(M10, "own", lambda: o)
    pts = M10.random_points(cfg)
    assert len(pts) == 2000
    hs = np.array([p["h_min"] for p in pts])
    assert hs.min() == 2 and hs.max() == 30
    # Log-uniform median around geometric mean ~6.76 (linear midpoint would be 16.0)
    assert 5.5 <= float(np.median(hs)) <= 8.5

    # Refuses null startup.random.n
    monkeypatch.setattr(M10, "own", lambda: {"startup": {"random": {"n": None, "seed": 1, "unlimited_p": 0.1}}})
    monkeypatch.setattr(M10, "CONFIG", ROOT / "configs/meta10_b1.json")
    with pytest.raises(RuntimeError, match="startup.random.n"):
        M10.random_points(cfg)

    # Constrained Optuna 5 TPE with log-uniform h_min + lag=1
    trials = []
    for i, p in enumerate(pts[:15]):
        adm = i % 4 != 0
        trials.append({
            "number": i,
            "name": f"t{i:02d}",
            "state": "COMPLETE",
            "params": S.record(p),
            "teacher_id": S.teacher_id(p),
            "Y": float(-0.05 * (i % 5)) if adm else -10.0,
            "admissible": adm,
            "violation": 0 if adm else 2,
            "seeds": {"110": -0.05, "111": -0.04} if adm else {"110": None},
        })
    p1 = M10.propose_v10(cfg, trials, 15, lag=1, exclude={t["teacher_id"] for t in trials})
    p2 = M10.propose_v10(cfg, trials[:14] + [dict(trials[14], state="RUNNING", Y=None)], 15, lag=1, exclude={t["teacher_id"] for t in trials})
    assert S.record(p1) == S.record(p2)
    assert 2 <= p1["h_min"] <= 30

    # Band-aware log-space GP encoding & assessment
    e_lo = M10.encode_v10(cfg, {"f_mode": "finite", "f": 0.01, "h_min": 2, "tau": 1e-5, "W": 1})
    e_hi = M10.encode_v10(cfg, {"f_mode": "finite", "f": 512.0, "h_min": 30, "tau": 0.1, "W": 60})
    e_mid = M10.encode_v10(cfg, {"f_mode": "unlimited", "f": None, "h_min": 8, "tau": 1e-3, "W": 30})
    assert e_lo == [0.0, 0.0, 0.0, 0.0]
    assert all(math.isclose(v, 1.0, abs_tol=1e-12) for v in e_hi)
    assert e_mid[0] == 1.1 and math.isclose(e_mid[1], math.log(8 / 2) / math.log(30 / 2), abs_tol=1e-12)

    gp_pts = [
        {"name": t["name"], "params": t["params"], "seeds": [-0.02 - 0.01 * i, -0.04 - 0.01 * i]}
        for i, t in enumerate(trials[:12])
    ]
    gp = M10.gp_assess_v10(cfg, gp_pts, starts=5)
    assert gp is not None and gp["n"] == 12 and "log_h_min" in gp["length_scales"]


def test_meta10_band_plans_and_undecided_guard():
    code = """
import json
from trilevel_v1.extopt import meta10 as M10, meta10_q75 as M10Q

out = {}
for name, cfg_path, use_q75 in [
    ("b1", "configs/meta10_b1.json", False),
    ("b2", "configs/meta10_b2.json", True),
    ("b3", "configs/meta10_b3.json", True),
]:
    if use_q75:
        M10Q.configure(cfg_path)
    else:
        M10.configure(cfg_path)
    cfg = M10.config()
    p = M10Q.plan(cfg, allow_undecided=False) if use_q75 else M10.plan(cfg, allow_undecided=False)
    orig_own = M10.own
    o_null = orig_own()
    o_null["startup"]["random"]["n"] = None
    M10.own = lambda o=o_null: o
    blocked = False
    try:
        M10.plan(cfg, allow_undecided=False)
    except RuntimeError as e:
        blocked = "startup.random.n" in str(e)
    finally:
        M10.own = orig_own
    out[name] = {
        "protocol": p["protocol_version"],
        "driver": p["driver_version"],
        "band": p["band_h_min"],
        "W": p["oracle_space"]["W"],
        "total_trials": p["total_trials"],
        "seeds": p["seeds"],
        "es_rule": p["objective"]["es_rule"],
        "measure": p["objective"]["measure"],
        "hof_trials": [(x["source_study"], x["source_trial"], x["params"]["h_min"]) for x in p["startup"] if x["origin"] == "seed"],
        "n_random": sum(1 for x in p["startup"] if x["origin"] == "random"),
        "n_startup": len(p["startup"]),
        "ready_to_run": p["ready_to_run"],
        "rung3_q": M10Q.rung3_quantile() if use_q75 else 0.5,
        "blocked_without_random_n": blocked,
        "has_meta10_code": "src/trilevel_v1/extopt/meta10.py" in p["code"],
        "has_meta10_q75_code": "src/trilevel_v1/extopt/meta10_q75.py" in p["code"],
        "has_es_select_code": "src/trilevel_v1/nets2/es_select.py" in p["code"],
        "has_hof_v3_input": "reports/stage1_hall_of_fame_v3.json" in p["v6_inputs"],
    }
print(json.dumps(out))
"""
    d = json.loads(_run_py(code))
    assert d["b1"]["band"] == {"lo": 2, "hi": 30, "log": True, "type": "int", "unit": "minutes"}
    assert d["b2"]["band"] == {"lo": 31, "hi": 120, "log": True, "type": "int", "unit": "minutes"}
    assert d["b3"]["band"] == {"lo": 121, "hi": 360, "log": True, "type": "int", "unit": "minutes"}
    assert len(d["b1"]["hof_trials"]) == 2 and d["b1"]["n_startup"] == 22
    assert len(d["b2"]["hof_trials"]) == 5 and d["b2"]["n_startup"] == 25
    assert len(d["b3"]["hof_trials"]) == 3 and d["b3"]["n_startup"] == 23
    assert d["b1"]["rung3_q"] == 0.5 and not d["b1"]["has_meta10_q75_code"]
    assert d["b2"]["rung3_q"] == 0.75 and d["b2"]["has_meta10_q75_code"]
    assert d["b3"]["rung3_q"] == 0.75 and d["b3"]["has_meta10_q75_code"]
    for b in ("b1", "b2", "b3"):
        assert d[b]["W"]["lo"] == 1 and d[b]["W"]["hi"] == 60
        assert d[b]["total_trials"] == 128
        assert d[b]["n_random"] == 20
        assert d[b]["seeds"] == {"ladder": [110, 111, 112, 113]}
        assert d[b]["measure"] == "log_growth_dd"
        assert d[b]["es_rule"] == {"checkpoint_rule": "ce_1se", "metric": "log_growth_dd", "min_es_closes": 2, "smooth_theta": False}
        assert d[b]["ready_to_run"] is True
        assert d[b]["blocked_without_random_n"] is True
        assert d[b]["has_meta10_code"] and d[b]["has_es_select_code"] and d[b]["has_hof_v3_input"]


def test_meta10_does_not_break_frozen_meta8_or_meta9_plans():
    # Always preserve original fee_schedule_history.json bytes so running pytest never flips CRLF->LF under a live coordinator.
    code8 = """
import json, os
os.environ["TRILEVEL_META_LADDER_CONFIG"] = "configs/meta8_v1.json"
from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML
ML.configure()
cfg = B.config()
orig_fee = B.FEE.read_bytes()
try:
    with B.fee_crlf():
        old = C.jread(C.run_dir(cfg) / "plan.json")
        new = B.plan(cfg, old["startup"])
finally:
    B.FEE.write_bytes(orig_fee)
top_diffs = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
code_diffs = sorted(k for k in set(old["code"]) | set(new["code"]) if old["code"].get(k) != new["code"].get(k))
print(json.dumps({"top_diffs": top_diffs, "code_diffs": code_diffs}))
"""
    code9 = """
import json
from trilevel_v1.extopt import common as C, meta6 as B, meta9
meta9.configure()
cfg = B.config()
orig_fee = B.FEE.read_bytes()
try:
    with B.fee_crlf():
        old = C.jread(C.run_dir(cfg) / "plan.json")
        new = B.plan(cfg, old["startup"])
finally:
    B.FEE.write_bytes(orig_fee)
top_diffs = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
code_diffs = sorted(k for k in set(old["code"]) | set(new["code"]) if old["code"].get(k) != new["code"].get(k))
print(json.dumps({"top_diffs": top_diffs, "code_diffs": code_diffs}))
"""
    # Only pre-existing Stage-3 rl/cont_action.py edit may differ; zero extopt/featgen/config/HoF diffs allowed.
    for code in (code8, code9):
        d = json.loads(_run_py(code))
        assert set(d["top_diffs"]) <= {"code"}, d
        assert set(d["code_diffs"]) <= {"src/trilevel_v1/rl/cont_action.py"}, d

    # Also verify Band 1 saved plan matches byte-for-bit if present on disk!
    if (ROOT / "data/results/trilevel/trilevel_meta_v10_b1/plan.json").exists():
        code_b1 = """
from trilevel_v1.extopt import meta6 as B, meta10 as M10
M10.configure("configs/meta10_b1.json")
orig_fee = B.FEE.read_bytes()
try:
    with B.fee_crlf():
        B.require_plan(M10.config())
finally:
    B.FEE.write_bytes(orig_fee)
print("B1_EXACT_MATCH")
"""
        assert "B1_EXACT_MATCH" in _run_py(code_b1)


def test_stage1_final_check_3_configures_meta10_bands_and_matches_plans():
    if not (ROOT / "data/results/trilevel/trilevel_meta_v10_b3/plan.json").exists():
        pytest.skip("meta10 b1-b3 results not on this machine")
    expected = {
        "b1": ("trilevel_v1.extopt.meta10", ["t72", "t90", "t75"]),
        "b2": ("trilevel_v1.extopt.meta10_q75", ["t77", "t59", "t118"]),
        "b3": ("trilevel_v1.extopt.meta10_q75", ["t103", "t63", "t125"]),
    }
    for b, (exp_mod, exp_picks) in expected.items():
        code = f"""
import json
from trilevel_v1.extopt import common as C, stage1_final as SF
fc = C.jread(C.ROOT / "configs/stage1_final_check_3_{b}.json")
G, B, ML, R = SF.configure_source(fc)
cfg = B.config()
orig_fee = B.FEE.read_bytes()
try:
    with B.fee_crlf():
        B.require_plan(cfg)
finally:
    B.FEE.write_bytes(orig_fee)
led = R.load_ledger(cfg)
pool = [t for t in led["trials"] if t["state"] == R.COMPLETE and t.get("admissible")]
raw = [t["name"] for t in sorted(pool, key=lambda t: -t["Y"])[:int(fc["selection"]["raw_top"])]]
print(json.dumps({{"module": B.MODULE, "raw": raw, "seeds": fc["final_seeds"]}}))
"""
        d = json.loads(_run_py(code))
        assert d["module"] == exp_mod
        assert d["raw"] == exp_picks
        assert d["seeds"] == [114, 115, 116]
