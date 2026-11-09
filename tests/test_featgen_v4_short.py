"""Short-test controls (instruction 2026-11-09 "domkniecie wydajnosci" section 7): explicit optional step of the
reduced plan, no run without arguments, wall-clock limit with checkpoint and resume, separation of results by the
score arithmetic (exec id), precision variants within the technical tolerance, full RP set, development-only reads.
Synthetic tests are fast; real-data tests use small budgets (skipped without local data)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from trilevel_v1.featgen import compare4, data, eval4, gen3, metric4, opt4, prec4, study4

from test_featgen_v4 import _problem, _cfg, HAVE_DATA

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="local Oracle targets / BASE not available")


# ------------------------------------------------------------------------------------------------ driver
def test_reduced_plan_optional_step_needs_explicit_choice():
    rp = {"steps": [{"oracles": ["a"]}, {"oracles": ["b"], "optional": True}]}
    assert [s["oracles"] for s in compare4.reduced_steps(rp, False)] == [["a"]]
    assert [s["oracles"] for s in compare4.reduced_steps(rp, True)] == [["a"], ["b"]]
    assert [s["oracles"] for s in compare4.reduced_steps(rp, False, [2])] == [["b"]]
    with pytest.raises(SystemExit):
        compare4.reduced_steps(rp, False, [3])
    real = gen3.config()["comparison_v4"]["reduced_plan"]
    assert all(not s.get("optional") for s in compare4.reduced_steps(real, False))


def test_no_arguments_runs_nothing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a plan was started without an explicit mode")
    for f in ("run_short", "run_grouped", "run_list"):
        monkeypatch.setattr(compare4, f, boom)
    assert compare4.main([]) is None
    assert "nothing is started" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        compare4.main(["--short", "--reduced"])


def test_short_test_scope_frozen_in_config():
    st = gen3.config()["comparison_v4"]["short_test"]
    assert st["oracle"] == "f4_h0" and st["case"] == "BASE" and st["families"] == ["MA", "ADX", "RP"]
    assert st["methods"] == list(opt4.METHODS) and st["seed"] == 37 and st["budget"] == 256
    assert st["points"] == [32, 64, 128, 256] and st["time_limit_s"] == 1800 and st["workers_per_study"] == 5


def test_study_stats_counts_valid_prefix():
    rec = {"status": "BUDGET_REACHED", "batches": [{"status": "TOLD", "duplicates": 1, "rejected": 2}],
           "evals": {str(i): {"key": str(i), "order": i, "score_v4": (None if i == 1 else float(i % 5)), "t_done": i}
                     for i in range(8)}}
    s = compare4.study_stats(rec, 4, (2, 4))
    assert s["n_valid"] == 4 and s["failed_generator"] == 1 and s["best_by_n"] == {2: 2.0, 4: 4.0}
    assert s["winner"] == "4" and s["duplicates"] == 1 and s["rejected"] == 2


# ------------------------------------------------------------------------------------------------ precision variants
def _sm(**kw):
    X, s, y, m, block, edges, rng = _problem(seed=3)
    sm = metric4.StageMetric4(X, [f"x{j}" for j in range(X.shape[1])], y, m, block, edges, 50, _cfg(),
                              log=lambda *a: None, shift_material={"case": "synthetic"}, **kw)
    Z = np.column_stack([s + 0.5 * rng.normal(size=len(s)), rng.normal(size=len(s))])
    Z[rng.random(len(s)) < 0.03, 1] = np.nan
    return sm, Z


def test_precision_variants_within_tolerance_and_separate_scope():
    sm, Z = _sm()
    names = ["z0", "z1"]
    ref = sm.score_v4(Z, names)
    scope0 = sm.scope
    for prec in ("hist-f32", "mixed"):
        sm.set_exec(prec)
        assert sm.exec_id == prec and sm.scope != scope0                     # own results / run keys
        r = sm.score_v4(Z, names)
        for a, b in zip(ref["s"] + [ref["score_v4"]], r["s"] + [r["score_v4"]]):
            assert abs(a - b) <= prec4.tol(a)
    sm.set_exec("cpu-f64")
    assert sm.scope == scope0 and sm.score_v4(Z, names)["s"] == ref["s"]   # default path bitwise unchanged
    sm.set_exec("cpu-f64", "float32")
    assert sm.exec_id == "cpu-f64+zf32" and sm.scope != scope0
    with pytest.raises(ValueError):
        sm.set_exec("fp16")


def test_default_constructor_scope_unchanged_by_precision_option():
    a, _ = _sm()
    b, _ = _sm(precision="hist-f32")
    c, _ = _sm(precision="cpu-f64")
    assert a.scope == c.scope != b.scope and b.exec_id == "hist-f32"


def test_compare_flags_exceedances_and_reversals():
    ref = {"a": {"s": [0.01, 0, 0, 0], "score_v4": 0.01}, "b": {"s": [0.005, 0, 0, 0], "score_v4": 0.005}}
    ok = {"a": {"s": [0.01 + 1e-6, 0, 0, 0], "score_v4": 0.01 + 1e-6}, "b": ref["b"]}
    bad = {"a": {"s": [0.004, 0, 0, 0], "score_v4": 0.004}, "b": ref["b"]}
    fam = {"a": "MA", "b": "MA"}
    assert prec4.compare(ref, ok, fam)["pass"]
    r = prec4.compare(ref, bad, fam)
    assert not r["pass"] and r["rank_reversals"] and r["exceedances"]


# ------------------------------------------------------------------------------------------------ real data
@needs_data
def test_real_time_limit_checkpoint_resume_and_exec_separation(tmp_path):
    cfg = gen3.config()
    case = eval4.Case("f4_h0", cfg, [], log=lambda *a: None, label="BASE")
    assert case.ctx.n == data.dev_end_index()                                # development rows only (no holdout)
    p0 = tmp_path / "past.json"
    r = study4.run_study(case, eval4.Evaluator(case, 2), "MA", "tpe", 37, 12, p0, cfg, deadline=time.time() - 1)
    assert r["status"] == "PARTIAL_TIME_LIMIT" and not r["evals"] and p0.exists()
    a = study4.run_study(case, eval4.Evaluator(case, 4), "MA", "tpe", 37, 12, tmp_path / "a.json", cfg,
                         confirm_at=(12,))
    pb = tmp_path / "b.json"
    t0 = time.time()
    b = study4.run_study(case, eval4.Evaluator(case, 1), "MA", "tpe", 37, 12, pb, cfg, confirm_at=(12,),
                         deadline=t0 + 3.0)
    assert b["status"] == "PARTIAL_TIME_LIMIT" and len(b["evals"]) < 12
    assert time.time() - t0 < 3.0 + 30.0                                     # only already running work finishes
    mid = json.loads(pb.read_text())
    assert mid["status"] == "PARTIAL_TIME_LIMIT" and mid["time_limit_stops"]
    b = study4.run_study(case, eval4.Evaluator(case, 3), "MA", "tpe", 37, 12, pb, cfg, confirm_at=(12,))
    assert {k: (e["score_v4"], e["order"], e["s"]) for k, e in a["evals"].items()} == \
        {k: (e["score_v4"], e["order"], e["s"]) for k, e in b["evals"].items()}
    assert a["winners"] == b["winners"]
    # another score arithmetic never continues (or mixes into) the float64 history
    case.sm.set_exec("hist-f32")
    try:
        with pytest.raises(RuntimeError, match="refusing"):
            study4.run_study(case, eval4.Evaluator(case, 2), "MA", "tpe", 37, 12, tmp_path / "a.json", cfg)
    finally:
        case.sm.set_exec("cpu-f64")
    assert compare4.short_root(cfg, "hist-f32") != compare4.short_root(cfg, "cpu-f64")


@needs_data
def test_real_rp_full_set_float32_features_only_working_copy():
    cfg = gen3.config()
    case = eval4.Case("f4_h0", cfg, [], log=lambda *a: None, label="BASE", feature_dtype="float32")
    p = gen3.source_default("RP")
    Z, names, _, _ = eval4.Evaluator(case, 1)._gen("RP", p)
    assert Z.dtype == np.float32 and Z.shape[1] == 28 == len(names)          # full 4-horizon set kept
    Z64 = gen3.make("RP", p).run(case.ctx.cols)
    assert Z64.dtype == np.float64                                           # generator output / states untouched
    assert np.array_equal(np.isfinite(Z64), np.isfinite(Z))
