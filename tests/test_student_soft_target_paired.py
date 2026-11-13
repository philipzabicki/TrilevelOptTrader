"""Hard reconstruction + paired hard vs soft comparison (protocol student_soft_target_paired_v2,
docs/student_soft_target_pilot_contract.md §10-§16). Synthetic data except the tests marked as local (skipped when
the fold references / market are not available)."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.market import horizon  # noqa: E402
from trilevel_v1.students import common as C  # noqa: E402
from trilevel_v1.students.market_only import family_refit as FR  # noqa: E402
from trilevel_v1.students.market_only import paired_metrics as PM  # noqa: E402
from trilevel_v1.students.market_only import soft_paired as SPP  # noqa: E402
from trilevel_v1.students.market_only import train as TR  # noqa: E402
from trilevel_v1.target_eng import costs_v1 as CV  # noqa: E402

from test_student_market_only import _recipe  # noqa: E402
from test_student_soft_target_pilot import TCFG, _fold  # noqa: E402
from test_target_engineering_joint import sim2  # noqa: E402
from test_target_engineering_soft_position import mk_market, trades  # noqa: E402

SIG = {"protocol_version": "student_soft_target_paired_v2", "inputs": "test"}


def _hz(max_epochs):
    return {"monitor": "validation_J", "mode": "min", "patience": 3, "min_delta": 0.0, "max_epochs": max_epochs}


def _fm(tmp, data, horizon_epochs, sig=SIG):
    Xn, rows, y, _ = data
    return FR.FoldModel(_recipe("TCN", 8, 16), len(rows), Xn.shape[1], TCFG, _hz(horizon_epochs), Path(tmp),
                        dict(sig), "sync_foreach", "cpu", log=lambda *_: None, epoch_weights=True)


def _sd(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def _eq(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# 1 -------------------------------------------------------------------------------------------- reconstruction
def test_stopping_after_two_epochs_keeps_the_lr_horizon_schedule_and_rng(tmp_path):
    """Two executed epochs of a 6-epoch horizon == the first two epochs of the full 6-epoch run (bitwise); a model
    whose horizon is cut to 2 epochs (max_epochs = 2 in the component that sets total_steps) trains differently."""
    data = _fold(1)
    Xn, rows, y, _ = data
    full = _fm(tmp_path / "full", data, 6)
    snap = {}
    for e in range(1, 5):
        full.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
        snap[e] = _sd(full.model)
    short = _fm(tmp_path / "short", data, 6)
    for _ in range(2):
        short.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    assert short.total == 6 * short.spe and short.warm == full.warm
    assert _eq(_sd(short.model), snap[2])
    assert [c["lr"] for c in short.rec["curve"]] == [c["lr"] for c in full.rec["curve"] if c["epoch"] <= 2]
    assert short.rec["epochs"][1]["lr_last"] == full.rec["epochs"][1]["lr_last"]
    cut = _fm(tmp_path / "cut", data, 2)              # NOT a reconstruction: total_steps of 2 epochs
    for _ in range(2):
        cut.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    assert cut.total == 2 * cut.spe and not _eq(_sd(cut.model), snap[2])
    # epoch weights of the stopped run are the weights after epoch 2 (not a later state)
    ck = torch.load(short.epoch_weights_path(2), weights_only=False)
    assert ck["epoch"] == 2 and _eq(ck["model"], snap[2])


def test_resume_reproduces_the_run_and_never_loads_a_foreign_checkpoint(tmp_path):
    data = _fold(2)
    Xn, rows, y, _ = data
    ref = _fm(tmp_path / "ref", data, 6)
    for _ in range(2):
        ref.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    a = _fm(tmp_path / "a", data, 6)
    a.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    del a
    b = _fm(tmp_path / "a", data, 6)                    # new process: resumes from last.pt (optimizer, RNG, step)
    assert b.epochs_done == 1
    b.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    assert _eq(_sd(b.model), _sd(ref.model)) and b.rec["step"] == ref.rec["step"]
    with pytest.raises(RuntimeError):                   # another signature (other fold / soft fit) is refused
        _fm(tmp_path / "a", data, 6, sig=dict(SIG, inputs="other fold"))
    with pytest.raises(RuntimeError):                   # another horizon is another signature
        _fm(tmp_path / "a", data, 2)


def _exp_rec(tmp_path, E=2):
    data = _fold(3)
    Xn, rows, y, _ = data
    fm = _fm(tmp_path / "x", data, 6)
    J = iter([0.71, 0.69, 0.68])
    for _ in range(E):
        fm.epoch(TR.TrainData(Xn, rows, y, "cpu"),
                 lambda m: {"J": next(J), "error_rows": 10, "confusion_ref_rows_pred_cols_FLAT_LONG_SHORT": [[1, 2], [3, 4]]})
    rec = copy.deepcopy(fm.rec)
    exp = {"signature": rec["signature"], **{f: rec[f] for f in ("seed", "steps_per_epoch", "max_steps", "warmup_steps",
                                                                 "support_rows", "n_feat", "params", "step_mode")},
           "epochs": [{k: v for k, v in ep.items() if k not in SPP.TIMING_KEYS} for ep in rec["epochs"]],
           "curve": [c for c in rec["curve"]], "steps_after_E": E * rec["steps_per_epoch"]}
    return exp, rec


def test_reconstruction_audit_separates_inputs_metrics_trace_and_old_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(SPP, "LR_HORIZON", 6)
    exp, rec = _exp_rec(tmp_path)
    a = SPP.audit_reconstruction(exp, rec, 2)
    assert a["status"] == "REPRODUCED" and a["training_trace"]["status"] == "IDENTICAL"
    assert a["weights_vs_old_artifact"].startswith("NOT_AVAILABLE")
    r2 = copy.deepcopy(rec)
    r2["epochs"][1]["validation"]["error_rows"] = 11            # one discrete count differs, J equal
    b = SPP.audit_reconstruction(exp, r2, 2)
    assert b["status"] == "REPRODUCTION_MISMATCH" and b["old_metrics"]["per_epoch"][1]["J_equal"]
    assert b["old_metrics"]["per_epoch"][1]["differences"][0]["field"] == "error_rows"
    r3 = copy.deepcopy(rec)
    r3["curve"][0]["loss"] += 1e-7                              # trace differs, metrics identical: separate fact
    c = SPP.audit_reconstruction(exp, r3, 2)
    assert c["status"] == "REPRODUCED" and c["training_trace"]["status"] == "DIFFERENT"
    r4 = copy.deepcopy(rec)
    r4["max_steps"] = 2 * r4["steps_per_epoch"]                 # horizon cut to the executed epochs
    assert SPP.audit_reconstruction(exp, r4, 2)["status"] == "REPRODUCTION_MISMATCH"


# 2 -------------------------------------------------------------------------------------------- probabilities
def _rand(n=500, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, size=(n, 3)).astype(np.float32)
    q = rng.dirichlet([0.3, 0.3, 0.3], size=n)
    q[:50] = np.eye(3)[rng.integers(0, 3, 50)]                  # exact zeros in q (one-hot rows)
    q[50:80, 2] = 0.0                                           # a zero class inside soft rows
    q[50:80] /= q[50:80].sum(1, keepdims=True)
    y = rng.integers(0, 3, n)
    return logits, q, y


def test_logits_are_converted_by_a_stable_float64_log_softmax():
    lg, q, y = _rand()
    lp = PM.log_softmax64(lg)
    assert lp.dtype == np.float64 and np.allclose(np.exp(lp).sum(1), 1.0, atol=1e-14)
    assert np.allclose(PM.log_softmax64(lg.astype(np.float64) + 1000.0), lp, atol=1e-9)   # shift-invariant, no overflow
    assert np.array_equal(np.argmax(lp, 1), np.argmax(lg, 1))               # argmax unchanged


def test_kl_nonnegative_zero_at_p_equal_q_and_expected_brier_identity():
    lg, q, y = _rand()
    r = PM.prob_rows(PM.log_softmax64(lg), y, q)
    assert r["kl_q"].min() >= -1e-12
    assert np.all(np.isfinite(r["ce_q"])) and np.all(np.isfinite(r["h_q"]))
    p = np.exp(PM.log_softmax64(lg))
    exp_brier = sum(q[:, c] * ((p - np.eye(3)[c]) ** 2).sum(1) for c in range(3))  # E_{C~q} of the Brier
    assert np.allclose(exp_brier, r["d_b"] + 1.0 - (q ** 2).sum(1), atol=1e-12)
    qq = np.clip(q, 1e-12, None)
    qq /= qq.sum(1, keepdims=True)
    r2 = PM.prob_rows(np.log(qq), y, qq)                                    # p = q
    assert np.abs(r2["kl_q"]).max() < 1e-12 and r2["d_b"].max() < 1e-24
    oh = np.eye(3)[y]
    r3 = PM.prob_rows(PM.log_softmax64(lg), y, oh)                          # one-hot q: CE = NLL, H = 0
    assert np.allclose(r3["ce_q"], r3["nll"]) and np.all(r3["h_q"] == 0) and np.allclose(r3["d_b"], r3["brier"])


def test_identical_predictions_give_zero_differences_and_sections_partition():
    lg, q, y = _rand()
    a = PM.prob_rows(PM.log_softmax64(lg), y, q)
    b = PM.prob_rows(PM.log_softmax64(lg.copy()), y, q)
    near = np.arange(len(y)) % 7 == 0
    sa, sb = PM.prob_sections(a, y, near), PM.prob_sections(b, y, near)
    assert sa == sb
    assert sa["near_change_le15"]["minutes"] + sa["far_from_change"]["minutes"] == sa["all"]["minutes"]
    assert sum(sa["by_source_class"][c]["minutes"] for c in PM.CLASS_NAMES) == len(y)
    d = PM.decision_breakdown(y, np.argmax(lg, 1), np.argmax(lg, 1), q)
    assert d["A"]["sum"] == 0 and d["changed"]["minutes"] == 0 and d["A"]["delta_R_q_soft_minus_hard"] == 0


# 3 -------------------------------------------------------------------------------------------- decisions
def test_decision_breakdown_sums_and_the_delta_risk_identity():
    lg, q, y = _rand(seed=4)
    a_h = np.argmax(lg, 1)
    a_s = np.argmax(lg + np.random.default_rng(9).normal(0, 2, lg.shape), 1)
    d = PM.decision_breakdown(y, a_h, a_s, q)
    assert d["categories_sum_equals_minutes"]
    assert np.sum(d["transition_ref_hard_soft"]) == len(y)
    A = d["A"]
    assert A["identity_delta_R_equals_minus_mean_A"]
    assert abs(A["sum_positive"] + A["sum_negative"] - A["sum"]) < 1e-9
    assert A["changed_rows"]["n"] == d["changed"]["minutes"] == int((a_h != a_s).sum())
    reg = d["categories"]["regression_hard_correct_soft_wrong"]["minutes"]
    cor = d["categories"]["correction_hard_wrong_soft_correct"]["minutes"]
    assert reg == int(((a_h == y) & (a_s != y)).sum()) and cor == int(((a_h != y) & (a_s == y)).sum())
    # hand example: q puts mass on LONG, soft says LONG where hard said SHORT -> A > 0, a correction if y = LONG
    d2 = PM.decision_breakdown(np.array([1]), np.array([2]), np.array([1]), np.array([[0.1, 0.7, 0.2]]))
    assert d2["A"]["sum"] == pytest.approx(0.5) and d2["categories"]["correction_hard_wrong_soft_correct"]["minutes"] == 1
    assert d2["changed"]["long_short_swap"] == 1


# 4 -------------------------------------------------------------------------------------------- events / segments
def _pos(n, changes):
    """Position series of n rows from {row: side} changes (FLAT at row 0)."""
    s = np.zeros(n, np.int64)
    cur = 0
    for r in range(n):
        cur = changes.get(r, cur)
        s[r] = cur
    return s


def test_event_curves_pure_shift_no_changes_extra_jumps_and_reversal_types():
    n, L = 200, 199
    mins = np.arange(n, dtype=np.int64)
    ref = _pos(n, {20: 1, 60: -1, 120: 0})
    st = _pos(n, {23: 1, 63: -1, 123: 0})                        # pure shift by +3 minutes
    c = PM.event_curves(ref, st, mins, 0, L)
    assert [x["f1"] for x in c[:3]] == [0.0, 0.0, 0.0] and all(x["f1"] == 1.0 for x in c[3:])
    lb = PM.lag_breakdown(ref, st, mins, 0, L, 5)
    assert lb["lags"]["median"] == 3 and lb["student_later"] == 3 and lb["matched"] == 3
    flat = np.zeros(n, np.int64)
    assert all(x["f1"] == 1.0 for x in PM.event_curves(flat, flat, mins, 0, L))   # no change on either side
    jit = st.copy()
    jit[90] = 1                                                   # an extra two-change jump inside a SHORT segment
    c2 = PM.event_curves(ref, jit, mins, 0, L)
    assert c2[5]["recall"] == 1.0 and c2[5]["precision"] == pytest.approx(3 / 5)
    rv = _pos(n, {20: 1, 60: 0, 61: -1, 120: 0})                  # LONG->FLAT->SHORT instead of a LONG->SHORT reversal
    c3 = PM.event_curves(ref, rv, mins, 0, L)
    assert c3[15]["matched"] == 2                                 # the reversal is never matched by other types


def test_segments_continuity_opposite_and_flat_exposure():
    n, L = 100, 99
    ref = _pos(n, {10: 1, 50: 0})
    st = _pos(n, {10: 1, 20: -1, 25: 1, 60: 1, 70: 0})            # inside LONG: 5 min SHORT; inside FLAT: LONG 50..69
    st[50:60] = 0
    st[60:70] = 1
    seg = PM.segments(ref, st, 0, L)
    assert list(seg["side"]) == [0, 1, 0] and list(seg["length"]) == [10, 40, 50]
    assert bool(seg["truncated_start"][0]) and bool(seg["truncated_end"][2]) and not seg["truncated_end"][1]
    assert seg["correct"][1] == 35 and seg["longest_correct"][1] == 25 and seg["opposite_total"][1] == 5
    assert seg["opposite_longest"][1] == 5 and seg["student_changes_inside"][1] == 2
    assert seg["exposure_total"][2] == 10 and seg["exposure_longest"][2] == 10 and seg["opposite_total"][2] == 0
    s = PM.segment_summary(seg)
    assert s["LONG"]["minute_pooled"]["opposite_share"] == pytest.approx(5 / 40)
    assert "opposite_share" not in s["FLAT"]["minute_pooled"]
    assert s["FLAT"]["minute_pooled"]["directional_exposure_share"] == pytest.approx(10 / 60)


# 5 -------------------------------------------------------------------------------------------- continuous score
@pytest.mark.parametrize("rows", [
    [(5, 9, 1, False), (9, 60, -1, False), (60, 61, 1, False), (61, 120, -1, False), (120, 180, 1, False),
     (181, 240, -1, False), (240, 300, 1, False), (330, 360, -1, True)],              # reversals on settlement minutes
    [(3, 4, 1, False), (4, 5, -1, False), (6, 359, 1, False)],                          # closed just before the end
    [(1, 360, -1, True)],                                                               # one trade open at the end
])
def test_schedule_score_equals_an_independent_cash_simulation(rows):
    """G of a fixed Student-like schedule (short trades, reversals on settlement minutes, open position at the end)
    == log(E_T / E_0) of the independent cash simulation (no double funding, no terminal exit fee)."""
    m = mk_market(n=361, settle_every=60, seed=11)
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    tr = trades([(a, (L + 1 if t else b), s, t) for a, b, s, t in rows])
    g, logm = PM.schedule_log_growth(ca, tr)
    assert g["status"] == "OK" and len(logm) == len(tr)
    assert abs(g["G"] - sim2(m, L, tr)) < 1e-12
    assert abs(g["G"] - sim2(m, L, tr, 3.7e9) - 0.0) < 1e-12          # capital-free
    if g["fills_on_settlement_minutes"]:
        assert abs(g["G"] - sim2(m, L, tr, order="double")) > 1e-9      # the test distinguishes double funding


def test_schedule_score_reports_unscorable_factors_instead_of_clipping():
    m = mk_market(n=361, settle_every=60, seed=11, unpriced_minute=120)
    ca = CV.build_cost_arrays(m, 359)                 # market.horizon refuses unpriced settlements: explicit L
    g, logm = PM.schedule_log_growth(ca, trades([(100, 150, 1, False), (200, 250, -1, False)]))
    assert g["status"] == "UNSCORABLE" and g["G"] is None and np.isnan(logm[0]) and np.isfinite(logm[1])


# 6 -------------------------------------------------------------------------------------------- aggregation
def test_paired_summary_direction_and_missing():
    s = PM.paired([0.5, 0.6, None, 0.7], [0.4, 0.6, 0.3, 0.8], "lower")
    assert s["n"] == 3 and s["n_missing"] == 1 and s["folds_soft_better"] == 1 and s["folds_soft_worse"] == 1
    assert s["folds_tie"] == 1 and s["diffs"][2] is None
    h = PM.paired([1.0, 2.0], [2.0, 3.0], "higher")
    assert h["folds_soft_better"] == 2 and h["diff_mean"] == 1.0


# 7 -------------------------------------------------------------------------------------------- scope
def test_scope_is_exactly_eighteen_hard_models_to_epochs_two_and_three():
    cfg = SPP.load_config()
    s = SPP.validate_scope(cfg)
    assert s["hard_epochs"] == {"f0.25_h0": 2, "funl_h0": 3} and s["hard_fold_epochs"] == 45
    for path, val in ((("approval", "soft_fits"), 1), (("approval", "hard_epochs"), {"f0.25_h0": 3, "funl_h0": 3}),
                      (("approval", "oracles"), ["f0.25_h0", "funl_h0", "f4_h120"]),
                      (("approval", "lr_horizon_epochs"), 3), (("approval", "max_new_hard_fold_epochs"), 54),
                      (("q_val", "role"), "training"), (("comparisons", "A_selection_rule", "funl_h0", "soft"), 3)):
        c = copy.deepcopy(cfg)
        d = c
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = val
        with pytest.raises(SPP.ScopeError):
            SPP.validate_scope(c)
    c = copy.deepcopy(cfg)
    c["q_val"]["tau"]["value"] = 0.002
    with pytest.raises(SPP.ScopeError):
        SPP.validate_scope(c)


def test_no_soft_fit_refit_solver_or_holdout_path():
    src = inspect.getsource(SPP)
    for bad in ("calibrate_soft", "final_fit", "oracle_bnb", "solve_family", "action_values", "load_frozen",
                "holdout_start", "TrainData(by[k].Xn, by[k].rows, qs"):
        assert bad not in src
    assert "compute=False" in inspect.getsource(SPP.block_reference)
    assert "TrainData(by[k].Xn, by[k].rows, by[k].y" in inspect.getsource(SPP.reconstruct_oracle)  # hard y only
    assert "epoch_weights=True" in inspect.getsource(SPP.reconstruct_oracle)
    v = {o: SPP.variants(o) for o in SPP.APPROVED_ORACLES}
    assert max(x["epoch"] for x in v["f0.25_h0"] if x["arm"] == "hard") == 2
    assert max(x["epoch"] for x in v["funl_h0"] if x["arm"] == "hard") == 3


# 8 -------------------------------------------------------------------------------------------- local q_val
def _local():
    return (C.ROOT / "data" / "results" / "students" / "expanding" / "references").exists()


@pytest.mark.skipif(not _local(), reason="fold references / market not available locally")
def test_q_val_is_aligned_evaluation_only_and_ignores_data_after_valid_end(tmp_path):
    from trilevel_v1.students.market_only import expanding as EX
    from trilevel_v1.students.market_only import soft_pilot as SPL
    cfg = SPP.load_config()
    ctx = SPL.Ctx(SPL.load_config(C.ROOT / cfg["pilot_config"]))
    pc = SimpleNamespace(ctx=ctx, cfg=cfg, pd=tmp_path)
    grid = EX.DevGrid(ctx.ecfg)
    f = ctx.folds[0]
    a = SPP.build_qval(pc, grid, "f0.25_h0", f, force=True, log=lambda *_: None)
    assert a["complete"] and a["role"] == "evaluation_only" and a["alignment"]["with_reference_side"]
    br = SPP.block_reference(pc, grid, "f0.25_h0", f)
    import polars as pl
    df = pl.read_parquet(tmp_path / "q_val" / "f0.25_h0" / "fold0" / "q_val.parquet")
    assert df.height == br["L"] and np.array_equal(df["position_row"].to_numpy(), np.arange(br["L"]) + 1)
    y = PM.side_class(br["side"][np.arange(br["L"]) + 1])
    assert np.array_equal(df["source_class"].to_numpy(), y)
    q = np.column_stack([df[c].to_numpy() for c in ("q_flat", "q_long", "q_short")])
    assert np.array_equal(q.argmax(1)[q.max(1) > 0.999], y[q.max(1) > 0.999])   # sharp rows = the source class
    m2 = copy.copy(grid.m)
    for nm in ("open", "close", "high", "low"):
        v = np.array(getattr(grid.m, nm), np.float64)
        v[br["ve"]:] *= 1.37                                       # everything at / after valid_end
        setattr(m2, nm, v)
    grid.m = m2
    b = SPP.build_qval(pc, grid, "f0.25_h0", f, force=True, log=lambda *_: None)
    assert b["q_float64_sha256"] == a["q_float64_sha256"] and b["key"] == a["key"]
