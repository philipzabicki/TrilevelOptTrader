"""Generator-metric choice experiment (instruction TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md): calendar periods,
frequency / balance statistics, block bootstrap with common draws, known-answer construction and its truth, minute
contributions of both methods (their sums reproduce the native raw values), agreement with the existing drivers.
Synthetic data only (the market run checks itself: reports/metric_choice/checks.json)."""
from __future__ import annotations

import json

import numpy as np

from trilevel_v1.featgen import mch, mch_real, metric5, rwg_real, select5

MIN = 60_000_000_000


def _toy(seed=3, n=6000, p=6):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    s = rng.standard_normal(n)
    u = 0.6 * X[:, 0] + 0.9 * s
    z = np.stack([np.zeros(n), u, -u], 1)
    q = np.exp(z - z.max(1, keepdims=True))
    return X, s, q / q.sum(1, keepdims=True)


def _fold():
    return {"fold": 1, "a": 4000, "b": 6000, "n_val": 2000, "train": np.arange(0, 4000, 2),
            "val": np.arange(4000, 6000, 4)}


# ------------------------------------------------------------------------------------------------ periods
def test_periods_full_days_and_weeks_inside_one_block():
    start = 4 * mch.DAY_NS + 600 * MIN                       # Monday 1970-01-05 10:00
    ns = start + MIN * np.arange(16 * 1440)
    d = mch.Periods(ns, "day")
    assert d.n == 17 and d.full.sum() == 15 and not d.full[0] and not d.full[-1]
    w = mch.Periods(ns, "week")
    assert w.n == 3 and list(w.full) == [False, True, False]  # only the week fully inside the block is counted
    rows = np.arange(0, ns.size, 7)
    g = np.ones(rows.size)
    s, c = d.table(rows, g)
    assert s.sum() == rows.size and np.array_equal(s, c)


def test_frequency_and_balance_can_have_opposite_signs_and_ties_are_kept():
    e = np.array([1.0] * 7 + [-5.0] * 3 + [0.0] * 2)          # helps in 7 days, harms in 3, two exact ties
    c = np.full(12, 10)
    full = np.ones(12, bool)
    full[-1] = False
    st = mch.freq_stats([(e * c, c, full), (np.array([2.0, 0.0]), np.array([4, 0]), np.array([True, True]))])
    assert (st["pos"], st["neg"], st["zero"], st["n"]) == (8, 3, 1, 12)
    assert st["skipped_partial"] == 1 and st["skipped_empty"] == 1
    assert abs(st["freq_diff_pp"] - 100 * 5 / 12) < 1e-12 and st["balance"] < 0
    assert st["mean_gain_pos"] > 0 > st["mean_loss_neg"]


def test_block_bootstrap_common_draws_and_verdicts():
    fulls = [np.ones(76, bool), np.r_[False, np.ones(76, bool), False]]
    b1, b2 = mch.Boot(fulls, 7, 500), mch.Boot(fulls, 7, 500)
    assert b1.nb == [11, 11] and all(np.array_equal(x, y) for x, y in zip(b1.draws, b2.draws))
    rng = np.random.default_rng(0)
    tabs = []
    for f in fulls:
        e = np.where(rng.random(f.size) < 0.9, 1.0, -1.0)
        tabs.append((e * 20, np.full(f.size, 20), f))
    ci = b1.ci(tabs)
    assert ci["freq"][0] > 0 and mch.verdict(ci["freq"]) == mch.HELPS and ci["blocks"] == 22
    neg = [(-s, c, f) for s, c, f in tabs]
    assert mch.verdict(b1.ci(neg)["freq"]) == mch.HARMS
    half = [(np.where(np.arange(f.size) % 2 == 0, 1.0, -1.0), np.ones(f.size, int), f) for f in fulls]
    assert mch.verdict(b1.ci(half)["freq"]) == mch.OPEN
    out = mch.summarize(tabs, tabs, {7: b1, 14: mch.Boot(fulls, 14, 500)}, 20)
    assert out["verdict"] == mch.HELPS and out["verdict_strict"] == mch.HELPS and len(out["folds"]) == 2
    assert mch.summarize(tabs, tabs, {7: b1, 14: mch.Boot(fulls, 14, 500)}, 30)["verdict_strict"] == mch.OPEN


# ------------------------------------------------------------------------------------------------ known answer
def test_regime_days_have_the_planned_count_in_runs():
    for share, want in ((0.3, 23), (0.5, 38)):
        m = mch.regime_minor(76, share, 3, np.random.default_rng(1))
        assert m.sum() == want
    ns = 600 * MIN + MIN * np.arange(5 * 1440)
    per = mch.Periods(ns, "day")
    minor = np.array([True, False, False, True])
    a = mch.block_amplitude(per, minor, 0.008, -0.035)
    day = per.local
    assert np.all(a[day == 0] == -0.035) and np.all(a[day == 1] == -0.035) and np.all(a[day == 2] == 0.008)
    assert np.all(a[day == 5] == -0.035)                      # the last partial day follows the last full day


def test_modified_target_keeps_valid_masses_also_from_zero_masses():
    q = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.0, 0.8], [1 / 3, 1 / 3, 1 / 3]])
    q0 = mch.q_mix(q, 0.88)
    assert abs(q0.min() - 0.04) < 1e-15
    for a in (0.035, -0.035):
        for z in (1.0, -1.0):
            qt = mch.q_shift(q0, a, np.full(4, z))
            assert qt.min() >= 0.005 - 1e-15 and np.allclose(qt.sum(1), 1.0, atol=1e-15)
    assert np.array_equal(mch.q_shift(q0, 0.0, np.ones(4)), q0)


def test_truth_of_the_conflict_scenarios_has_opposite_signs():
    cfg = mch_real.load_config()
    rng = np.random.default_rng(2)
    q = rng.dirichlet([0.3, 0.3, 0.3], 4000)
    q0 = mch.q_mix(q, cfg["known_answer"]["mix_weight"])
    day = np.repeat(np.arange(100), 40)
    minor = (np.arange(100) % 10) < 3
    seen = 0
    for sc in cfg["known_answer"]["scenarios"]:
        v, e = sc["val"], sc["expect"]
        if v.get("part") != "p70" or e["balance"] is None:
            continue
        seen += 1
        a = np.where(minor[day], v["minor"], v["major"])
        for c in (sc["train"], sc["train"] / 2):
            g = mch.truth_rows(q0, a, c)
            d = np.bincount(day, weights=g) / 40
            assert np.sign((d > 0).sum() - (d < 0).sum()) == e["freq"], sc["id"]
            assert np.sign(g.sum()) == e["balance"], sc["id"]
    assert seen == 5
    assert np.all(mch.truth_rows(q0, np.zeros(4000), 0.008) < 0)        # a frozen correction without a signal costs
    assert np.all(mch.truth_rows(q0, np.full(4000, 0.008), 0.008) > 0)
    assert np.all(mch.truth_rows(q0, np.full(4000, -0.008), 0.008) < 0)


def test_sign_processes_are_deterministic_and_slow():
    a = mch.ar_sign({"rule": "t", "real": 0, "role": "sig"}, 20000)
    b = mch.ar_sign({"rule": "t", "real": 0, "role": "sig"}, 20000)
    c = mch.ar_sign({"rule": "t", "real": 0, "role": "ctl"}, 20000)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and set(np.unique(a)) <= {-1.0, 1.0}
    assert (np.diff(a) != 0).mean() < 0.05


# ------------------------------------------------------------------------------------------------ RWG minutes
def test_rwg_minutes_sum_to_native_and_match_the_existing_fold_context():
    X, s, q = _toy(5)
    names = [f"x{i}" for i in range(6)]
    f = _fold()
    sh = [300, 900, 1500]
    old = rwg_real.FoldCtx(X, names, q, f, sh, ()).eval(s[:, None], ["s"])
    rf = mch.RwgFold(X, names, f, sh, ())
    qp = rf.target(q)
    q2 = mch.q_mix(q, 0.88)
    r = rf.eval(qp, s[:, None], ["s"], extra_Qc=[q[rf.c], q2[rf.c]])
    assert r["g_sum"] == old["g_sum"] and r["rule"]["index"] == old["rule"]["index"] and r["amp"] == old["amp"]
    assert abs(r["g_rows"].sum() - r["g_sum"][0]) < 1e-12
    assert np.array_equal(r["extra"][0][0], r["g_rows"])
    assert [float(g.sum()) for g in r["extra"][0]] == r["g_sum"]         # same target -> the stored sums
    alt = rf.eval(rf.target(q, q2[rf.c]), s[:, None], ["s"])            # other validation target, same fit
    assert alt["amp"] == r["amp"] and np.array_equal(alt["g_rows"], r["extra"][1][0])
    dense = np.arange(4000, 6000)
    rd = mch.RwgFold(X, names, f, sh, (), val_rows=dense)
    gd = rd.eval(rd.target(q), s[:, None], ["s"])
    assert np.allclose(gd["g_rows"][rf.c - 4000], r["g_rows"], atol=1e-14) and gd["amp"] == r["amp"]
    empty = rf.eval(qp, np.zeros((6000, 1)), ["c"], extra_Qc=[q2[rf.c]])
    assert empty["status"] == "NO_TRAIN_VARIATION" and not empty["g_rows"].any() and not empty["extra"][0][0].any()


# ------------------------------------------------------------------------------------------------ v5 minutes
def _v5cfg():
    c = json.loads(json.dumps(select5.load_config()))
    c["reference"].update(rounds=20, min_rows_leaf=50)
    c["correction"].update(min_rows_leaf=50)
    return c


def test_v5_minutes_sum_to_native_and_match_the_existing_stage(tmp_path):
    X, s, q = _toy(7)
    names = [f"x{i}" for i in range(6)]
    f = _fold()
    sh = [300, 900, 1500]
    cfg = _v5cfg()
    Z = np.column_stack([s, np.random.default_rng(1).standard_normal(6000)])
    t = metric5.Teacher.__new__(metric5.Teacher)
    t.sid, t.q, t.signature = "t", q, {"t": 1}
    t.folds = [{"fold": 1, "train": f["train"], "val_block": (4000, 6000), "val": f["val"]}]
    st = metric5.Stage(t, X, names, cfg, cache_dir=None, log=lambda *a: None)
    st.shifts = {1: sh}
    old = st.evaluate(Z)
    xh = [metric5.col_hash(X[:, j]) for j in range(6)]
    v = mch.V5Fold(X, names, xh, q, f, sh, cfg, "orig", tmp_path, None)
    r = v.eval(Z)
    rs = r["res"][0]
    assert rs["L"] == old["L"] and rs["L_control"] == old["L_control"] and r["start_tree"] < 8
    assert abs(rs["g"].sum() - (rs["L_control"] - rs["L"][0])) < 1e-9
    nat = mch.combine_v5([{"n": r["n"], **rs}], 1e-12)
    assert nat["score"] == old["score"] and nat["raw"] == old["s"][0] and nat["raw"] > 0
    # second target on the same fit: only the validation losses change
    q2 = mch.q_mix(q, 0.88)
    r2 = v.eval(Z, [q[f["val"]], q2[f["val"]]])
    assert r2["res"][0]["L"] == rs["L"] and r2["res"][1]["L"] != rs["L"]
    assert abs(r2["res"][1]["g"].sum() - (r2["res"][1]["L_control"] - r2["res"][1]["L"][0])) < 1e-9
    # cache: same key -> cached F0 and identical numbers; the target identifier and the target are part of the key
    v2 = mch.V5Fold(X, names, xh, q, f, sh, cfg, "orig", tmp_path, None)
    assert v2.f0_cached and v2.eval(Z)["res"][0]["L"] == rs["L"]
    assert not mch.V5Fold(X, names, xh, q, f, sh, cfg, "other", tmp_path, None).f0_cached
    assert not mch.V5Fold(X, names, xh, q2, f, sh, cfg, "orig", tmp_path, None).f0_cached
    # all validation minutes with the same fit: the sample is a subset
    dense = np.arange(4000, 6000)
    vd = mch.V5Fold(X, names, xh, q, f, sh, cfg, "orig", tmp_path, None, val_rows=dense)
    gd = vd.eval(Z)["res"][0]["g"]
    assert np.allclose(gd[f["val"] - 4000], rs["g"], atol=1e-13)
    # a candidate that never wins a split is the control: exact zeros (ties)
    r0 = v.eval(np.zeros((6000, 1)))
    assert r0["start_tree"] == 8 and not r0["res"][0]["g"].any() and r0["res"][0]["L"][0] == r0["res"][0]["L_control"]


# ------------------------------------------------------------------------------------------------ config / plan
def test_config_scope_and_scenarios():
    cfg = mch_real.load_config()
    ka = cfg["known_answer"]
    assert cfg["frozen_before_results"] and cfg["comparison_rule"]["frozen_before_results"]
    assert cfg["teachers"] == ["f0.25_h0__tau0.001__W15__tev2", "funl_h0__tau0.001__W15__tev2"]
    assert ka["realizations"] == 24 and ka["realizations_wide"] == 6 and ka["mix_weight"] == 0.88
    ids = [s["id"] for s in ka["scenarios"]]
    assert len(ids) == len(set(ids)) == 14
    for s in ka["scenarios"]:
        v = s["val"]
        amps = [abs(v[k]) for k in ("a", "major", "minor") if k in v] + [s["train"]]
        assert max(amps) <= ka["max_abs_amplitude"] and s["train"] >= 0          # training direction never negative
    assert len(mch_real.control_units(cfg)) == 2 * (24 + 6)
    assert cfg["bootstrap"]["length_days"] == 7 and cfg["bootstrap"]["sensitivity_length_days"] == 14
    for word in ("TPE", "Student", "campaign"):
        assert word in cfg["status_meaning"]
