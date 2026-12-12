"""Students v2 pilot: cost-weighted soft target, its LightGBM objective, the action-choosing policy and the budget
clock (instruction 2026-11-10 v2 §7 items 4-6, 9, 10). Tolerances fixed before running: finite differences
|analytic - numeric| <= 1e-6 (relative to max(1, |value|)); compiled trees vs Booster.predict exactly 0."""
from __future__ import annotations

import json

import numpy as np
import pytest

from trilevel_v1.students import soft as SO

LG_PARAMS = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 5,
             "lambda_l1": 0.0, "lambda_l2": 1.0, "max_bin": 63, "feature_fraction": 1.0, "bagging_fraction": 1.0,
             "bagging_freq": 0, "seed": 37, "data_random_seed": 37, "feature_fraction_seed": 37, "bagging_seed": 37,
             "drop_seed": 37, "extra_seed": 37, "objective_seed": 37, "deterministic": True, "force_row_wise": True,
             "verbosity": -1, "num_threads": 2, "use_missing": True, "zero_as_missing": False}


# ---------------------------------------------------------------- 4. target transform, masks, gradients
def test_soft_targets_nonnegative_sum_to_one_masks_and_g0():
    A = np.array([[0.0, 0.2, -0.1, np.nan],        # flat-like row: TO_SHORT illegal
                  [0.0, np.nan, 0.0, 0.0],          # all equal: G = 0
                  [0.0, -0.3, np.nan, 0.5]])
    legal = np.isfinite(A)
    st = SO.soft_targets(A, legal)
    assert (st["g"] >= 0).all()
    assert np.all(st["g"][~legal] == 0)
    assert st["G"][1] == 0 and np.isnan(st["z"][1]).all()
    for i in (0, 2):
        assert np.isclose(np.nansum(st["z"][i]), 1.0)
        assert np.isnan(st["z"][i][~legal[i]]).all()
    # regret c = max A - A; g = max c - c
    for i in range(3):
        c = st["c"][i][legal[i]]
        assert np.allclose(st["g"][i][legal[i]], c.max() - c)
    with pytest.raises(ValueError):
        SO.soft_targets(np.array([[0.0, np.nan, 0.1, 0.2]]), np.array([[True, True, True, True]]))


def _loss(lg, g, G, legal, u):
    return SO.grad_hess(lg, g, G, legal, u)[2]


def test_gradient_and_diagonal_hessian_match_finite_differences():
    rng = np.random.default_rng(3)
    N = 7
    A = rng.normal(0, 0.05, (N, 4))
    A[:, 0] = 0.0
    legal = rng.random((N, 4)) > 0.3
    legal[:, 0] = True
    A[~legal] = np.nan
    st = SO.soft_targets(A, legal)
    u = np.full(N, 1.0 / max(st["G"].mean(), 1e-12))
    lg = rng.normal(0, 1, (N, 4))
    gr, he, _ = SO.grad_hess(lg, st["g"], st["G"], legal, u)
    assert gr.shape == (N, 4) and he.shape == (N, 4)
    eps = 1e-6
    for i in range(N):
        for a in range(4):
            d = np.zeros((N, 4))
            d[i, a] = eps
            fp, fm, f0 = (_loss(lg + d, st["g"], st["G"], legal, u), _loss(lg - d, st["g"], st["G"], legal, u),
                          _loss(lg, st["g"], st["G"], legal, u))
            num_g = (fp - fm) / (2 * eps)
            gp = SO.grad_hess(lg + d, st["g"], st["G"], legal, u)[0][i, a]
            gm = SO.grad_hess(lg - d, st["g"], st["G"], legal, u)[0][i, a]
            num_h = (gp - gm) / (2 * eps)          # diagonal of the Hessian from the analytic gradient
            assert abs(num_g - gr[i, a]) <= 1e-6 * max(1, abs(gr[i, a])), (i, a)
            assert abs(num_h - he[i, a]) <= 1e-6 * max(1, abs(he[i, a])), (i, a)
            if not legal[i, a]:
                assert gr[i, a] == 0 and he[i, a] == 0
    # gradient sums to zero over the legal actions of a row (softmax invariance)
    assert np.allclose(gr.sum(axis=1), 0.0, atol=1e-12)


def test_lightgbm_custom_objective_shapes_and_raw_logits():
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(5)
    N = 300
    X = rng.normal(size=(N, 3))
    A = np.column_stack([np.zeros(N), 0.01 * X[:, 0], -0.01 * X[:, 0], np.full(N, np.nan)])
    legal = np.isfinite(A)
    st = SO.soft_targets(A, legal)
    seen = []
    fobj = SO.make_objective(st["g"], st["G"], legal, np.full(N, 1 / st["G"].mean()))

    def spy(preds, ds):
        seen.append(np.asarray(preds).shape)
        return fobj(preds, ds)
    p = dict(LG_PARAMS, objective=spy, num_class=4)
    bst = lgb.train(dict(p, num_iterations=5), lgb.Dataset(X, label=np.zeros(N), params={"verbose": -1}))
    assert seen[0] == (N, 4)
    raw = bst.predict(X, raw_score=True)
    assert raw.shape == (N, 4)


# ---------------------------------------------------------------- 5. size of the losses decides, not frequency
@pytest.mark.parametrize("small, expect", [(0.001, 0), (0.05, 2)])
def test_rare_costly_mistake_outweighs_frequent_small_gain(small, expect):
    pytest.importorskip("lightgbm")
    N = 400
    X = np.zeros((N, 2))
    X[:, 0] = np.arange(N) % 2                     # uninformative w.r.t. the pattern below
    X[:, 1] = np.random.default_rng(1).normal(size=N)   # noise: lets LightGBM split (it builds no split-less tree)
    A = np.zeros((N, 4))
    A[:, 1] = np.nan
    A[:, 3] = np.nan
    big = np.isin(np.arange(N) % 20, (0, 1))       # 10 % of states (in both x groups): TO_LONG loses 0.1
    A[:, 2] = np.where(big, -0.1, small)           # 90 %: TO_LONG gains `small`
    legal = np.isfinite(A)
    st = SO.soft_targets(A, legal)
    u = np.full(N, 1 / st["G"].mean())
    # every leaf holds the same 90 / 10 mixture; lambda_l2 = 0 because on 400 rows the L2 penalty blocks every
    # split of the small-gradient case (LightGBM then stops after one split-less iteration with zero logits)
    p = dict(LG_PARAMS, min_data_in_leaf=50, lambda_l2=0.0)
    bst, info = SO.fit(X, st["g"], st["G"], legal, u, p, ["x", "noise"], 30)
    assert info["trees"] == 120
    raw = bst.predict(X, raw_score=True)
    ch = SO.choose(raw, legal)
    # the noise feature lets single leaves overfit a little: the decision of the large majority and the sign of
    # the mean logit gap follow the cost-weighted average, not the class frequency
    assert (ch == expect).mean() >= 0.8
    gap = float(np.mean(raw[:, 2] - raw[:, 0]))
    assert (gap > 0) == (expect == 2)
    # frequency alone would always say TO_LONG (90 % of the states prefer it)
    assert (A[:, 2] > 0).mean() == 0.9


# ---------------------------------------------------------------- 6. KEEP learned, argmax / ties, compiled == library
def test_choose_ties_and_keep_is_learned():
    lg = np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.5, 0.5, 0.2], [1.0, 2.0, 3.0, 4.0], [0.3, -1, 0.2, 0.1]])
    legal = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 1]], bool)
    assert SO.choose(lg, legal).tolist() == [0, 1, 1, 0]


def test_compiled_multiclass_equals_library_after_save_load(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(9)
    N = 2000
    X = rng.normal(size=(N, 4))
    X[rng.random((N, 4)) < 0.05] = np.nan
    A = np.column_stack([np.zeros(N), 0.02 * np.nan_to_num(X[:, 0]), 0.02 * np.nan_to_num(X[:, 1]),
                         -0.02 * np.nan_to_num(X[:, 1])])
    legal = np.ones((N, 4), bool)
    legal[: N // 3, 1] = False
    A[~legal] = np.nan
    st = SO.soft_targets(A, legal)
    bst, info = SO.fit(X, st["g"], st["G"], legal, np.full(N, 1 / st["G"].mean()), LG_PARAMS, list("abcd"), 40)
    assert info["trees"] == 160
    f = tmp_path / "m.txt"
    bst.save_model(str(f))
    bl = lgb.Booster(model_file=str(f))
    fl = SO.compile_multiclass(bl, 4)
    comp = SO.logits_rows(X, np.zeros((N, 0)), np.arange(N, dtype=np.int64), fl.roots, fl.feat, fl.thr, fl.left,
                          fl.right, fl.dleft, fl.mtype, fl.val)
    assert np.max(np.abs(comp - bl.predict(X, raw_score=True))) == 0.0
    assert np.max(np.abs(bst.predict(X, raw_score=True) - bl.predict(X, raw_score=True))) == 0.0
    # KEEP is an output of the model, not a constant 0
    assert np.ptp(comp[:, 0]) > 0


def test_soft_policy_kernel_uses_logits_of_the_compiled_model():
    lgb = pytest.importorskip("lightgbm")
    from trilevel_v1 import oracle_budget as ob
    from trilevel_v1.market import horizon
    from trilevel_v1.students import policy as P
    from test_oracle_v1 import mk
    rng = np.random.default_rng(2)
    n = 60
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    hz = horizon(mk(px))
    g = ob.prepare(hz, terminal="mtm_v2")
    Xm = rng.normal(size=(n, 2))
    N = 1000
    Xt = rng.normal(size=(N, 6))
    A = np.column_stack([np.zeros(N), 0.01 * Xt[:, 0], 0.01 * Xt[:, 1], -0.01 * Xt[:, 1]])
    st = SO.soft_targets(A, np.ones((N, 4), bool))
    bst, _ = SO.fit(Xt, st["g"], st["G"], np.ones((N, 4), bool), np.full(N, 1 / st["G"].mean()), LG_PARAMS,
                    list("abcdef"), 30)
    fl = SO.compile_multiclass(bst, 6)
    sim = P.simulate_soft(g, Xm, 5, 3, fl, True)
    lg = sim["log"]
    dec = np.flatnonzero(np.isfinite(lg["pred"][:, 0]))
    assert len(dec) > 0
    Xd = np.column_stack([Xm[dec], (lg["side_before"][dec] > 0), (lg["side_before"][dec] < 0), lg["hold_left"][dec],
                          lg["budget_rate"][dec]]).astype(float)
    lib = bst.predict(Xd, raw_score=True)
    used = lg["pred"][dec]
    m = np.isfinite(used)
    assert np.max(np.abs(used[m] - lib[m])) == 0.0
    assert np.array_equal(SO.choose(lib, lg["reason"][dec] == 0), lg["action"][dec])
    assert len(sim["trades"]) <= 5


# ---------------------------------------------------------------- 9. budget clock: cumulative, never reopened
def test_budget_clock_is_cumulative_and_not_reset(tmp_path):
    import time
    from trilevel_v1.students.v2common import Clock
    f = tmp_path / "budget.json"
    c = Clock(f, 0.3, 32, "test")
    c.start()
    time.sleep(0.2)
    c.stop("RUNNING")
    c2 = Clock(f, 0.3, 32, "test")
    assert c2.spent >= 0.2 and c2.remaining() <= 0.1
    c2.start()
    time.sleep(0.15)
    c2.stop("PARTIAL_BUDGET_LIMIT")
    c3 = Clock(f, 0.3, 32, "test")
    assert c3.remaining() < 0 and json.loads(f.read_text())["status"] == "PARTIAL_BUDGET_LIMIT"
    assert len(c3.d["sessions"]) == 2
    with pytest.raises(RuntimeError):
        Clock(f, 10.0, 32, "test")             # a limit is never reopened by a new value


def test_watchdog_kills_a_long_worker_and_the_limit_stays_closed(tmp_path):
    import sys
    from trilevel_v1.students.v2common import Clock, run_budgeted
    f = tmp_path / "budget.json"
    clk = Clock(f, 1.5, 32, "test")
    clk.start()
    with open(tmp_path / "w.log", "w") as lg:
        reason, rc, peak = run_budgeted([sys.executable, "-c", "import time; time.sleep(60)"], None, None, clk, lg,
                                        poll_s=0.2)
    clk.stop("PARTIAL_BUDGET_LIMIT", limit_reason=reason)
    assert reason == "wall_clock" and rc != 0
    assert 1.5 <= clk.spent < 10
    # RAM limit on the whole tree
    f2 = tmp_path / "b2.json"
    c2 = Clock(f2, 60, 0.05, "test")
    c2.start()
    with open(tmp_path / "w2.log", "w") as lg:
        reason2, _, peak2 = run_budgeted([sys.executable, "-c", "import time; x = bytearray(200_000_000); "
                                          "time.sleep(60)"], None, None, c2, lg, poll_s=0.2)
    assert reason2 == "ram" and peak2 > 0.05
    c3 = Clock(f, 1.5, 32, "test")
    assert c3.remaining() <= 0
