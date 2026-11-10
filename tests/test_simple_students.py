"""Targeted checks of the simple-Student path (docs/simple_students_contract.md §10): own-account replay (h_min, K,
reversal, terminal, end-of-period masks), KEEP ties, compiled trees == LightGBM, Ridge == normal equations,
save / load, Pareto dominance and degenerate knees. Synthetic market only (fast)."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1 import oracle_budget as ob
from trilevel_v1.market import Market, horizon
from trilevel_v1.oracle_family import _check_fh
from trilevel_v1.replay import replay
from trilevel_v1.students import models as M
from trilevel_v1.students import pareto as PA
from trilevel_v1.students import policy as P

T0 = np.datetime64("2026-08-03T00:00", "ns").astype(np.int64)


def market(n=60, invalid=()):
    rng = np.random.default_rng(1)
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    valid = np.ones(n, bool)
    valid[list(invalid)] = False
    e = np.zeros(0)
    return Market(t_ns=T0 + np.arange(n, dtype=np.int64) * 60_000_000_000, open=px, high=px * 1.001,
                  low=px * 0.999, close=px, valid=valid, volume_btc=np.ones(n), taker_buy_volume_btc=np.ones(n) / 2,
                  trade_count=np.ones(n), settle_ns=np.zeros(0, np.int64), rate=e, ref_px=e,
                  ref_src=np.zeros(0, np.int8), ref_after_gap=np.zeros(0, bool))


def ridge_flat(b, beta=None, p=4):
    fl = M.Flat(M.KIND_RIDGE, np.ones(3, bool), p)
    fl.b = np.array(b, float)
    fl.beta = np.zeros((3, p)) if beta is None else np.array(beta, float)
    return fl


def run(n, fl, K, h, budget=True, invalid=()):
    hz = horizon(market(n, invalid))
    g = ob.prepare(hz)
    sim = P.simulate(g, np.zeros((g.n, 0)), K, h, fl, budget)
    return hz, g, sim


def tl(sim):
    return [(int(t["entry"]), int(t["exit"]), int(t["side"]), bool(t["terminal"])) for t in sim["trades"]]


def test_own_state_hold_budget_and_replay():
    # always prefer TO_LONG when flat, CLOSE (0.5) over TO_SHORT (-1) when long
    hz, g, sim = run(60, ridge_flat([0.5, 1.0, -1.0]), K=3, h=5)
    assert tl(sim) == [(1, 6, 1, False), (7, 12, 1, False), (13, 18, 1, False)]
    assert sim["openings"] == 3
    lg = sim["log"]
    assert lg["reason"][20, P.TO_LONG] == 4                   # budget exhausted after 3 openings
    assert lg["hold_left"][3] == 1 + 5 - 4                   # entry 1, h 5, decision t=3 (fill 4)
    assert lg["reason"][3, P.CLOSE] == 5                     # min_hold
    rep = replay(hz, sim["trades"], g.equity0)
    assert abs(rep.summary["equity_final"] / sim["cash_final_solver"] - 1) < 1e-9
    assert _check_fh(sim["trades"], 3, 5)


def test_reversal_uses_own_side_and_terminal_close():
    # to_long = 1 - 2 is_short, to_short = -1 + 2 is_long, close = -1 (x = [is_long, is_short, hold, brate])
    beta = [[0, 0, 0, 0], [0, -2, 0, 0], [2, 0, 0, 0]]
    hz, g, sim = run(40, ridge_flat([-1.0, 1.0, -1.0], beta), K=2, h=3)
    assert tl(sim) == [(1, 4, 1, False), (4, hz.L + 1, -1, True)]
    assert sim["log"]["side_before"][5] == -1                # own position after the reversal at the open of 4
    rep = replay(hz, sim["trades"], g.equity0)
    assert rep.summary["n_trades"] == 2 and rep.summary["n_terminal"] == 1


def test_teacher_columns_do_not_enter_the_replay():
    # the kernel only takes the market matrix, the model and the grid: two calls with the same inputs are identical
    fl = ridge_flat([0.5, 1.0, -1.0])
    a = run(50, fl, K=4, h=2)[2]
    b = run(50, fl, K=4, h=2)[2]
    assert tl(a) == tl(b)
    import inspect
    params = inspect.signature(P.run_policy).parameters
    assert not any(k.startswith(("state_", "ref_", "q_", "target", "eps")) for k in params)


def test_keep_ties_and_non_positive():
    for b in ([0.0, 0.0, 0.0], [-1e-12, -1.0, -2.0]):
        _, _, sim = run(30, ridge_flat(b), K=5, h=1)
        assert len(sim["trades"]) == 0
        ch = sim["log"]["choice"]
        assert (ch[ch != P.C_BOUNDARY] == P.C_KEEP_NOT_POSITIVE).all()


def test_tie_order_among_actions():
    # flat: TO_LONG and TO_SHORT both 1.0 -> TO_LONG (order CLOSE, TO_LONG, TO_SHORT)
    _, _, sim = run(10, ridge_flat([-1.0, 1.0, 1.0]), K=1, h=1)
    assert tl(sim)[0][2] == 1


def test_end_of_period_no_exit_and_not_executable():
    hz, g, sim = run(20, ridge_flat([0.5, 1.0, -1.0]), K=None, h=6, budget=False, invalid=(9,))
    lg = sim["log"]
    L = hz.L
    for t in range(g.n):
        f = t + 1
        if f > L:
            assert lg["choice"][t] == P.C_BOUNDARY
        elif lg["side_before"][t] == 0 and f + 6 > L + 1 and hz.exe[f]:
            assert lg["reason"][t, P.TO_LONG] == 6           # no legal exit before the end
    assert not hz.exe[9] and not hz.exe[10]                  # invalid minute and the one after it
    assert lg["choice"][8] == P.C_NOT_EXECUTABLE
    assert all(int(t["entry"]) + 6 <= L + 1 for t in sim["trades"])
    assert _check_fh(sim["trades"], None, 6)


def test_f0_flat():
    _, g, sim = run(30, M.Flat(M.KIND_NONE, np.zeros(3, bool), 0), K=0, h=0)
    assert len(sim["trades"]) == 0 and sim["cash_final_solver"] == g.equity0
    assert (sim["log"]["reason"][:-1, 2:] == 4).all()        # budget K = 0


def test_missing_head_is_never_selected():
    fl = ridge_flat([5.0, 5.0, 5.0])
    fl.head_ok = np.array([True, False, True])
    _, _, sim = run(20, fl, K=3, h=1)
    assert all(t["side"] < 0 for t in sim["trades"])         # TO_LONG has no head
    assert np.isnan(sim["log"]["pred"][:, 1]).all()


def test_compiled_trees_equal_lightgbm(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5000, 6))
    X[rng.random(X.shape) < 0.1] = np.nan
    X[:, 5] = np.where(rng.random(5000) < 0.3, 0.0, X[:, 5])
    Y = np.column_stack([np.nansum(X[:, :2], 1), np.where(np.isnan(X[:, 2]), 1.0, X[:, 2]) ** 2, X[:, 3] * 0 + 0.25])
    Y[rng.random(5000) < 0.2, 0] = np.nan
    W = rng.uniform(0.5, 1.0, 5000)
    cfg = {"models": {"lgbm": {"common": {"objective": "regression", "learning_rate": 0.1, "num_iterations": 40,
                                          "min_data_in_leaf": 50, "lambda_l1": 0.0, "lambda_l2": 10.0, "max_bin": 63,
                                          "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
                                          "seed": 37, "derived_seeds": {"data_random_seed": 37},
                                          "deterministic": True, "force_row_wise": True, "verbosity": -1},
                               "lgbm7": {"num_leaves": 7, "max_depth": 3}}}}
    bst, info = M.lgbm_fit(X, Y, W, M.lgbm_params(cfg, "lgbm7", 2), [f"c{i}" for i in range(6)])
    files = M.lgbm_save(bst, tmp_path)
    loaded = M.lgbm_load(tmp_path, files)
    fl = M.compile_trees(loaded, 6)
    assert M.check_tree_compile(bst, fl, X) == 0.0
    assert M.check_tree_compile(loaded, fl, X) == 0.0
    assert info["heads"]["to_short"]["target_const"]


def test_ridge_matches_normal_equations(tmp_path):
    rng = np.random.default_rng(4)
    N, p = 400, 5
    X = rng.normal(size=(N, p))
    X[:, 4] = 3.0                                            # constant column
    X[rng.random((N, p)) < 0.05] = np.nan
    Y = np.column_stack([X[:, 0] * 2 + 1, rng.normal(size=N), np.full(N, np.nan)])
    Y[np.isnan(Y[:, 0]), 0] = 0.3
    W = rng.choice([0.5, 1.0], N)
    fl, info = M.ridge_fit(X, Y, W, 0.01)
    assert not fl.head_ok[2] and info["heads"]["to_short"]["status"] == "NO_TRAINING_TARGETS"
    pre = M.ridge_preprocess(X)
    Z = pre["Z"]
    for h in range(2):
        A = np.column_stack([np.ones(N), Z])
        R = np.diag(np.r_[0.0, np.full(p, 0.01 * N)])
        sol = np.linalg.solve(A.T @ (W[:, None] * A) + R, A.T @ (W * Y[:, h]))
        assert np.allclose(np.r_[fl.b[h], fl.beta[h]], sol, rtol=1e-8, atol=1e-10)
    assert pre["status"][4] == "constant_train" and pre["sd"][4] == 1.0
    M.ridge_save(fl, tmp_path / "r.npz", {"x": 1})
    fl2, meta = M.ridge_load(tmp_path / "r.npz")
    rows = np.arange(N, dtype=np.int64)
    a = M.predict_rows(X, np.zeros((N, 0)), rows, *fl.args())
    b = M.predict_rows(X, np.zeros((N, 0)), rows, *fl2.args())
    assert np.array_equal(a, b, equal_nan=True) and meta == {"x": 1}


def test_pareto_dominance_and_knees():
    ids = ["a", "b", "c", "d", "f0"]
    X = [1.0, 2.0, 3.0, 1.5, 0.0]
    Y = [3.0, 2.5, 0.0, 1.0, 0.0]
    assert PA.front(ids, X, Y) == ["a", "b", "c"]            # d dominated by b, f0 by every point with y >= 0
    k = PA.knee(ids, X, Y)
    assert k["status"] == "knee" and k["knee"] == "b"
    # two distinct points / duplicates / zero range
    assert PA.knee(["p", "q", "r"], [1, 2, 2], [2, 1, 1])["status"].startswith("no_knee_fewer")
    assert PA.knee(["p", "q"], [0, 0], [0, 0])["status"].startswith("no_knee_fewer")
    # collinear front -> no clear knee
    assert PA.knee(["p", "q", "r"], [0, 1, 2], [2, 1, 0])["status"].startswith("no_clear_knee")
    # negative Y stays negative and FLAT (0, 0) dominates a point with x <= 0... and y < 0
    assert PA.front(["s", "f0"], [0.0, 0.0], [-0.1, 0.0]) == ["f0"]
