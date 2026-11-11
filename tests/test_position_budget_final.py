"""Last M1 test (instruction TRILEVELOPTTRADER_OSTATNI_TEST_M1_BUDGET_20261111.md §7) on tiny fixtures: the budget
column (manual example before / after an opening, a reversal and the exhaustion of K; absolute index after the
warm-up), the training matrix (= M1 rows / labels / weights / market columns + one column), and the closed loop of
the model on its own account (budget from its own openings, kernel scores = library raw scores, the logged requests
through the precomputed-request path give the same account, h_min and the open position at the end).
Tolerances fixed before running: scores |a - b| <= 1e-12 + 1e-10 |b|; indices, budgets, trades and decisions exact."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from trilevel_v1 import oracle_action_targets as oat
from trilevel_v1 import oracle_budget as ob
from trilevel_v1.market import horizon
from trilevel_v1.oracle_solver import TRADE_DTYPE
from trilevel_v1.students import pb_final as PB
from trilevel_v1.students import soft as SO
from trilevel_v1.students import tp_exec as EX
from trilevel_v1.students import tp_labels as LB
from trilevel_v1.students import tp_models as TM
from trilevel_v1.students.revalue import check_trades

from test_oracle_family import random_market

MTM = "mtm_v2"


def _grid(seed, n=400):
    rng = np.random.default_rng(seed)
    m = random_market(rng, n, gaps=True, funding=True)
    hz = horizon(m)
    return hz, ob.prepare(hz, terminal=MTM), rng


# ---------------------------------------------------------------- 1. budget column: manual example
def test_budget_rate_manual_example_opening_reversal_exhaustion_and_absolute_index():
    hz, g, _ = _grid(11, 60)
    K = 3
    tr = np.zeros(3, dtype=TRADE_DTYPE)                 # open long at 10, reverse to short at 20, close at 30,
    tr["entry"], tr["exit"] = [10, 20, 40], [20, 30, g.L + 1]   # open again at 40 (the last slot), open at the end
    tr["side"], tr["terminal"] = [1, -1, 1], [False, False, True]
    st = oat.reference_states(g, tr)
    used = st["used"]
    # decision after the close of t sees the fills at opens <= t
    assert used[9] == 0 and used[10] == 1 and used[19] == 1 and used[20] == 2 and used[39] == 2 and used[40] == 3
    n = g.n
    br = PB.budget_rate(K, used, n, np.arange(n))
    assert br[9] == 3 / ((n - 9) / 1440.0)               # before the opening: 3 slots
    assert br[10] == 2 / ((n - 10) / 1440.0)             # after the opening
    assert br[20] == 1 / ((n - 20) / 1440.0)             # a reversal uses one new slot
    assert br[40] == 0.0 and (br[40:] == 0.0).all()      # exhausted: 0, not clipped / renormalised
    assert br[n - 1] == 0.0 and PB.budget_rate(K, 0, n, n) == K / (1.0 / 1440.0)   # floor of the remaining time
    # absolute index after a warm-up: the same value as the full-period row, never re-based on the warm-up end
    warm = 7
    rows = np.arange(warm, g.L)
    assert np.array_equal(PB.budget_rate(K, used[rows], n, rows), br[rows])
    # the wrong variant (row counted from the warm-up end against the full n) would give another value
    assert PB.budget_rate(K, 0, n, warm) == K / ((n - warm) / 1440.0) != PB.budget_rate(K, 0, n, 0)


def test_training_matrix_is_m1_plus_one_column_and_labels_end_before_L():
    hz, g, rng = _grid(12, 300)
    sol = ob.solve_family(g, 6, 1)
    st = oat.reference_states(g, sol.trades)
    warm = 40
    lp = LB.position_labels(st["side"], warm, g.L)
    Xdev = rng.normal(size=(g.n, 5))
    Xdev[rng.random(Xdev.shape) < 0.05] = np.nan
    br = PB.budget_rate(6, st["used"], g.n, np.arange(g.n))[lp["rows"]]
    X = PB.train_matrix(Xdev, lp["rows"], br)
    assert X.shape == (len(lp["rows"]), 6)
    assert np.array_equal(X[:, :5], Xdev[lp["rows"]], equal_nan=True)
    assert np.array_equal(X[:, 5], br)
    assert lp["rows"][0] == warm and lp["rows"][-1] + 1 == g.L     # label = side after the fill at t + 1 <= L
    assert np.array_equal(lp["y"], LB.side_to_class(st["side"][lp["rows"] + 1]))


# ---------------------------------------------------------------- 2. closed loop on the own account
def _model(rng, n_feat, rounds=25):
    import lightgbm as lgb
    N = 3000
    X = rng.normal(size=(N, n_feat + 1))
    X[:, -1] = rng.uniform(0, 20000, N)                  # a budget-rate-like column
    y = np.where(X[:, 0] > 0.4, 1, np.where(X[:, 0] < -0.4, 2, 0))
    y = np.where((X[:, -1] < 3000) & (y != 0) & (X[:, 1] > 0), 0, y)
    p = {"objective": "multiclass", "num_class": 3, "num_leaves": 5, "max_depth": 3, "learning_rate": 0.2,
         "min_data_in_leaf": 20, "deterministic": True, "force_row_wise": True, "verbosity": -1, "seed": 37,
         "num_threads": 1, "max_bin": 63}
    return lgb.train(dict(p, num_iterations=rounds), lgb.Dataset(X, label=y))


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_model_loop_uses_its_own_budget_and_matches_library_and_request_path(seed, tmp_path):
    import lightgbm as lgb
    seen = {"exhausted": 0, "refused_budget": 0, "open_end": 0, "h": 0, "differs_from_ref": 0}
    for it, (K, h, warm) in enumerate(((3, 1, 30), (8, 30, 0), (2, 1, 60), (None, 15, 10))):
        hz, g, rng = _grid(seed * 10 + it, 400)
        Xm = rng.normal(size=(g.n, 4))
        Xm[rng.random(Xm.shape) < 0.03] = np.nan
        bst = _model(rng, 4)
        f = tmp_path / f"m{seed}_{it}.txt"
        bst.save_model(str(f))
        b2 = lgb.Booster(model_file=str(f))
        fl = SO.compile_multiclass(b2, 5, 3)
        sim = EX.execute_model(g, Xm, fl, K, h, warm_keep=warm)
        lg = sim["log"]
        dec = np.flatnonzero(np.isfinite(lg["budget_rate"])) if K is not None else \
            np.flatnonzero(np.isfinite(lg["score"][:, 0]))
        t = np.arange(g.n)
        exp_dec = t[(t >= warm) & (t + 1 <= g.L)]
        assert np.array_equal(dec, exp_dec)               # decisions exactly after the warm-up, t + 1 <= L
        # budget column = the own account (reference_states of the own trades), bitwise
        st = oat.reference_states(g, sim["trades"])
        if K is not None:
            own = PB.budget_rate(K, st["used"], g.n, t)
            assert np.array_equal(own[dec], lg["budget_rate"][dec])
            ref = ob.solve_family(g, K, max(1, h))
            rst = oat.reference_states(g, ref.trades)
            seen["differs_from_ref"] += int((PB.budget_rate(K, rst["used"], g.n, t)[dec] != own[dec]).any())
        assert np.array_equal(st["side"], lg["side_before"])
        # kernel scores = library raw scores; first argmax = the request
        Xd = np.column_stack([Xm[dec], lg["budget_rate"][dec]])
        lib = TM.raw(b2, Xd, 1)
        assert np.all(np.abs(lg["score"][dec] - lib) <= 1e-12 + 1e-10 * np.abs(lib))
        assert np.array_equal(TM.argmax_first(lib), LB.side_to_class(lg["request"][dec]))
        assert (lg["request"][:warm] == EX.REQ_KEEP).all() and (lg["side_before"][:warm + 1] == 0).all()
        # the same executor through the precomputed requests: the same account and log
        ex2 = EX.execute(g, lg["request"], K, h, warm_keep=warm)
        for k in ("entry", "exit", "side", "terminal"):
            assert np.array_equal(ex2["trades"][k], sim["trades"][k])
        for k in ("side_before", "used_before", "cash_before_solver", "reason", "action", "outcome", "refused_reason"):
            assert np.array_equal(ex2["log"][k], lg[k])
        assert check_trades(sim["trades"], K, ob.eff_hold(h))
        tr = sim["trades"]
        if len(tr) and tr["terminal"][-1]:                 # mtm_v2: valued at the end, no forced close fill
            assert tr["exit"][-1] == g.L + 1
            seen["open_end"] += 1
        assert not tr["terminal"][:-1].any()
        if K is not None and len(tr) == K:
            seen["exhausted"] += 1
            after = np.flatnonzero(lg["outcome"] == EX.O_REFUSED)
            seen["refused_budget"] += int((lg["refused_reason"][after] == oat.R_BUDGET).sum())
            last = int(tr["entry"][K - 1])
            assert (lg["budget_rate"][last:g.L] == 0.0).all()
        seen["h"] += int(h > 1 and len(tr) > 1)
    assert seen["exhausted"] > 0 and seen["refused_budget"] > 0 and seen["h"] > 0, seen
    assert seen["differs_from_ref"] > 0, seen


def test_open_position_at_the_end_is_kept_and_valued():
    hz, g, rng = _grid(31, 300)
    import lightgbm as lgb
    N = 500
    X = np.zeros((N, 3))                                   # constant inputs: no split, always LONG
    y = np.ones(N)
    y[:5] = 0
    y[5:10] = 2
    bst = lgb.train({"objective": "multiclass", "num_class": 3, "num_iterations": 3, "verbosity": -1,
                     "min_data_in_leaf": 2, "deterministic": True, "force_row_wise": True, "num_threads": 1},
                    lgb.Dataset(X, label=y))
    fl = SO.compile_multiclass(bst, 3, 3)
    sim = EX.execute_model(g, rng.normal(size=(g.n, 2)), fl, 5, 120, warm_keep=0)
    tr = sim["trades"]
    assert len(tr) == 1 and tr["side"][0] == 1 and tr["terminal"][0] and tr["exit"][0] == g.L + 1


def test_the_loop_never_receives_the_reference():
    params = list(inspect.signature(EX.execute_model).parameters)
    assert params == ["g", "Xm", "fl", "K", "h_min", "warm_keep"]
    src = inspect.getsource(EX._run_core)
    assert "ref" not in src.replace("refused", "").replace("lg_ref", "")


def test_k_exhaustion_day_and_flat_share():
    tr = np.zeros(2, dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"] = [1500, 3000], [2000, 3100], [1, -1]
    side = np.zeros(4000, np.int8)
    side[1500:2000] = 1
    side[3000:3100] = -1
    r = PB.k_exhaustion(tr, side, 2, 60, 4000)
    assert r["exhausted"] and r["day"] == (3000 - 60) / 1440.0
    assert r["flat_share_after"] == 900 / 1000
    assert not PB.k_exhaustion(tr, side, 3, 0, 4000)["exhausted"]
