"""Target pilot (instruction TRILEVELOPTTRADER_TARGETY_IMITACJA_PILOT_45MIN_20261111.md §14) on tiny fixtures:
reference -> labels / events, the common executor, the imitation metrics, the pairwise objective, the next-event
labels, the forced-KEEP delay cost vs the exhaustive review, the small network, the trajectory optimiser and the
budget / watchdog. Tolerances fixed before running: money |a - b| <= 1e-9 + 1e-12 |b|; gradients relative 1e-6;
actions, indices, statuses and decisions exact."""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pytest

from trilevel_v1 import oracle_action_targets as oat
from trilevel_v1 import oracle_bnb as bb
from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_relaxed as orx
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay
from trilevel_v1.students import tp_exec as EX
from trilevel_v1.students import tp_labels as LB
from trilevel_v1.students import tp_metrics as MT
from trilevel_v1.students import tp_models as TM

from test_mtm_terminal import enum_mtm
from test_oracle_family import best, fixtures, random_market
from test_oracle_v1 import close_enough

MTM = "mtm_v2"


def _ref(g, K, h):
    sol = ob.solve_family(g, K, h)
    return sol, oat.reference_states(g, sol.trades)


# ---------------------------------------------------------------- 1. reference -> position target -> executor
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_executor_reproduces_the_reference_from_its_position_targets(seed):
    rng = np.random.default_rng(seed)
    n_checked = {"reversal": 0, "close": 0, "open_end": 0, "h": 0}
    for _ in range(4):
        m = random_market(rng, 400, gaps=True, funding=True)
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        for K, h in ((6, 1), (10, 1), (4, 30), (None, 15)):
            sol, st = _ref(g, K, h)
            pl = LB.position_labels(st["side"], 0, g.L)
            req = np.full(g.n, EX.REQ_KEEP, np.int8)
            req[pl["rows"]] = pl["side"]
            ex = EX.execute(g, req, K, h)
            tr, rt = ex["trades"], sol.trades
            assert np.array_equal(tr["entry"], rt["entry"]) and np.array_equal(tr["exit"], rt["exit"])
            assert np.array_equal(tr["side"], rt["side"]) and np.array_equal(tr["terminal"], rt["terminal"])
            assert (ex["log"]["outcome"] != EX.O_REFUSED).all()
            # side after the fills of every minute = the reference side; the action is the reference action
            assert np.array_equal(ex["log"]["side_before"][:g.L + 1], st["side"][:g.L + 1])   # rows <= L
            dec = np.arange(g.n) + 1 <= g.L
            assert np.array_equal(ex["log"]["action"][dec], st["ref_action"][dec])
            rep = replay(hz, tr, g.equity0, terminal=MTM)
            assert close_enough(rep.summary["equity_final"], sol.objective)
            # transitions: a reversal is ONE side transition, the open position at the end is not an event
            et, ety = MT.events(st["side"][:g.L + 1], np.arange(g.L + 1))
            n_rev = sum(1 for i in range(1, len(rt)) if rt["entry"][i] == rt["exit"][i - 1])
            n_close = sum(1 for i in range(len(rt)) if not rt["terminal"][i] and
                          (i + 1 == len(rt) or rt["entry"][i + 1] != rt["exit"][i]))
            assert len(et) == len(rt) + n_close              # every opening (incl. reversal) + every pure close
            n_checked["reversal"] += n_rev
            n_checked["close"] += n_close
            n_checked["open_end"] += int(len(rt) > 0 and rt["terminal"][-1])
            n_checked["h"] += int(h > 1 and len(rt) > 0)
    assert all(v > 0 for v in n_checked.values()), n_checked


@pytest.mark.parametrize("seed", [4, 5])
def test_executor_legality_equals_vectorised_legality_and_refuses_without_substitution(seed):
    rng = np.random.default_rng(seed)
    m = random_market(rng, 300, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz, terminal=MTM)
    for K, h, warm in ((5, 20, 30), (40, 1, 0), (3, 60, 10)):
        req = rng.choice(np.array([-9, 0, 1, -1], np.int8), g.n, p=[0.4, 0.2, 0.2, 0.2]).astype(np.int8)
        ex = EX.execute(g, req, K, h, warm_keep=warm)
        lg, tr = ex["log"], ex["trades"]
        st = oat.reference_states(g, tr)
        rs, _ = oat.legality(g, st, K, max(1, h))
        Lp = g.L + 1
        assert np.array_equal(lg["side_before"][:Lp], st["side"][:Lp])
        assert np.array_equal(lg["used_before"][:Lp], st["used"][:Lp])
        assert np.array_equal(lg["reason"], rs)
        assert int(tr["entry"].min()) > warm if len(tr) else True
        out = lg["outcome"]
        ref = out == EX.O_REFUSED
        assert ref.any()
        # a refused request keeps the side (no CLOSE substitute); its reason is the requested action's reason
        for t in np.flatnonzero(ref)[:50]:
            a = {0: EX.CLOSE, 1: EX.TO_LONG, -1: EX.TO_SHORT}[int(req[t])]
            assert lg["action"][t] == EX.KEEP and lg["refused_reason"][t] == rs[t, a] != 0
            if t + 1 < g.n:
                assert st["side"][t + 1] == st["side"][t]
        assert len(tr) <= K and all(int(x["exit"]) - int(x["entry"]) >= max(1, h) for x in tr if not x["terminal"])
        rep = replay(hz, tr, g.equity0, terminal=MTM)
        assert close_enough(rep.summary["equity_final"], ex["cash_final_solver"])
        assert rep.summary["n_entries_refused"] == 0


# ---------------------------------------------------------------- 2. close t -> open t + 1, labels inside calibration
def test_position_label_is_the_side_after_the_next_fill_and_ends_at_L():
    side = np.array([0, 0, 1, 1, 1, -1, -1, 0, 0, 1], np.int8)       # side after the fills at each open
    pl = LB.position_labels(side, warm=1, L=8)
    assert pl["rows"].tolist() == list(range(1, 8))                  # t + 1 <= L
    assert pl["side"].tolist() == side[2:9].tolist()                 # p*_t = side[t + 1]
    assert pl["y"].tolist() == [1, 1, 1, 2, 2, 0, 0]
    # segments of the label: [1,1,1], [2,2], [0,0] -> equal total mass, mean 1
    w = pl["w"]
    assert np.isclose(w.mean(), 1.0) and np.isclose(w[:3].sum(), w[3:5].sum()) and np.isclose(w[3:5].sum(), w[5:].sum())


# ---------------------------------------------------------------- 4. M2 pairwise objective
def test_pairwise_gradient_matches_numeric_and_illegal_classes_do_not_enter():
    rng = np.random.default_rng(7)
    N = 9
    Z = rng.normal(0, 2, (N, 4))
    legal = rng.random((N, 4)) < 0.7
    legal[:, 0] = True
    legal[3] = [True, False, False, False]                           # one legal action: no comparison
    tgt = np.array([rng.choice(np.flatnonzero(legal[i])) for i in range(N)])
    w = rng.uniform(0.2, 2.0, N)
    g, h, loss, ws = TM.pairwise_grad_hess(Z, tgt, legal, w)

    def L(Zx):
        return TM.pairwise_grad_hess(Zx, tgt, legal, w)[2]
    num = np.zeros_like(Z)
    e = 1e-6
    for i in range(N):
        for a in range(4):
            Zp, Zm = Z.copy(), Z.copy()
            Zp[i, a] += e
            Zm[i, a] -= e
            num[i, a] = (L(Zp) - L(Zm)) / (2 * e)
    assert np.allclose(g, num, rtol=1e-6, atol=1e-9)
    assert (g[~legal] == 0).all() and (h[~legal] == 0).all() and (h >= 0).all()
    assert (g[3] == 0).all() and (h[3] == 0).all()
    # direct formula of one row
    i = int(np.flatnonzero(legal.sum(axis=1) >= 3)[0])
    a0 = tgt[i]
    others = [a for a in range(4) if legal[i, a] and a != a0]
    ell = np.mean([np.logaddexp(0.0, Z[i, a] - Z[i, a0]) for a in others])
    li = TM.pairwise_grad_hess(Z[i:i + 1], tgt[i:i + 1], legal[i:i + 1], w[i:i + 1])[2]
    assert np.isclose(li, w[i] * ell)
    # huge differences stay finite (stable softplus / sigmoid)
    Zh = Z * 1e4
    gg, hh, ll, _ = TM.pairwise_grad_hess(Zh, tgt, legal, w)
    assert np.isfinite(gg).all() and np.isfinite(hh).all() and np.isfinite(ll)


def test_m2_policy_is_the_legal_argmax_with_keep_first_ties():
    from trilevel_v1.students import soft as SO
    lt = np.array([[0.0, 1.0, 5.0, 2.0], [1.0, 1.0, 1.0, 1.0], [0.0, 3.0, 3.0, -1.0]])
    legal = np.array([[True, True, False, True], [True, True, True, True], [True, False, True, True]])
    assert SO.choose(lt, legal).tolist() == [3, 0, 2]


def test_action_groups_and_weights():
    ra = np.array([0, 0, 2, 0, 0, 0, 3, 1, 0, 0], np.int8)
    gid = LB.action_groups(ra)
    assert gid[0] == gid[1] and gid[3] == gid[4] == gid[5] and gid[8] == gid[9]
    assert len({gid[1], gid[2], gid[3], gid[6], gid[7], gid[8]}) == 6        # blocks split by real changes
    legal = np.ones((10, 4), bool)
    legal[4, 1:] = False                                                     # one legal action -> excluded
    dec = np.ones(10, bool)
    al = LB.action_labels(ra, legal, dec, warm=0, L=10)
    assert 4 not in al["rows"] and al["single_legal_excluded"] == 1
    w = dict(zip(al["rows"].tolist(), al["w"]))
    assert np.isclose(np.mean(al["w"]), 1.0)
    assert np.isclose(w[3] + w[5], w[2]) and np.isclose(w[0] + w[1], w[6]) and np.isclose(w[8] + w[9], w[7])


# ---------------------------------------------------------------- 5. M3 next event
def test_next_event_classes_bounds_and_censoring():
    n = 200
    ra = np.zeros(n, np.int8)
    for t, a in ((50, 2), (56, 1), (100, 3)):
        ra[t] = a
    side = np.zeros(n, np.int8)
    side[51:57] = 1
    side[101:] = -1
    mins = np.arange(n)
    ne = LB.next_event(ra, side, mins, warm=0, L=n - 1)
    r = dict(zip(ne["rows"].tolist(), ne["time_cls"].tolist()))
    d = dict(zip(ne["rows"].tolist(), ne["d"].tolist()))
    assert r[50] == 0 and d[50] == 0                         # change decided at t -> NOW
    assert r[45] == 1 and r[44] == 2 and r[35] == 2 and r[34] == 3 and r[51] == 1
    assert r[57] == 3 and d[57] == 43                        # 100 - 57 = 43 in (15, 60]
    assert r[39] == 2 and d[39] == 11                        # 50 - 39 = 11 in (5, 15]
    assert r[0] == 3 and d[0] == 50                          # 50 in (15, 60]
    # rows near the end without a full 60-minute horizon are censored (absent), never an event
    assert max(ne["rows"]) == (n - 2) - 60
    assert r[101] == 4                                        # no further change in the observed horizon
    # side of the next event: after the fill (side[t' + 1]); one equal mass per event
    sr = dict(zip(ne["side_rows"].tolist(), ne["side_y"].tolist()))
    assert sr[50] == 1 and sr[52] == 0 and sr[60] == 2
    ev = ne["side_event"]
    for e in np.unique(ev):
        assert np.isclose(ne["w_side"][ev == e].sum(), ne["w_side"][ev == ev[0]].sum())


# ---------------------------------------------------------------- 6. M4 forced KEEP vs the exhaustive review
@pytest.mark.parametrize("seed", [91, 92])
def test_forced_keep_cost_matches_the_exhaustive_review_with_funding_and_budget(seed):
    checked, pos, flat, nonzero = 0, 0, 0, 0
    for mk_ in fixtures(seed, 4, 8, 10):
        hz = horizon(mk_)
        g = ob.prepare(hz, terminal=MTM)
        for K, h in ((2, 1), (3, 1), (2, 2)):
            paths, points, L = enum_mtm(mk_, K, h)
            sol, st = _ref(g, K, h)
            bpath = best(paths)
            rg = orx.rgrid(g, h)
            band = orx.solve_relaxed(rg, K, oat._r_ref(g.n, sol.trades, K), B=K, Bu=K, margin=1, threads=1)
            for t in range(0, L):
                npre = sum(1 for p in points if p <= t)
                pref = tuple(int(ob.state_at(g, sol.trades, p).side) for p in points[:npre])
                cur = int(st["side"][t])
                for d in (1, 2, 3):
                    if t + 1 + d > L:
                        continue
                    blocked = [i for i, p in enumerate(points) if t < p <= t + d]
                    vals = [p[1] for p in paths if p[0][:npre] == pref and all(p[0][i] == cur for i in blocked)]
                    qd = LB.keep_query(st, K, t, d)
                    if d == 1:
                        assert qd == oat._query_of(g, st, np.zeros(g.n), K, t, oat.KEEP)
                    out = bb.run_queries(rg, band, {k: np.array([v]) for k, v in qd.items()})
                    assert out[0, 2] in (bb.OK, bb.GREEDY_FALLBACK)
                    assert close_enough(out[0, 0], max(vals)), (t, d, out[0, 0], max(vals))
                    # never above the optimum; equal to it when the reference itself keeps
                    assert out[0, 0] <= sol.objective * (1 + 1e-12)
                    if LB.reference_free(st["ref_action"], t, d):
                        assert close_enough(out[0, 0], sol.objective)
                    else:
                        nonzero += int(out[0, 0] < sol.objective * (1 - 1e-12))
                    # the forced KEEP keeps the Oracle's budget (no reset): the remaining K is inherited
                    assert qd["r0"] == K - int(st["used"][t])
                    pos += int(cur != 0)
                    flat += int(cur == 0)
                    checked += 1
            assert close_enough(sol.objective, bpath[1])
    assert checked > 50 and pos > 0 and flat > 0 and nonzero > 0


def test_m4_sample_plan_is_frozen_by_time_rules():
    cfg = {"horizons": [5, 15, 60], "bins": 8, "per_bin": 64, "event_quota_per_bin": 32,
           "event_offsets": [0, -5, -15, -60], "seed": 37}
    chg = np.arange(1000, 60000, 400)
    a = LB.m4_sample(chg, warm=500, L=60000, cfg=cfg)
    b = LB.m4_sample(chg, warm=500, L=60000, cfg=cfg)
    assert np.array_equal(a["rows"], b["rows"]) and len(a["rows"]) == 512
    assert a["rows"].min() >= 500 and a["rows"].max() + 1 + 60 <= 60000
    for k in range(8):
        sel = a["bin"] == k
        assert sel.sum() == 64 and (a["group"][sel] == 0).sum() <= 32
    ev = set((chg[:, None] + np.array([0, -5, -15, -60])[None, :]).ravel().tolist())
    assert all(r in ev for r in a["rows"][a["group"] == 0])
    # sparse events: the missing event quota is filled by the time rule
    c = LB.m4_sample(np.array([5000]), warm=500, L=60000, cfg=cfg)
    assert len(c["rows"]) == 512 and (c["group"] == 0).sum() == 4


# ---------------------------------------------------------------- 6b. small network: gradients, lambda = 0
def _toy(rng, N=60, p=5):
    Z = rng.normal(0, 1, (N, p))
    y = rng.integers(0, 3, N)
    w = rng.uniform(0.5, 1.5, N)
    Za = rng.normal(0, 1, (12, p))
    U = rng.normal(0, 1, (12, 3))
    M = rng.random((12, 3)) < 0.8
    M[:, 2] = False                                  # an inactive horizon
    U[~M] = np.nan
    V = rng.uniform(0.5, 2.0, 12)
    return Z, y, w, Za, U, M, V


def test_network_gradients_main_and_auxiliary():
    rng = np.random.default_rng(11)
    Z, y, w, Za, U, M, V = _toy(rng)
    th = TM.mlp_init(Z.shape[1], 4, 3)
    for lam in (0.0, 0.1):
        L0, parts, g = TM.mlp_loss_grad(th, Z, y, w, Za, U, M, V, lam, 1e-4)
        for k in TM.PARAM_KEYS:
            num = np.zeros_like(th[k])
            for idx in np.ndindex(th[k].shape):
                tp = {kk: vv.copy() for kk, vv in th.items()}
                tm = {kk: vv.copy() for kk, vv in th.items()}
                tp[k][idx] += 1e-6
                tm[k][idx] -= 1e-6
                num[idx] = (TM.mlp_loss_grad(tp, Z, y, w, Za, U, M, V, lam, 1e-4)[0] -
                            TM.mlp_loss_grad(tm, Z, y, w, Za, U, M, V, lam, 1e-4)[0]) / 2e-6
            assert np.allclose(g[k], num, rtol=1e-5, atol=1e-9), (lam, k)
        if lam == 0.0:                                   # only the weight decay reaches the unused aux head
            assert np.array_equal(g["Wa"], 1e-4 * th["Wa"]) and (g["ba"] == 0).all()
    # the auxiliary loss changes the shared layer
    _, _, g0 = TM.mlp_loss_grad(th, Z, y, w, Za, U, M, V, 0.0, 1e-4)
    _, _, g1 = TM.mlp_loss_grad(th, Z, y, w, Za, U, M, V, 0.1, 1e-4)
    assert not np.allclose(g0["W1"], g1["W1"])


def test_network_lambda_zero_trains_the_control_identically_and_save_load_keeps_decisions(tmp_path):
    rng = np.random.default_rng(12)
    Z, y, w, Za, U, M, V = _toy(rng, N=300)
    mc = {"hidden": 6, "adam": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}, "clip_global_norm": 5.0,
          "epochs": 2, "batch": 64, "aux_batch": 5, "l2_weights": 1e-4}
    aux = {"Z": Za, "U": U, "M": M, "V": V}
    a, _ = TM.mlp_train(Z, y, w, aux, mc, 0.0, 37)
    b, _ = TM.mlp_train(Z, y, w, None, mc, 0.0, 37)
    c, _ = TM.mlp_train(Z, y, w, aux, mc, 0.1, 37)
    for k in ("W1", "b1", "Wp", "bp"):
        assert np.array_equal(a[k], b[k])
    assert not np.array_equal(a["W1"], c["W1"])
    pre = TM.prep_fit(Z)
    TM.mlp_save(c, pre, tmp_path / "m.npz", {"x": 1})
    c2, pre2 = TM.mlp_load(tmp_path / "m.npz")
    s1 = TM.mlp_forward(c, TM.prep_apply(pre, Z))[1]
    s2 = TM.mlp_forward(c2, TM.prep_apply(pre2, Z))[1]
    assert np.array_equal(s1, s2) and np.array_equal(TM.argmax_first(s1), TM.argmax_first(s2))


# ---------------------------------------------------------------- 7. trajectory optimiser
def test_es_is_deterministic_keeps_the_control_first_and_respects_the_budget():
    p = 3
    target = np.arange(3 * (p + 1), dtype=float) / 10.0

    def fit(th):
        J = float(np.sum((TM.centre(th, p) - TM.centre(target, p)) ** 2))
        return {"J": J, "L_position": J, "extra_tol5": 0, "tol5": {"f1": 0.0}, "events_student": 0}
    es = {"generations": 12, "population": 32, "seed": 37, "sigma_rel": [0.25] * 6 + [0.1] * 6, "elite": 8,
          "max_fitness_runs": 416, "reserve_seconds": 0}
    r1 = TM.es_optimise(np.zeros(3 * (p + 1)), p, fit, es, lambda: 1e9, 0.0)
    r2 = TM.es_optimise(np.zeros(3 * (p + 1)), p, fit, es, lambda: 1e9, 0.0)
    assert r1["runs"] == 1 + 12 * 33 <= 416 and r1["history"][0]["kind"] == "control"
    assert r1["best_idx"] == r2["best_idx"] and np.array_equal(r1["best_theta"], r2["best_theta"])
    assert r1["best_metrics"]["J"] < r1["control_metrics"]["J"]
    assert np.isclose(r1["best_metrics"]["J"], fit(r1["best_theta"])["J"])
    r3 = TM.es_optimise(np.zeros(3 * (p + 1)), p, fit, es, lambda: 100.0, 10.0)      # 33 runs need 330 s
    assert r3["status"] == "BUDGET_STOPPED" and r3["generations"] == 0 and r3["best_idx"] == 0
    # a flat fitness: nothing changes, the control stays the best (ties -> older index)
    r4 = TM.es_optimise(np.zeros(3 * (p + 1)), p, lambda th: {"J": 1.0, "L_position": 1.0, "extra_tol5": 0,
                                                              "tol5": {"f1": 0.0}, "events_student": 0},
                        es, lambda: 1e9, 0.0)
    assert r4["best_idx"] == 0


def test_centre_removes_the_class_component_without_changing_argmax():
    rng = np.random.default_rng(3)
    p = 4
    th = rng.normal(0, 1, 3 * (p + 1))
    c = TM.centre(th, p)
    Z = rng.normal(0, 1, (50, p))
    T, Tc = th.reshape(3, p + 1), c.reshape(3, p + 1)
    s1 = TM.linear_scores(Z, T[:, :p], T[:, p])
    s2 = TM.linear_scores(Z, Tc[:, :p], Tc[:, p])
    assert np.array_equal(TM.argmax_first(s1), TM.argmax_first(s2)) and np.allclose(Tc.sum(axis=0), 0)


# ---------------------------------------------------------------- 8. events and matching
def _brute_max_matching(a, b, tol):
    adj = [[j for j in range(len(b)) if abs(b[j] - a[i]) <= tol] for i in range(len(a))]
    match_b = [-1] * len(b)

    def aug(i, seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if match_b[j] < 0 or aug(match_b[j], seen):
                match_b[j] = i
                return True
        return False
    return sum(aug(i, set()) for i in range(len(a)))


def test_matching_is_one_to_one_and_maximum():
    rng = np.random.default_rng(5)
    for _ in range(300):
        a = np.sort(rng.choice(60, rng.integers(0, 12), replace=False))
        b = np.sort(rng.choice(60, rng.integers(0, 12), replace=False))
        ta = rng.integers(0, 2, len(a))
        tb = rng.integers(0, 2, len(b))
        m, lags = MT.match(a, ta, b, tb, 5)
        exp = sum(_brute_max_matching(a[ta == k], b[tb == k], 5) for k in (0, 1))
        assert m == exp and len(lags) == m and (np.abs(lags) <= 5).all()
    # window collision: one Student event between two reference events is used once
    m, _ = MT.match(np.array([10, 14]), np.array([0, 0]), np.array([12]), np.array([0]), 5)
    assert m == 1
    # nearest-neighbour would fail, maximum matching pairs both
    m, _ = MT.match(np.array([10, 16]), np.array([0, 0]), np.array([12, 20]), np.array([0, 0]), 5)
    assert m == 2


def test_imitation_metrics_definitions():
    mins = np.arange(20)
    ref = np.array([0] * 5 + [1] * 5 + [-1] * 5 + [-1] * 5)
    same = MT.imitation(ref, ref, mins)
    assert same["J"] == 0.0 and same["tol5"]["f1"] == 1.0 and same["events_ref"] == 2
    late = np.array([0] * 7 + [1] * 5 + [-1] * 8)
    m = MT.imitation(ref, late, mins)
    assert m["exact"]["matched"] == 0 and m["tol5"]["matched"] == 2 and m["lag_tol5"]["mean"] == 2.0
    pe = MT.position_error(ref, late)
    assert np.isclose(pe["per_class"]["FLAT"]["error"], 0.0) and np.isclose(pe["per_class"]["LONG"]["error"], 0.4)
    flat = np.zeros(20, int)
    f = MT.imitation(np.zeros(20, int), flat, mins)
    assert f["tol5"]["f1"] == 1.0 and f["J"] == 0.0                 # no events on both sides -> F1 = 1
    g = MT.imitation(ref, flat, mins)
    assert g["tol5"]["f1"] == 0.0 and np.isclose(g["L_position"], (0 + 1 + 1) / 3)
    # an open position at the end adds no event
    h = MT.imitation(ref, ref, mins, r0=0)
    assert h["events_student"] == 2


# ---------------------------------------------------------------- 10. budget, stages, watchdog
def test_stage_watchdog_stops_a_stage_at_its_cap_and_the_clock_persists(tmp_path):
    import subprocess
    from trilevel_v1.students import tp_run as TR
    from trilevel_v1.students import v2common as V
    rd = tmp_path
    clk = V.Clock(rd / "budget.json", 60.0, 32.0, "test")
    src = ("import json, time\njson.dump({'stage': 'm5', 'phase': 'fit'}, open(r'@RD@/inflight.json', 'w'))\n"
           "time.sleep(60)\n").replace("@RD@", str(rd))
    f = tmp_path / "w.py"
    f.write_text(src)
    clk.start()
    proc = subprocess.Popen([sys.executable, str(f)])
    reason, rc, peak, infl = TR.watch(proc, rd, clk, {"run": {"poll_seconds": 0.1}}, {"m5": 1.0}, label="test")
    clk.stop("STOPPED")
    assert reason == "stage_cap" and infl["stage"] == "m5"
    assert clk.d["stage_spent"]["m5"] >= 1.0
    c2 = V.Clock(rd / "budget.json", 60.0, 32.0, "test")
    assert c2.d["stage_spent"]["m5"] == clk.d["stage_spent"]["m5"] and c2.spent >= 1.0


def test_portion_timeout_and_attempt_reserve(tmp_path):
    import subprocess
    from trilevel_v1.students import tp_run as TR
    from trilevel_v1.students import v2common as V
    rd = tmp_path
    clk = V.Clock(rd / "budget.json", 60.0, 32.0, "test")
    src = ("import json, time\njson.dump({'stage': 'm4', 'phase': 'queries', 'portion': 'p00003', 'idx': [1, 2],"
           " 'attempt': 0, 'timeout': 0.5}, open(r'@RD@/inflight.json', 'w'))\ntime.sleep(60)\n").replace("@RD@", str(rd))
    f = tmp_path / "w.py"
    f.write_text(src)
    clk.start()
    proc = subprocess.Popen([sys.executable, str(f)])
    reason, rc, peak, infl = TR.watch(proc, rd, clk, {"run": {"poll_seconds": 0.1}}, {"m4": 600.0}, label="test")
    clk.stop("STOPPED")
    assert reason == "portion_timeout"
    qd = tmp_path / "q"
    qd.mkdir()
    TR.record_killed_portion(qd, infl)
    TR.record_killed_portion(qd, infl)                     # idempotent
    z = np.load(qd / "p00003.npz")
    assert z["idx"].tolist() == [1, 2] and (z["OUT"][:, 2] == TR.A_TIMEOUT).all()
    # first attempts and retries have separate caps
    assert TR.attempt_room(6144, 0, {"max_first_attempts": 6144, "max_retry_attempts": 2048,
                                     "max_attempts_total": 8192}, attempt=0) == 0
    assert TR.attempt_room(6000, 2048, {"max_first_attempts": 6144, "max_retry_attempts": 2048,
                                        "max_attempts_total": 8192}, attempt=1) == 0
    assert TR.attempt_room(6000, 100, {"max_first_attempts": 6144, "max_retry_attempts": 2048,
                                       "max_attempts_total": 8192}, attempt=1) == 1948


def test_finished_clock_is_not_reopened(tmp_path, monkeypatch):
    from trilevel_v1.students import tp_run as TR
    from trilevel_v1.students import v2common as V
    clk = V.Clock(tmp_path / "budget.json", 10.0, 32.0, "test")
    clk.start()
    clk.stop("FINISHED")
    assert TR.clock_closed(V.Clock(tmp_path / "budget.json", 10.0, 32.0, "test"))
    c2 = V.Clock(tmp_path / "b2.json", 0.5, 32.0, "test")
    c2.start()
    import time
    time.sleep(0.6)
    c2.stop("RUNNING")
    assert TR.clock_closed(V.Clock(tmp_path / "b2.json", 0.5, 32.0, "test"))


# ---------------------------------------------------------------- stage functions end to end on synthetic data
class _FakeCtx:
    def __init__(self, cfg, grids, od, plan, threads=2):
        from trilevel_v1.students import common as C
        self.cfg, self._g, self._od, self.plan, self.threads = cfg, grids, od, plan, threads
        self.cfg1 = C.load_config()

    def grids(self):
        return self._g

    def oracle(self, o):
        return self._od


def _synthetic_ctx(tmp_path):
    import copy
    import hashlib
    import math
    import polars as pl
    from trilevel_v1.students import tp_run as TR
    from hlhist.io import atomic_write_json, atomic_write_parquet
    rng = np.random.default_rng(17)
    mc_ = random_market(rng, 2500, gaps=True, funding=True)
    me_ = random_market(rng, 900, gaps=True, funding=True)
    hz_c, hz_e = horizon(mc_), horizon(me_)
    g_c, g_e = ob.prepare(hz_c, terminal=MTM), ob.prepare(hz_e, terminal=MTM)
    K, Ke, h, warm = 12, 6, 1, 200
    sol_c, sol_e = ob.solve_family(g_c, K, h), ob.solve_family(g_e, Ke, h)
    cfg = copy.deepcopy(TR.load_config())
    cfg["run"]["root"] = str(tmp_path / "runs")
    cfg["oracles"] = ["syn"]
    cfg["matrix"] = {"syn": ["M1_POSITION", "M2_ACTION_RANK", "M3_NEXT_EVENT", "M4_DELAY_AUX", "M4_CONTROL",
                             "M5_ROLLOUT", "M5_CONTROL"]}
    cfg["m4_sample"].update({"oracle": "syn", "per_bin": 6, "event_quota_per_bin": 3, "band_layers": K})
    cfg["models"]["M4"].update({"epochs": 1, "batch": 256})
    cfg["models"]["M5"].update({"maxiter": 5})
    cfg["models"]["M5"]["es"].update({"generations": 2, "population": 4, "reserve_seconds": 0})
    for k in ("M1_POSITION", "M2_ACTION_RANK"):
        cfg["models"][k]["num_iterations"] = 3
    cfg["models"]["M3_NEXT_EVENT"]["time"]["num_iterations"] = 3
    cfg["models"]["M3_NEXT_EVENT"]["side"]["num_iterations"] = 3
    cfg["models"]["lgbm_common"]["min_data_in_leaf"] = 20
    st_c, st_e = oat.reference_states(g_c, sol_c.trades), oat.reference_states(g_e, sol_e.trades)
    rs, _ = oat.legality(g_c, st_c, K, h)
    t = np.arange(g_c.n)
    od = type("OD", (), {})()
    od.o, od.K_cal, od.K_eval, od.h_min, od.h_eff = "syn", K, Ke, 0, 1
    od.G_log = math.log(sol_c.objective / g_c.equity0)
    od.mm = {"Xdev": rng.normal(0, 1, (g_c.n, 5)), "Xev": rng.normal(0, 1, (g_e.n, 5)),
             "names": [f"x{i}" for i in range(5)]}
    od.mm["Xdev"][::7, 2] = np.nan
    od.ref_c, od.ref_e, od.st_c, od.st_e = sol_c.trades, sol_e.trades, st_c, st_e
    od.side_e = st_e["side"].astype(np.int8)
    od.tg = {"n": g_c.n, "legal": rs == 0, "decision": (t + 1 <= g_c.L) & (rs[:, 0] == 0) &
             np.r_[g_c.exe[1:], False], "side": st_c["side"].astype(float),
             "hold_left": np.zeros(g_c.n), "left": (K - st_c["used"]).astype(float)}
    od.warm, od.L = warm, g_c.L
    min_c, min_e = np.arange(g_c.n), np.arange(g_e.n)
    od.lab_pos = LB.position_labels(st_c["side"], warm, g_c.L)
    od.lab_act = LB.action_labels(st_c["ref_action"], od.tg["legal"], od.tg["decision"], warm, g_c.L)
    od.lab_ne = LB.next_event(st_c["ref_action"], st_c["side"], min_c, warm, g_c.L)
    rd = TR.run_dir(cfg)
    chg = np.flatnonzero(st_c["ref_action"] != 0)
    smp = LB.m4_sample(chg, warm, g_c.L, cfg["m4_sample"])
    atomic_write_parquet(pl.DataFrame({"order": np.arange(len(smp["rows"])), "row": smp["rows"].astype(np.int64),
                                       "bin": smp["bin"], "group": smp["group"]}), rd / "m4_sample_plan.parquet")
    plan = {"m4_sample": {"rows_sha256": hashlib.sha256(smp["rows"].astype(np.int64).tobytes()).hexdigest(),
                          "change_rows_from_trades": int(len(chg))}}
    (rd / "oracles" / "syn").mkdir(parents=True, exist_ok=True)
    atomic_write_json({"checks": {"ok": True}}, rd / "oracles" / "syn" / "prepare.json")
    return _FakeCtx(cfg, (hz_c, g_c, hz_e, g_e, min_c, min_e), od, plan), sol_c


def test_stage_functions_end_to_end_on_synthetic_data(tmp_path):
    pytest.importorskip("lightgbm")
    import json as js
    import polars as pl
    from trilevel_v1.students import tp_run as TR
    ctx, sol_c = _synthetic_ctx(tmp_path)
    rd = TR.run_dir(ctx.cfg)
    assert TR.st_m123(ctx, TR.SClock("m123:syn", 600, 0), "syn")["status"] == "COMPLETE"
    r4 = TR.st_m4(ctx, TR.SClock("m4", 600, 0))
    assert r4["status"] == "COMPLETE"
    r5 = TR.st_m5(ctx, TR.SClock("m5", 600, 0))
    assert r5["status"] == "COMPLETE"
    for v in ctx.cfg["matrix"]["syn"]:
        r = js.loads((rd / "oracles" / "syn" / v / "result.json").read_text())
        assert r["status"] in ("COMPLETE", "INSUFFICIENT_LABELS"), (v, r.get("status"), r.get("checks"))
        if r["status"] == "COMPLETE":
            assert r["prediction_check"]["ok"] and 0 <= r["metrics"]["J"] <= 1
    # delay labels: every exact value equals G* - Q(KEEP d) computed directly; reference-free values are 0
    lab = pl.read_parquet(rd / "m4" / "delay_labels.parquet")
    summ = js.loads((rd / "m4" / "delay_summary.json").read_text())
    assert summ["values_exact"] == summ["values_planned"] and summ["negative_beyond_tolerance"] == 0
    g_c = ctx.grids()[1]
    rg = orx.rgrid(g_c, 1)
    band = orx.solve_relaxed(rg, 12, oat._r_ref(g_c.n, sol_c.trades, 12), B=12, Bu=12, margin=1, threads=1)
    for rec in lab.head(10).iter_rows(named=True):
        for dd in (5, 15, 60):
            q = LB.keep_query(ctx.oracle("syn").st_c, 12, rec["row"], dd)
            out = bb.run_queries(rg, band, {k: np.array([v]) for k, v in q.items()})
            Dx = ctx.oracle("syn").G_log - (np.log(out[0, 0]) - np.log(g_c.equity0))
            assert abs(max(Dx, 0.0) - rec[f"D_{dd}"]) <= 1e-9 + 1e-12 * abs(Dx), (rec["row"], dd, Dx, rec[f"D_{dd}"])
    es = js.loads((rd / "m5" / "es.json").read_text())
    assert es["checks"]["ok"] and es["fitness_runs"] == 1 + 2 * 5 and es["J_train_best"] <= es["J_train_control"]
    # resume: every variant done -> nothing recomputed
    assert TR.st_m4(ctx, TR.SClock("m4", 600, 0))["status"] == "COMPLETE"
