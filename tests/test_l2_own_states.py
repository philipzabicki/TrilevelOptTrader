"""L2 own-states pilot (instruction TRILEVELOPTTRADER_L2_WLASNE_STANY_30MIN_20261111.md §8, items 1-7) on tiny
fixtures: queries from the Student's own account, values vs the independent exhaustive review and the forward
solver (mtm_v2), the snapshot before the action, the 50 / 50 weights, the watchdog / persistent clock, the
time-range guards and the frozen sample plan. Tolerances fixed before running (as tests/test_oracle_family.py):
money |a - b| <= 1e-9 + 1e-12 |b| USDC; actions, indices and statuses exact."""
from __future__ import annotations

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
from trilevel_v1.students import models as M
from trilevel_v1.students import ownstates as OW
from trilevel_v1.students import v2common as V

from test_mtm_terminal import enum_mtm, fix_term
from test_oracle_family import as_trades, best, exhaustive_q, fixtures
from test_oracle_v1 import close_enough, mk

MTM = "mtm_v2"
ACT2TGT = {oat.KEEP: None, oat.CLOSE: 0, oat.TO_LONG: 1, oat.TO_SHORT: -1}


def _student_paths(m, K, h, rng, k=4):
    """Legal but non-optimal own paths (the Student's trade lists) from the exhaustive enumeration."""
    paths, points, L = enum_mtm(m, K, h)
    b = best(paths)
    others = [p for p in paths if p[0] != b[0] and len(p[2])]
    pick = [others[i] for i in rng.choice(len(others), size=min(k, len(others)), replace=False)] if others else []
    return paths, points, L, pick


def _queries_for(g, trades, K, h, rows=None):
    st = oat.reference_states(g, trades)
    rs, ca = oat.legality(g, st, K, max(1, h))
    if rows is None:
        rows = np.flatnonzero((rs[:, 0] == 0) & (np.arange(g.n) + 1 <= g.L))
    Q = OW.state_queries(g, st, ca, rs, K, rows)
    return st, rs, ca, rows, Q


def _band(g, h, K, trades, Bd, Bu):
    rg = orx.rgrid(g, max(1, h))
    return rg, orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, trades, K), B=Bd, Bu=Bu, margin=1,
                                 threads=1)


# ---------------------------------------------------------------- 1. inherited state, keys, no free Q_ref
def test_query_inherits_student_state_and_key_changes_with_every_field():
    m = mk([100_000, 100_400, 100_100, 100_900, 100_300, 101_200, 100_800, 101_500, 101_000, 101_900])
    hz = horizon(m)
    g = ob.prepare(hz, terminal=MTM)
    K, h = 3, 1
    trades = fix_term(ob._trades([(2, 5, 1, False)]), g.L)       # Student: LONG from fill 2 to fill 5
    st, rs, ca, rows, Q = _queries_for(g, trades, K, h, rows=np.array([3]))
    # state at row 3 = Student's open LONG (entry 2, one opening used), not the Oracle's reference
    assert st["side"][3] == 1 and st["entry"][3] == 2 and st["used"][3] == 1
    acts = Q["action"].tolist()
    assert oat.KEEP in acts and oat.CLOSE in acts and oat.TO_SHORT in acts      # KEEP is queried too (no shortcut)
    i_keep = acts.index(oat.KEEP)
    assert Q["kind"][i_keep] == 2 and Q["j0"][i_keep] == 2 and Q["q0"][i_keep] == st["q"][3]
    assert Q["cb0"][i_keep] == st["cash"][3] and Q["r0"][i_keep] == K - 1
    scope = {"x": 1}
    base = OW.query_keys(Q, scope)
    assert len(set(base)) == len(base)
    for fld, delta in (("cb0", 1.0), ("q0", 1e-5), ("j0", -1), ("r0", 1), ("t0", 1)):
        Q2 = {k: v.copy() for k, v in Q.items()}
        Q2[fld][i_keep] = Q2[fld][i_keep] + delta
        assert OW.query_keys(Q2, scope)[i_keep] != base[i_keep], fld
    assert OW.query_keys(Q, {"x": 2})[i_keep] != base[i_keep]
    # different cash / budget -> different value of the same forced action
    rg, band = _band(g, h, K, trades, K, K)
    v = []
    for cash, r0 in ((st["cash"][3], K - 1), (2 * st["cash"][3], K - 1), (st["cash"][3], 0)):
        q = {k: Q[k][[i_keep]].copy() for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")}
        q["cb0"][0], q["r0"][0] = cash, r0
        if cash != st["cash"][3]:
            q["q0"][0] = ob.qty(g, cash, 0, 2)
        v.append(bb.run_queries(rg, band, q)[0, 0])
    assert len(set(v)) == 3


# ---------------------------------------------------------------- 2. off-reference states vs exhaustive / forward solver
@pytest.mark.parametrize("seed", [71, 72])
@pytest.mark.parametrize("bands", [(None, None), (1, 1)])
def test_own_state_values_match_exhaustive_and_forward_solver(seed, bands):
    rng = np.random.default_rng(seed)
    n_cmp = {"flat": 0, "long": 0, "short": 0}
    for m in fixtures(seed, 4):
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        for K, h in ((2, 1), (3, 2), (1, 1)):
            paths, points, L, pick = _student_paths(m, K, h, rng)
            for seq, final, trs in pick:
                trades = fix_term(as_trades(trs), L)
                st, rs, ca, rows, Q = _queries_for(g, trades, K, h)
                if not len(Q["row"]):
                    continue
                Bd, Bu = (K, K) if bands[0] is None else bands
                rg, band = _band(g, h, K, trades, Bd, Bu)
                OUT = bb.run_queries(rg, band, Q)
                ql, w, qs = OW.query_status(OUT, 1e-9, g.equity0)
                assert (qs == OW.Q_EXACT).all()
                for i in range(len(Q["row"])):
                    t, a = int(Q["row"][i]), int(Q["action"][i])
                    d = ob.state_at(g, trades, t)
                    assert (d.side, d.used) == (int(st["side"][t]), int(st["used"][t]))
                    assert d.cash == st["cash"][t]
                    npre = sum(1 for p in points if p <= t)
                    tgt = d.side if a == oat.KEEP else ACT2TGT[a]
                    q_ex = exhaustive_q(paths, points, npre, seq[:npre], tgt) if (t + 1) in points else \
                        exhaustive_q(paths, points, npre, seq[:npre], None)
                    assert q_ex is not None, (t, a)
                    assert close_enough(OUT[i, 0], q_ex), (seed, K, h, t, oat.ACTIONS[a], OUT[i, 0], q_ex)
                    fw = {r["action"]: r for r in ob.action_values(g, d, K, h)}
                    name = {oat.KEEP: "wait" if d.side == 0 else "hold", oat.CLOSE: "close",
                            oat.TO_LONG: "open_long" if d.side == 0 else "reverse",
                            oat.TO_SHORT: "open_short" if d.side == 0 else "reverse"}[a]
                    assert close_enough(OUT[i, 0], fw[name]["Q"])
                    n_cmp[{0: "flat", 1: "long", -1: "short"}[d.side]] += 1
                # targets = Q_log(a) - Q_log(KEEP); KEEP target 0; illegal -> NaN (never 0)
                A = OW.assemble(len(rows), rs[rows], Q, ql, qs)
                for si, t in enumerate(rows):
                    qk = A["qlog"][si, 0]
                    for b in range(1, 4):
                        if rs[t, b] == 0:
                            assert abs(A["target"][si, b] - (A["qlog"][si, b] - qk)) <= 1e-15
                        else:
                            assert np.isnan(A["target"][si, b])
                    assert A["target"][si, 0] == 0.0
    assert min(n_cmp.values()) > 0, n_cmp


# ---------------------------------------------------------------- 3. snapshot before the action, warm-up, h_min, budget
def _ridge_flat(p, rng):
    fl = M.Flat(M.KIND_RIDGE, np.array([True, True, True]), p)
    fl.beta = rng.normal(0, 1, (3, p))
    fl.beta[:, 3:] = 0.0                         # context columns (budget rate is large on tiny grids) unused
    fl.b = np.array([-0.2, 0.1, 0.1])
    return fl


@pytest.mark.parametrize("seed", [81, 82, 83])
def test_rollout_snapshot_is_before_the_action_and_respects_warmup_hold_budget(seed):
    rng = np.random.default_rng(seed)
    from test_oracle_family import random_market
    m = random_market(rng, 300, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz, terminal=MTM)
    for K, h, warm in ((6, 5, 40), (20, 1, 10), (3, 30, 100)):
        Xm = rng.normal(0, 1, (g.n, 3))
        fl = _ridge_flat(3 + 4, rng)
        ro = OW.rollout(g, Xm, K, h, fl, warm)
        tr = ro["trades"]
        assert len(tr) > 0
        assert int(tr["entry"].min()) > warm                    # no fill at an open <= warm (forced KEEP)
        os_ = OW.own_states(g, ro, K, max(1, h), warm)
        assert os_["check"]["ok"], os_["check"]
        st = os_["st"]
        # the state at row t is before the action taken at t: the side changes only at the next row
        act = ro["log"]["action"]
        for t in np.flatnonzero(act > 0)[:20]:
            if t + 1 < g.n:
                assert st["side"][t] == ro["log"]["side_before"][t]
                assert st["side"][t + 1] != st["side"][t] or act[t] == oat.CLOSE and st["side"][t] == 0
        # one fill per change (no double fill / funding): booking of the own trade list = kernel cash
        rep = replay(hz, tr, g.equity0, terminal=MTM)
        assert close_enough(rep.summary["equity_final"], ro["cash_final_solver"])
        assert len(tr) <= K and ro["openings"] == len(tr)        # a reversal is one opening
        assert all(int(x["exit"]) - int(x["entry"]) >= max(1, h) for x in tr if not x["terminal"])
        # every queried state has the Student's own state; ob.state_at agrees
        for t in rng.choice(np.arange(warm, g.L), 10, replace=False):
            d = ob.state_at(g, tr, int(t))
            assert (d.side, d.used, d.cash) == (int(st["side"][t]), int(st["used"][t]), float(st["cash"][t]))


# ---------------------------------------------------------------- 4. weights 50 / 50, missing targets, N_S = 0
def test_mixture_weights_sum_and_shares():
    rng = np.random.default_rng(4)
    kH = rng.integers(1, 4, 1000)
    kS = rng.integers(1, 4, 37)
    w = OW.mixture_weights(kH, kS)
    assert w["N_H"] == 1000 and w["N_S"] == 37
    assert abs(w["sum_H"] - 500.0) < 1e-9 and abs(w["sum_S"] - 500.0) < 1e-9     # per legal pair: w * k
    assert abs(w["sum_H"] + w["sum_S"] - 1000.0) < 1e-9                         # = baseline sum with 1 / k
    assert np.allclose(w["W_H"], 0.5 / kH) and np.allclose(w["W_S"], 0.5 * (1000 / 37) / kS)
    z = OW.mixture_weights(kH, np.zeros(0, np.int64))
    assert z["status"] == "NO_COMPLETE_OWN_STATES" and z["W_S"] is None
    with pytest.raises(ValueError):
        OW.mixture_weights(kH, np.array([0, 1]))


def test_assemble_never_turns_a_gap_into_zero():
    rs = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.uint8)     # per state: legal actions
    Q = {"state": np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]), "action": np.array([0, 1, 3, 0, 2, 3, 0, 1, 3], np.int8)}
    ql = np.array([1.0, 1.2, 0.9, 2.0, 2.5, np.nan, np.nan, 3.1, 3.0])
    qs = np.array([OW.Q_EXACT] * 5 + [OW.Q_TIMEOUT, OW.Q_PENDING, OW.Q_EXACT, OW.Q_EXACT], np.int8)
    A = OW.assemble(3, rs, Q, ql, qs)
    assert A["complete"].tolist() == [True, False, False]
    assert np.isclose(A["target"][0, 1], 0.2) and np.isclose(A["target"][0, 3], -0.1) and np.isnan(A["target"][0, 2])
    assert np.isclose(A["target"][1, 2], 0.5) and np.isnan(A["target"][1, 3])            # timeout: no target
    assert np.isnan(A["target"][2]).all()                                                # KEEP pending: nothing
    assert A["k"].tolist() == [2, 1, 0]


def test_query_status_codes():
    OUT = np.zeros((6, bb.NOUT))
    OUT[:, 0] = [10.0, 10.0, 10.0, 0.0, 10.0, 10.0]
    OUT[:, 1] = [10.0, 10.5, 10.0, 0.0, 10.0, 10.0]
    OUT[:, 2] = [bb.OK, bb.OK, bb.OVERFLOW_LIVE, bb.OK, OW.A_TIMEOUT, -1]
    ql, w, qs = OW.query_status(OUT, 1e-9, 10.0)
    assert qs.tolist() == [OW.Q_EXACT, OW.Q_INTERVAL, OW.Q_ERROR, OW.Q_INFEASIBLE, OW.Q_TIMEOUT, OW.Q_PENDING]
    assert ql[0] == 0.0 and np.isnan(ql[2]) and np.isnan(ql[4])


# ---------------------------------------------------------------- 5. watchdog, persistent clock, counted attempts
def _watch(tmp_path, worker_src, limit=60.0):
    import subprocess
    rd = tmp_path
    clk = V.Clock(rd / "budget.json", limit, 32.0, "test")
    cfg = {"run": {"poll_seconds": 0.2}}
    f = tmp_path / "w.py"
    f.write_text(worker_src.replace("@RD@", str(rd).replace("\\", "/")))
    clk.start()
    proc = subprocess.Popen([sys.executable, str(f)])
    out = OW.watch(proc, rd, clk, cfg, label="test")
    clk.stop("STOPPED")
    return clk, out


WORKER_HANG = """
import json, time, os
json.dump({"phase": "queries", "oracle": "o", "portion": "p00000", "idx": [3, 4, 5], "attempt": 0,
           "timeout": 1.0, "maxl": 4096, "deadline_spent": 0.0}, open("@RD@/inflight.json", "w"))
time.sleep(60)
"""


def test_watchdog_kills_a_hung_portion_and_the_attempt_is_counted(tmp_path):
    t0 = __import__("time").monotonic()
    clk, (reason, rc, peak, infl) = _watch(tmp_path, WORKER_HANG)
    el = __import__("time").monotonic() - t0
    assert reason == "portion_timeout" and el < 10
    qd = tmp_path / "q"
    qd.mkdir()
    OW.record_killed_portion(qd, infl, OW.A_TIMEOUT)
    z = np.load(qd / "p00000.npz")
    assert z["idx"].tolist() == [3, 4, 5] and (z["OUT"][:, 2] == OW.A_TIMEOUT).all()
    OW.record_killed_portion(qd, infl, OW.A_KILLED)                 # idempotent: never counted twice
    assert (np.load(qd / "p00000.npz")["OUT"][:, 2] == OW.A_TIMEOUT).all()
    # the clock persists: a new instance continues from the spent seconds, a changed limit is refused
    spent = clk.spent
    assert spent > 0.5
    c2 = V.Clock(tmp_path / "budget.json", 60.0, 32.0, "test")
    assert abs(c2.spent - spent) < 1e-9 and c2.remaining() < 60.0
    with pytest.raises(RuntimeError):
        V.Clock(tmp_path / "budget.json", 120.0, 32.0, "test")


WORKER_SLOW = """
import json, time
json.dump({"phase": "refit", "oracle": "o", "deadline_spent": 1e9}, open("@RD@/inflight.json", "w"))
time.sleep(60)
"""


def test_watchdog_stops_at_the_cumulative_limit(tmp_path):
    clk, (reason, rc, peak, infl) = _watch(tmp_path, WORKER_SLOW, limit=1.5)
    assert reason == "wall_clock"
    assert clk.remaining() <= 0.3


WORKER_DEADLINE = """
import json, time
json.dump({"phase": "refit", "oracle": "o", "deadline_spent": 0.5}, open("@RD@/inflight.json", "w"))
time.sleep(60)
"""


def test_watchdog_stops_an_oracle_at_its_deadline(tmp_path):
    clk, (reason, rc, peak, infl) = _watch(tmp_path, WORKER_DEADLINE)
    assert reason == "oracle_deadline"


# ---------------------------------------------------------------- 6. time-range guards
def test_candidates_exclude_warmup_and_boundary_rows():
    n, L, warm = 50, 47, 10
    rs = np.zeros((n, 4), np.uint8)
    rs[20, 1:] = 1                                  # no legal alternative
    rs[21, 0] = 2                                   # KEEP not legal
    c = OW.candidates(rs, warm, L)
    assert c.min() == warm and c.max() == L - 1 and 20 not in c and 21 not in c


def test_teacher_training_rows_refuse_rows_at_or_after_the_holdout():
    from trilevel_v1.students import pilot as PI
    n = 30
    y = np.full((n, 4), np.nan)
    y[:, 0] = 0.0
    y[:, 1] = 0.1
    tg = {"n": n, "y": y, "legal": np.isfinite(y), "exact": np.isfinite(y), "decision": np.ones(n, bool),
          "complete": np.ones(n, bool), "side": np.zeros(n), "hold_left": np.zeros(n), "left": np.ones(n)}
    tr = PI.train_rows(tg, 5, 30, True)
    assert tr["rows"].min() == 5                    # warm-up rows have zero share of the training
    with pytest.raises(RuntimeError):
        PI.train_rows(tg, 5, 20, True)              # a row at / after the holdout start index


# ---------------------------------------------------------------- frozen sample plan
def test_sample_plan_quotas_duplicates_order_and_determinism():
    rng = np.random.default_rng(9)
    N = 20_000
    cand = np.sort(rng.choice(np.arange(43_200, 700_000), N, replace=False))
    side = rng.choice([0, 1, -1], N, p=[0.5, 0.3, 0.2])
    age = np.where(side != 0, rng.integers(1, 5000, N), 0)
    scfg = {"max_states": 1000, "uniform_time": 500, "open_long": 250, "open_short": 250, "age_bins": 4,
            "time_bins": 4}
    a = OW.sample_plan(cand, side, age, scfg, 37 + 5)
    b = OW.sample_plan(cand, side, age, scfg, 37 + 5)
    assert np.array_equal(a["pos"], b["pos"]) and np.array_equal(a["group"], b["group"])
    assert len(a["pos"]) == 1000 == len(set(a["pos"].tolist()))
    gc = np.bincount(a["group"], minlength=5)
    assert gc[0] == 500 and gc[1] == 250 and gc[2] == 250 and gc[3] == 0
    assert (side[a["pos"][a["group"] == 1]] == 1).all() and (side[a["pos"][a["group"] == 2]] == -1).all()
    # all 16 strata of each side are used; the first 32 states mix the groups and span the time axis
    assert len(set(a["strata"][a["group"] == 1].tolist())) == 16
    first = a["pos"][:32]
    assert set(a["group"][:32].tolist()) == {0, 1, 2}
    assert cand[first].max() - cand[first].min() > 0.8 * (cand[-1] - cand[0])
    # few SHORT states: the free places are filled from the uniform rule, never above 1000
    s2 = np.where((side == -1) & (np.cumsum(side == -1) > 100), 0, side)
    c = OW.sample_plan(cand, s2, np.where(s2 != 0, age, 0), scfg, 1)
    gcc = np.bincount(c["group"], minlength=5)
    short_in_uniform = int((s2[c["pos"][c["group"] == 0]] == -1).sum())
    assert gcc[2] + short_in_uniform == 100                      # duplicates of the uniform group skipped
    assert gcc[3] == 1000 - 500 - 250 - gcc[2] and len(c["pos"]) == 1000
    # fewer candidates than the plan: all of them
    d = OW.sample_plan(cand[:600], side[:600], age[:600], scfg, 1)
    assert len(d["pos"]) == 600 and (d["group"] == 4).all()


def test_vdc_order_is_a_permutation():
    for m in (1, 2, 3, 7, 16, 33, 500):
        o = OW._vdc_order(m)
        assert sorted(o.tolist()) == list(range(m))


# ---------------------------------------------------------------- non-binding budget -> unlimited search (exact)
@pytest.mark.parametrize("seed", [91, 92])
def test_unlimited_dispatch_equals_budgeted_value_when_the_budget_cannot_bind(seed):
    rng = np.random.default_rng(seed)
    n_disp = 0
    for m in fixtures(seed, 4):
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        for K, h in ((4, 1), (3, 2), (2, 3)):
            paths, points, L, pick = _student_paths(m, K, h, rng)
            rgu = orx.rgrid(g, max(1, h))
            band_u = orx.solve_relaxed(rgu, None, threads=1)
            for seq, final, trs in pick:
                trades = fix_term(as_trades(trs), L)
                st, rs, ca, rows, Q = _queries_for(g, trades, K, h)
                if not len(Q["row"]):
                    continue
                nmax = OW.max_openings(Q["kind"], Q["j0"], Q["t0"], g.L, max(1, h))
                sel = np.flatnonzero(Q["r0"] >= nmax)
                if not len(sel):
                    continue
                sub = {k: Q[k][sel].copy() for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")}
                rg, band = _band(g, h, K, trades, K, K)
                out_k = bb.run_queries(rg, band, sub)
                sub["r0"][:] = 0
                out_u = bb.run_queries(rgu, band_u, sub)
                for jj, i in enumerate(sel):
                    t, a = int(Q["row"][i]), int(Q["action"][i])
                    d = ob.state_at(g, trades, t)
                    npre = sum(1 for p in points if p <= t)
                    tgt = d.side if a == oat.KEEP else ACT2TGT[a]
                    q_ex = exhaustive_q(paths, points, npre, seq[:npre], tgt if (t + 1) in points else None)
                    assert close_enough(out_u[jj, 0], q_ex), (seed, K, h, t, a, out_u[jj, 0], q_ex)
                    assert close_enough(out_k[jj, 0], out_u[jj, 0])
                    n_disp += 1
    assert n_disp > 10


def test_max_openings_bound_is_tight_for_a_greedy_schedule():
    L = 100
    for h in (1, 3, 7, 120):
        for t0 in (0, 5, 50, 99, 100, 101):
            for j0 in (0, 3, 60):
                for kind in (0, 1, 2):
                    a = {0: t0, 1: j0, 2: max(t0, j0 + h)}[kind]
                    sched = list(range(a, L + 1, h)) if a <= L else []
                    nm = OW.max_openings(np.array([kind]), np.array([j0]), np.array([t0]), L, h)[0]
                    assert nm == len(sched)
