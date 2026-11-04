"""Oracle family (K, h_min, epsilon): budget solver and action values vs the independent exhaustive reference,
shared replay, global epsilon rule (docs/oracle_family_contract.md §8).

Tolerances fixed before running (as tests/test_oracle_v1.py): money |a-b| <= 1e-9 + 1e-12*|b| USDC between
the three implementations; actions, times and q exact. Epsilon decisions use the solver values exactly; the
arithmetic tolerance is a separate, reported quantity."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_exhaustive as ex
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay

from test_oracle_v1 import NS_MIN, NS_MS, T_2025, _fee_json, close_enough, mk

TARGET = {"wait": 0, "open_long": 1, "open_short": -1}


def enum(m, K, h):
    settle = list(zip(m.settle_ns.tolist(), m.rate.tolist(), m.ref_px.tolist()))
    return ex.enumerate_paths(m.t_ns.tolist(), m.open.tolist(), m.close.tolist(), m.valid.tolist(), settle,
                              lambda ts: _fee_json(ts)[0], lambda ts: _fee_json(ts)[1], min_hold=max(1, h),
                              max_trades=K)


def best(paths):
    return max(paths, key=lambda p: (p[1], -len(p[2])))


def as_trades(tr):
    return ob._trades([(j, e, s, False) for (j, e, s, unit, q) in tr])


def fix_terminal(trades, L):
    t = trades.copy()
    t["terminal"] = t["exit"] == L + 1
    return t


def random_market(rng, n, gaps=True, funding=True):
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    cl = px * np.exp(rng.normal(0, 0.002, n))
    valid = (rng.random(n) > 0.12) if gaps else np.ones(n, bool)
    valid[0] = True
    settle = []
    if funding:
        for i in range(1, n):
            if rng.random() < 0.2:
                settle.append((T_2025 + i * NS_MIN + int(rng.integers(0, 900)) * NS_MS, float(rng.normal(0, 3e-4)),
                               float(px[i - 1])))
    return mk(px, cl, valid, settle=settle)


def fixtures(seed, count, nmin=6, nmax=10):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        m = random_market(rng, int(rng.integers(nmin, nmax + 1)))
        hz = horizon(m)
        if 3 <= hz.exe.sum() <= 8:
            out.append(m)
    return out


# ---------------------------------------------------------------- optimum vs exhaustive, monotonicity
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_budget_optimum_matches_exhaustive_and_is_monotone(seed):
    for m in fixtures(seed, 6):
        hz = horizon(m)
        g = ob.prepare(hz)
        table = {}
        for h in (0, 1, 2, 3):
            for K in (0, 1, 2, 3, None):
                paths, points, L = enum(m, K, h)
                b = best(paths)
                s = ob.solve_family(g, K, h)
                assert close_enough(s.objective, b[1]), (K, h, s.objective, b[1], s.trades, b[2])
                assert K is None or s.n_trades <= K
                assert all(int(t["exit"]) - int(t["entry"]) >= max(1, h) for t in s.trades)
                r = replay(hz, s.trades)
                assert close_enough(r.summary["equity_final"], s.objective)
                if s.n_trades:
                    assert np.array_equal(np.abs(r.trades["qty"].to_numpy()), s.detail["qty"])
                table[(K, h)] = s.objective
        for h in (0, 1, 2, 3):          # K up at fixed h: never worse; h_min 0 == 1
            vals = [table[(K, h)] for K in (0, 1, 2, 3, None)]
            assert all(a <= b for a, b in zip(vals, vals[1:]))
        for K in (0, 1, 2, 3, None):    # h up at fixed K: never better
            assert table[(K, 0)] == table[(K, 1)]
            vals = [table[(K, h)] for h in (1, 2, 3)]
            assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_f0_is_flat_and_reversal_uses_one_slot():
    m = mk([100_000, 100_000, 102_000, 104_000, 102_000, 100_000, 100_000])
    hz = horizon(m)
    g = ob.prepare(hz)
    s0 = ob.solve_family(g, 0, 0)
    assert s0.n_trades == 0 and s0.objective == 10_000.0 and s0.status == "TRIVIAL_FLAT"
    su = ob.solve_family(g, None, 0)
    assert [int(t["side"]) for t in su.trades] == [1, -1]
    assert int(su.trades[0]["exit"]) == int(su.trades[1]["entry"])          # a reversal
    s2 = ob.solve_family(g, 2, 0)
    assert s2.objective == su.objective and s2.n_trades == 2                 # close + one opening = 2 slots total
    s1 = ob.solve_family(g, 1, 0)
    assert s1.n_trades == 1 and s1.objective < su.objective
    r = replay(hz, s2.trades)
    assert r.summary["n_fills"] == 4 and (r.ledger["fee_amount"] > 0).all()  # both fees of the reversal


def test_budget_is_not_a_truncation_of_the_unlimited_path():
    """K=1 optimum: one long over the whole rise, not the best single trade of the unlimited path."""
    o = [100_000, 100_000, 101_000, 100_600, 102_000, 101_600, 103_000, 103_000]
    m = mk(o)
    g = ob.prepare(horizon(m))
    su = ob.solve_family(g, None, 1)
    s1 = ob.solve_family(g, 1, 1)
    assert su.n_trades > 1
    unl_trades = {(int(t["entry"]), int(t["exit"])) for t in su.trades}
    assert (int(s1.trades[0]["entry"]), int(s1.trades[0]["exit"])) not in unl_trades


def test_hmin_is_real_time_through_gaps_and_at_the_end():
    v = [True, True, True, False, False, True, True, True, True]
    o = [100_000, 100_000, 101_000, 102_000, 103_000, 104_000, 104_500, 105_000, 105_000]
    m = mk(o, valid=v)
    hz = horizon(m)
    g = ob.prepare(hz)
    for h in (2, 4, 6):
        paths, points, L = enum(m, None, h)
        b = best(paths)
        s = ob.solve_family(g, None, h)
        assert close_enough(s.objective, b[1])
        for t in s.trades:
            assert hz.time_of_exit(int(t["exit"])) - int(hz.m.t_ns[int(t["entry"])]) >= h * NS_MIN
    # an opening that cannot be held h minutes before the end is illegal (no shortened terminal hold)
    L = hz.L
    d = ob.Decision(t=L - 2, side=0, cash=10_000.0, q=0.0, entry=-1, used=0)
    rows = {r["action"]: r for r in ob.legal_actions(g, d, None, 3)}
    assert not rows["open_long"]["legal"] and rows["open_long"]["reason"] == "no_legal_exit_before_end"
    rows = {r["action"]: r for r in ob.legal_actions(g, d, None, 2)}
    assert rows["open_long"]["legal"]


def test_costs_funding_and_illegal_fills_in_budget_mode():
    from test_oracle_v1 import T_FEECHANGE
    t0 = T_2025
    m = mk([100_000.0, 100_000, 100_400, 100_000, 99_600, 99_600, 100_000, 100_000],
           settle=[(t0 + 4 * NS_MIN + 38 * NS_MS, 0.002, 100_000.0)])
    hz = horizon(m)
    assert not hz.exe[4]
    g = ob.prepare(hz)
    for K in (1, 2, None):
        paths, *_ = enum(m, K, 1)
        s = ob.solve_family(g, K, 1)
        assert close_enough(s.objective, best(paths)[1])
        assert all(hz.exe[int(t["entry"])] for t in s.trades)
    m2 = mk(np.linspace(100_000, 101_300, 14), t0=T_FEECHANGE)      # fee-uncertain window: no fills there
    hz2 = horizon(m2)
    g2 = ob.prepare(hz2)
    for K in (1, 2):
        paths, *_ = enum(m2, K, 1)
        s = ob.solve_family(g2, K, 1)
        assert close_enough(s.objective, best(paths)[1])
        assert all(hz2.exe[int(t["entry"])] for t in s.trades)


# ---------------------------------------------------------------- action values Q vs forced exhaustive
def exhaustive_q(paths, points, prefix_len, prefix, target):
    vals = [p[1] for p in paths if p[0][:prefix_len] == prefix and (target is None or p[0][prefix_len] == target)]
    return max(vals) if vals else None


@pytest.mark.parametrize("seed", [21, 22])
def test_action_values_match_forced_exhaustive(seed):
    rng = np.random.default_rng(seed)
    checked = {"flat": 0, "long": 0, "short": 0, "illegal": 0, "off_ref": 0}
    for m in fixtures(seed, 5):
        hz = horizon(m)
        g = ob.prepare(hz)
        for K, h in ((None, 1), (2, 1), (1, 2), (3, 2)):
            paths, points, L = enum(m, K, h)
            bpath = best(paths)
            sample = [bpath] + [paths[i] for i in rng.choice(len(paths), size=min(6, len(paths)), replace=False)]
            for seq, final, trs in sample:
                trades = fix_terminal(as_trades(trs), L)
                for t in range(0, L):
                    d = ob.state_at(g, trades, t)
                    npre = sum(1 for p in points if p <= t)
                    prefix = seq[:npre]
                    rows = ob.action_values(g, d, K, h)
                    for r in rows:
                        a = r["action"]
                        if (t + 1) in points:
                            cur = d.side
                            tgt = {"wait": 0, "open_long": 1, "open_short": -1, "hold": cur, "close": 0,
                                   "reverse": -cur}[a]
                            q = exhaustive_q(paths, points, npre, prefix, tgt)
                        else:
                            q = exhaustive_q(paths, points, npre, prefix, None) if a in ("wait", "hold") else None
                        if q is None:
                            assert not r["legal"] or not np.isfinite(r["Q"]), (t, a, r)
                            checked["illegal"] += 1
                            continue
                        assert r["legal"], (t, a, r["reason"], q)
                        assert close_enough(r["Q"], q), (t, a, r["Q"], q, d)
                        # the witness path (prefix + action + continuation) replays to Q in the shared accounting
                        fp = ob.full_path(trades, d, r, L)
                        rr = replay(hz, fp)
                        assert close_enough(rr.summary["equity_final"], r["Q"])
                        assert K is None or len(fp) <= K
                        checked[{0: "flat", 1: "long", -1: "short"}[d.side]] += 1
                        checked["off_ref"] += seq != bpath[0]
                    # forcing is real: Q of the path's own action is the best value, alternatives differ
    assert min(checked.values()) > 0, checked


def test_forced_action_is_real_and_bellman_consistent():
    """On the optimal path, Q(own action) = E_star at every decision (resume from a mid-path state keeps the
    budget and the position); a different forced action generally gives a different value."""
    rng = np.random.default_rng(5)
    m = random_market(rng, 400, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    from trilevel_v1.oracle_family import path_action
    for K, h in ((None, 1), (6, 3), (3, 10)):
        s = ob.solve_family(g, K, h)
        differs = 0
        for t in list(range(5, hz.L, 37)):
            d = ob.state_at(g, s.trades, t)
            rows = {r["action"]: r for r in ob.action_values(g, d, K, h)}
            own = rows[path_action(s.trades, d)]
            assert close_enough(own["Q"], s.objective), (K, h, t, own["Q"], s.objective)
            differs += sum(1 for r in rows.values() if r["legal"] and r["Q"] != own["Q"])
        assert differs > 0


# ---------------------------------------------------------------- epsilon
def test_epsilon_sets_monotone_and_estar_unchanged():
    for m in fixtures(31, 4):
        hz = horizon(m)
        g = ob.prepare(hz)
        for K, h in ((None, 1), (1, 1), (2, 2)):
            paths, points, L = enum(m, K, h)
            e_star = ob.solve_family(g, K, h).objective
            assert close_enough(e_star, best(paths)[1])
            sizes = []
            for eps in (0.0, 0.001, 0.01, 0.05, 0.2):
                # E_star is the same object for every epsilon: epsilon only defines the admissible set
                e_min = (1 - eps) * e_star
                adm = {p[0] for p in paths if p[1] >= e_min * (1 - 1e-12)}
                sizes.append(adm)
                assert ob.solve_family(g, K, h).objective == e_star
            for a, b in zip(sizes, sizes[1:]):
                assert a <= b


def test_epsilon_zero_admits_exact_ties():
    # flat candles at minutes 1 and 2: opening long at 1 or at 2 gives the identical final equity
    o = [100_000.0, 100_000.0, 100_000.0, 101_500.0, 101_500.0]
    m = mk(o, closes=o)
    hz = horizon(m)
    g = ob.prepare(hz)
    s = ob.solve_family(g, None, 1)
    d = ob.state_at(g, ob._trades([]), 0)                      # decision after the close of 0: fill at 1
    rows = {r["action"]: r for r in ob.action_values(g, d, None, 1)}
    assert rows["open_long"]["Q"] == s.objective and rows["wait"]["Q"] == s.objective   # exact tie
    assert ob.global_admissible(rows["wait"]["Q"], (1 - 0.0) * s.objective)
    paths, *_ = enum(m, None, 1)
    assert sum(1 for p in paths if p[1] == s.objective) >= 2


def test_local_tolerance_can_break_the_global_epsilon_and_the_global_rule_detects_it():
    """Two deviations, each within epsilon of the best value AT ITS OWN state, together lose more than epsilon
    of E_star; the global test Q >= E_min (E_min fixed from E_star) refuses the second one."""
    found = 0
    for seed in range(40, 52):
        rng = np.random.default_rng(seed)
        m = random_market(rng, 60, gaps=False, funding=False)
        hz = horizon(m)
        g = ob.prepare(hz)
        K, h = None, 1
        s = ob.solve_family(g, K, h)
        e_star = s.objective
        for eps in (0.002, 0.005, 0.01):
            e_min = (1 - eps) * e_star
            from trilevel_v1.oracle_family import path_action
            for t1 in range(2, hz.L - 20, 7):
                d1 = ob.state_at(g, s.trades, t1)
                rows1 = ob.action_values(g, d1, K, h)
                pa = path_action(s.trades, d1)
                for r1 in rows1:
                    if not r1["legal"] or r1["action"] == pa:
                        continue
                    loss1 = 1 - r1["Q"] / e_star
                    if not (eps / 2 < loss1 <= eps):
                        continue
                    p1 = ob.full_path(s.trades, d1, r1, hz.L)
                    for t2 in range(t1 + 2, hz.L - 1, 3):
                        d2 = ob.state_at(g, p1, t2)
                        rows2 = ob.action_values(g, d2, K, h)
                        qmax = max(x["Q"] for x in rows2 if x["legal"])
                        for r2 in rows2:
                            if r2["legal"] and r2["Q"] >= (1 - eps) * qmax and r2["Q"] < e_min:
                                assert not ob.global_admissible(r2["Q"], e_min)
                                fp = ob.full_path(p1, d2, r2, hz.L)
                                fin = replay(hz, fp).summary["equity_final"]
                                assert fin < e_min and close_enough(fin, r2["Q"])
                                found += 1
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
        if found:
            break
    assert found


# ---------------------------------------------------------------- determinism, threads, checkpoints, large numbers
def test_threads_segments_and_spill_identical(tmp_path):
    rng = np.random.default_rng(77)
    m = random_market(rng, 3000, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    for K, h in ((7, 1), (40, 5), (25, 30)):
        a = ob.solve_family(g, K, h)
        for kw in ({"threads": 3}, {"threads": 4, "seg_mb": 0.0}, {"threads": 2, "ckpt_ram_mb": 0.01,
                                                                   "spill_dir": tmp_path}):
            b = ob.solve_family(g, K, h, **kw)
            assert np.array_equal(a.trades, b.trades) and a.objective == b.objective
        assert ob.solve_family(g, K, h).objective == a.objective           # rerun
        assert not list(tmp_path.glob("*.npy"))                             # spilled checkpoints removed
        # resume from a mid-path state (budget and position carried) reproduces the optimum
        t = int(a.trades[len(a.trades) // 2]["entry"]) + 1
        d = ob.state_at(g, a.trades, t)
        from trilevel_v1.oracle_family import path_action
        own = next(r for r in ob.action_values(g, d, K, h) if r["action"] == path_action(a.trades, d))
        assert own["Q"] == a.objective or close_enough(own["Q"], a.objective)


def test_huge_equity_budget_mode_keeps_trading():
    m = mk([100_000, 100_000, 103_000, 100_000, 103_000, 100_000, 103_000])
    g = ob.prepare(horizon(m), equity0=3e21)
    s = ob.solve_family(g, 4, 1)
    assert s.n_trades == 4 and s.objective > 3e21
