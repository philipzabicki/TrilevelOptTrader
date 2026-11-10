"""terminal_semantics mtm_v2 (docs/simple_students_v2_contract.md §2): the period end is a valuation, not a fill.

Checks of the instruction TRILEVELOPTTRADER_STUDENCI_V2_MTM_PILOT_20261110.md §7 (items 1-3, 7) on tiny fixtures:
replay booking of an open position at the end, legality of openings that cannot finish h_min before the end, the
budget solver / relaxed bounds / batch search vs the independent exhaustive reference with the mtm terminal, and
action values from arbitrary own account states. Tolerances fixed before running (as tests/test_oracle_family.py):
money |a - b| <= 1e-9 + 1e-12 |b| USDC."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1 import oracle_action_targets as oat
from trilevel_v1 import oracle_bnb as bb
from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_exhaustive as ex
from trilevel_v1 import oracle_relaxed as orx
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay

from test_oracle_family import as_trades, best, exhaustive_q, fixtures
from test_oracle_v1 import NS_MIN, T_2025, _fee_json, close_enough, mk

MTM = "mtm_v2"


def enum_mtm(m, K, h, terminal="mtm"):
    settle = list(zip(m.settle_ns.tolist(), m.rate.tolist(), m.ref_px.tolist()))
    return ex.enumerate_paths(m.t_ns.tolist(), m.open.tolist(), m.close.tolist(), m.valid.tolist(), settle,
                              lambda ts: _fee_json(ts)[0], lambda ts: _fee_json(ts)[1], min_hold=max(1, h),
                              max_trades=K, terminal=terminal)


def fix_term(trades, L):
    t = trades.copy()
    t["terminal"] = t["exit"] == L + 1
    return t


# ---------------------------------------------------------------- 1. replay: open position at the end
@pytest.mark.parametrize("side", [1, -1])
def test_open_position_at_end_is_marked_without_fill_or_fee(side):
    px = [100_000, 100_500, 101_000, 99_000, 102_000, 103_000]
    settle = [(T_2025 + 2 * NS_MIN + 5_000_000, 1e-4, 100_900.0)]
    m = mk(px, settle=settle)
    hz = horizon(m)
    L = hz.L
    tr = ob._trades([(1, L + 1, side, True)])
    old = replay(hz, tr)
    new = replay(hz, tr, terminal=MTM)
    S = new.summary
    # no terminal fill, no exit fee; one entry fill, the funding event kept
    fills = new.ledger.filter(new.ledger["event_type"] != "funding")
    assert fills["event_type"].to_list() == ["fill_entry"]
    assert S["n_closes"] == 0 and S["n_openings"] == 1 and S["open_at_end"] and S["n_terminal_fills"] == 0
    op = new.open_position
    q, pe = op["qty"], op["entry_px"]
    assert op["mark_px"] == m.close[L] and op["mark_idx"] == L
    assert close_enough(op["unrealized"], q * (m.close[L] - pe))
    assert close_enough(S["equity_final"], op["cash_at_mark"] + op["unrealized"])
    # equity = cash + value of the position; fees = entry fee only; funding the same as the old booking
    assert close_enough(S["fees"], op["entry_fee"])
    assert close_enough(S["funding"], old.summary["funding"])
    assert abs(S["accounting_residual"]) <= 1e-9 and abs(S["path_vs_ledger_final"]) <= 1e-9
    assert close_enough(S["unrealized_price_pnl"], op["unrealized"]) and S["realized_price_pnl"] == 0.0
    # the saved fictitious exit fee is exactly the old exit fee (same q, same entry, same funding)
    old_exit_fee = float(old.trades["exit_fee"][0])
    assert close_enough(S["equity_final"] - old.summary["equity_final"], old_exit_fee)
    row = new.trades.row(0, named=True)
    assert row["status"] == "open_at_end" and row["exit_idx"] is None and row["exit_time_ns"] is None
    assert row["exit_fee"] is None and row["realized"] is None
    # path: position held through minute L, equity at L = final
    assert new.path["qty"][L] == q and close_enough(new.path["equity"][L], S["equity_final"])


def test_real_close_pays_the_normal_fee_and_no_double_pnl():
    px = [100_000, 100_500, 101_000, 99_000, 102_000, 103_000, 103_500]
    m = mk(px)
    hz = horizon(m)
    L = hz.L
    tr = ob._trades([(1, 3, 1, False), (3, L + 1, -1, True)])     # long, reversal at 3, short open at the end
    a = replay(hz, tr)
    b = replay(hz, tr, terminal=MTM)
    # the real exit / reversal fills are identical in both semantics
    ea = a.ledger.filter(a.ledger["event_type"].is_in(["fill_entry", "fill_reverse_close", "fill_reverse_open"]))
    eb = b.ledger.filter(b.ledger["event_type"].is_in(["fill_entry", "fill_reverse_close", "fill_reverse_open"]))
    assert ea["fee_amount"].to_list() == eb["fee_amount"].to_list()
    assert b.summary["n_closes"] == 1 and b.summary["n_openings"] == 2 and b.summary["open_at_end"]
    S = b.summary
    assert close_enough(S["equity_final"], 10_000 + S["realized_price_pnl"] + S["unrealized_price_pnl"] - S["fees"]
                        + S["funding"])
    assert abs(S["accounting_residual"]) <= 1e-9


# ---------------------------------------------------------------- 2. legality: unfinished h_min at the end
def test_opening_with_unfinished_hold_at_the_end_is_legal_only_in_mtm():
    m = mk([100_000, 100_100, 100_200, 100_300, 100_400, 100_500, 100_600])
    hz = horizon(m)
    L = hz.L
    h = 4
    for term, legal in (("close_v1", False), (MTM, True)):
        g = ob.prepare(hz, terminal=term)
        d = ob.Decision(L - 2, 0, 10_000.0, 0.0, -1, 0)          # fill at L - 1: L + 1 - (L - 1) = 2 < h
        rows = {r["action"]: r for r in ob.legal_actions(g, d, 5, h)}
        assert bool(rows["open_long"]["legal"]) is legal
        st = {"side": np.zeros(g.n, np.int8), "q": np.zeros(g.n), "entry": np.full(g.n, -1, np.int64),
              "cash": np.full(g.n, 10_000.0), "used": np.zeros(g.n, np.int64)}
        rs, _ = oat.legality(g, st, 5, h)
        assert bool(rs[L - 2, oat.TO_LONG] == oat.R_LEGAL) is legal
        if not legal:
            assert rs[L - 2, oat.TO_LONG] == oat.R_NO_EXIT
    # the min hold still binds real closes: a position entered at L - 1 cannot close at L
    g = ob.prepare(hz, terminal=MTM)
    d = ob.Decision(L - 1, 1, 10_000.0, 0.09, L - 1, 1)
    rows = {r["action"]: r for r in ob.legal_actions(g, d, 5, h)}
    assert not rows["close"]["legal"] and rows["close"]["reason"] == "min_hold"


# ---------------------------------------------------------------- 3. solver / bounds / search vs exhaustive (mtm)
@pytest.mark.parametrize("seed", [41, 42, 43])
def test_mtm_optimum_matches_exhaustive(seed):
    differs = 0
    for m in fixtures(seed, 6):
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        g_old = ob.prepare(hz)
        for K, h in ((None, 1), (1, 1), (2, 2), (3, 3), (2, 6)):
            paths, points, L = enum_mtm(m, K, h)
            b = best(paths)
            sol = ob.solve_family(g, K, h)
            assert close_enough(sol.objective, b[1]), (seed, K, h, sol.objective, b[1])
            # the witness replays to the optimum in the shared accounting with the mtm terminal
            rep = replay(hz, sol.trades, terminal=MTM)
            assert close_enough(rep.summary["equity_final"], sol.objective)
            assert K is None or len(sol.trades) <= K
            assert all(int(t["exit"]) - int(t["entry"]) >= max(1, h) for t in sol.trades if not t["terminal"])
            old = ob.solve_family(g_old, K, h)
            if not np.array_equal(old.trades, sol.trades):
                differs += 1
    assert differs > 0          # the old forced close changes the optimal path on some fixtures


def test_mtm_case_where_forced_close_changed_the_optimum():
    # close_v1 may open only at j = 1 (j + h <= L + 1) and the end mark equals that open: no profit; mtm can
    # buy the dip at j >= 3 and is valued at the end with an unfinished hold
    o = [100_000, 100_000, 99_500, 99_000, 99_000, 99_000, 99_500]
    c = o[1:] + [100_000]
    m = mk(o, c)
    hz = horizon(m)
    L = hz.L
    assert L == 6
    h = 6
    old = ob.solve_family(ob.prepare(hz), None, h)
    new = ob.solve_family(ob.prepare(hz, terminal=MTM), None, h)
    paths, points, _ = enum_mtm(m, None, h)
    assert close_enough(new.objective, best(paths)[1])
    assert old.n_trades == 0 and old.objective == 10_000.0
    assert new.n_trades == 1 and new.trades[0]["terminal"] and new.objective > 10_000.0
    assert int(new.trades[0]["exit"]) - int(new.trades[0]["entry"]) < h


def pipeline_mtm(g, trades, K, h):
    st = oat.reference_states(g, trades)
    rs, ca = oat.legality(g, st, K, h)
    Q = oat.build_queries(g, st, rs, ca, K)
    rg = orx.rgrid(g, h)
    band = orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, trades, K), B=8, Bu=128, threads=2)
    OUT = bb.run_queries(rg, band, Q) if len(Q["row"]) else np.zeros((0, bb.NOUT))
    return st, rs, Q, rg, band, OUT


@pytest.mark.parametrize("seed", [51, 52])
def test_mtm_batch_search_every_forced_action_matches_exhaustive(seed):
    checked = 0
    for m in fixtures(seed, 5):
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        for K, h in ((None, 1), (2, 1), (1, 2), (3, 3)):
            paths, points, L = enum_mtm(m, K, h)
            sol = ob.solve_family(g, K, h)
            trades = sol.trades
            st, rs, Q, rg, band, OUT = pipeline_mtm(g, trades, K, h)
            assert rg.mtm
            for i in range(len(Q["row"])):
                t, a = int(Q["row"][i]), int(Q["action"][i])
                npre = sum(1 for p in points if p <= t)
                seq_ref = tuple(int(ob.state_at(g, trades, p).side) for p in points[:npre])
                cur = int(st["side"][t])
                tgt = {oat.KEEP: cur, oat.CLOSE: 0, oat.TO_LONG: 1, oat.TO_SHORT: -1}[a]
                q = exhaustive_q(paths, points, npre, seq_ref, tgt)
                assert q is not None, (t, a)
                assert OUT[i, 2] in (bb.OK, bb.GREEDY_FALLBACK)
                assert close_enough(OUT[i, 0], q), (seed, K, h, t, oat.ACTIONS[a], OUT[i, 0], q)
                checked += 1
            # relaxed upper bound of the flat start state is a valid bound of the mtm optimum
            ub = 10_000.0 * band.F[orx_ix(band, K, 1)]
            assert ub * (1 + 1e-10) >= sol.objective
    assert checked > 0


def orx_ix(band, K, t):
    if band.unl:
        return t
    r = K
    return int(band.base[r] + t - band.lo[r])


# ---------------------------------------------------------------- 7. own account states: distinct keys / values
@pytest.mark.parametrize("seed", [61])
def test_mtm_search_from_arbitrary_own_states_matches_forward_solver(seed):
    rng = np.random.default_rng(seed)
    n_cmp = 0
    for m in fixtures(seed, 4, 8, 10):
        hz = horizon(m)
        g = ob.prepare(hz, terminal=MTM)
        L = g.L
        for K, h in ((3, 1), (2, 3), (None, 2)):
            sol = ob.solve_family(g, K, h)
            rg = orx.rgrid(g, h)
            band = orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, sol.trades, K), B=8, Bu=128)
            exe = np.flatnonzero(g.exe[1:L + 1]) + 1
            for _ in range(6):
                t = int(rng.integers(0, L))
                cash = float(rng.uniform(3_000, 30_000))
                used = int(rng.integers(0, 2)) if K else 0
                ent = exe[exe <= t]
                if len(ent) and rng.random() < 0.6:
                    j = int(rng.choice(ent))
                    side = int(rng.choice([1, -1]))
                    q = ob.qty(g, cash, 0 if side > 0 else 1, j)
                    if q <= 0:
                        continue
                    d = ob.Decision(t, side, cash, q, j, max(used, 1) if K else used)
                else:
                    d = ob.Decision(t, 0, cash, 0.0, -1, used)
                rows = ob.action_values(g, d, K, h)
                for r in rows:
                    if not r["legal"]:
                        continue
                    qd = oat._start_query(r, K)
                    Qa = {k: np.array([v]) for k, v in qd.items()}
                    out = bb.run_queries(rg, band, Qa)
                    assert out[0, 2] in (bb.OK, bb.GREEDY_FALLBACK)
                    assert close_enough(out[0, 0], r["Q"]), (t, r["action"], d, out[0, 0], r["Q"])
                    n_cmp += 1
    assert n_cmp > 20


def test_same_minute_different_account_gives_different_values():
    m = mk([100_000, 100_400, 100_100, 100_900, 100_300, 101_200, 100_800, 101_500])
    hz = horizon(m)
    g = ob.prepare(hz, terminal=MTM)
    t = 2
    v = []
    for d in (ob.Decision(t, 0, 10_000.0, 0.0, -1, 0), ob.Decision(t, 0, 20_000.0, 0.0, -1, 0),
              ob.Decision(t, 0, 10_000.0, 0.0, -1, 2)):
        rows = {r["action"]: r for r in ob.action_values(g, d, 3, 1)}
        v.append(rows["wait"]["Q"])
    assert len(set(v)) == 3
