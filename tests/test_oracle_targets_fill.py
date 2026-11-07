"""Completion of the action-value targets (src/trilevel_v1/oracle_targets_fill.py, oracle_targets_ref.py):
the cause of the base ERROR queries (live states above the stored relaxed band), the distinct failure statuses,
the resumable exact reference and the preservation check of the merge.

Tolerances fixed before running: money |a - b| <= 1e-9 + 1e-12 * |b| USDC (as tests/test_oracle_family.py);
values of the exact search independent of the band width up to the certified tolerance (1e-9 in log)."""
from __future__ import annotations

import numpy as np
import polars as pl

from trilevel_v1 import oracle_action_targets as oat
from trilevel_v1 import oracle_bnb as bb
from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_relaxed as orx
from trilevel_v1 import oracle_targets_fill as otf
from trilevel_v1 import oracle_targets_ref as otr
from trilevel_v1.market import horizon

from test_oracle_family import random_market
from test_oracle_targets import pipeline, table
from test_oracle_v1 import close_enough


def _setup(seed, n, K, h=1):
    rng = np.random.default_rng(seed)
    m = random_market(rng, n, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    sol = ob.solve_family(g, K, h)
    st = oat.reference_states(g, sol.trades)
    rs, ca = oat.legality(g, st, K, h)
    Q = oat.build_queries(g, st, rs, ca, K)
    return g, hz, sol, st, rs, ca, Q


# ---------------------------------------------------------------- 1. the cause: states above the band
def test_band_width_changes_only_completion_never_values():
    """States with more openings left than the reference above the stored band are bounded only by the loose
    Lagrangian bound (the cause of the base ERROR queries): with a narrow band and a small live list the search
    overflows (status live_positions_capacity, never a value); a band covering those layers completes, with
    the same values as any other band (all bounds are valid, the result is the exact optimum)."""
    g, hz, sol, st, rs, ca, Q = _setup(41, 900, 40)
    K = 40
    rg = orx.rgrid(g, 1)
    r_ref = oat._r_ref(g.n, sol.trades, K)
    narrow = orx.solve_relaxed(rg, K, r_ref, B=0, Bu=0, margin=0, threads=2)
    wide = orx.solve_relaxed(rg, K, r_ref, B=K, Bu=K, margin=64, threads=2)
    o_n = bb.run_queries(rg, narrow, Q, maxl=3)
    o_w = bb.run_queries(rg, wide, Q, maxl=3)
    o_big = bb.run_queries(rg, wide, Q, maxl=4096)
    assert (o_n[:, 2] == bb.OVERFLOW_LIVE).any()                    # the failure is reproduced
    assert (o_n[:, 8] > 0).any()                                   # with states above the reference
    assert (o_w[:, 5] == 0).all()                                  # wide band: no out-of-band lookup
    assert int((o_w[:, 2] == bb.OVERFLOW_LIVE).sum()) < int((o_n[:, 2] == bb.OVERFLOW_LIVE).sum())
    ok = np.isin(o_big[:, 2], (bb.OK, bb.GREEDY_FALLBACK))
    assert ok.all()
    for o in (o_n, o_w):
        m = np.isin(o[:, 2], (bb.OK, bb.GREEDY_FALLBACK))
        assert np.all(np.abs(np.log(o[m, 0]) - np.log(o_big[m, 0])) <= 1e-12)
    # and the completed values are the forward solver's Q on a sample of states
    for i in np.linspace(0, len(Q["row"]) - 1, 12).astype(int):
        t, a = int(Q["row"][i]), int(Q["action"][i])
        d = ob.state_at(g, sol.trades, t)
        rows = {r["action"]: r for r in ob.action_values(g, d, K, 1)}
        name = oat.INTERNAL[int(d.side)][a]
        assert close_enough(o_big[i, 0], rows[name]["Q"])


def test_failure_statuses_are_distinct_and_counted():
    names = set(bb.STATUS_NAMES.values())
    assert len(names) == len(bb.STATUS_NAMES)
    assert bb.OVERFLOW == bb.OVERFLOW_LIVE
    g, hz, sol, st, rs, ca, Q = _setup(43, 400, 12)
    rg = orx.rgrid(g, 1)
    band = orx.solve_relaxed(rg, 12, oat._r_ref(g.n, sol.trades, 12), threads=2)
    # event buffer of the path reconstruction: its own status, not a live-list overflow
    res, _ = bb.run_path(rg, band, 0, 0, 0, 0.0, g.equity0, 12, 1, max_events=3)
    assert res[2] == bb.OVERFLOW_EVENTS
    out = bb.run_queries(rg, band, Q)
    assert np.isin(out[:, 2], (bb.OK, bb.GREEDY_FALLBACK)).all()
    assert out[:, 16].sum() > 0 and out[:, 17].sum() + out[:, 19].sum() > 0     # opened / cut by the bound
    # a failed status is a computation gap in the table (null, never 0)
    out[0, 2] = bb.OVERFLOW_FLAT
    df, counts, tgt, qst = table(g, hz, {"oracle_id": "x", "h_eff": 1}, 12, st, rs, Q, out, sol.objective)
    r0, a0 = int(Q["row"][0]), int(Q["action"][0])
    assert qst[r0, a0] == oat.Q_ERROR and not np.isfinite(tgt[r0, a0])


# ---------------------------------------------------------------- 2. resumable exact reference
def test_resumable_reference_equals_family_solver_after_interrupts(tmp_path):
    rng = np.random.default_rng(5)
    g = ob.prepare(horizon(random_market(rng, 3000)))
    K = 60
    ref = ob.solve_family(g, K, 1, threads=2)
    orig = ob._run_stack
    for stop_at in (5, 40):                  # forward pass / reconstruction
        d = tmp_path / f"ck{stop_at}"
        calls = [0]

        def boom(*a, **k):
            calls[0] += 1
            if calls[0] == stop_at:
                raise KeyboardInterrupt
            return orig(*a, **k)
        ob._run_stack = boom
        try:
            otr.solve_resumable(g, K, 1, d, threads=2, log=lambda s: None)
        except KeyboardInterrupt:
            pass
        finally:
            ob._run_stack = orig
        sol = otr.solve_resumable(g, K, 1, d, threads=2, log=lambda s: None)
        assert sol.objective == ref.objective
        assert np.array_equal(sol.trades, ref.trades)
        assert sol.n_trades <= K


# ---------------------------------------------------------------- 3. merge keeps stored values
def test_preservation_detects_any_change_of_stored_values():
    rng = np.random.default_rng(13)
    hz = horizon(random_market(rng, 300, gaps=True, funding=True))
    g = ob.prepare(hz)
    sol = ob.solve_family(g, None, 1)
    st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, None, 1)
    o = {"oracle_id": "x", "h_eff": 1}
    gap = np.arange(0, len(Q["row"]), 7)
    OUTb = OUT.copy()
    OUTb[gap, 2] = bb.OVERFLOW
    base, *_ = table(g, hz, o, None, st, rs, Q, OUTb, sol.objective)
    new, *_ = table(g, hz, o, None, st, rs, Q, OUT, sol.objective)
    p = otf._preservation(base, new, Q["row"][gap])
    assert p["ok"] and p["new_values"] > 0 and p["stored_values_changed"] == 0
    # a stored value that changes is caught
    bad = new.with_columns(pl.when(pl.col("decision_idx") == int(Q["row"][1]))
                           .then(pl.col("keep_q_log") + 1e-12).otherwise(pl.col("keep_q_log")).alias("keep_q_log"))
    assert not otf._preservation(base, bad, Q["row"][gap])["ok"]
