"""Action-value targets (docs/oracle_action_targets_contract.md §9): the batch search vs the independent
exhaustive reference and the forward solver, the target definition, masks, statuses, resume / threads / chunks,
period boundary, row coverage, huge amounts.

Tolerances fixed before running: money |a - b| <= 1e-9 + 1e-12 * |b| USDC (as tests/test_oracle_family.py);
search vs forward solver exact up to that; target arithmetic exact (differences of the same float64 values)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numba
import numpy as np
import pytest

from trilevel_v1 import oracle_action_targets as oat
from trilevel_v1 import oracle_bnb as bb
from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_relaxed as orx
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay

from test_oracle_family import best, enum, exhaustive_q, fixtures, random_market
from test_oracle_v1 import close_enough

CFG = {"tolerance": {"q_log_exact": 1e-9, "search_margin_rel": 1e-10, "tail_slack_rel": 1e-10, "replay_rel": 1e-9},
       "search": {"band_down": 8, "band_up": 128, "band_margin_minutes": 64, "max_live_positions": 4096,
                  "retry_max_live_positions": 32768}, "run": {"chunk_queries": 7}}


def pipeline(g, trades, K, h, tol_tail=0.0, threads=None):
    """States, legality, queries and search values of one (oracle, period) on a fixture."""
    st = oat.reference_states(g, trades)
    rs, ca = oat.legality(g, st, K, h)
    Q = oat.build_queries(g, st, rs, ca, K)
    rg = orx.rgrid(g, h)
    band = orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, trades, K), B=8, Bu=128, threads=2)
    if threads:
        numba.set_num_threads(threads)
    OUT = bb.run_queries(rg, band, Q, tol_tail=tol_tail) if len(Q["row"]) else np.zeros((0, bb.NOUT))
    return st, rs, ca, Q, rg, band, OUT


class _P:
    def __init__(self, g, hz, name="test", out=None):
        self.g, self.hz, self.name, self.out = g, hz, name, out

    def manifest(self):
        return {"label_end_time": "T"}


def table(g, hz, o, K, st, rs, Q, OUT, G):
    return oat.build_table(_P(g, hz), o, K, st, rs, Q, OUT, math.log(G / oat.E0), CFG)


# ---------------------------------------------------------------- 1. every forced action vs the exhaustive reference
@pytest.mark.parametrize("seed", [31, 32])
def test_every_forced_action_matches_exhaustive(seed):
    checked = {"flat": 0, "long": 0, "short": 0}
    for m in fixtures(seed, 5):
        hz = horizon(m)
        g = ob.prepare(hz)
        for K, h in ((None, 1), (2, 1), (1, 2), (3, 2)):
            paths, points, L = enum(m, K, h)
            sol = ob.solve_family(g, K, h)
            trades = sol.trades
            st, rs, ca, Q, rg, band, OUT = pipeline(g, trades, K, h)
            assert close_enough(sol.objective, best(paths)[1])
            for i in range(len(Q["row"])):
                t, a = int(Q["row"][i]), int(Q["action"][i])
                d = ob.state_at(g, trades, t)
                npre = sum(1 for p in points if p <= t)
                # the reference prefix as a target sequence: position held after each executable open <= t
                seq_ref = []
                for p in points[:npre]:
                    s_ = ob.state_at(g, trades, p)
                    seq_ref.append(int(s_.side))
                cur = d.side
                tgt = {oat.KEEP: cur, oat.CLOSE: 0, oat.TO_LONG: 1, oat.TO_SHORT: -1}[a]
                q = exhaustive_q(paths, points, npre, tuple(seq_ref), tgt)
                assert q is not None, (t, a)
                assert OUT[i, 2] in (bb.OK, bb.GREEDY_FALLBACK)
                assert close_enough(OUT[i, 0], q), (seed, K, h, t, oat.ACTIONS[a], OUT[i, 0], q)
                checked[{0: "flat", 1: "long", -1: "short"}[cur]] += 1
    assert min(checked.values()) > 0, checked


# ---------------------------------------------------------------- 2. batch search vs the forward solver API
def test_batch_search_matches_forward_action_values():
    rng = np.random.default_rng(7)
    m = random_market(rng, 600, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    n = 0
    for K, h in ((None, 1), (None, 7), (5, 1), (4, 12), (9, 3)):
        sol = ob.solve_family(g, K, h)
        st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, K, h)
        sel = np.unique(np.linspace(0, len(Q["row"]) - 1, 25).astype(int)) if len(Q["row"]) else []
        for i in sel:
            t, a = int(Q["row"][i]), int(Q["action"][i])
            d = ob.state_at(g, sol.trades, t)
            rows = {r["action"]: r for r in ob.action_values(g, d, K, h)}
            r = rows[oat.INTERNAL[int(d.side)][a]]
            assert r["legal"]
            assert close_enough(OUT[i, 0], r["Q"]), (K, h, t, a, OUT[i, 0], r["Q"])
            n += 1
    assert n > 60


def test_audit_rows_of_the_run_match_the_forward_api():
    """On the 153 audited rows of the family stage (if the full run has been made): exact agreement."""
    from trilevel_v1 import oracle_common as oc
    root = oc.config.REPO_ROOT / "data" / "results" / "oracle_targets" / "v1" / "full"
    parts = sorted(root.glob(f"*_{oat.targets_code_hash()}/partition_*.json")) if root.exists() else []
    aud = [json.loads(p.read_text(encoding="utf-8"))["verify"]["audit_compare"] for p in parts]
    aud = [a for a in aud if a]
    if not aud:
        pytest.skip("full-period targets not generated")
    assert sum(a["audit_rows"] for a in aud) == 153 or len(aud) < 5
    assert max(a["max_abs_rel_diff"] for a in aud) <= 1e-12


# ---------------------------------------------------------------- 3./4. KEEP = 0, signs, reference = G*, maximum
def test_keep_zero_signs_and_reference_is_the_maximum():
    rng = np.random.default_rng(11)
    m = random_market(rng, 500, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    o = {"oracle_id": "x", "h_eff": 3}
    for K, h in ((None, 3), (6, 3)):
        o["h_eff"] = h
        sol = ob.solve_family(g, K, h)
        st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, K, h)
        df, counts, tgt, qst = table(g, hz, o, K, st, rs, Q, OUT, sol.objective)
        G = math.log(sol.objective / oat.E0)
        keep = tgt[:, oat.KEEP]
        ok = np.isfinite(keep)
        assert np.all(keep[ok] == 0.0)
        qlog = np.column_stack([df[f"{a}_q_log"].to_numpy() for a in ("keep", "close", "to_long", "to_short")])
        assert np.nanmax(qlog) <= G + 1e-12
        ref = st["ref_action"].astype(int)
        dec = df["row_status"].to_numpy() != 2
        rq = qlog[np.arange(len(ref)), ref]
        assert np.all(rq[dec] == G)
        # the reference action is in the maximum of every row (ties allowed): its target >= every other one
        for a in range(4):
            fin = np.isfinite(tgt[:, a]) & dec
            assert np.all(tgt[fin, a] <= tgt[fin, ref[fin]] + 1e-12)
        # percentage interpretation: 100 * expm1(target) = relative difference of final equity vs KEEP
        fin = np.isfinite(tgt[:, oat.TO_LONG]) & dec
        i = np.flatnonzero(fin)[0]
        e_a = math.exp(qlog[i, oat.TO_LONG]) * oat.E0
        e_k = math.exp(qlog[i, oat.KEEP]) * oat.E0
        assert abs(100 * math.expm1(tgt[i, oat.TO_LONG]) - 100 * (e_a / e_k - 1)) < 1e-9
        assert counts["rows_written"] == g.n


# ---------------------------------------------------------------- 5./6. h_min, budget, close != keep, flip costs
def test_hmin_budget_close_keep_and_flip_semantics():
    rng = np.random.default_rng(3)
    m = random_market(rng, 400, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    K, h = 5, 9
    sol = ob.solve_family(g, K, h)
    st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, K, h)
    side = st["side"]
    pos = np.flatnonzero(side != 0)
    # not applicable / re-entry: no TO_<own side> while holding that side, no CLOSE when flat
    assert np.all(rs[side > 0, oat.TO_LONG] == oat.R_NOT_APPLICABLE)
    assert np.all(rs[side < 0, oat.TO_SHORT] == oat.R_NOT_APPLICABLE)
    assert np.all(rs[(side == 0) & (np.arange(g.n) + 1 <= g.L), oat.CLOSE] == oat.R_NOT_APPLICABLE)
    # min hold: no CLOSE / reverse before entry + h_eff
    t = np.arange(g.n)
    early = (side != 0) & (t + 1 - st["entry"] < h) & (t + 1 <= g.L)
    fill_ok = np.zeros(g.n, bool)
    fill_ok[t + 1 <= g.L] = g.exe[(t + 1)[t + 1 <= g.L]]
    assert early.any() and np.all(rs[early & fill_ok, oat.CLOSE] == oat.R_MIN_HOLD)
    assert np.all(rs[early & ~fill_ok, oat.CLOSE] == oat.R_FILL_NOT_EXECUTABLE)   # same order as legal_actions
    # budget: no opening once the K openings of the whole period are used (no reset)
    used_up = (st["used"] >= K) & (side == 0) & (t + 1 <= g.L)
    assert np.all(rs[used_up, oat.TO_LONG] != oat.R_LEGAL)
    # KEEP and CLOSE of a position are different actions with (generally) different values
    df, counts, tgt, qst = table(g, hz, {"oracle_id": "x", "h_eff": h}, K, st, rs, Q, OUT, sol.objective)
    both = np.isfinite(df["close_q_log"].to_numpy()) & np.isfinite(df["keep_q_log"].to_numpy())
    assert both.any() and np.any(df["close_q_log"].to_numpy()[both] != df["keep_q_log"].to_numpy()[both])
    # a forced reversal is a close + a new opening at the same open: two fills, two fees in the replay
    i = next(i for i in range(len(Q["row"])) if Q["action"][i] >= oat.TO_LONG and side[Q["row"][i]] != 0)
    tt, a = int(Q["row"][i]), int(Q["action"][i])
    res, pth = bb.run_path(rg, band, *(Q[k][i] for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")))
    fp = oat._full_path(sol.trades, st, tt, a, pth, g.L)
    rep = replay(hz, fp, g.equity0)
    led = rep.ledger
    fills_f = led.filter((led["event_type"] != "funding") & (led["minute_idx"] == tt + 1))
    assert fills_f.height == 2 and float(fills_f["fee_amount"].min()) > 0
    assert close_enough(rep.summary["equity_final"], res[0]) and close_enough(res[0], OUT[i, 0])
    assert len(fp) <= K and int((fp["exit"] - fp["entry"]).min()) >= h


# ---------------------------------------------------------------- 7. gaps never become zero targets
def test_errors_pending_intervals_and_illegal_are_not_zero():
    rng = np.random.default_rng(13)
    m = random_market(rng, 300, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    sol = ob.solve_family(g, None, 1)
    st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, None, 1)
    OUT2 = OUT.copy()
    OUT2[0, 2] = bb.OVERFLOW              # a failed search
    OUT2[1, 1] = OUT2[1, 0] * 1.01        # an interval wider than the tolerance
    df, counts, tgt, qst = table(g, hz, {"oracle_id": "x", "h_eff": 1}, None, st, rs, Q, OUT2, sol.objective)
    r0, a0 = int(Q["row"][0]), int(Q["action"][0])
    r1, a1 = int(Q["row"][1]), int(Q["action"][1])
    assert qst[r0, a0] == oat.Q_ERROR and not np.isfinite(tgt[r0, a0])
    assert qst[r1, a1] == oat.Q_INTERVAL and not np.isfinite(tgt[r1, a1])
    ill = rs != oat.R_LEGAL
    assert np.all(~np.isfinite(tgt[ill])) and np.all(qst[ill] == oat.Q_NONE)
    assert not df["row_complete"].to_numpy()[r0]


# ---------------------------------------------------------------- 8. threads, chunks, resume
def test_threads_chunks_and_resume_do_not_change_values(tmp_path):
    rng = np.random.default_rng(17)
    m = random_market(rng, 500, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    K, h = 7, 2
    sol = ob.solve_family(g, K, h)
    st, rs, ca, Q, rg, band, OUT1 = pipeline(g, sol.trades, K, h, threads=1)
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    OUT4 = bb.run_queries(rg, band, Q)
    assert np.array_equal(OUT1[:, :2], OUT4[:, :2])
    pr = _P(g, hz, out=tmp_path)
    OUTc, _ = oat._run_chunks(pr, "x", rg, band, Q, CFG, 0.0)
    assert np.array_equal(OUTc[:, :2], OUT1[:, :2])
    # resume: drop one checkpoint chunk, the rest is read back, the result is identical
    ck = sorted((tmp_path / "_ckpt" / "x").glob("chunk_*.npy"))
    assert len(ck) > 2
    ck[1].unlink()
    OUTr, stt = oat._run_chunks(pr, "x", rg, band, Q, CFG, 0.0)
    assert stt["resumed_queries"] > 0 and np.array_equal(OUTr[:, :2], OUT1[:, :2])
    # certified tail: within the declared tolerance of the exact values
    OUTt = bb.run_queries(rg, band, Q, tol_tail=1e-10)
    assert np.all(np.abs(np.log(OUTt[:, 0] / OUT1[:, 0])) <= 1e-9)


# ---------------------------------------------------------------- 9. period boundary (calibration)
def test_calibration_period_uses_only_its_own_data():
    rng = np.random.default_rng(19)
    m = random_market(rng, 420, gaps=True, funding=True)
    T = 260
    K, h = 4, 2

    def run(mm):
        hz = horizon(mm.slice(0, T))
        g = ob.prepare(hz)
        sol = ob.solve_family(g, K, h)
        st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, K, h)
        df, *_ = table(g, hz, {"oracle_id": "x", "h_eff": h}, K, st, rs, Q, OUT, sol.objective)
        return df, sol
    df1, s1 = run(m)
    m2 = random_market(np.random.default_rng(19), 420, gaps=True, funding=True)
    m2.open[T + 5:] *= 1.3                 # different data after the cutoff
    m2.close[T + 5:] *= 1.3
    df2, s2 = run(m2)
    assert df1.height == T and df1.equals(df2)
    # not a cut of the longer optimisation: the longer period has its own optimum
    hzl = horizon(m2)
    gl = ob.prepare(hzl)
    sl = ob.solve_family(gl, K, h)
    assert not np.isclose(sl.objective, s2.objective)


# ---------------------------------------------------------------- 10./11. coverage and huge amounts
def test_row_keys_unique_and_huge_equity_finite():
    rng = np.random.default_rng(23)
    m = random_market(rng, 300, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz, equity0=1e60)
    sol = ob.solve_family(g, None, 1)
    st, rs, ca, Q, rg, band, OUT = pipeline(g, sol.trades, None, 1)
    assert np.all(np.isfinite(OUT[:, 0])) and np.all(OUT[:, 0] > 0)
    oat_E0 = oat.E0
    try:
        oat.E0 = 1e60
        df, counts, tgt, qst = table(g, hz, {"oracle_id": "x", "h_eff": 1}, None, st, rs, Q, OUT, sol.objective)
    finally:
        oat.E0 = oat_E0
    idx = df["decision_idx"].to_numpy()
    assert len(np.unique(idx)) == len(idx) == g.n and np.array_equal(idx, np.arange(g.n))
    fin = np.isfinite(tgt)
    assert fin.any() and not np.any(np.isnan(tgt[np.isfinite(df["keep_q_log"].to_numpy())][:, 0]))
    assert np.all(st["q"][st["side"] != 0] > 1e50)       # q in float64, no int64 overflow
    assert (df["row_status"].to_numpy() == 2).sum() == g.n - g.L


def test_reference_path_reconstruction_reproduces_the_exact_optimum():
    """The search from the period start with path tracking returns the exact optimum and a replayable path."""
    rng = np.random.default_rng(29)
    m = random_market(rng, 700, gaps=True, funding=True)
    hz = horizon(m)
    g = ob.prepare(hz)
    for K, h in ((None, 1), (8, 1), (5, 6)):
        sol = ob.solve_family(g, K, h)
        rg = orx.rgrid(g, h)
        band = orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, sol.trades, K), threads=2)
        res, pth = bb.run_path(rg, band, 0, 0, 0, 0.0, g.equity0, 0 if K is None else K, 1)
        assert close_enough(res[0], sol.objective)
        tr = ob._trades([(int(a), int(b), 1 if s == 0 else -1, int(b) == g.L + 1) for a, b, s in pth])
        assert close_enough(replay(hz, tr, g.equity0).summary["equity_final"], res[0])
        assert K is None or len(tr) <= K
