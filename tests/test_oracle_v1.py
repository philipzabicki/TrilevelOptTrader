"""Oracle V1: solver vs exhaustive reference vs replay on tiny fixtures (docs/oracle_v1_contract.md).

Tolerance (fixed before running): |a - b| <= 1e-9 + 1e-12 * |b| USDC for money and 0 for actions, times,
prices and q. Float64 has ~1.1e-16 relative precision; a fixture sums < 100 terms of size <= 1e5, so
ordering differences stay below ~1e-10 absolute. The three implementations add the same terms in different
orders (line algebra / per-minute loop / verified engine), so exact equality of money is not expected."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from trilevel_v1 import oracle_exhaustive as ex
from trilevel_v1.market import NS_MIN, NS_MS, Market, horizon, taker_rate_tier0
from trilevel_v1.oracle_solver import OracleParams, solve
from trilevel_v1.replay import replay

T_2025 = int(np.datetime64("2025-06-02T10:01").astype("datetime64[ns]").astype(np.int64))
T_FEECHANGE = int(np.datetime64("2025-05-05T01:52").astype("datetime64[ns]").astype(np.int64))


def close_enough(a, b):
    return abs(a - b) <= 1e-9 + 1e-12 * abs(b)


def mk(opens, closes=None, valid=None, t0=T_2025, settle=()):
    n = len(opens)
    o = np.asarray(opens, float)
    c = np.asarray(closes if closes is not None else np.r_[o[1:], o[-1]], float)
    v = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    o, c = np.where(v, o, np.nan), np.where(v, c, np.nan)
    t = t0 + NS_MIN * np.arange(n, dtype=np.int64)
    s = sorted(settle)
    return Market(t_ns=t, open=o, high=np.fmax(o, c), low=np.fmin(o, c), close=c, valid=v,
                  volume_btc=np.ones(n), taker_buy_volume_btc=np.ones(n) / 2, trade_count=np.ones(n),
                  settle_ns=np.array([x[0] for x in s], np.int64), rate=np.array([x[1] for x in s], float),
                  ref_px=np.array([x[2] for x in s], float), ref_src=np.zeros(len(s), np.int8),
                  ref_after_gap=np.zeros(len(s), bool))


def _fee_json(ts):
    """Independent tier-0 taker lookup straight from the schedule file (not market.taker_rate_tier0)."""
    from hlhist.fees import SCHEDULE_PATH
    doc = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
    for v in doc["versions"]:
        lo = np.datetime64(v["effective_from"].replace("Z", "")).astype("datetime64[ns]").astype(np.int64) \
            if v["effective_from"] else -2 ** 62
        hi = np.datetime64(v["effective_to"].replace("Z", "")).astype("datetime64[ns]").astype(np.int64) \
            if v["effective_to"] else 2 ** 62
        if lo <= ts < hi:
            unc = False
            for w in (v.get("effective_from_uncertainty"), v.get("effective_to_uncertainty")):
                if w:
                    a, b = (np.datetime64(x.replace("Z", "")).astype("datetime64[ns]").astype(np.int64) for x in w)
                    unc |= a <= ts < b
            r = v["taker"] if v["kind"] == "flat" else [t for t in v["tiers"]
                                                        if t["min_volume_14d_exclusive"] is None][0]["taker"]
            return r, unc
    raise ValueError


def brute(m: Market, **kw):
    settle = list(zip(m.settle_ns.tolist(), m.rate.tolist(), m.ref_px.tolist()))
    return ex.search(m.t_ns.tolist(), m.open.tolist(), m.close.tolist(), m.valid.tolist(), settle,
                     lambda ts: _fee_json(ts)[0], lambda ts: _fee_json(ts)[1], **kw)


def check_all(m: Market, p: OracleParams, **bkw):
    hz = horizon(m)
    sol = solve(hz, p)
    b = brute(m, equity0=p.equity0, min_hold=p.min_hold, min_edge=p.min_edge if p.edge_on else None,
              virtual_fee=p.virtual_fee, **bkw)
    assert close_enough(sol.objective, b["final"]), (sol.objective, b["final"], sol.trades, b["trades"])
    assert sol.n_trades == b["n_trades"]
    # the solver path re-booked by the independent loop gives the solver objective (feasibility)
    seq = _seq_from_trades(sol.trades, b["points"])
    settle = list(zip(m.settle_ns.tolist(), m.rate.tolist(), m.ref_px.tolist()))
    rb = ex.book(seq, b["points"], m.t_ns.tolist(), m.open.tolist(), m.close.tolist(), settle, b["L"],
                 lambda ts: _fee_json(ts)[0], p.equity0, virtual_fee=p.virtual_fee)
    assert rb is not None and close_enough(rb["final"], sol.objective)
    for (j, e, s, unit, q) in rb["trades"]:
        assert e - j >= p.min_hold
    if p.virtual_fee > 0:
        rv = replay(hz, sol.trades, p.equity0, check_virtual_fee=p.virtual_fee)
        assert close_enough(rv.summary["equity_final"], sol.objective)
    if p.virtual_fee == 0:
        r = replay(hz, sol.trades, p.equity0)
        assert close_enough(r.summary["equity_final"], sol.objective)
        assert abs(r.summary["accounting_residual"]) <= 1e-9
        assert abs(r.summary["path_vs_ledger_final"]) <= 1e-9
        # per-trade q, prices and times equal the independent booking
        filled = r.trades.filter(r.trades["status"] == "filled")
        assert len(filled) == len(rb["trades"])
        for row, (j, e, s, unit, q) in zip(filled.iter_rows(named=True), rb["trades"]):
            assert (row["entry_idx"], row["exit_idx"], row["side"]) == (j, e, s)
            assert abs(row["qty"]) == q
    return sol, b, hz


def _seq_from_trades(trades, points):
    pos, out = {}, []
    cur = 0
    ent = {int(t["entry"]): int(t["side"]) for t in trades}
    ext = {int(t["exit"]) for t in trades}
    for pnt in points:
        if pnt in ext:
            cur = 0
        if pnt in ent:
            cur = ent[pnt]
        out.append(cur)
    return tuple(out)


# ---------------------------------------------------------------- fee arrays vs the verified resolver
def test_fee_arrays_match_fee_resolver():
    from hlhist.fees import FeeResolver, UncertainFeeError
    import pandas as pd
    fr = FeeResolver()
    ts = np.array([T_2025, T_FEECHANGE, T_FEECHANGE + 9 * NS_MIN, T_FEECHANGE + 300 * NS_MIN,
                   T_2025 - 90 * 86400 * 10 ** 9], np.int64)
    rate, unc = taker_rate_tier0(ts)
    for x, r, u in zip(ts, rate, unc):
        try:
            q = fr.rate(pd.Timestamp(int(x), tz="UTC"), "taker")
            assert not u and q.rate == r
        except UncertainFeeError:
            assert u


# ---------------------------------------------------------------- required control cases
def test_constant_price_flat_is_optimal():
    m = mk([100_000.0] * 8)
    sol, b, hz = check_all(m, OracleParams())
    assert sol.n_trades == 0 and sol.objective == 10_000.0


def test_rise_and_fall_signs():
    up = mk([100_000, 100_000, 101_000, 102_000, 103_000, 104_000, 104_000])
    sol, _, _ = check_all(up, OracleParams())
    assert [int(t["side"]) for t in sol.trades] == [1] and sol.objective > 10_000
    dn = mk([100_000, 100_000, 99_000, 98_000, 97_000, 96_000, 96_000])
    sol, _, _ = check_all(dn, OracleParams())
    assert [int(t["side"]) for t in sol.trades] == [-1] and sol.objective > 10_000


def test_reversal_two_fills_both_fees():
    m = mk([100_000, 100_000, 102_000, 104_000, 102_000, 100_000, 100_000])
    sol, b, hz = check_all(m, OracleParams())
    sides = [int(t["side"]) for t in sol.trades]
    assert sides == [1, -1] and int(sol.trades[0]["exit"]) == int(sol.trades[1]["entry"])
    r = replay(hz, sol.trades)
    types = r.ledger["event_type"].to_list()
    assert types[:3] == ["fill_entry", "fill_reverse_close", "fill_reverse_open"]
    assert types[3] in ("fill_exit", "fill_terminal_close") and len(types) == 4
    assert (r.ledger["fee_amount"] > 0).all()
    tr = r.trades.to_dicts()
    # second leg sized from the cash after the first leg is settled
    assert tr[1]["cash_before"] == pytest.approx(r.ledger["cash_after"][1], abs=0)


@pytest.mark.parametrize("rate", [0.001, -0.001])
def test_funding_sign_and_single_charge(rate):
    # flat price, one settlement 38 ms into minute 4: long pays a positive rate, short receives it
    t0 = T_2025
    m = mk([100_000.0] * 9, settle=[(t0 + 4 * NS_MIN + 38 * NS_MS, rate, 100_000.0)])
    hz = horizon(m)
    assert not hz.exe[4]                       # no fill in a settlement minute
    sol, b, _ = check_all(m, OracleParams())
    if sol.n_trades:
        side = int(sol.trades[0]["side"])
        assert side == (-1 if rate > 0 else 1)
        r = replay(hz, sol.trades)
        f = r.ledger.filter(r.ledger["event_type"] == "funding")
        assert len(f) == 1 and f["funding_cashflow"][0] > 0
    # manual: holding long across the settlement pays exactly q*ref*rate once
    trades = np.array([(3, 6, 1, False)], dtype=sol.trades.dtype)
    r = replay(hz, trades)
    f = r.ledger.filter(r.ledger["event_type"] == "funding")
    q = r.trades["qty"][0]
    assert len(f) == 1 and f["funding_cashflow"][0] == pytest.approx(-q * 100_000.0 * rate, rel=1e-15)
    # entry right after the settlement minute (open of 5) does not pay it
    r2 = replay(hz, np.array([(5, 7, 1, False)], dtype=sol.trades.dtype))
    assert r2.summary["settlements_in_position"] == 0


def test_settlement_minute_and_exit_boundary():
    t0 = T_2025
    m = mk([100_000.0] * 8, settle=[(t0 + 3 * NS_MIN + 5 * NS_MS, 0.01, 100_000.0)])
    hz = horizon(m)
    with pytest.raises(ValueError):
        replay(hz, np.array([(3, 5, 1, False)], dtype=[("entry", "i8"), ("exit", "i8"), ("side", "i1"),
                                                       ("terminal", "?")]))
    # exit at the open of 4 (after the settlement minute 3): the settlement is inside the position
    r = replay(hz, np.array([(2, 4, -1, False)], dtype=[("entry", "i8"), ("exit", "i8"), ("side", "i1"),
                                                        ("terminal", "?")]))
    assert r.summary["settlements_in_position"] == 1
    check_all(m, OracleParams())


def test_fee_change_while_holding_and_uncertain_window():
    # 2025-05-05 01:52 .. : v2 (0.00035) until 02:00, uncertain 02:00-06:00 -> no fills there
    n = 14
    m = mk(np.linspace(100_000, 101_300, n), t0=T_FEECHANGE)
    hz = horizon(m)
    assert hz.exe[1:8].all() and not hz.exe[8:].any() and hz.L == 7
    sol, b, _ = check_all(m, OracleParams())
    # hold across 02:00 is impossible to exit inside the window; the terminal minute is the last certain one
    r = replay(hz, sol.trades)
    assert set(r.ledger.filter(r.ledger["event_type"] != "funding")["fee_rate"].to_list()) == {0.00035}


def test_fee_rate_change_inside_holding_charges_only_fills():
    # tariff change at 2025-05-05 03:00 inside a 6h hold: entry 0.00035 (v2), exit 0.00045 (v3)
    t0 = T_FEECHANGE - 10 * NS_MIN
    n = 6 * 60 + 30
    o = np.full(n, 100_000.0)
    o[-10:] = 101_000.0
    m = mk(o, t0=t0)
    hz = horizon(m)
    e = n - 5
    r = replay(hz, np.array([(2, e, 1, False)], dtype=[("entry", "i8"), ("exit", "i8"), ("side", "i1"),
                                                       ("terminal", "?")]))
    fills = r.ledger.filter(r.ledger["event_type"] != "funding")
    assert fills["fee_rate"].to_list() == [0.00035, 0.00045]
    assert len(fills) == 2


def test_lot_rounding_and_1x_after_fee():
    m = mk([97_531.0, 97_531.0, 98_000, 99_000, 99_500, 99_500])
    sol, b, hz = check_all(m, OracleParams(equity0=1234.5678))
    r = replay(hz, sol.trades, 1234.5678)
    t = r.trades.to_dicts()[0]
    q = abs(t["qty"])
    assert q == round(q, 5) and t["exposure_after_fee"] <= 1.0
    # one more lot would breach 1x after the fee
    assert (q + 1e-5) * t["entry_px"] * (1 + 0.00045) > t["cash_before"]


def test_q_constant_within_and_varies_between_trades():
    m = mk([100_000, 100_000, 103_000, 106_000, 103_000, 100_000, 103_000, 106_000, 106_000])
    sol, b, hz = check_all(m, OracleParams())
    r = replay(hz, sol.trades)
    qs = [abs(x) for x in r.trades["qty"].to_list()]
    assert len(set(qs)) == len(qs)              # each trade re-sized from its own entry equity
    for tid in range(len(qs)):
        led = r.ledger.filter(r.ledger["trade_id"] == tid)
        held = set(abs(v) for v in led["qty_before"].to_list() + led["qty_after"].to_list() if v)
        assert held == {qs[tid]}


@pytest.mark.parametrize("h", [1, 2, 3, 5])
def test_min_hold_exact(h):
    rng = np.random.default_rng(37 + h)
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.004, 9)))
    check_all(mk(px), OracleParams(min_hold=h))


@pytest.mark.parametrize("eps", [0.0, 0.002, 0.006])
def test_min_edge_exact(eps):
    rng = np.random.default_rng(370 + int(eps * 1e4))
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.004, 9)))
    check_all(mk(px), OracleParams(min_edge=eps, edge_on=True, oracle_id="edge"))


@pytest.mark.parametrize("kappa", [0.0005, 0.002])
def test_virtual_fee_exact(kappa):
    rng = np.random.default_rng(3700 + int(kappa * 1e4))
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.004, 9)))
    check_all(mk(px), OracleParams(virtual_fee=kappa, oracle_id="vfee"))


def test_random_fixtures_with_gaps_and_funding():
    rng = np.random.default_rng(37)
    traded = checked = 0
    for case in range(25):
        n = int(rng.integers(5, 11))
        px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
        cl = px * np.exp(rng.normal(0, 0.002, n))
        valid = rng.random(n) > 0.12
        valid[0] = True
        settle = []
        for i in range(1, n):
            if rng.random() < 0.2:
                settle.append((T_2025 + i * NS_MIN + int(rng.integers(0, 900)) * NS_MS,
                               float(rng.normal(0, 3e-4)), float(px[i - 1])))
        m = mk(px, cl, valid, settle=settle)
        hz = horizon(m)
        if hz.exe.sum() > 9 or hz.exe.sum() < 2:
            continue
        for p in (OracleParams(), OracleParams(min_hold=2)):
            sol, b, _ = check_all(m, p)
            checked += 1
            traded += sol.n_trades > 0
            assert b["feasible"] > 1
    assert checked >= 20 and traded >= checked // 2      # the fixtures are not trivially flat


def test_same_side_reentry_at_exit_open_is_refused():
    m = mk([100_000, 100_000, 101_000, 102_000, 103_000, 104_000])
    hz = horizon(m)
    dt = [("entry", "i8"), ("exit", "i8"), ("side", "i1"), ("terminal", "?")]
    with pytest.raises(ValueError, match="resize"):
        replay(hz, np.array([(1, 3, 1, False), (3, 5, 1, False)], dtype=dt))
    replay(hz, np.array([(1, 3, 1, False), (4, 5, 1, False)], dtype=dt))   # next minute: a new trade


@pytest.mark.skipif(not __import__("hlhist.config", fromlist=["x"]).datasets_pointer().exists(),
                    reason="frozen data not available")
def test_replay_reproduces_stage4_hold_long():
    """Regression link to the verified stage-4 engine: the HOLD_LONG trade (open of the first valid bar ->
    close of the last valid bar), replayed without the Oracle decision rule, gives the stage-4 numbers."""
    import pandas as pd
    from trilevel_v1.market import load_frozen
    st = pd.read_csv(__import__("hlhist.config", fromlist=["x"]).REPO_ROOT
                     / "reports/tables/hyperliquid_control_backtest/results.csv").set_index("scenario")
    m = load_frozen()
    stage4_exit_ns = pd.Timestamp(st.loc["HOLD_LONG", "exit_bar"]).value
    if int(m.t_ns[np.flatnonzero(m.valid)[-1]]) > stage4_exit_ns:
        pytest.skip("frozen market extended past the stage-4 table (data updated to 2026-11-30 on 2026-12-07); "
                    "the whole-range hold no longer matches the stage-4 period")
    hz = horizon(m)
    first = int(np.flatnonzero(m.valid)[0])
    dt = [("entry", "i8"), ("exit", "i8"), ("side", "i1"), ("terminal", "?")]
    for name, s in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        r = replay(hz, np.array([(first, hz.L + 1, s, True)], dtype=dt), check_contract=False)
        S = r.summary
        for k_new, k_old in (("equity_final", "equity_final"), ("price_pnl", "price_pnl"), ("fees", "fees"),
                             ("funding", "funding_net"), ("settlements_in_position", "settlements_in_position")):
            assert abs(S[k_new] - st.loc[name, k_old]) <= 1e-6, (name, k_new, S[k_new], st.loc[name, k_old])
        assert r.trades["qty"][0] == st.loc[name, "qty_btc"]


def test_gap_expires_decision_and_terminal():
    v = [True, True, True, False, True, True, True]
    m = mk([100_000, 100_500, 101_000, 101_500, 102_000, 102_500, 103_000], valid=v)
    hz = horizon(m)
    assert list(hz.exe) == [False, True, True, False, False, True, True] and hz.L == 6
    check_all(m, OracleParams())


def test_flat_candles_are_valid_observations():
    o = [100_000.0, 100_000.0, 100_000.0, 100_000.0, 100_900.0, 100_900.0]
    m = mk(o, closes=o)                          # O=H=L=C minutes stay as they are
    sol, b, hz = check_all(m, OracleParams())
    assert hz.exe[1:].all()


def test_chunking_and_rerun_identical():
    rng = np.random.default_rng(3737)
    n = 5000
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    valid = rng.random(n) > 0.01
    settle = [(T_2025 + i * NS_MIN + 40 * NS_MS, float(rng.normal(0, 1e-4)), float(px[i])) for i in range(30, n, 60)]
    m = mk(px, px * np.exp(rng.normal(0, 3e-4, n)), valid, settle=settle)
    hz = horizon(m)
    for p in (OracleParams(), OracleParams(min_hold=15), OracleParams(min_edge=0.002, edge_on=True),
              OracleParams(virtual_fee=0.001)):
        ref = solve(hz, p)
        for ch in (1, 7, 256, 1000, 4999):
            s2 = solve(hz, p, chunk=ch)
            assert np.array_equal(s2.trades, ref.trades) and s2.objective == ref.objective
        if p.virtual_fee == 0:
            r1, r2 = replay(hz, ref.trades), replay(hz, ref.trades)
            assert r1.ledger.equals(r2.ledger)
            assert abs(r1.summary["equity_final"] - ref.objective) <= 1e-9 * ref.objective


def test_invalid_inputs_have_status():
    m = mk([100_000.0] * 6, settle=[(T_2025 + 2 * NS_MIN + 1, 0.001, np.nan)])
    with pytest.raises(ValueError, match="unpriced"):
        horizon(m)
    m = mk([100_000.0, np.nan, 100_000.0, 100_000.0, 100_000.0], valid=[True] * 5)
    with pytest.raises(ValueError):
        solve(horizon(m), OracleParams())
    # equity too small for one lot: entry refused with an explicit status, no position, no fee
    m = mk([100_000, 100_000, 101_000, 102_000, 102_000])
    hz = horizon(m)
    r = replay(hz, np.array([(1, 3, 1, False)], dtype=[("entry", "i8"), ("exit", "i8"), ("side", "i1"),
                                                       ("terminal", "?")]), equity0=0.5)
    assert r.trades["status"].to_list() == ["entry_refused"] and r.summary["fees"] == 0
    assert solve(hz, OracleParams(equity0=0.5)).n_trades == 0


def test_hold_is_feasible_and_not_better_than_oracle():
    rng = np.random.default_rng(99)
    n = 3000
    px = 100_000 * np.exp(np.cumsum(rng.normal(0.0002, 0.001, n)))
    m = mk(px)
    hz = horizon(m)
    sol = solve(hz, OracleParams())
    first = int(np.flatnonzero(hz.exe)[0])
    for s in (1, -1):
        r = replay(hz, np.array([(first, hz.L + 1, s, True)], dtype=sol.trades.dtype))
        assert r.summary["equity_final"] <= sol.objective * (1 + 1e-12)


def test_huge_equity_keeps_trading():
    """Hindsight compounding reaches > 1e19 USDC: sizing must not overflow (int64 floor) and stop trading."""
    from trilevel_v1.sizing import floor_lot
    m = mk([100_000, 100_000, 103_000, 100_000, 103_000, 100_000, 103_000])
    sol = solve(horizon(m), OracleParams(equity0=3e21))
    assert sol.n_trades >= 5
    hz = horizon(m)
    r = replay(hz, sol.trades, 3e21)
    assert close_enough(r.summary["equity_final"], sol.objective) or         abs(r.summary["equity_final"] / sol.objective - 1) <= 1e-12
    x = 3e21 / (100_000 * (1 + 0.00045))
    assert np.floor(x * 1e5 + 1e-9) / 1e5 == floor_lot(x, 5)
