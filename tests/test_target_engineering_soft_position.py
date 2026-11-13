"""Soft-position target engineering (docs/target_engineering_soft_position_contract.md).

Synthetic periods only (no development / holdout data). The independent check is a direct cash simulation of a whole
schedule (fees from hlhist.fees FeeResolver on_uncertain="max", funding settlement by settlement) — not the prefix
algebra of the kernel."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.market import Market, horizon
from trilevel_v1.target_eng import costs_v1 as CV
from trilevel_v1.target_eng import shift_profiles as SP
from trilevel_v1.target_eng import soft_labels as SL

NS_MIN = 60_000_000_000
ROOT = Path(__file__).resolve().parents[1]
TR_DTYPE = [("entry", np.int64), ("exit", np.int64), ("side", np.int8), ("terminal", np.bool_)]


def mk_market(start="2025-05-05T01:00", n=360, seed=3, const_px=None, settle_every=60, rates=None, gap=(),
              unpriced_minute=None, settle_offset_ns=39_000_000):
    rng = np.random.default_rng(seed)
    t = np.datetime64(start, "ns").astype(np.int64) + np.arange(n, dtype=np.int64) * NS_MIN
    if const_px is None:
        px = 95_000.0 * np.exp(np.cumsum(rng.normal(0, 8e-4, n)))
    else:
        px = np.full(n, float(const_px))
    o = px.copy()
    c = np.r_[px[1:], px[-1]]
    valid = np.ones(n, bool)
    for g in gap:
        valid[g] = False
        o[g] = c[g] = np.nan
    smin = np.arange(0, n, settle_every) if settle_every else np.zeros(0, np.int64)
    sns = t[smin] + settle_offset_ns
    rate = (rng.choice([-1.0, 1.0], len(smin)) * rng.uniform(2e-5, 9e-5, len(smin))) if rates is None else \
        np.asarray(rates, float)
    ref = np.where(np.isfinite(o[smin]), o[smin], 95_000.0)
    if unpriced_minute is not None:
        ref = ref.copy()
        ref[list(smin).index(unpriced_minute)] = np.nan
    return Market(t, o, np.fmax(o, c), np.fmin(o, c), c, valid, np.ones(n), np.ones(n), np.ones(n),
                  sns.astype(np.int64), rate, ref, np.zeros(len(smin), np.int8), np.zeros(len(smin), bool))


def trades(rows):
    return np.array(rows, dtype=TR_DTYPE)


# events: open 8, close 75, open 100, reversal 130, close 170, open 236, reversal 290, close 352, open 356 (terminal)
BASE_TRADES = [(8, 75, 1, False), (100, 130, -1, False), (130, 170, 1, False), (236, 290, -1, False),
               (290, 352, 1, False), (356, 360, -1, True)]


@pytest.fixture(scope="module")
def setup():
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    tr = trades(BASE_TRADES)
    return m, L, ca, tr, SP.build_profiles(ca, tr, -15, 15)


# ------------------------------------------------------------------------------------------------ independent sim
def sim(m, L, tr, E0=10_000.0):
    """Cash simulation of a whole schedule. Returns (log(E_T / E0), pending) under the production boundary rule."""
    from hlhist.fees import FeeResolver
    fr = FeeResolver()
    t = m.t_ns
    fee = lambda i: fr.rate(int(t[i]), "taker", on_uncertain="max").rate   # noqa: E731
    sx = ((m.settle_ns - t[0]) // NS_MIN).astype(int)
    sF = m.ref_px * m.rate
    cash, pending = E0, False
    tr = list(tr)
    for k, (j, e, s, term) in enumerate(tr):
        j, e, s = int(j), int(e), float(s)
        ent_rev = k > 0 and int(tr[k - 1][1]) == j
        ex_rev = k + 1 < len(tr) and int(tr[k + 1][0]) == e
        P, f = m.open[j], fee(j)
        q = cash / (P * (1 + f))
        cash -= q * P * f
        end = L + 1 if term else e
        for x, F in zip(sx, sF):
            if j < x < end:
                cash += -s * q * F
            if x == j:
                a = -s * q * F
                if ent_rev or a > 0:
                    pending = True
                else:
                    cash += a
            if not term and x == e:
                a = -s * q * F
                if ex_rev or a > 0:
                    pending = True
                else:
                    cash += a
        if term:
            cash += s * q * (m.close[L] - P)
        else:
            px, fe = m.open[e], fee(e)
            cash += s * q * (px - P) - q * px * fe
    return math.log(cash / E0), pending


def shifted(tr, ev, k, c):
    t2 = tr.copy()
    kind, a, b = ev["kind"][k], ev["ta"][k], ev["tb"][k]
    if kind == SP.KIND_OPEN:
        t2["entry"][b] = c
    elif kind == SP.KIND_CLOSE:
        t2["exit"][a] = c
    else:
        t2["exit"][a] = c
        t2["entry"][b] = c
    return t2


# ------------------------------------------------------------------------------------------------ score
def test_events_structure(setup):
    _, L, ca, tr, pr = setup
    ev = pr["events"]
    assert list(ev["u"]) == [8, 75, 100, 130, 170, 236, 290, 352, 356]
    assert [SP.KIND_NAMES[k] for k in ev["kind"]] == ["OPEN", "CLOSE", "OPEN", "REVERSAL", "CLOSE", "OPEN",
                                                       "REVERSAL", "CLOSE", "OPEN"]
    assert list(ev["from_side"]) == [0, 1, 0, -1, 1, 0, -1, 1, 0]
    assert list(ev["to_side"]) == [1, 0, -1, 1, 0, -1, 1, 0, -1]


def test_zero_shift_is_zero(setup):
    pr = setup[4]
    z = 15
    assert np.all(pr["status"][:, z] == SP.OK)
    assert np.all(pr["dG"][:, z] == 0.0)


def test_local_algebra_matches_independent_simulation(setup):
    m, L, ca, tr, pr = setup
    ev = pr["events"]
    g0, p0 = sim(m, L, tr)
    assert not p0
    assert abs(SP.source_log_growth(pr) - g0) < 1e-12
    n_ok = n_pend = 0
    for k in range(len(ev["u"])):
        for b, d in enumerate(range(-15, 16)):
            st = pr["status"][k, b]
            if st not in (SP.OK, SP.PENDING_FUNDING):
                continue
            g1, p1 = sim(m, L, shifted(tr, ev, k, int(ev["u"][k] + d)))
            if st == SP.OK:
                assert not p1
                assert abs((g1 - g0) - pr["dG"][k, b]) < 1e-12, (k, d)
                n_ok += 1
            else:
                assert p1 and np.isnan(pr["dG"][k, b])
                n_pend += 1
    assert n_ok > 150 and n_pend >= 2


def test_capital_does_not_change_dG(setup):
    m, L, ca, tr, pr = setup
    ev = pr["events"]
    for k, d in ((1, -3), (3, 4), (6, -2)):
        t2 = shifted(tr, ev, k, int(ev["u"][k] + d))
        a = sim(m, L, t2, 1e4)[0] - sim(m, L, tr, 1e4)[0]
        b = sim(m, L, t2, 3.7e9)[0] - sim(m, L, tr, 3.7e9)[0]
        assert abs(a - b) < 1e-12
    assert "E" not in inspect.signature(SP.build_profiles).parameters


def test_constant_price_constant_fee_no_funding_gives_zero():
    m = mk_market(start="2026-01-01T00:00", const_px=100_000.0, settle_every=0)
    ca = CV.build_cost_arrays(m, len(m) - 1)
    pr = SP.build_profiles(ca, trades(BASE_TRADES), -15, 15)
    ok = pr["status"] == SP.OK
    assert ok.sum() > 100
    assert np.max(np.abs(pr["dG"][ok])) < 1e-14


def test_funding_signs_long_short():
    rates = np.zeros(6)
    rates[2] = 1e-4                                 # positive rate at minute 120: longs pay, shorts receive
    m = mk_market(start="2026-01-01T00:00", const_px=100_000.0, rates=rates)
    ca = CV.build_cost_arrays(m, len(m) - 1)
    for side in (1, -1):
        pr = SP.build_profiles(ca, trades([(100, 130, side, False)]), -15, 15)
        b0 = 15
        fund0 = pr["comp"][0, b0, 2]                 # event 0 = OPEN at 100 -> trade b components at col 5..
        fund_b = pr["comp"][0, b0, 7]
        assert np.isnan(fund0)
        assert np.sign(fund_b) == -side
        # closing before the settlement minute removes the funding: better for the long, worse for the short
        k_close = 1
        b_before = 15 + (115 - 130)
        assert pr["status"][k_close, b_before] == SP.OK
        assert np.sign(pr["dG"][k_close, b_before]) == side


def test_reversal_moves_both_fills_with_both_fees(setup):
    m, L, ca, tr, pr = setup
    k = 3                                            # reversal at 130 (SHORT -> LONG)
    b = 15 + 2
    c = 132
    comp = pr["comp"][k, b]
    f = ca.fee[c]
    P_b = m.open[c]
    # trade a (old SHORT, entry 100) pays its entry fee + the exit fee at c; trade b (new LONG) the entry fee at c
    exp_a_fee = (-ca.fee[100] * m.open[100] - f * P_b) / (m.open[100] * (1 + ca.fee[100]))
    assert abs(comp[1] - exp_a_fee) < 1e-15
    assert abs(comp[6] - (-ca.fee[c] * P_b - ca.fee[170] * m.open[170]) / (P_b * (1 + f))) < 1e-15
    assert abs(comp[5] - (m.open[170] - P_b) / (P_b * (1 + f))) < 1e-15     # sizing of the new side at c
    assert np.isfinite(comp[4]) and np.isfinite(comp[9])


def test_settlement_and_uncertain_fee_minutes_not_removed(setup):
    m, L, ca, tr, pr = setup
    old = horizon(m)
    assert not old.exe[60] and ca.exe_ok[60]                    # settlement minute: excluded by the old grid only
    assert not old.exe[150] and ca.exe_ok[150]                  # 03:30 in the 02:00-06:00 tariff window
    from hlhist.fees import FeeResolver
    fr = FeeResolver()
    for i in (59, 60, 150, 299, 300, 330):
        assert ca.fee[i] == fr.rate(int(m.t_ns[i]), "taker", on_uncertain="max").rate
    assert ca.fee[150] == 0.00045 and ca.fee_uncertain[150]
    assert ca.fee[30] == 0.00035 and not ca.fee_uncertain[30]
    st = pr["status"]
    ev = pr["events"]
    cand = ev["u"][:, None] + np.arange(-15, 16)[None, :]
    in_win = (cand >= 60) & (cand < 300)
    assert np.any((st == SP.OK) & in_win)
    at_settle = np.isin(cand, [60, 120, 180, 240, 300])
    assert np.all(np.isin(st[at_settle], [SP.OK, SP.PENDING_FUNDING, SP.ORDER_COINCIDENT, SP.ORDER_CROSSING]))


def test_boundary_funding_charge_receipt_reversal(setup):
    m, L, ca, tr, pr = setup
    ev = pr["events"]
    d = np.arange(-15, 16)
    for k in range(len(ev["u"])):
        for b in range(31):
            c = int(ev["u"][k] + d[b])
            if not (0 <= c < len(m)) or not ca.has_settle[c] or pr["status"][k, b] not in (SP.OK, SP.PENDING_FUNDING):
                continue
            F = ca.Fm[c]
            kind = ev["kind"][k]
            if kind == SP.KIND_REVERSAL:
                assert pr["status"][k, b] == SP.PENDING_FUNDING         # never independent double charge
                assert np.isfinite(pr["dG_diag"][k, b]).all()
            else:
                side = ev["from_side"][k] if kind == SP.KIND_CLOSE else ev["to_side"][k]
                a = -side * F
                if a < 0:
                    assert pr["status"][k, b] == SP.OK                  # charge booked: never avoided
                    col = 3 if kind == SP.KIND_CLOSE else 8
                    assert pr["comp"][k, b, col] < 0
                else:
                    assert pr["status"][k, b] == SP.PENDING_FUNDING     # receipt: undecided, no final score
                    assert np.isnan(pr["dG"][k, b])


def test_boundary_receipt_is_pending_charge_is_booked():
    rates = np.zeros(6)
    rates[2] = 1e-4                                  # minute 120: longs pay, shorts receive
    m = mk_market(start="2026-01-01T00:00", const_px=100_000.0, rates=rates)
    ca = CV.build_cost_arrays(m, len(m) - 1)
    b120 = 15 + (120 - 125)
    for side, exp in ((1, SP.OK), (-1, SP.PENDING_FUNDING)):
        pr = SP.build_profiles(ca, trades([(125, 200, side, False)]), -15, 15)    # OPEN at 125 -> 120
        assert pr["status"][0, b120] == exp
        g1, p1 = sim(m, len(m) - 1, trades([(120, 200, side, False)]))
        g0, _ = sim(m, len(m) - 1, trades([(125, 200, side, False)]))
        assert p1 == (exp == SP.PENDING_FUNDING)
        if exp == SP.OK:
            assert pr["comp"][0, b120, 8] < 0 and abs(pr["dG"][0, b120] - (g1 - g0)) < 1e-12
        else:
            dg = pr["dG_diag"][0, b120]
            assert np.isnan(pr["dG"][0, b120]) and np.all(np.isfinite(dg))
            assert dg[0] == pytest.approx(0.0, abs=1e-15)          # D1 before fill: the new short misses it
            assert dg[1] > 0 and dg[2] == pytest.approx(0.0, abs=1e-15)   # D2 receipt credited; D3 no charge
    pr = SP.build_profiles(ca, trades([(60, 115, -1, False)]), -15, 15)  # CLOSE SHORT 115 -> 120: receipt
    assert pr["status"][1, 15 + 5] == SP.PENDING_FUNDING
    pr = SP.build_profiles(ca, trades([(60, 115, 1, False)]), -15, 15)   # CLOSE LONG 115 -> 120: charge
    assert pr["status"][1, 15 + 5] == SP.OK and pr["comp"][1, 15 + 5, 3] < 0


def test_teacher_parameters_are_not_inputs(setup):
    m, L, ca, tr, pr = setup
    params = set(inspect.signature(SP.build_profiles).parameters)
    assert params == {"ca", "trades", "d_min", "d_max"}
    for bad in ("f", "K", "h_min", "epsilon", "budget"):
        with pytest.raises(TypeError):
            SP.build_profiles(ca, tr, -15, 15, **{bad: 1})
    src_a = {"trades": tr, "f": 0.25, "K": 124, "h_min": 0}
    src_b = {"trades": tr.copy(), "f": 97.4, "K": None, "h_min": 120, "epsilon": 0.3}
    pa, pb = SP.build_profiles(ca, src_a["trades"], -15, 15), SP.build_profiles(ca, src_b["trades"], -15, 15)
    assert np.array_equal(pa["status"], pb["status"]) and np.array_equal(pa["dG"], pb["dG"], equal_nan=True)


def test_shift_violating_old_min_hold_is_scored():
    m = mk_market(start="2026-01-01T00:00", settle_every=0)
    ca = CV.build_cost_arrays(m, len(m) - 1)
    pr2 = SP.build_profiles(ca, trades([(100, 110, 1, False)]), -15, 15)
    assert pr2["status"][1, 15 - 9] == SP.OK                     # exit at 101
    assert pr2["status"][1, 15 - 10] == SP.ORDER_COINCIDENT      # exit at 100 = entry
    assert pr2["status"][1, 15 - 11] == SP.ORDER_CROSSING


def test_horizon_gaps_and_unpriced(setup):
    m, L, ca, tr, pr = setup
    st = pr["status"]
    assert st[0, 15 - 8] == SP.OUT_OF_HORIZON                    # open 8 -> minute 0
    assert st[0, 15 - 7] == SP.OK                                # minute 1
    assert st[0, 15 + 4] == SP.NO_DATA and st[0, 15 + 5] == SP.NO_DATA and st[0, 15 + 6] == SP.NO_DATA  # 12, 13, 14
    assert st[7, 15 + 8] == SP.OUT_OF_HORIZON                    # close 352 -> 360 > L
    assert st[7, 15 + 4] == SP.ORDER_COINCIDENT                  # close 352 -> 356 = next open
    m2 = mk_market(unpriced_minute=120)
    ca2 = CV.build_cost_arrays(m2, len(m2) - 1)
    assert ca2.meta["unpriced_settlement_minutes"] == 1
    pr2 = SP.build_profiles(ca2, trades(BASE_TRADES), -15, 15)
    assert pr2["base_status"][1] == SP.NO_FUNDING_PRICE         # SHORT 100 -> 130 holds through minute 120
    assert pr2["base_status"][2] == SP.OK
    s2 = pr2["status"][2]                                        # OPEN 100: its trade is unscorable -> no score
    assert np.all(np.isin(s2, [SP.BASE_UNSCORABLE, SP.ORDER_COINCIDENT, SP.ORDER_CROSSING]))
    assert np.all(np.isnan(pr2["dG"][2]))
    s4 = pr2["status"][4]                                        # CLOSE 170 of the LONG 130 -> 170: still scored
    assert np.sum(s4 == SP.OK) > 0


def test_positive_dG_kept_and_no_certificate(setup):
    pr = setup[4]
    ok = pr["status"] == SP.OK
    assert np.any(pr["dG"][ok] > 1e-6)                           # source moment not the maximum: kept, not clipped
    assert "optimum" not in json.dumps(CV.POLICY).lower()


# ------------------------------------------------------------------------------------------------ labels
def test_tau_has_no_default(setup):
    pr = setup[4]
    assert inspect.signature(SL.event_weights).parameters["tau"].default is inspect.Parameter.empty
    assert inspect.signature(SL.soft_position_labels).parameters["tau"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        SL.event_weights(pr)
    for bad in (None, True, "1"):
        with pytest.raises(TypeError):
            SL.event_weights(pr, bad)
    for bad in (0.0, -1e-3, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            SL.event_weights(pr, bad)
    cfg = json.loads((ROOT / "configs" / "target_engineering_soft_position_v1.json").read_text())
    assert cfg["undecided"]["tau"] is None and cfg["undecided"]["collision_policy"] is None


def test_weights_softmax_stable_and_asymmetric(setup):
    pr = setup[4]
    tau = 1e-3                                                   # fixture value only
    W, evs = SL.event_weights(pr, tau)
    for k in np.flatnonzero(evs == SL.EV_READY):
        ok = pr["status"][k] == SP.OK
        assert abs(W[k].sum() - 1) < 1e-12 and np.all(W[k][~ok] == 0)
        x = pr["dG"][k][ok] / tau
        ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
        assert np.allclose(W[k][ok], ref, rtol=0, atol=1e-15)
    # huge scale does not overflow
    W2, _ = SL.event_weights(pr, 1e-12)
    assert np.all(np.isfinite(W2[evs == SL.EV_READY]))
    # no symmetry imposed: some ready event has w(+d) != w(-d)
    r = np.flatnonzero(evs == SL.EV_READY)
    assert np.any(np.abs(W[r, 16:] - W[r, 14::-1]) > 1e-6)


def test_soft_labels_mass_classes_and_collisions(setup):
    m, L, ca, tr, pr = setup
    sa = SP.side_after(tr, len(m))
    lab = SL.soft_position_labels(pr, sa, L, 1e-3)
    q, rs = lab["q"], lab["row_status"]
    col = lab["collisions"]
    # close 75 / open 100 (gap 25) and close 352 / open 356 collide; 236 / 290 do not
    assert col["involved"][1] and col["involved"][2] and col["involved"][7] and col["involved"][8]
    assert not col["involved"][5]
    assert np.all(np.isnan(q[rs & SL.ROW_PENDING_COLLISION > 0]))
    defined = rs <= SL.ROW_SOFT
    chk = SL.check_targets(q, defined)
    assert chk["ok"] and chk["defined"] == defined.sum()
    # hard rows = source side one-hot
    hard = rs == SL.ROW_HARD
    cls = SL.side_class(sa[1:L + 1])
    assert np.all(q[hard, :].argmax(1) == cls[hard]) and np.all(q[hard].max(1) == 1.0)
    # SHORT <-> LONG reversal (event 6 at 290, not colliding, not pending at tau scale): FLAT mass stays 0
    span = slice(int(col["cmin"][6]) - 1, int(col["cmax"][6]) - 1)
    if lab["event_state"][6] == 0:
        assert np.all(q[span, 0] == 0.0) and np.all(rs[span] == SL.ROW_SOFT)
    with pytest.raises(NotImplementedError):
        SL.soft_position_labels(pr, sa, L, 1e-3, collision_policy="split_half")


def test_const_flat_control_has_no_events():
    m = mk_market()
    ca = CV.build_cost_arrays(m, len(m) - 1)
    pr = SP.build_profiles(ca, trades([]), -15, 15)
    assert pr["status"].shape == (0, 31)
    lab = SL.soft_position_labels(pr, SP.side_after(trades([]), len(m)), len(m) - 1, 1e-3)
    assert np.all(lab["q"][:, 0] == 1.0) and np.all(lab["row_status"] == SL.ROW_HARD)


def test_side_after_matches_reference_side(setup):
    m, L, ca, tr, pr = setup
    from trilevel_v1 import oracle_budget as ob
    from trilevel_v1.students.market_only.labels import reference_side
    g = ob.prepare(horizon(m), terminal="mtm_v2")
    assert np.array_equal(SP.side_after(tr, len(m)), reference_side(g, tr))


def test_thread_count_does_not_change_results(setup):
    import numba
    m, L, ca, tr, pr = setup
    n0 = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        p1 = SP.build_profiles(ca, tr, -15, 15)
    finally:
        numba.set_num_threads(n0)
    assert np.array_equal(p1["status"], pr["status"]) and np.array_equal(p1["dG"], pr["dG"], equal_nan=True)
    assert np.array_equal(p1["dG_diag"], pr["dG_diag"], equal_nan=True)


def test_historical_policy_untouched():
    m = mk_market()
    hz = horizon(m)
    assert not hz.exe[hz.settle_min].any()                       # old grid still excludes settlement minutes
    assert hz.flags["fee_uncertain_minutes"] == 240


def test_export_refuses_without_decisions(capsys):
    from trilevel_v1.target_eng import run
    assert run.main(["--export-labels"]) == 2
    assert "REFUSED" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ soft CE
def test_soft_ce_matches_hard_ce_and_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from trilevel_v1.target_eng import soft_ce
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 3, generator=g, dtype=torch.float32, requires_grad=True)
    y = torch.randint(0, 3, (64,), generator=g)
    q = F.one_hot(y, 3).float()
    soft_ce.validate_targets(q)
    l_soft = soft_ce.soft_loss(logits, q)
    gs = torch.autograd.grad(l_soft, logits)[0]
    l_hard = F.cross_entropy(logits.float(), y)
    gh = torch.autograd.grad(l_hard, logits)[0]
    assert torch.allclose(l_soft, l_hard, atol=1e-6) and torch.allclose(gs, gh, atol=1e-7)
    from trilevel_v1.students.market_only.train import loss_rows
    assert torch.allclose(soft_ce.soft_loss_rows(logits, q), loss_rows(logits, y), atol=1e-6)
    qs = torch.softmax(torch.randn(64, 3, generator=g), -1)
    assert torch.allclose(soft_ce.soft_loss_rows(logits, qs), soft_ce.torch_ce_prob_targets(logits, qs), atol=1e-6)
    for bad in (torch.full((4, 3), float("nan")), torch.ones(4, 3), torch.ones(4, 2) / 2):
        with pytest.raises(ValueError):
            soft_ce.validate_targets(bad)
