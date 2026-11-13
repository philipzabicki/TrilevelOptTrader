"""Joint ordered shift inference + approved boundary funding v2 (docs/target_engineering_soft_position_contract.md §9–§13).

Synthetic periods only. Independent references: a brute-force enumeration of every ordered schedule of small
families, each scored by a direct cash simulation (fees from hlhist.fees FeeResolver on_uncertain="max", funding
settlement by settlement, the approved order of the single settlement and the fill applied explicitly) — not the
prefix algebra or the factor helper of the kernel."""
from __future__ import annotations

import inspect
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.market import horizon
from trilevel_v1.target_eng import costs_v1 as CV
from trilevel_v1.target_eng import joint_shift as JS
from trilevel_v1.target_eng import shift_profiles as SP
from trilevel_v1.target_eng import soft_labels as SL

from test_target_engineering_soft_position import BASE_TRADES, NS_MIN, mk_market, trades

ROOT = Path(__file__).resolve().parents[1]
V2 = CV.SCORING_POLICY_V2
TAU = 1e-3          # the approved common value (also used as the fixture value)


# ------------------------------------------------------------------------------------------------ independent sim
def sim2(m, L, tr, E0=10_000.0, order="approved"):
    """Cash simulation of a whole schedule under the approved boundary rule. order="approved": a charge of the old
    side is paid before the new sizing, a charge of the new side after it; a receipt at a boundary is not credited.
    Other orders exist only to show that the test distinguishes them: "old_after_sizing" (old side's charge paid
    after sizing the new side), "double" (both sides charged at a reversal, receipts credited as charges)."""
    from hlhist.fees import FeeResolver
    fr = FeeResolver()
    t = m.t_ns
    fee = lambda i: fr.rate(int(t[i]), "taker", on_uncertain="max").rate   # noqa: E731
    sx = ((m.settle_ns - t[0]) // NS_MIN).astype(int)
    sF = m.ref_px * m.rate
    cash = E0
    carry = 0.0                                   # charge of the old side not yet paid (wrong-order variant)
    for (j, e, s, term) in list(tr):
        j, e, s = int(j), int(e), float(s)
        P, f = m.open[j], fee(j)
        q = cash / (P * (1 + f))
        cash -= q * P * f
        cash += carry
        carry = 0.0
        for x, F in zip(sx, sF):
            if x == j:
                a = -s * q * F
                if a < 0 or order == "double":
                    cash += -abs(a) if order == "double" else a
        end = L + 1 if term else e
        for x, F in zip(sx, sF):
            if j < x < end:
                cash += -s * q * F
        if term:
            cash += s * q * (m.close[L] - P)
        else:
            px, fe = m.open[e], fee(e)
            cash += s * q * (px - P) - q * px * fe
            for x, F in zip(sx, sF):
                if x == e:
                    a = -s * q * F
                    if order == "double":
                        cash += -abs(a)
                    elif a < 0:
                        if order == "old_after_sizing":
                            carry += a
                        else:
                            cash += a
    cash += carry
    return math.log(cash / E0)


def schedule_trades(ev, T, L):
    """Trades of an ordered schedule T (one moment per change) with the source sides."""
    rows = []
    M = len(T)
    for k in range(M):
        s = int(ev["to_side"][k])
        if s == 0:
            continue
        if k + 1 < M:
            rows.append((int(T[k]), int(T[k + 1]), s, False))
        else:
            rows.append((int(T[k]), L + 1, s, True))
    return trades(rows)


def brute_force(m, L, tr, dmin, dmax, tau):
    """Enumerate every ordered schedule (own domain rule: 1 <= c <= L, valid[c] and valid[c - 1], finite open)."""
    ev = SP.events_of(tr, L)
    u = ev["u"]
    valid = np.asarray(m.valid, bool)
    doms = [[c for c in range(int(x) + dmin, int(x) + dmax + 1)
             if 1 <= c <= L and valid[c] and valid[c - 1] and np.isfinite(m.open[c])] for x in u]
    scheds, G = [], []
    for T in itertools.product(*doms):
        if all(T[i] < T[i + 1] for i in range(len(T) - 1)):
            scheds.append(T)
            G.append(sim2(m, L, schedule_trades(ev, T, L)))
    G = np.array(G)
    g0 = sim2(m, L, tr)
    S = np.array(scheds)
    logw = (G - g0) / tau
    mx = logw.max()
    w = np.exp(logw - mx)
    Z = w.sum()
    P = w / Z
    M = len(u)
    B = dmax - dmin + 1
    rho = np.zeros((M, B))
    for k in range(M):
        np.add.at(rho[k], S[:, k] - u[k] - dmin, P)
    # direct average of the minute positions over the full paths: row t -> position during minute p = t + 1
    sides = np.r_[int(ev["from_side"][0]), ev["to_side"].astype(int)]
    cls_of = np.where(sides > 0, 1, np.where(sides < 0, 2, 0))
    p = np.arange(1, L + 1)
    q = np.zeros((L, 3))
    for T, pw in zip(S, P):
        n_done = np.searchsorted(T, p, side="right")
        np.add.at(q, (p - 1, cls_of[n_done]), pw)
    return {"rho": rho, "q": q, "logZ": float(mx + math.log(Z)), "n": len(S), "g0": g0, "S": S, "P": P}


# family A: OPEN 56, CLOSE 60, OPEN 62, REVERSAL 66, CLOSE 70 — overlapping domains, a FLAT segment, the start of
# the 02:00 fee-uncertainty window at minute 60, a settlement every 2 minutes with random signs
FAM_A = [(56, 60, 1, False), (62, 66, -1, False), (66, 70, 1, False)]
# family B: OPEN 56, REVERSAL 60, CLOSE 64, OPEN 76 terminal SHORT (open position at the end, horizon cut at L = 79)
FAM_B = [(56, 60, 1, False), (60, 64, -1, False), (76, 80, -1, True)]


@pytest.fixture(scope="module")
def fam():
    out = {}
    for nm, rows, n, d in (("A", FAM_A, 120, 3), ("B", FAM_B, 80, 4)):
        m = mk_market(n=n, seed=11, settle_every=2)
        L = len(m) - 1
        ca = CV.build_cost_arrays(m, L)
        tr = trades(rows)
        out[nm] = (m, L, ca, tr, d, JS.joint_inference(ca, tr, -d, d, TAU), brute_force(m, L, tr, -d, d, TAU))
    return out


# ------------------------------------------------------------------------------------------------ 1, 2, 6, 12
@pytest.mark.parametrize("nm", ["A", "B"])
def test_full_enumeration_matches_forward_backward(fam, nm):
    m, L, ca, tr, d, r, bf = fam[nm]
    assert bf["n"] > 500
    assert abs(r["logZ"] - bf["logZ"]) < 1e-8
    assert np.max(np.abs(r["rho"] - bf["rho"])) < 1e-9
    assert np.max(np.abs(r["q"] - bf["q"])) < 1e-9
    assert abs(JS.source_log_growth(r) - bf["g0"]) < 1e-12
    c = r["checks"]
    assert c["rho_max_abs_mass_err"] < 1e-12 and c["labels_max_abs_mass_err"] < 1e-12
    assert c["labels_min"] >= 0.0 and c["rho_min"] >= 0.0 and c["labels_finite"]
    assert c["pair_marginal_row_vs_rho_max_abs"] < 1e-12 and c["logZ_fwd_bwd_abs_diff"] < 1e-9


@pytest.mark.parametrize("nm", ["A", "B"])
def test_enumerated_schedules_keep_order_kinds_range_horizon(fam, nm):
    m, L, ca, tr, d, r, bf = fam[nm]
    S, u = bf["S"], r["events"]["u"]
    assert np.all(np.diff(S, axis=1) > 0)
    assert np.all(np.abs(S - u[None, :]) <= d) and S.min() >= 1 and S.max() <= L
    # the forward-backward support never leaves the domains; mass on every schedule kind is positive
    assert r["checks"]["rho_outside_domain_max"] == 0.0
    assert r["checks"]["support_lo_increasing"] and r["checks"]["support_hi_increasing"]
    if nm == "B":
        assert r["dom_status"][-1, -1] == JS.D_OUT_OF_HORIZON           # 76 + 4 = 80 > L = 79
        assert np.all(r["rho"][r["dom_status"] == JS.D_OUT_OF_HORIZON] == 0.0)


def test_terminal_open_position_flat_segments_and_start(fam):
    m, L, ca, tr, d, r, bf = fam["B"]
    # labels before every possible first change are FLAT, after the last possible change the terminal side
    assert np.allclose(r["q"][: 56 - d - 1, 0], 1.0, rtol=0, atol=1e-12)
    assert np.all(r["q"][: 56 - d - 1, 1:] == 0.0)
    assert np.allclose(r["q"][L - 1:, 2], 1.0, rtol=0, atol=1e-12)
    # terminal factor: valuation at close[L] without an exit fee (hand formula: entry boundary min(F, 0) of the
    # SHORT, signed interior funding up to minute L inclusive)
    from hlhist.fees import FeeResolver
    fr = FeeResolver()
    j = 76
    P, f = m.open[j], fr.rate(int(m.t_ns[j]), "taker", on_uncertain="max").rate
    sx = ((m.settle_ns - m.t_ns[0]) // NS_MIN).astype(int)
    F = (m.ref_px * m.rate)
    fund = sum(-(-1) * F[i] for i in range(len(sx)) if j < sx[i] <= L) + sum(min(F[i], 0.0) * 1.0
                                                                            for i in range(len(sx)) if sx[i] == j)
    mm = 1 + (-(m.close[L] - P) - f * P + fund) / (P * (1 + f))
    assert abs(r["gend_src"] - math.log(mm)) < 1e-12
    mA, LA, caA, trA, dA, rA, bfA = fam["A"]
    flat = rA["events"]["to_side"][1] == 0                               # CLOSE 60 -> OPEN 62: FLAT segment
    assert flat and rA["gsrc"][1] == 0.0


# ------------------------------------------------------------------------------------------------ 3
def test_joint_move_valid_where_single_move_conflicts():
    m = mk_market(start="2026-01-01T00:00", const_px=100_000.0, settle_every=0)
    ca = CV.build_cost_arrays(m, len(m) - 1)
    tr = trades([(100, 106, 1, False)])                                  # entry 12:00-like 100, exit 106
    pr = SP.build_profiles(ca, tr, -15, 15, V2)
    assert pr["status"][0, 15 + 8] == SP.ORDER_CROSSING                  # entry 108 vs the frozen exit 106
    r = JS.joint_inference(ca, tr, -15, 15, TAU)
    assert r["rho"][0, 15 + 8] > 0.0 and r["rho"][1, 15 + 6] > 0.0       # entry 108 / exit 112 carry mass
    # with constant price / fee and no funding every ordered pair is equally good -> uniform over the pairs
    a = 100 + np.arange(-15, 16)
    b = 106 + np.arange(-15, 16)
    npairs = (a[:, None] < b[None, :]).sum()
    assert abs(r["rho"][0, 15 + 8] - (b > 108).sum() / npairs) < 1e-12


# ------------------------------------------------------------------------------------------------ 4, 11
def test_joint_pair_score_matches_cash_simulation_and_capital_free(fam):
    m, L, ca, tr, d, r, bf = fam["A"]
    ev = r["events"]
    for T in ([53, 61, 63, 64, 73], [59, 60, 65, 69, 70], [57, 58, 59, 63, 67]):
        t2 = schedule_trades(ev, T, L)
        g_a = sim2(m, L, t2, 1e4) - sim2(m, L, tr, 1e4)
        g_b = sim2(m, L, t2, 3.7e9) - sim2(m, L, tr, 3.7e9)
        assert abs(g_a - g_b) < 1e-12
        i = np.flatnonzero(np.all(bf["S"] == np.array(T), axis=1))[0]
        assert abs(math.log(bf["P"][i]) - (g_a / TAU - bf["logZ"])) < 1e-8
    params = set(inspect.signature(JS.joint_inference).parameters)
    assert params == {"ca", "trades", "d_min", "d_max", "tau", "chunk_layers", "restrict_domain"}
    for bad in ("f", "K", "h_min", "epsilon", "budget", "E"):
        with pytest.raises(TypeError):
            JS.joint_inference(ca, tr, -3, 3, TAU, **{bad: 1})


# ------------------------------------------------------------------------------------------------ 5
def test_conditional_with_frozen_neighbours_is_single_profile_softmax():
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    tr = trades(BASE_TRADES)
    pr = SP.build_profiles(ca, tr, -15, 15, V2)
    M = pr["status"].shape[0]
    assert not np.any(pr["status"] == SP.PENDING_FUNDING)              # v2: nothing pending
    rf = JS.joint_inference(ca, tr, -15, 15, TAU)
    diff = 0.0
    for k in range(M):
        restrict = np.zeros((M, 31), bool)
        restrict[:, 15] = True
        restrict[k, :] = True
        r = JS.joint_inference(ca, tr, -15, 15, TAU, restrict_domain=restrict)
        ok = pr["status"][k] == SP.OK
        x = pr["dG"][k][ok] / TAU
        w = np.exp(x - x.max())
        w /= w.sum()
        assert np.max(np.abs(r["rho"][k][ok] - w)) < 1e-10, k
        assert np.all(r["rho"][k][~ok] == 0.0)
        diff = max(diff, float(np.max(np.abs(rf["rho"][k] - r["rho"][k]))))
    assert diff > 1e-3            # the free marginals of the chain differ from the conditional ones (not an error)


# ------------------------------------------------------------------------------------------------ 7, 8, 9
def _const_market(rate_at_100):
    rates = np.zeros(4)
    rates[1] = rate_at_100                                               # settlements at 0, 100, 200, 300
    return mk_market(start="2026-01-01T00:00", n=400, const_px=100_000.0, settle_every=100, rates=rates)


@pytest.mark.parametrize("old,new,rate,payer", [(1, -1, 1e-4, "old"), (-1, 1, 1e-4, "new"),
                                                (1, -1, -1e-4, "new"), (-1, 1, -1e-4, "old")])
def test_reversal_funding_four_cases(old, new, rate, payer):
    m = _const_market(rate)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    tr = trades([(50, 100, old, False), (100, 150, new, False)])         # reversal on the settlement minute 100
    r = JS.joint_inference(ca, tr, -15, 15, TAU)
    G = JS.source_log_growth(r)
    assert abs(G - sim2(m, L, tr)) < 1e-12
    # hand formula with the approved order (constant price P, fee f, one settlement F at the reversal)
    P, f, F = 100_000.0, float(ca.fee[100]), 100_000.0 * rate
    E = 1.0
    q1 = E / (P * (1 + f))
    E = E - q1 * P * f - q1 * P * f                                      # entry + exit fee, no price change
    if payer == "old":
        E -= q1 * abs(F)                                                 # old side pays BEFORE the new sizing
    q2 = E / (P * (1 + f))
    E -= q2 * P * f
    if payer == "new":
        E -= q2 * abs(F)                                                 # new side pays AFTER its sizing
    E -= q2 * P * f
    assert abs(G - math.log(E)) < 1e-12
    # the test distinguishes the wrong orders / a double payment
    if payer == "old":
        assert abs(sim2(m, L, tr, order="old_after_sizing") - G) > 1e-12
    assert abs(sim2(m, L, tr, order="double") - G) > 1e-9
    # and exactly one payment: the zero-rate market differs by one charge only
    m0 = _const_market(0.0)
    G0 = JS.source_log_growth(JS.joint_inference(CV.build_cost_arrays(m0, L), tr, -15, 15, TAU))
    assert G < G0


@pytest.mark.parametrize("side,rate", [(1, 1e-4), (1, -1e-4), (-1, 1e-4), (-1, -1e-4)])
def test_plain_entry_exit_charge_booked_receipt_not_credited_interior_kept(side, rate):
    m = _const_market(rate)
    m0 = _const_market(0.0)
    L = len(m) - 1
    for tr in (trades([(100, 150, side, False)]), trades([(50, 100, side, False)])):   # entry / exit on 100
        G = JS.source_log_growth(JS.joint_inference(CV.build_cost_arrays(m, L), tr, -15, 15, TAU))
        G0 = JS.source_log_growth(JS.joint_inference(CV.build_cost_arrays(m0, L), tr, -15, 15, TAU))
        charge = -side * rate < 0
        assert (G < G0) if charge else (G == G0)                       # receipt at the boundary: not credited
        assert abs(G - sim2(m, L, tr)) < 1e-12
    tr = trades([(50, 150, side, False)])                               # holding through minute 100: signed
    G = JS.source_log_growth(JS.joint_inference(CV.build_cost_arrays(m, L), tr, -15, 15, TAU))
    G0 = JS.source_log_growth(JS.joint_inference(CV.build_cost_arrays(m0, L), tr, -15, 15, TAU))
    assert (G > G0) if -side * rate > 0 else (G < G0)                  # interior receipts are kept


def test_v2_profiles_equal_former_d3_and_have_no_pending():
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    tr = trades(BASE_TRADES)
    p1 = SP.build_profiles(ca, tr, -15, 15, CV.SCORING_POLICY)
    p2 = SP.build_profiles(ca, tr, -15, 15, V2)
    assert not np.any(p2["status"] == SP.PENDING_FUNDING) and np.any(p1["status"] == SP.PENDING_FUNDING)
    pend = p1["status"] == SP.PENDING_FUNDING
    assert np.allclose(p2["dG"][pend], p1["dG_diag"][pend][:, 2], rtol=0, atol=1e-14)
    ok = p1["status"] == SP.OK
    assert np.array_equal(p2["dG"][ok], p1["dG"][ok])
    with pytest.raises(ValueError):
        SP.build_profiles(ca, tr, -15, 15, "continuous_shift_score_v9")


# ------------------------------------------------------------------------------------------------ 10
def test_worst_of_two_fee_both_fills_and_sizing(fam):
    m, L, ca, tr, d, r, bf = fam["A"]
    assert ca.fee[60] == 0.00045 and ca.fee_uncertain[60] and ca.fee[59] == 0.00035
    # the enumeration straddles the window start (domains 53..73) and matches the cash simulation (both fills,
    # the entry rate in the sizing reserve) -> test_full_enumeration_matches_forward_backward; here: sizing reserve
    trA = trades([(60, 70, 1, False)])
    mm = mk_market(n=120, seed=11, settle_every=0)
    caA = CV.build_cost_arrays(mm, len(mm) - 1)
    G = JS.source_log_growth(JS.joint_inference(caA, trA, -3, 3, TAU))
    P, P2 = mm.open[60], mm.open[70]
    hand = math.log(1 + ((P2 - P) - 0.00045 * P - 0.00045 * P2) / (P * (1 + 0.00045)))
    assert abs(G - hand) < 1e-12


# ------------------------------------------------------------------------------------------------ 14
def test_missing_prices_are_errors_not_zero():
    m = mk_market(start="2026-01-01T00:00", settle_every=0, gap=(100,))
    ca = CV.build_cost_arrays(m, len(m) - 1)
    with pytest.raises(JS.JointFamilyError, match="not in its domain"):
        JS.joint_inference(ca, trades([(100, 130, 1, False)]), -15, 15, TAU)
    m2 = mk_market(unpriced_minute=120)
    ca2 = CV.build_cost_arrays(m2, len(m2) - 1)
    with pytest.raises(JS.JointFamilyError, match="not priced"):
        JS.joint_inference(ca2, trades([(100, 130, -1, False)]), -15, 15, TAU)
    # a shifted pair crossing the unpriced settlement is a pricing failure, reported (the export refuses)
    r = JS.joint_inference(ca2, trades([(100, 118, -1, False)]), -15, 15, TAU)
    s = JS.pair_count_summary(r)
    assert s["pairs_unpriced_funding"] > 0 and s["pricing_failures"] > 0
    from trilevel_v1.target_eng import run
    cfg = run.load_config()
    gate = run.export_gate(cfg, r, s)
    assert gate["status"] != "COMPLETE" and any("pricing" in x for x in gate["reasons"])


def test_no_leak_past_the_end():
    m = mk_market(n=80, seed=11, settle_every=2)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    r = JS.joint_inference(ca, trades(FAM_B), -15, 15, TAU)
    assert r["q"].shape == (L, 3)
    c = r["events"]["u"][:, None] + np.arange(-15, 16)[None, :]
    assert np.all(r["rho"][c > L] == 0.0) and np.all(r["rho"][c < 1] == 0.0)


# ------------------------------------------------------------------------------------------------ 15
def test_chunks_threads_repeats_bitwise_identical():
    import numba
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    ca = CV.build_cost_arrays(m, L)
    tr = trades(BASE_TRADES)
    ref = JS.joint_inference(ca, tr, -15, 15, TAU)
    for ch in (1, 2, 3, 5, 100):
        r = JS.joint_inference(ca, tr, -15, 15, TAU, chunk_layers=ch)
        assert np.array_equal(r["q"], ref["q"]) and np.array_equal(r["rho"], ref["rho"]) and r["logZ"] == ref["logZ"]
        assert np.array_equal(r["pair_counts"], ref["pair_counts"])
    n0 = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        r = JS.joint_inference(ca, tr, -15, 15, TAU, chunk_layers=3)
    finally:
        numba.set_num_threads(n0)
    assert np.array_equal(r["q"], ref["q"]) and np.array_equal(r["rho"], ref["rho"])
    with pytest.raises(ValueError):
        JS.joint_inference(ca, tr, -15, 15, TAU, chunk_layers=0)


# ------------------------------------------------------------------------------------------------ 16
def test_single_change_reduces_to_previous_cdf_and_flat_source_has_no_events():
    m = mk_market(start="2026-01-01T00:00", n=300, seed=5, settle_every=7)
    L = len(m) - 1
    ca = CV.build_cost_arrays(m, L)
    tr = trades([(120, L + 1, 1, True)])                                 # one OPEN, open position at the end
    r = JS.joint_inference(ca, tr, -15, 15, TAU)
    pr = SP.build_profiles(ca, tr, -15, 15, V2)
    lab = SL.soft_position_labels(pr, SP.side_after(tr, len(m)), L, TAU)
    assert np.all(lab["row_status"] <= SL.ROW_SOFT)
    assert np.max(np.abs(r["q"] - lab["q"])) < 1e-12
    rf = JS.joint_inference(ca, trades([]), -15, 15, TAU)
    assert rf["M"] == 0 and np.all(rf["q"][:, 0] == 1.0) and np.all(rf["q"][:, 1:] == 0.0)


def test_tau_is_explicit_and_validated(fam):
    m, L, ca, tr, d, r, bf = fam["A"]
    assert inspect.signature(JS.joint_inference).parameters["tau"].default is inspect.Parameter.empty
    for bad in (None, True, "1e-3"):
        with pytest.raises(TypeError):
            JS.joint_inference(ca, tr, -3, 3, bad)
    for bad in (0.0, -1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            JS.joint_inference(ca, tr, -3, 3, bad)


def test_reversal_mixture_never_creates_flat(fam):
    m, L, ca, tr, d, r, bf = fam["B"]
    # REVERSAL 60 (LONG -> SHORT) sits between OPEN 56 and CLOSE 64 (d = 4): around it the paths are LONG / SHORT
    # / FLAT only through the neighbouring changes; FLAT mass at p equals P(T_1 > p) + P(T_3 <= p < T_4)
    ev = r["events"]
    assert SP.KIND_NAMES[ev["kind"][1]] == "REVERSAL"
    S, P = bf["S"], bf["P"]
    for p in range(55, 70):
        flat = P[(S[:, 0] > p) | ((S[:, 2] <= p) & (S[:, 3] > p))].sum()
        assert abs(r["q"][p - 1, 0] - flat) < 1e-9


# ------------------------------------------------------------------------------------------------ 17, 18
def test_config_records_tau_as_planning_decision():
    cfg = json.loads((ROOT / "configs" / "target_engineering_soft_position_v1.json").read_text(encoding="utf-8"))
    t = cfg["tau"]
    assert t["value"] == 0.001 and t["scope"] == "common_fixed" and t["units"] == "log_growth"
    assert t["provenance"] == "user_approved_planning_decision" and t["approved_on"] == "2026-11-13"
    assert t["tuned"] is False and t["revision_requires_user_agreement"] is True
    assert cfg["shift_range"]["provenance"] == "user_planning_assumption"
    assert "undecided" not in cfg or all(v is not None for k, v in cfg["undecided"].items() if k != "note")
    from trilevel_v1.target_eng import run
    reg = run.planning_decisions(cfg)
    assert reg["tau"]["value"] == 0.001 and reg["tau"]["tuned"] is False
    assert "not a theoretical constant" in reg["tau"]["meaning"]


def test_export_no_longer_blocked_by_decisions_but_by_bad_config(tmp_path, capsys):
    from trilevel_v1.target_eng import run
    cfg = run.load_config()
    assert run.validate_decisions(cfg)["tau"] == 0.001
    for mut in ({"value": 0.002}, {"tuned": True}, {"scope": "per_oracle"}, None):
        c2 = json.loads(json.dumps(cfg))
        if mut is None:
            del c2["tau"]
        else:
            c2["tau"].update(mut)
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(c2), encoding="utf-8")
        assert run.main(["--export-labels", "--config", str(p)]) == 2
        assert "REFUSED" in capsys.readouterr().out
    # a good family passes the gate
    m = mk_market(gap=(12, 13))
    L = int(horizon(m).L)
    r = JS.joint_inference(CV.build_cost_arrays(m, L), trades(BASE_TRADES), -15, 15, TAU)
    assert run.export_gate(cfg, r, JS.pair_count_summary(r))["status"] == "COMPLETE"
