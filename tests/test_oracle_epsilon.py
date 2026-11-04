"""Epsilon correction (relative log growth, v2) of the Oracle family: thresholds, edge cases, bounds statuses,
global vs local rule, units of Q, witnesses in the shared replay (docs/oracle_family_contract.md §5,
configs/oracle_epsilon_v2.json, instruction KOREKTA_EPSILON_LOG_GROWTH §8).

Tolerances fixed before running: thresholds 1e-12 absolute in log units (the closed forms are exact up to
float rounding); the v1 example 1e-7 (the instruction quotes 7 decimals); money as tests/test_oracle_v1.py."""
from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pytest

from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_epsilon as oe
from trilevel_v1.market import horizon
from trilevel_v1.replay import replay

from test_oracle_family import best, enum, fixtures, random_market
from test_oracle_v1 import close_enough, mk

E0 = 10_000.0
TOL = 1e-9


def G(e):
    return oe.growth(e, E0)


# 1 ---------------------------------------------------------------- epsilon = 0, ties, monotone sets
def test_v2_epsilon_zero_is_the_optimum_and_sets_grow():
    for m in fixtures(31, 4):
        hz = horizon(m)
        g = ob.prepare(hz)
        for K, h in ((None, 1), (1, 1), (2, 2)):
            paths, points, L = enum(m, K, h)
            g_star = G(ob.solve_family(g, K, h).objective)
            assert close_enough(math.exp(g_star) * E0, best(paths)[1])
            sets = []
            for eps in (0, 0.01, 0.05, 0.1, 0.25, 1):
                gmin = oe.g_min(max(g_star, 0.0), eps)
                sets.append({p[0] for p in paths if oe.admissible(G(p[1]), gmin, TOL)})
            assert any(abs(G(p[1]) - g_star) <= TOL for p in paths if p[0] in sets[0])
            assert all(abs(G(p[1]) - g_star) <= TOL for p in paths if p[0] in sets[0])
            for a, b in zip(sets, sets[1:]):
                assert a <= b


def test_v2_epsilon_zero_admits_exact_ties():
    o = [100_000.0, 100_000.0, 100_000.0, 101_500.0, 101_500.0]
    m = mk(o, closes=o)
    g = ob.prepare(horizon(m))
    s = ob.solve_family(g, None, 1)
    d = ob.state_at(g, ob._trades([]), 0)
    rows = {r["action"]: r for r in ob.action_values(g, d, None, 1)}
    thr = oe.g_min(G(s.objective), 0.0)
    assert oe.admissible(rows["wait"]["log_Q"], thr) and oe.admissible(rows["open_long"]["log_Q"], thr)
    assert oe.epsilon_required(G(s.objective), rows["wait"]["log_Q"], TOL)[0] == 0.0


# 2, 3, 4 -------------------------------------------------------- closed forms; v1 kept and distinguishable
def test_v2_thresholds_at_g_star_145():
    for eps, want in ((0.01, 143.55), (0.05, 137.75), (0.10, 130.5)):
        assert abs(oe.g_min(145.0, eps) - want) <= 1e-12


def test_v1_threshold_reproducible_and_not_swapped():
    v1 = oe.g_min(145.0, 0.05, oe.V1)
    assert abs(v1 - 144.9487067) <= 1e-7
    assert abs(oe.g_min(145.0, 0.05, oe.V2) - 137.75) <= 1e-12
    assert v1 != oe.g_min(145.0, 0.05, oe.V2)
    with pytest.raises(ValueError):
        oe.g_min(145.0, 0.05, "epsilon")            # missing / unknown unit is ambiguous, never guessed


def test_doubling_case_loses_6_7_percent_of_final_equity_not_10():
    g_star = math.log(2.0)                           # E_star = 2 * E_initial
    thr = oe.g_min(g_star, 0.10)
    assert abs(oe.wealth_loss_equivalent(0.10, g_star) - 0.066967) < 1e-6
    e_ok = 2 * E0 * (1 - 0.0669)                     # loses 6.69% of E_star: admissible
    e_bad = 2 * E0 * (1 - 0.0671)
    e_v1 = 2 * E0 * 0.90                             # the old reading of epsilon = 0.10
    assert oe.admissible(G(e_ok), thr) and not oe.admissible(G(e_bad), thr) and not oe.admissible(G(e_v1), thr)
    assert oe.admissible(G(e_v1), oe.g_min(g_star, 0.10, oe.V1), TOL)


# 5 ---------------------------------------------------------------- degenerate and invalid cases
def test_g_star_zero_flat_epsilon_one_and_non_positive_equity():
    m = random_market(np.random.default_rng(3), 40)
    g = ob.prepare(horizon(m))
    flat = ob.solve_family(g, 0, 1)                  # f = 0: FLAT control
    g0 = G(flat.objective)
    assert g0 == 0.0 and oe.degenerate(g0, TOL)
    for eps in (0, 0.25, 1):
        assert oe.g_min(g0, eps) == 0.0
    assert oe.epsilon_required(g0, 0.0, TOL)[0] is None            # no division by G_star = 0
    assert oe.growth_regret_fraction(g0, 0.0, TOL) is None
    assert oe.g_min(37.5, 1.0) == 0.0                              # epsilon = 1: keep E >= E_initial
    for bad in (0.0, -5.0, math.nan, math.inf):
        assert oe.growth(bad, E0) is None and not oe.admissible(oe.growth(bad, E0), 0.0)
    with pytest.raises(ValueError):
        oe.g_min(-0.5, 0.1)                                         # negative optimum although FLAT is legal
    with pytest.raises(ValueError):
        oe.g_min(10.0, 1.5)
    e, note = oe.epsilon_required(10.0, -2.0, TOL)
    assert e == pytest.approx(1.2) and "above 1" in note             # reported, not clipped
    e, note = oe.epsilon_required(10.0, 10.0 + 1e-6, TOL)
    assert e is None and "above the certified optimum" in note


# 6 ---------------------------------------------------------------- local renewals vs the global rule
def test_many_local_deviations_break_the_global_v2_threshold():
    g_star, eps = 10.0, 0.10
    thr = oe.g_min(g_star, eps)
    best_here, taken = g_star, []
    for _ in range(3):                    # each step keeps 92% of the best growth still reachable from its state
        v = 0.92 * best_here
        assert v >= (1 - eps) * best_here                     # locally within epsilon (renewed reference)
        taken.append(v)
        best_here = v
    assert oe.admissible(taken[0], thr) and not oe.admissible(taken[1], thr)


def test_global_v2_rule_detects_local_breach_on_a_real_market():
    from trilevel_v1.oracle_family import path_action
    found = 0
    for seed in range(40, 56):
        m = random_market(np.random.default_rng(seed), 60, gaps=False, funding=False)
        hz = horizon(m)
        g = ob.prepare(hz)
        s = ob.solve_family(g, None, 1)
        g_star = G(s.objective)
        if g_star <= 0:
            continue
        for eps in (0.01, 0.02, 0.05):
            thr = oe.g_min(g_star, eps)
            for t1 in range(2, hz.L - 20, 7):
                d1 = ob.state_at(g, s.trades, t1)
                pa = path_action(s.trades, d1)
                for r1 in ob.action_values(g, d1, None, 1):
                    if not r1["legal"] or r1["action"] == pa or not (thr < r1["log_Q"] < g_star):
                        continue
                    p1 = ob.full_path(s.trades, d1, r1, hz.L)
                    for t2 in range(t1 + 2, hz.L - 1, 3):
                        rows2 = ob.action_values(g, ob.state_at(g, p1, t2), None, 1)
                        gmax = max(x["log_Q"] for x in rows2 if x["legal"])
                        for r2 in rows2:
                            if r2["legal"] and r2["log_Q"] >= (1 - eps) * gmax and r2["log_Q"] < thr:
                                fp = ob.full_path(p1, ob.state_at(g, p1, t2), r2, hz.L)
                                gf = G(replay(hz, fp).summary["equity_final"])
                                assert not oe.admissible(gf, thr, TOL) and abs(gf - r2["log_Q"]) < 1e-9
                                found += 1
                                break
                        if found:
                            return
    assert found


# 7 ---------------------------------------------------------------- units: log Q_terminal, Q_log, delta_log
def test_q_log_is_normalised_by_the_period_start_equity_mid_period():
    m = random_market(np.random.default_rng(9), 300)
    g = ob.prepare(horizon(m))
    s = ob.solve_family(g, None, 1)
    t = int(s.trades["exit"][len(s.trades) // 2]) + 1          # after several closed trades: cash != E0
    d = ob.state_at(g, s.trades, t)
    assert d.cash != g.equity0
    rows = {r["action"]: r for r in ob.action_values(g, d, None, 1)}
    ref = rows["hold" if d.side else "wait"]
    g_star = G(s.objective)
    for r in rows.values():
        if not r["legal"]:
            continue
        assert abs(r["log_Q"] - (math.log(r["Q"]) - math.log(g.equity0))) < 1e-12   # E_initial, not d.cash
        assert abs(r["delta_log"] - (r["log_Q"] - ref["log_Q"])) < 1e-12
        thr = oe.g_min(g_star, 0.05)
        assert oe.admissible(r["log_Q"], thr) == oe.admissible(math.log(r["Q"]), thr + math.log(g.equity0))
    # the raw log(Q_terminal) is not in G units, and the advantage vs wait/hold is a different quantity
    assert math.log(ref["Q"]) > ref["log_Q"] + 9 and ref["delta_log"] == 0.0 != ref["log_Q"]


# 8 ---------------------------------------------------------------- huge G_star without exp(G_star)
def test_huge_g_star_stays_finite_without_materialising_equity():
    g_star = 1000.0                                  # exp(1000) overflows float64: never computed
    with pytest.raises(OverflowError):
        math.exp(g_star)
    for eps in (0, 0.01, 0.1, 1):
        thr = oe.g_min(g_star, eps)
        assert math.isfinite(thr)
        assert oe.admissible(999.0, thr) == (999.0 >= thr)
        assert math.isfinite(oe.wealth_loss_equivalent(eps, g_star))
    assert oe.epsilon_required(g_star, 990.0, TOL)[0] == pytest.approx(0.01)
    assert oe.classify_path(850.0, 900.0, 1000.0, 0.1) == oe.UNRESOLVED
    assert oe.classify_path(800.0, 900.0, 1000.0, 0.1) == oe.REJECTED
    assert oe.classify_path(901.0, 900.0, 1000.0, 0.1) == oe.ACCEPTED


# 9 ---------------------------------------------------------------- versioned outputs; references independent of eps
def test_new_run_keys_do_not_collide_and_optimum_has_no_epsilon_input():
    assert oe.V2 in oe.OUT_SUBDIR and oe.V1 not in oe.OUT_SUBDIR
    for f in (ob.solve_family, ob.action_values):
        assert not any("eps" in p for p in inspect.signature(f).parameters)
    src = inspect.getsource(oe.run_correction)
    for name in ("audit_action_values_v2.parquet", "thresholds_v2.parquet", "candidate_paths_v2.parquet",
                 "epsilon_v2_summary.json"):
        assert name in src
    assert "out_dir / " in src and "per.dir / f\"audit_" in src           # writes only under the v2 subdir
    from trilevel_v1.oracle_common import CONFIG_DIR
    cfg2 = json.loads((CONFIG_DIR / "oracle_epsilon_v2.json").read_text(encoding="utf-8"))
    fam = json.loads((CONFIG_DIR / "oracle_family.json").read_text(encoding="utf-8"))
    assert cfg2["epsilon_semantics"] == oe.V2
    assert fam["axes"]["epsilon"]["epsilon_semantics"] == oe.V1 == fam["audit"]["epsilon_semantics"]


# 10 ---------------------------------------------------------------- witnesses replay to the v2 threshold
def test_v2_witnesses_replay_above_g_min_and_respect_f_hmin():
    from trilevel_v1.oracle_family import _check_fh, path_action
    checked = 0
    for seed in (21, 22, 23):
        m = random_market(np.random.default_rng(seed), 200)
        hz = horizon(m)
        g = ob.prepare(hz)
        for K, h in ((None, 1), (4, 3), (2, 10)):
            s = ob.solve_family(g, K, h)
            g_star = G(s.objective)
            if g_star <= TOL:
                continue
            for eps in (0.05, 0.25, 1.0):
                thr = oe.g_min(g_star, eps)
                cands = []
                for t in range(3, hz.L - 3, 17):
                    d = ob.state_at(g, s.trades, t)
                    pa = path_action(s.trades, d)
                    cands += [(r["Q"], t, r, d) for r in ob.action_values(g, d, K, h)
                              if r["legal"] and r["action"] != pa and oe.admissible(r["log_Q"], thr)]
                if not cands:
                    continue
                q, t, r, d = min(cands, key=lambda x: (x[0], x[1]))
                fp = ob.full_path(s.trades, d, r, hz.L)
                gf = G(replay(hz, fp).summary["equity_final"])
                assert oe.admissible(gf, thr, TOL) and _check_fh(fp, K, max(1, h))
                checked += 1
    assert checked >= 5


# 11 ---------------------------------------------------------------- BOUNDS_ONLY statuses
def test_bounds_only_paths_and_q_intervals():
    lo, hi, eps = 110.9, 145.4, 0.10
    assert oe.g_min(lo, eps) == pytest.approx(99.81) and oe.g_min(hi, eps) == pytest.approx(130.86)
    assert oe.classify_path(131.0, lo, hi, eps) == oe.ACCEPTED
    assert oe.classify_path(99.0, lo, hi, eps) == oe.REJECTED
    assert oe.classify_path(120.0, lo, hi, eps) == oe.UNRESOLVED
    # substituting L* as the exact optimum would wrongly accept 120
    assert oe.admissible(120.0, oe.g_min(lo, eps)) and oe.classify_path(120.0, lo, hi, eps) != oe.ACCEPTED
    assert oe.classify_path(None, lo, hi, eps) == oe.REJECTED
    assert oe.classify_path(0.0, lo, hi, 1.0) == oe.ACCEPTED                    # epsilon = 1: threshold 0
    assert oe.classify_path(120.0, 120.0, 120.0, 0.0) == oe.ACCEPTED            # exact optimum = binary rule
    assert oe.classify_q(131.0, 140.0, lo, hi, eps, lo_has_witness=True) == oe.ACCEPTED
    assert oe.classify_q(131.0, 140.0, lo, hi, eps, lo_has_witness=False) == oe.UNRESOLVED
    assert oe.classify_q(90.0, 99.0, lo, hi, eps, lo_has_witness=True) == oe.REJECTED
    assert oe.classify_q(100.0, 135.0, lo, hi, eps, lo_has_witness=True) == oe.UNRESOLVED
    assert oe.classify_q(0.0, 5.0, lo, hi, 1.0, lo_has_witness=True) == oe.ACCEPTED
    with pytest.raises(ValueError):
        oe.classify_path(100.0, hi, lo, eps)


# 12 ---------------------------------------------------------------- reuse of the re-run audit (local data)
def test_reused_audit_keeps_the_off_reference_states():
    from trilevel_v1.oracle_common import results_root
    d = results_root() / "family" / "full" / "615f4b7bd27e989d_6a7e67a71486a96b"
    p = d / oe.OUT_SUBDIR / "audit_action_values_v2.parquet"
    if not p.exists():
        pytest.skip("correction run not present on this machine")
    import polars as pl
    new = pl.read_parquet(p)
    old = pl.read_parquet(d / "audit_action_values.parquet")
    assert new.height == old.height == 153
    assert new.select(["config", "state"]).unique().height == old.select(["config", "state"]).unique().height
    key = ["config", "state", "action"]
    j = new.join(old.select(key + ["Q", "t", "off_ref_kind"]), on=key, how="inner", suffix="_old")
    assert j.height == 153 and (j["t"] == j["t_old"]).all()
    assert j.filter(pl.col("legal"))["Q"].equals(j.filter(pl.col("legal"))["Q_old"])
    off = j.filter(~pl.col("on_reference"))
    assert off.height > 0 and (off["off_ref_kind"] == off["off_ref_kind_old"]).all()
