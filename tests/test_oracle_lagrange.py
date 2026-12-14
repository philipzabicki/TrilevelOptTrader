"""Lagrangian Oracle prototype (oracle_lagrange) vs the exact layered budget solver (oracle_budget).

Checks fixed before running: at lam = 0 the penalised pass is the unlimited solver (identical trades and objective);
for a target K the returned path is identical (trades and objective, exact float equality) to solve_family at the
returned count; the returned count is <= K and the reachable count above is > K; the parallel lam search returns
the same path as the sequential one; the certificate is a valid upper bound (non-negative gap)."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1 import oracle_budget as ob
from trilevel_v1 import oracle_lagrange as lg
from trilevel_v1.market import horizon

from test_oracle_v1 import NS_MIN, NS_MS, T_2025, mk


def market(seed, n):
    rng = np.random.default_rng(seed)
    v = 0.0012 * np.exp(np.cumsum(rng.normal(0, 0.02, n)).clip(-2, 2))
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 1, n) * v))
    cl = px * np.exp(rng.normal(0, 1, n) * v * 0.5)
    valid = rng.random(n) > 0.01
    valid[0] = True
    settle = [(T_2025 + i * NS_MIN + 5 * NS_MS, float(rng.normal(1e-5, 2e-5)), float(px[i - 1]))
              for i in range(60, n, 60)]
    return mk(px, cl, valid, settle=settle)


@pytest.mark.parametrize("terminal", ["mtm_v2", "close_v1"])
@pytest.mark.parametrize("h", [1, 4, 15])
def test_lam0_is_the_unlimited_solver(terminal, h):
    g = ob.prepare(horizon(market(5, 3000)), terminal=terminal)
    r = lg.solve_penalized(g, h, 0.0)
    obj, tr, _, _ = ob._solve_unlimited(g, ob.eff_hold(h), ob.Start(t0=1, cash=g.equity0))
    assert np.array_equal(r.trades, tr)
    assert r.E == obj


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("h", [1, 4, 15])
@pytest.mark.parametrize("frac", [0.1, 0.5])
def test_path_equals_exact_budget_optimum_at_its_count(seed, h, frac):
    g = ob.prepare(horizon(market(seed, 3000)), terminal="mtm_v2")
    n0 = lg.solve_penalized(g, h, 0.0).n
    K = max(1, int(n0 * frac))
    s = lg.solve_lagrange(g, K, h)
    assert s.n_trades <= K < s.above.n
    ex = ob.solve_family(g, s.n_trades, h)
    assert np.array_equal(s.trades, ex.trades)
    assert s.objective == ex.objective
    sp = lg.solve_lagrange(g, K, h, threads=3)
    assert sp.n_trades == s.n_trades and np.array_equal(sp.trades, s.trades)
    c = lg.certificate(g, s)
    assert c["certified_gap_log"] >= 0.0


def test_unlimited_fits_budget():
    g = ob.prepare(horizon(market(3, 2000)), terminal="mtm_v2")
    n0 = lg.solve_penalized(g, 4, 0.0).n
    s = lg.solve_lagrange(g, n0 + 5, 4)
    assert s.status == "UNLIMITED_FITS" and s.n_trades == n0 and s.lam == 0.0


def test_huge_lam_and_tiny_budget_threads():
    """The ramp is capped at lam_max (flat optimal beyond it); discount underflow is not an error."""
    g = ob.prepare(horizon(market(4, 3000)), terminal="mtm_v2")
    r = lg.solve_penalized(g, 4, 5e3)
    assert r.n == 0 and r.E == g.equity0
    for K in (0, 1, 2):
        s = lg.solve_lagrange(g, K, 4, threads=16)
        assert s.n_trades <= K
        ex = ob.solve_family(g, s.n_trades, 4)
        assert s.objective == ex.objective


def test_certificate_covers_the_target_count():
    g = ob.prepare(horizon(market(1, 3000)), terminal="mtm_v2")
    n0 = lg.solve_penalized(g, 4, 0.0).n
    for K in range(max(1, n0 // 3), max(2, n0 // 3) + 6):
        s = lg.solve_lagrange(g, K, 4)
        c = lg.certificate(g, s)
        exK = ob.solve_family(g, K, 4)
        import math
        assert math.log(exK.objective) <= c["log_upper_bound_K"] + 1e-12
        assert c["gap_to_K_log"] >= c["certified_gap_log"] - 1e-15
