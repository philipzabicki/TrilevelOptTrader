"""Oracle V1 population pieces: Student execution rule, causal features, fold labels, Pareto/knee."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1 import features_v1 as fv
from trilevel_v1 import pareto
from trilevel_v1.market import horizon
from trilevel_v1.oracle_solver import OracleParams, solve
from trilevel_v1.oracle_targets import build_targets, position_during, trainable_mask
from trilevel_v1.replay import replay
from trilevel_v1.student import NODEC, desired_from_proba, signals_to_trades, to_trades

from test_oracle_v1 import T_2025, mk


def test_signals_expire_on_non_executable_open_and_reverse():
    v = [True] * 10
    v[4] = False
    m = mk(np.linspace(100_000, 101_000, 10), valid=v)
    hz = horizon(m)
    d = np.array([1, 1, -1, 1, NODEC, 0, 1, 1, 1, 1], np.int8)
    ent, ext, sd, term = signals_to_trades(d, hz.exe, hz.L)
    tr = to_trades(ent, ext, sd, term)
    # t=0 -> fill at 1 (long); t=2 -> reverse at 3; t=3 wants long but open 4 is a gap -> expires;
    # t=4 no decision; t=5 flat at 6? exe[6] needs valid 5 and 6 -> yes: close short at 6; t=6 long at 7; terminal
    assert [(int(a), int(b), int(c), bool(t)) for a, b, c, t in tr] == [(1, 3, 1, False), (3, 6, -1, False),
                                                                         (7, hz.L + 1, 1, True)]
    r = replay(hz, tr)
    assert r.summary["n_trades"] == 3 and r.summary["n_terminal"] == 1


def test_desired_rule():
    p = np.array([[0.1, 0.2, 0.7], [0.45, 0.1, 0.45], [0.5, 0.3, 0.2], [0.3, 0.4, 0.3]])
    d = desired_from_proba(p, 0.4, np.array([True, True, True, False]))
    assert d.tolist() == [1, 1, -1, NODEC]
    assert desired_from_proba(p, 0.6, np.ones(4, bool)).tolist() == [1, 0, 0, 0]


def test_features_are_causal_and_break_on_gaps():
    rng = np.random.default_rng(37)
    n = 3000
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    v = np.ones(n, bool)
    v[1500:1503] = False
    m = mk(px, px * np.exp(rng.normal(0, 2e-4, n)), v,
           settle=[(T_2025 + i * 60_000_000_000 + 40_000_000, 1e-5 * (i % 7), 1e5) for i in range(60, n, 60)])
    names = list(fv.BASE) + fv.candidate_names({"ret": {"w": [3, 240]}, "rvr": {"pair": [[5, 60]]},
                                                 "rng": {"w": [60]}, "ema": {"span": [30]}, "flow": {"w": [15]},
                                                 "fund": {"kind": ["last", "ma24"]}})
    a = {nm: fv.FeatureBuilder(m).compute(nm) for nm in names}
    cut = 2200
    m2 = mk(np.r_[px[:cut + 1], px[cut + 1:] * 1.3], np.r_[m.close[:cut + 1], m.close[cut + 1:] * 0.7], v,
            settle=[(s, r * (1 if s < m.t_ns[cut] + 60_000_000_000 else -5), p)
                    for s, r, p in zip(m.settle_ns, m.rate, m.ref_px)])
    b = {nm: fv.FeatureBuilder(m2).compute(nm) for nm in names}
    for nm in names:
        assert np.array_equal(a[nm][:cut + 1], b[nm][:cut + 1], equal_nan=True), nm      # future changes nothing
    assert np.isnan(a["ret_240"][1503 + 100]) and not np.isnan(a["ret_240"][1503 + 240])  # warm-up after the gap
    assert np.isnan(a["ret_1"][1500:1504]).all()


def test_fold_labels_from_prefix_do_not_use_later_data():
    rng = np.random.default_rng(3)
    n = 2000
    px = 100_000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    cl = px * np.exp(rng.normal(0, 3e-4, n))
    m = mk(px, cl)
    cut = 1200
    hz_pre = horizon(m.slice(0, cut))
    m2 = mk(np.r_[px[:cut], px[cut:] * 0.5], np.r_[cl[:cut], cl[cut:] * 0.5])   # a different future only
    hz_pre2 = horizon(m2.slice(0, cut))
    p = OracleParams(min_hold=15)
    s1, s2 = solve(hz_pre, p), solve(hz_pre2, p)
    assert np.array_equal(s1.trades, s2.trades)        # prefix labels are independent of the future
    t = build_targets(hz_pre, s1.trades, "x")
    assert (t["label_dependency_end"].dt.epoch("ns") <= m.t_ns[cut - 1] + 60_000_000_000).all()
    pos, _ = position_during(hz_pre, s1.trades)
    assert trainable_mask(hz_pre).sum() > 0 and len(pos) == cut


def test_pareto_front_and_knee():
    ids = ["a", "b", "c", "d", "e"]
    X = np.array([10.0, 8.0, 5.0, 2.0, 4.0])
    Y = np.array([0.0, 0.5, 0.9, 1.0, 0.3])
    assert pareto.front(ids, X, Y) == ["a", "b", "c", "d"]
    k = pareto.knee(ids, X, Y)
    assert k["knee"] in ("b", "c") and k["status"] == "knee"
    # degenerate fronts are reported, not forced
    assert pareto.knee(["a", "b"], np.array([1.0, 2.0]), np.array([1.0, 2.0]))["status"].startswith("degenerate")
    s = pareto.select(["a", "b"], np.array([1.0, 2.0]), np.array([2.0, 1.0]))
    assert s["selected"] == "a" and s["rule"].startswith("max_Y")
    # collinear front -> no clear knee
    k2 = pareto.knee(["a", "b", "c"], np.array([3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0]))
    assert k2["status"] == "no_clear_knee"
