"""Gap repair (market_feature_repair_mc_v1), BASE25-mc adapter and the experimental metric engine (instruction
2026-11-14 NAPRAWA_LUK). Synthetic arrays only (fast); the real-data checks are repair_mc_check."""
from __future__ import annotations

import copy
import math

import numpy as np
import polars as pl
import pytest

from trilevel_v1 import base25mc, base_features as bf, repair_mc as rm
from trilevel_v1.featgen import mcmp

NS = bf.NS_MIN


def small_cfg():
    cfg = copy.deepcopy(rm.load_config())
    cfg["calibration"]["window_minutes"] = 3000
    cfg["calibration"]["min_prefix_real_minutes"] = 200
    cfg["extra_fields"]["donor_grid"]["min_donors"] = 8
    return cfg


def market(n=12000, seed=1, gaps=((5000, 5001), (7000, 7002), (9000, 9042))):
    rng = np.random.default_rng(seed)
    c = np.round(100000 * np.exp(np.cumsum(rng.normal(0, 3e-4, n))))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.integers(0, 30, n)
    l = np.minimum(o, c) - rng.integers(0, 30, n)
    v = np.round(rng.lognormal(1.5, 1.0, n) * 1e5) / 1e5 + 1e-5
    tc = np.maximum(1, rng.poisson(100, n))
    ve8 = np.round(v * 1e8).astype(np.int64)
    tb = (np.round(rng.uniform(0, 1, n) * ve8 / 1000) * 1000).astype(np.int64)
    vw = l + rng.uniform(0, 1, n) * (h - l)
    a = {"ms": (1_740_000_000 // 60 + np.arange(n)) * NS, "obs": np.ones(n, bool), "open": o.astype(float),
         "high": h.astype(float), "low": l.astype(float), "close": c.astype(float), "volume_btc": ve8 / 1e8,
         "volume_quote": vw * ve8 / 1e8, "taker_buy_volume_btc": tb / 1e8, "trade_count": tc.astype(np.int64),
         "volume_btc_e8": ve8, "taker_buy_volume_btc_e8": tb}
    for k in ("open", "high", "low", "close"):
        a[f"{k}_e8"] = (a[k].astype(np.int64)) * 100_000_000
    for s, e in gaps:
        a["obs"][s:e] = False
        for k in ("open", "high", "low", "close", "volume_btc", "volume_quote", "taker_buy_volume_btc"):
            a[k][s:e] = np.nan
        for k in ("trade_count", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc_e8", "taker_buy_volume_btc_e8"):
            a[k][s:e] = 0
    return a


def test_gap_runs_length_one_and_two():
    m = np.zeros(10, bool)
    m[[2, 5, 6]] = True
    assert rm.gap_runs(m) == [(2, 3), (5, 7)]


def test_bridge_anchors_physics_and_observed_unchanged():
    cfg = small_cfg()
    a = market()
    r, recs = rm.repair(a, cfg, 37)
    assert len(recs) == 3 and all(g["anchor_kind"] == "bridge" for g in recs)
    for g in recs:
        s, e = g["start_row"], g["end_row"]
        assert r["open"][s] == a["close"][s - 1]
        assert r["close"][e - 1] == a["open"][e]
        assert np.all(r["open"][s + 1:e] == r["close"][s:e - 1])
    assert rm.check_physics(r, np.flatnonzero(r["synthetic"]))["ok"]
    obs = a["obs"]
    for k in ("open", "high", "low", "close", "volume_btc", "trade_count", "volume_btc_e8"):
        assert np.array_equal(r[k][obs], a[k][obs])


def test_initial_gap_backward_and_pending_without_calibration():
    cfg = small_cfg()
    a = market(gaps=((0, 3), (5000, 5002)))
    r, recs = rm.repair(a, cfg, 37)
    g0 = recs[0]
    assert g0["anchor_kind"] == "right_only_backward" and g0["calibration_kind"] == "initial_first_30d"
    assert r["close"][2] == a["open"][3]
    # rows before the initial calibration end are not available earlier than that end
    W = cfg["calibration"]["window_minutes"]
    assert np.all(r["row_available_ns"][:W] == a["ms"][0] + W * NS)
    ap = {k: (v[:1000] if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    rp, rec_p = rm.repair(ap, cfg, 37)
    assert rec_p[0]["status"] == "PENDING_CALIBRATION" and np.isnan(rp["close"][0])


def test_rng_bound_to_gap_id_not_to_gap_count():
    cfg = small_cfg()
    a1 = market(gaps=((9000, 9010),))
    a2 = market(gaps=((2000, 2005), (9000, 9010)))       # an extra earlier gap outside the calibration window
    r1, _ = rm.repair(a1, cfg, 37)
    r2, _ = rm.repair(a2, cfg, 37)
    for k in ("open", "high", "low", "close", "volume_btc_e8", "trade_count", "taker_buy_volume_btc_e8"):
        assert np.array_equal(r1[k][9000:9010], r2[k][9000:9010])
    r3, _ = rm.repair(a1, cfg, 38)
    assert not np.array_equal(r1["close"][9000:9009], r3["close"][9000:9009])


def test_stream_equals_batch_with_restart_mid_gap(tmp_path):
    cfg = small_cfg()
    a = market()
    r, _ = rm.repair(a, cfg, 37)
    n = a["ms"].size
    st = rm.RepairStream(cfg, 37, n)
    for i in range(n):
        if i in (7001, 9020):
            st.to_npz(tmp_path / "s.npz")
            st = rm.RepairStream.from_npz(tmp_path / "s.npz", cfg, 37)
        st.feed({k: a[k][i] for k in rm.RepairStream.FIELDS})
    for k in ("open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count", "taker_buy_volume_btc_e8"):
        assert np.array_equal(st.out[k], r[k], equal_nan=True)
    assert np.array_equal(st.emit_ns, r["row_available_ns"])
    assert r["row_available_ns"][9000] == a["ms"][9042] + NS     # available at the bar end of the right anchor


def test_prefix_invariance_of_available_rows():
    cfg = small_cfg()
    a = market()
    r, _ = rm.repair(a, cfg, 37)
    p = 9020                                                   # inside the 42-minute gap
    ap = {k: (v[:p] if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    rp, _ = rm.repair(ap, cfg, 37, end_ns=int(a["ms"][p - 1] + NS))
    assert np.array_equal(rp["close"][:9000], r["close"][:9000])
    assert np.all(rp["row_available_ns"][9000:p] >= a["ms"][p - 1] + NS)


def test_adapter_new_view_only():
    view = pl.DataFrame({"minute_start": pl.Series([0, NS, 2 * NS]).cast(pl.Datetime("ns", "UTC")),
                         "open": [1.0, 1.0, 1.0], "high": [1.0, 1.0, 1.0], "low": [1.0, 1.0, 1.0],
                         "close": [1.0, 1.0, 1.0], "volume_btc": [1.0, 1.0, 1.0],
                         "status": ["trades", "synthetic_mc", "source_gap"],
                         "quality": ["valid", "repaired_mc_v1", "source_gap"],
                         "origin": ["observed", "synthetic", "missing"]})
    new = base25mc.bar_inputs_mc(view)
    old = bf.bar_inputs(view)
    assert new["has_candle"].tolist() == [True, True, False]
    assert old["has_candle"].tolist() == [True, False, False]       # the old validation is not relaxed


# ------------------------------------------------------------------------------------------------ metric engine
def test_knn_ce_manual_and_one_hot():
    rng = np.random.default_rng(0)
    Qtr = rng.dirichlet([1, 1, 1], 20)
    Qv = rng.dirichlet([1, 1, 1], 3)
    DX = rng.random((3, 20))
    prior = mcmp.soft_prior(Qtr, 0.5)
    ce = np.empty(3)
    tt = np.empty(3, np.int64)
    mcmp.knn_ce(DX, 1.0, np.empty((3, 0)), np.empty((20, 0)), 0.0, 20, Qtr, prior, 1.0, Qv, ce, tt)
    p = (Qtr.sum(0) + prior) / (Qtr.sum() + 1.0)                    # k = n_train: every row a neighbour
    assert np.allclose(ce, mcmp.ce_rows(np.tile(p, (3, 1)), Qv))
    oh = np.eye(3)[[0, 1, 2]]
    mcmp.knn_ce(DX, 1.0, np.empty((3, 0)), np.empty((20, 0)), 0.0, 20, Qtr, prior, 1.0, oh, ce, tt)
    assert np.allclose(ce, -np.log(p))                              # one-hot q = hard CE of the same p


def test_knn_fractional_ties():
    Qtr = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], float)
    DX = np.array([[0.0, 1.0, 1.0, 5.0]])                           # k = 2: one row below, two tied at d_k
    ce = np.empty(1)
    tt = np.empty(1, np.int64)
    prior = np.array([1 / 3, 1 / 3, 1 / 3])
    Qv = np.array([[0.2, 0.3, 0.5]])
    mcmp.knn_ce(DX, 1.0, np.empty((1, 0)), np.empty((4, 0)), 0.0, 2, Qtr, prior, 1.0, Qv, ce, tt)
    p = (np.array([1, 0.5, 0.5]) + prior) / 3.0
    assert tt[0] == 2 and math.isclose(ce[0], float(-(Qv[0] * np.log(p)).sum()))


def test_encoder_rank_missing_categorical_constant():
    X = np.array([[1.0, 0, 5, np.nan], [2.0, 1, 5, 1.0], [2.0, 2, 5, 2.0], [4.0, 0, 5, 3.0]])
    enc = mcmp.Encoder(X, ["a", "day_of_week", "c", "d"])
    assert enc.constant == 1 and enc.k_eff == 3
    s = enc.cols[0]
    u = enc._coords(s, np.array([2.0, 0.0, 9.0]))[:, 0]
    assert np.allclose(u, [(1 + 3) / 8, 0.0, 1.0])
    C = enc.transform(X)
    assert C.shape[1] == 1 + 3 + 2                                  # rank, one-hot of 3 days, rank + missing flag
    # every non-constant column has mean pairwise squared distance 1 / k_eff on the train rows
    for sp, sl in ((enc.cols[0], slice(0, 1)), (enc.cols[1], slice(1, 4)), (enc.cols[3], slice(4, 6))):
        c = C[:, sl]
        assert math.isclose(2 * c.var(axis=0).sum(), 1 / 3, rel_tol=1e-12)


def test_shifted_rows_and_sampling():
    v = np.array([100, 150, 199])
    assert mcmp.shifted_rows(v, 100, 100, 30).tolist() == [170, 120, 169]
    rows = np.arange(1000)
    s1 = mcmp.strat_sample(rows, 10, mcmp.rng_from({"x": 1}))
    s2 = mcmp.strat_sample(rows, 10, mcmp.rng_from({"x": 1}))
    assert np.array_equal(s1, s2) and np.all((s1 // 100) == np.arange(10))


def test_combine_degenerate_and_b_formula():
    a = mcmp.combine_a([{"L_X": 2.0, "L": [2.0] * 4, "status": "EMPTY_Z", "n_val": 5}])
    assert a["score"] == 0.0 and a["status"] == "EMPTY_Z"
    z = mcmp.combine_a([{"L_X": 0.0, "L": [0.0] * 4, "status": "OK", "n_val": 5}])
    assert z["status"] == "LX_ZERO" and z["score"] is None
    rng = np.random.default_rng(3)
    n = 3000
    X = rng.standard_normal((n, 2))
    S = rng.standard_normal(n)
    u = X[:, 0] + S
    q = np.exp(np.stack([np.zeros(n), u, -u], 1))
    q /= q.sum(1, keepdims=True)
    f = {"fold": 1, "train": np.arange(0, 2000), "val": np.arange(2000, 3000), "a": 2000, "b": 3000, "n_val": 1000}
    p = mcmp.FoldPrep(X, ["x0", "x1"], q, f, [300, 500, 700])
    assert p.eval_b(None, 16, 8, 1e-3, 1, "c", "e")["T"] == [0.0] * 4
    zc = p.z_coords(S[:, None], ["s"])
    r = p.eval_b(zc, 16, 8, 1e-3, 1, "c", "s")
    assert r["status"] == "OK" and r["T"][0] > max(r["T"][1:])
    qc = np.tile([0.2, 0.5, 0.3], (n, 1))
    pc = mcmp.FoldPrep(X, ["x0", "x1"], qc, f, [300, 500, 700])
    assert pc.eval_b(pc.z_coords(S[:, None], ["s"]), 16, 8, 1e-3, 1, "c", "s")["status"] == "NO_VARIATION"
    assert p.z_coords(np.full((n, 1), 3.0), ["k"]) is None          # constant Z = empty
