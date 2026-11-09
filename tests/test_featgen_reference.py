"""Deterministic BASE+ reference (featgen/reference.py): identical for any thread count and repeat; chronological OOF
uses only the past (predictions of block b do not change when targets of blocks >= b change); bins only from
block 0; the boosting reduces the in-sample loss on a planted signal."""
from __future__ import annotations

import numba
import numpy as np

from trilevel_v1.featgen import loss, reference

P = {"bins": 32, "lambda": 1.0, "learning_rate": 0.2, "depth": 3, "rounds": 12, "min_rows_leaf": 50,
     "train_row_stride": 1}


def _data(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[rng.random((n, 5)) < 0.02] = np.nan
    f = np.where(np.nan_to_num(X[:, 0]) > 0, 0.01, -0.01)
    y = np.column_stack([f, -f, 0 * f]) + rng.normal(0, 0.01, (n, 3))
    m = rng.random((n, 3)) < 0.8
    prob = {"y": np.where(m, y, 0.0), "m": m}
    block = np.repeat(np.arange(6), n // 6)
    edges = np.arange(7) * (n // 6)
    return X, prob, block, edges


def test_deterministic_across_threads_and_repeats():
    X, prob, block, edges = _data()
    nt = numba.get_num_threads()
    try:
        a, _ = reference.oof_reference("hist_gbdt", X, prob, block, edges, 10, P)
        b, _ = reference.oof_reference("hist_gbdt", X, prob, block, edges, 10, P)
        numba.set_num_threads(1)
        c, _ = reference.oof_reference("hist_gbdt", X, prob, block, edges, 10, P)
    finally:
        numba.set_num_threads(nt)
    assert np.array_equal(a, b, equal_nan=True) and np.array_equal(a, c, equal_nan=True)
    assert np.isnan(a[block == 0]).all() and np.isfinite(a[block >= 1]).all()


def test_oof_uses_only_the_past():
    X, prob, block, edges = _data()
    F, _ = reference.oof_reference("hist_gbdt", X, prob, block, edges, 10, P)
    for b in (2, 4):
        p2 = {"y": prob["y"].copy(), "m": prob["m"]}
        p2["y"][block >= b] = 5.0                     # change every target of blocks >= b
        X2 = X.copy()
        X2[block >= b] = 0.0                          # and their inputs (bins come from block 0 only)
        F2, _ = reference.oof_reference("hist_gbdt", X2, p2, block, edges, 10, P)
        assert np.array_equal(F[(block >= 1) & (block < b)], F2[(block >= 1) & (block < b)])


def test_learns_planted_signal():
    X, prob, block, edges = _data()
    F, info = reference.oof_reference("hist_gbdt", X, prob, block, edges, 10, dict(P, rounds=30))
    r = block >= 1
    assert loss.loss(F[r], prob["y"][r], prob["m"][r]) < 0.7 * loss.loss(np.zeros_like(F[r]), prob["y"][r], prob["m"][r])
    z, _ = reference.oof_reference("zero", X, prob, block, edges, 10, P)
    assert (z[r] == 0).all()
